"""
Hikrobot MV-CU020-90UM (spectrU 410mc) - spectrU Lab V1 (PyQt5)
----------------------------------------------------------------
Top-left tabs: "Main Screen", "Tab 2", "Tab 3".
Main Screen layout:
  - Left (14%): "Image Adjustment", "Camera Control", "Spectral Observation",
    "Saved datacube location", "Datacube Scan", and "Preview datacube".
  - Center (48%): Clean live preview with bottom-right pixel coordinate
    readout ("Height: ... | Width: ..."), horizontal feature readout bar
    ("N/A" when closed), and bottom Log panel.
  - Right (38%): Dynamic-aspect-ratio column-mean intensity / DN vs. band index
    or wavelength (nm) plot over sensor region Height [0:1024], Width [0:1800]
    + Wavelength Mapping section below it (2-pair linear, 3-pair polynomial,
    and 6-pair least-squares polynomial) + Cube Preview below it.

Exit: Close the window or click "Close Camera" before exiting.
"""

import io
import os
import struct
import sys
import threading
import time
import zipfile
from ctypes import *
from datetime import datetime
from pathlib import Path

import ctypes
from PIL import Image
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import QSplashScreen

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

def resource_path(relative_path):
    """Resolve asset paths in both normal Python runs and PyInstaller --onefile bundles."""
    base_path = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, relative_path)


def create_pil_splash(app, png_name="spectru_aqui_png.png", max_width=420):
    """Load and resize spectru_aqui_png.png with Pillow and show a frameless splash screen."""
    logo_path = resource_path(png_name)
    if not os.path.exists(logo_path):
        return None

    pil_img = Image.open(logo_path).convert("RGBA")
    if pil_img.width > max_width:
        ratio = max_width / float(pil_img.width)
        new_size = (max_width, max(1, int(round(pil_img.height * ratio))))
        pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)

    raw_bytes = pil_img.tobytes("raw", "RGBA")
    qimg = QImage(
        raw_bytes, pil_img.width, pil_img.height, pil_img.width * 4, QImage.Format_RGBA8888
    )
    pixmap = QPixmap.fromImage(qimg.copy())

    splash = QSplashScreen(pixmap, Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint)
    splash.setAttribute(Qt.WA_TranslucentBackground, True)
    splash.show()
    app.processEvents()
    return splash


MVIMPORT_PATH = resource_path(".")
sys.path.append(os.path.join(MVIMPORT_PATH, "MvImport"))

from MvCameraControl_class import *  # noqa: E402

DEFAULT_WIDTH = 2048
DEFAULT_HEIGHT = 1200
TARGET_MODEL_NAME = "MV-CU020-90UM"

# Full spectrum / hyperspectral cube spatial & spectral bounds
SPEC_ROW_START = 95
SPEC_ROW_END = 950
SPEC_COL_START = 0
SPEC_COL_END = 2000

# Row range used ONLY for live spectral plotting (e.g., illuminated middle band)
PLOT_ROW_START = 300
PLOT_ROW_END = 601

# Moving window for peak identification
PEAK_WINDOW_HALF_WIDTH = 25

# Fixed header length for streaming .npy inside .npz
NPY_FIXED_HEADER_LEN = 128


def _decode_c_str(raw_bytes):
    if isinstance(raw_bytes, bytes):
        data = raw_bytes
    else:
        try:
            data = bytes(raw_bytes)
        except TypeError:
            return str(raw_bytes).rstrip("\x00").strip()
    return data.decode("utf-8", errors="ignore").rstrip("\x00").strip()


def enum_usb_devices():
    """Enumerate connected USB3 Hikrobot devices safely and return list of dicts."""
    device_list = MV_CC_DEVICE_INFO_LIST()
    try:
        ret = MvCamera.MV_CC_EnumDevices(MV_USB_DEVICE, device_list)
    except Exception as exc:
        print(f"[USB Enum Warning] {exc}")
        return []

    if ret != 0:
        return []

    devices = []
    for i in range(int(device_list.nDeviceNum)):
        info = cast(device_list.pDeviceInfo[i], POINTER(MV_CC_DEVICE_INFO)).contents
        usb_info = info.SpecialInfo.stUsb3VInfo
        model = _decode_c_str(usb_info.chModelName)
        serial = _decode_c_str(usb_info.chSerialNumber)
        user_id = _decode_c_str(usb_info.chUserDefinedName)
        devices.append(
            {
                "index": i,
                "raw_info": info,
                "model": model,
                "serial": serial,
                "user_id": user_id,
            }
        )
    return devices


def get_float_bounds(cam, name, default_inc=1.0):
    """Return (cur, min, max, inc) or None."""
    st = MVCC_FLOATVALUE()
    memset(byref(st), 0, sizeof(st))
    if cam.MV_CC_GetFloatValue(name, st) != 0:
        return None
    inc = float(getattr(st, "fInc", 0.0) or 0.0)
    if inc <= 0.0:
        inc = float(default_inc)
    return float(st.fCurValue), float(st.fMin), float(st.fMax), inc


def get_int_cur(cam, name, default=None):
    st = MVCC_INTVALUE()
    memset(byref(st), 0, sizeof(st))
    if cam.MV_CC_GetIntValue(name, st) != 0:
        return default
    return int(st.nCurValue)


def get_pixel_format_label(cam):
    st = MVCC_ENUMVALUE()
    memset(byref(st), 0, sizeof(st))
    if cam.MV_CC_GetEnumValue("PixelFormat", st) != 0:
        return "N/A"
    val = int(st.nCurValue)
    if val == PixelType_Gvsp_Mono8:
        return "Mono8"
    entry = MVCC_ENUMENTRY()
    memset(byref(entry), 0, sizeof(entry))
    entry.nValue = val
    if cam.MV_CC_GetEnumEntrySymbolic("PixelFormat", entry) == 0:
        sym = _decode_c_str(entry.chSymbolic)
        return sym if sym else f"0x{val:x}"
    return f"0x{val:x}"


def compute_column_mean_spectrum(
    full_img,
    row_start=PLOT_ROW_START,
    row_end=PLOT_ROW_END,
    col_start=SPEC_COL_START,
    col_end=SPEC_COL_END,
):
    """Return (band_indices, mean_dn) for rows [row_start:row_end) and cols [col_start:col_end)."""
    h, w = full_img.shape[:2]
    r0 = min(max(0, int(row_start)), h)
    r1 = min(max(0, int(row_end)), h)
    c0 = min(max(0, int(col_start)), w)
    c1 = min(max(0, int(col_end)), w)
    if r1 <= r0 or c1 <= c0:
        return None, None

    roi = full_img[r0:r1, c0:c1]
    if roi.ndim == 3:
        roi_gray = roi.mean(axis=2)
    else:
        roi_gray = roi

    mean_dn = roi_gray.mean(axis=0).astype(np.float64)
    band_indices = np.arange(c0, c0 + len(mean_dn), dtype=np.float64)
    return band_indices, mean_dn


def fit_wavelength_coeffs(mode_label, xs, lambdas):
    """Fit pixel-to-wavelength polynomial coefficients for '2-Pair Linear',
    '3-Pair Polynomial', or '6-Pair Least-Squares'. Returns (coeffs, err_msg).
    """
    x_arr = np.asarray(xs, dtype=np.float64)
    l_arr = np.asarray(lambdas, dtype=np.float64)

    if np.any(~np.isfinite(x_arr)) or np.any(~np.isfinite(l_arr)):
        return None, "Wavelength mapping failed: non-finite values"

    if np.any(np.diff(x_arr) <= 0):
        return None, "Wavelength mapping failed: pixel x values must be strictly increasing"

    if mode_label == "2-Pair Linear":
        if len(x_arr) != 2:
            return None, "Wavelength mapping failed: requires 2 pairs"
        deg = 1
    elif mode_label == "3-Pair Polynomial":
        if len(x_arr) != 3:
            return None, "Wavelength mapping failed: requires 3 pairs"
        deg = 2
    elif mode_label == "6-Pair Least-Squares":
        if len(x_arr) != 6:
            return None, "Wavelength mapping failed: requires 6 pairs"
        deg = 3
    else:
        return None, f"Wavelength mapping failed: unknown mode '{mode_label}'"

    try:
        coeffs = np.polyfit(x_arr, l_arr, deg)
    except np.linalg.LinAlgError:
        return None, "Wavelength mapping failed: singular polynomial fit"

    if np.any(~np.isfinite(coeffs)):
        return None, "Wavelength mapping failed: invalid fitted coefficients"

    return coeffs, None


def _build_fixed_npy_header(shape, dtype_str="<u1", header_len=NPY_FIXED_HEADER_LEN):
    """Build a padded v1.0 .npy header of exact fixed byte length so the shape
    tuple can be patched in-place at the end of a streaming scan.
    """
    shape_str = ", ".join(str(int(d)) for d in shape) + ("," if len(shape) == 1 else "")
    dict_bytes = (
        f"{{'descr': '{dtype_str}', 'fortran_order': False, 'shape': ({shape_str}), }}"
    ).encode("ascii")
    # 10-byte preamble: magic (6) + version (2) + uint16 header_data_len (2)
    preamble_len = 10
    data_len = header_len - preamble_len
    pad_len = data_len - len(dict_bytes) - 1  # reserve 1 byte for trailing '\n'
    if pad_len < 0:
        raise ValueError("NPY header dictionary exceeds fixed header length")
    header_data = dict_bytes + (b" " * pad_len) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", data_len) + header_data


def _parse_npy_header(header_bytes):
    """Parse a v1.0/v2.0 .npy header and return (shape, dtype, total_header_bytes)."""
    if len(header_bytes) < 10 or header_bytes[:6] != b"\x93NUMPY":
        raise ValueError("Invalid .npy magic header")
    major, _minor = header_bytes[6], header_bytes[7]
    if major == 1:
        hlen = struct.unpack("<H", header_bytes[8:10])[0]
        offset = 10
    elif major == 2:
        hlen = struct.unpack("<I", header_bytes[8:12])[0]
        offset = 12
    else:
        raise ValueError(f"Unsupported .npy version {major}")
    meta = eval(header_bytes[offset : offset + hlen].decode("ascii"), {"__builtins__": {}})
    if meta.get("fortran_order", False):
        raise ValueError("Fortran-order .npy arrays are not supported")
    return tuple(meta["shape"]), np.dtype(meta["descr"]), offset + hlen


class StreamingNpzCubeWriter:
    """Streams cropped 2D sensor frames directly into an uncompressed (ZIP_STORED)
    'cube.npy' member inside a single .npz archive during scanning, then patches
    the exact line count in-place and appends wavelength/metadata arrays on close.
    """

    def __init__(self, target_dir, target_lines, frame_height, frame_width, dtype=np.uint8):
        self.target_dir = Path(target_dir)
        self.target_dir.mkdir(parents=True, exist_ok=True)
        self.target_lines = max(1, int(target_lines))
        self.frame_height = int(frame_height)
        self.frame_width = int(frame_width)
        self.dtype = np.dtype(dtype)
        self.dtype_descr = self.dtype.str

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.temp_path = self.target_dir / f".tmp_datacube_{timestamp}_{os.getpid()}.npz"
        self.lines_written = 0
        self._closed = False

        self._raw_file = open(self.temp_path, "w+b")
        self._zip = zipfile.ZipFile(self._raw_file, mode="w", compression=zipfile.ZIP_STORED)

        zinfo = zipfile.ZipInfo("cube.npy", date_time=time.localtime()[:6])
        zinfo.compress_type = zipfile.ZIP_STORED
        self._cube_stream = self._zip.open(zinfo, mode="w", force_zip64=True)

        # ZipFile.open() has just written the exact ZIP local header (including any ZIP64
        # extra bytes), so tell() is now the exact start byte of cube.npy in the file.
        self._npy_header_file_offset = self._raw_file.tell()

        init_header = _build_fixed_npy_header(
            (self.target_lines, self.frame_height, self.frame_width),
            dtype_str=self.dtype_descr,
        )
        self._cube_stream.write(init_header)
        self._cube_stream.flush()

    def write_line(self, cropped_2d):
        if self._closed:
            return
        arr = np.ascontiguousarray(cropped_2d, dtype=self.dtype)
        self._cube_stream.write(arr.tobytes())
        self.lines_written += 1

    def finalize(self, wave_coeffs=None, metadata=None):
        """Close the streaming cube entry, patch its exact line count, append
        wavelength/metadata entries into the same .npz, and rename to final path.
        Returns (final_Path_or_None, lines_written).
        """
        if self._closed:
            return None, self.lines_written
        self._closed = True

        count = self.lines_written
        if count <= 0:
            try:
                self._cube_stream.close()
                self._zip.close()
                self._raw_file.close()
            except Exception:
                pass
            if self.temp_path.exists():
                try:
                    self.temp_path.unlink()
                except OSError:
                    pass
            return None, 0

    # Finalize the ZIP entry for cube.npy (writes data descriptor / CRC32)
        self._cube_stream.close()

        # Patch the 128-byte .npy header in-place using the exact ZIP entry header size
        end_pos = self._raw_file.tell()
        cinfo = self._zip.getinfo("cube.npy")
        self._raw_file.seek(cinfo.header_offset)
        local_hdr = self._raw_file.read(30)
        fname_len, extra_len = struct.unpack("<HH", local_hdr[26:30])
        exact_npy_offset = cinfo.header_offset + 30 + fname_len + extra_len

        final_header = _build_fixed_npy_header(
            (count, self.frame_height, self.frame_width),
            dtype_str=self.dtype_descr,
        )
        self._raw_file.seek(exact_npy_offset)
        self._raw_file.write(final_header)
        self._raw_file.seek(end_pos)

        # Append small auxiliary arrays into the same single .npz file
        band_indices = np.arange(
            SPEC_COL_START, SPEC_COL_START + self.frame_width, dtype=np.float64
        )
        aux_arrays = {
            "band_indices": band_indices,
            "num_lines": np.array(count, dtype=np.int32),
            "row_range": np.array([SPEC_ROW_START, SPEC_ROW_END], dtype=np.int32),
            "col_range": np.array([SPEC_COL_START, SPEC_COL_END], dtype=np.int32),
        }
        if wave_coeffs is not None:
            coeffs_arr = np.asarray(wave_coeffs, dtype=np.float64)
            aux_arrays["wave_coeffs"] = coeffs_arr
            aux_arrays["wavelengths_nm"] = np.polyval(coeffs_arr, band_indices)

        if metadata:
            for k, v in metadata.items():
                aux_arrays[f"meta_{k}"] = np.array(v)

        for key, arr in aux_arrays.items():
            buf = io.BytesIO()
            np.save(buf, arr, allow_pickle=False)
            self._zip.writestr(f"{key}.npy", buf.getvalue(), compress_type=zipfile.ZIP_STORED)

        self._zip.close()
        self._raw_file.flush()
        self._raw_file.close()

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        final_path = self.target_dir / f"datacube_{timestamp}_{count}lines.npz"
        try:
            os.replace(self.temp_path, final_path)
        except OSError:
            final_path = self.temp_path
        return final_path, count


def _normalize_channel_u8(arr_2d):
    arr = np.asarray(arr_2d, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    p_min = float(np.percentile(arr, 2))
    p_max = float(np.percentile(arr, 98))
    if p_max <= p_min:
        p_max = p_min + 1.0
    norm = np.clip((arr - p_min) / (p_max - p_min), 0.0, 1.0)
    return (norm * 255.0).astype(np.uint8)


def _open_npz_cube_fast(path):
    """Return (cube_array_or_memmap, wavelengths_nm_or_None).
    Uses direct byte-offset np.memmap when 'cube.npy' is stored uncompressed
    (ZIP_STORED) inside the .npz so only requested bands are read from disk.
    Falls back to standard np.load for compressed .npz archives.
    """
    with zipfile.ZipFile(path, mode="r") as zf:
        names = set(zf.namelist())
        if "cube.npy" not in names:
            raise ValueError("Invalid datacube: missing 'cube' array")

        wavelengths = None
        if "wavelengths_nm.npy" in names:
            with zf.open("wavelengths_nm.npy", "r") as wf:
                wavelengths = np.load(io.BytesIO(wf.read()), allow_pickle=False)

        cinfo = zf.getinfo("cube.npy")
        if cinfo.compress_type == zipfile.ZIP_STORED:
            with open(path, "rb") as f:
                f.seek(cinfo.header_offset)
                local_hdr = f.read(30)
                fname_len, extra_len = struct.unpack("<HH", local_hdr[26:30])
                npy_start = cinfo.header_offset + 30 + fname_len + extra_len
                f.seek(npy_start)
                npy_hdr_probe = f.read(512)
                shape, dtype, npy_hdr_len = _parse_npy_header(npy_hdr_probe)
                data_offset = npy_start + npy_hdr_len

            cube_mm = np.memmap(
                path, dtype=dtype, mode="r", offset=data_offset, shape=shape
            )
            return cube_mm, wavelengths

    # Fallback for legacy compressed .npz files
    with np.load(path, allow_pickle=False) as data:
        cube = data["cube"]
        wl = data["wavelengths_nm"] if "wavelengths_nm" in data else None
        return cube, wl


def build_2d_preview_from_npz(filepath):
    """Load a saved .npz datacube and render a 2D image preserving natural spatial ratio,
    orienting height_roi along the vertical (height) axis and num_lines along the
    horizontal (width) axis to match the object/scene view.
    - If `wavelengths_nm` is present and valid for the spectral axis, render a false-color
      RGB 2D view across the stored wavelength span (R=high, G=mid, B=low nm).
    - Otherwise (band index / DN only), render a grayscale 2D view.
    Returns (preview_rgb_u8, mode_str, err_msg).
    """
    path = Path(filepath)
    if not path.exists() or not path.is_file():
        return None, None, f"Datacube not found: {path}"

    try:
        cube, wavelengths = _open_npz_cube_fast(path)
        if wavelengths is not None:
            wavelengths = np.asarray(wavelengths, dtype=np.float64)
    except Exception as exc:
        return None, None, f"Failed to read datacube: {exc}"

    if cube.ndim != 3 or cube.shape[0] == 0 or cube.shape[1] == 0 or cube.shape[2] == 0:
        return None, None, "Datacube is empty or not 3D (lines, height_roi, spectral)"

    num_bands = cube.shape[2]

    if (
        wavelengths is not None
        and wavelengths.ndim == 1
        and len(wavelengths) == num_bands
        and np.all(np.isfinite(wavelengths))
    ):
        w_min = float(np.min(wavelengths))
        w_max = float(np.max(wavelengths))
        if w_max > w_min:
            target_r = w_min + 0.80 * (w_max - w_min)
            target_g = w_min + 0.50 * (w_max - w_min)
            target_b = w_min + 0.20 * (w_max - w_min)
            idx_r = int(np.argmin(np.abs(wavelengths - target_r)))
            idx_g = int(np.argmin(np.abs(wavelengths - target_g)))
            idx_b = int(np.argmin(np.abs(wavelengths - target_b)))
        else:
            idx_r = min(num_bands - 1, int(round(0.80 * (num_bands - 1))))
            idx_g = min(num_bands - 1, int(round(0.50 * (num_bands - 1))))
            idx_b = min(num_bands - 1, int(round(0.20 * (num_bands - 1))))

        r_ch = _normalize_channel_u8(cube[:, :, idx_r].T)
        g_ch = _normalize_channel_u8(cube[:, :, idx_g].T)
        b_ch = _normalize_channel_u8(cube[:, :, idx_b].T)
        rgb = np.ascontiguousarray(np.stack([r_ch, g_ch, b_ch], axis=-1), dtype=np.uint8)
        return rgb, "RGB (wavelength nm)", None

    # Strided spectral average avoids reading all 2000 bands on memmapped cubes
    band_step = max(1, num_bands // 64)
    mean_spatial = np.mean(cube[:, :, ::band_step], axis=2, dtype=np.float32).T
    gray_u8 = _normalize_channel_u8(mean_spatial)
    rgb = np.ascontiguousarray(np.stack([gray_u8, gray_u8, gray_u8], axis=-1), dtype=np.uint8)
    return rgb, "Grayscale (band index / DN)", None


class GrabThread(QThread):
    """High-throughput acquisition thread keeping grab rate near AcquisitionFrameRate,
    with real-time streaming pushbroom/line-scan datacube collection directly to disk.
    """

    frame_ready = pyqtSignal(np.ndarray, int, int, object)
    telemetry_ready = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)
    cube_scan_progress = pyqtSignal(int, int)
    cube_scan_finished = pyqtSignal(object, int, int, bool)

    def __init__(self, cam, max_display_w=960, parent=None):
        super().__init__(parent)
        self.cam = cam
        self.max_display_w = max_display_w
        self._running = False
        self._plotting_enabled = False
        self._telem_interval = 0.25
        self._spec_interval = 0.08
        self._last_spec_time = 0.0

        self._scan_lock = threading.Lock()
        self._scan_active = False
        self._scan_target_lines = 0
        self._scan_freq_s = 0.02
        self._last_scan_time = 0.0
        self._cube_writer = None

    def set_plotting_enabled(self, enabled):
        self._plotting_enabled = bool(enabled)

    def start_cube_scan(self, total_lines, frequency_s, target_dir):
        r0 = max(0, SPEC_ROW_START)
        r1 = max(r0 + 1, SPEC_ROW_END)
        c0 = max(0, SPEC_COL_START)
        c1 = max(c0 + 1, SPEC_COL_END)
        crop_h = r1 - r0
        crop_w = c1 - c0

        writer = StreamingNpzCubeWriter(
            target_dir=target_dir,
            target_lines=total_lines,
            frame_height=crop_h,
            frame_width=crop_w,
            dtype=np.uint8,
        )
        with self._scan_lock:
            self._cube_writer = writer
            self._scan_target_lines = max(1, int(total_lines))
            self._scan_freq_s = max(0.0, float(frequency_s))
            self._last_scan_time = 0.0
            self._scan_active = True

    def stop_cube_scan(self, force=False):
        with self._scan_lock:
            was_active = self._scan_active
            self._scan_active = False
            writer = self._cube_writer
            self._cube_writer = None
            target_count = self._scan_target_lines
        if was_active and writer is not None:
            captured_count = writer.lines_written
            self.cube_scan_finished.emit(writer, captured_count, target_count, not force)

    def get_current_scan_count(self):
        with self._scan_lock:
            return self._cube_writer.lines_written if self._cube_writer is not None else 0

    def run(self):
        self._running = True
        frame_info = MV_FRAME_OUT_INFO_EX()
        buf_size = int(DEFAULT_WIDTH * DEFAULT_HEIGHT * 1.2)
        data_buf = (c_ubyte * buf_size)()

        dst_size = DEFAULT_WIDTH * DEFAULT_HEIGHT
        dst_buf = (c_ubyte * dst_size)()
        convert_param = MV_CC_PIXEL_CONVERT_PARAM()

        ret = self.cam.MV_CC_StartGrabbing()
        if ret != 0:
            self.error_occurred.emit(f"StartGrabbing failed (0x{ret:x})")
            return

        last_telem = time.perf_counter()
        grab_count = 0

        while self._running:
            memset(byref(frame_info), 0, sizeof(frame_info))
            r = self.cam.MV_CC_GetOneFrameTimeout(data_buf, buf_size, frame_info, 500)
            if r != 0:
                continue

            grab_count += 1
            h, w = int(frame_info.nHeight), int(frame_info.nWidth)

            if frame_info.enPixelType == PixelType_Gvsp_Mono8:
                img = np.frombuffer(data_buf, dtype=np.uint8, count=w * h).reshape((h, w))
            else:
                memset(byref(convert_param), 0, sizeof(convert_param))
                convert_param.nWidth = w
                convert_param.nHeight = h
                convert_param.pSrcData = data_buf
                convert_param.nSrcDataLen = frame_info.nFrameLen
                convert_param.enSrcPixelType = frame_info.enPixelType
                convert_param.enDstPixelType = PixelType_Gvsp_Mono8
                convert_param.pDstBuffer = dst_buf
                convert_param.nDstBufferSize = dst_size
                if self.cam.MV_CC_ConvertPixelType(convert_param) != 0:
                    continue
                img = np.frombuffer(dst_buf, dtype=np.uint8, count=w * h).reshape((h, w))

            now = time.perf_counter()

            finished_payload = None
            with self._scan_lock:
                if self._scan_active and self._cube_writer is not None:
                    if self._last_scan_time == 0.0 or (now - self._last_scan_time) >= self._scan_freq_s:
                        self._last_scan_time = now
                        r0 = max(0, min(SPEC_ROW_START, h))
                        r1 = max(r0 + 1, min(SPEC_ROW_END, h))
                        c0 = max(0, min(SPEC_COL_START, w))
                        c1 = max(c0 + 1, min(SPEC_COL_END, w))
                        cropped = img[r0:r1, c0:c1]

                        self._cube_writer.write_line(cropped)
                        curr_count = self._cube_writer.lines_written
                        target_count = self._scan_target_lines
                        self.cube_scan_progress.emit(curr_count, target_count)

                        if curr_count >= target_count:
                            self._scan_active = False
                            finished_payload = (self._cube_writer, curr_count, target_count)
                            self._cube_writer = None

            if finished_payload is not None:
                writer_done, cap_cnt, tgt_cnt = finished_payload
                self.cube_scan_finished.emit(writer_done, cap_cnt, tgt_cnt, True)

            spec_payload = None
            if self._plotting_enabled and (now - self._last_spec_time) >= self._spec_interval:
                bands, mean_dn = compute_column_mean_spectrum(
                    img,
                    row_start=PLOT_ROW_START,
                    row_end=PLOT_ROW_END,
                    col_start=SPEC_COL_START,
                    col_end=SPEC_COL_END,
                )
                if bands is not None and mean_dn is not None:
                    spec_payload = (bands, mean_dn)
                    self._last_spec_time = now

            if w > self.max_display_w:
                scale = self.max_display_w / float(w)
                disp_img = cv2.resize(
                    img,
                    (self.max_display_w, max(1, int(round(h * scale)))),
                    interpolation=cv2.INTER_NEAREST,
                )
            else:
                disp_img = img.copy()

            self.frame_ready.emit(disp_img, h, w, spec_payload)

            dt = now - last_telem
            if dt >= self._telem_interval:
                actual_acq_fps = grab_count / dt
                grab_count = 0
                last_telem = now

                exp_b = get_float_bounds(self.cam, "ExposureTime")
                gain_b = get_float_bounds(self.cam, "Gain", default_inc=0.01)
                acq_fps_b = get_float_bounds(
                    self.cam, "AcquisitionFrameRate", default_inc=0.01
                )
                res_fps_b = get_float_bounds(
                    self.cam, "ResultingFrameRate", default_inc=0.01
                )
                self.telemetry_ready.emit(
                    {
                        "format": get_pixel_format_label(self.cam),
                        "width": str(get_int_cur(self.cam, "Width", w)),
                        "height": str(get_int_cur(self.cam, "Height", h)),
                        "gain": f"{gain_b[0]:.2f} dB" if gain_b else "N/A",
                        "exposure": f"{exp_b[0]:.1f} us" if exp_b else "N/A",
                        "acq_fps": (
                            f"{actual_acq_fps:.2f} (set {acq_fps_b[0]:.1f})"
                            if acq_fps_b
                            else f"{actual_acq_fps:.2f}"
                        ),
                        "res_fps": f"{res_fps_b[0]:.2f}" if res_fps_b else "N/A",
                    }
                )

        self.cam.MV_CC_StopGrabbing()

    def stop(self):
        self._running = False
        with self._scan_lock:
            self._scan_active = False
            writer = self._cube_writer
            self._cube_writer = None
        self.wait(2000)
        if writer is not None:
            try:
                writer.finalize()
            except Exception:
                pass


class ParameterSliderRow(QWidget):
    """Slider + value readout + live [min, max] range label with optional piecewise scale."""

    value_changed = pyqtSignal(str, float)

    def __init__(
        self,
        param_name,
        unit,
        decimals=1,
        steps=2000,
        piecewise_mode=None,
        parent=None,
    ):
        super().__init__(parent)
        self.param_name = param_name
        self.unit = unit
        self.decimals = decimals
        self.steps = steps
        self.piecewise_mode = piecewise_mode
        self.min_val = 0.0
        self.max_val = 1.0
        self.inc_val = 1.0 if param_name == "ExposureTime" else 0.01
        self._block = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 6)
        layout.setSpacing(2)

        top_row = QHBoxLayout()
        self.lbl_title = QLabel(f"{param_name} ({unit})")
        self.lbl_title.setStyleSheet("font-weight: bold; font-size: 11px;")
        self.lbl_value = QLabel("--")
        self.lbl_value.setStyleSheet("font-size: 11px; color: #111;")
        top_row.addWidget(self.lbl_title)
        top_row.addStretch()
        top_row.addWidget(self.lbl_value)
        layout.addLayout(top_row)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, self.steps)
        self.slider.valueChanged.connect(self._on_slider_moved)
        layout.addWidget(self.slider)

        self.lbl_range = QLabel("Range: [N/A, N/A]")
        self.lbl_range.setStyleSheet("font-size: 10px; color: #444;")
        layout.addWidget(self.lbl_range)

    def _snap_to_step(self, val):
        clamped = min(max(float(val), self.min_val), self.max_val)
        if self.inc_val > 0:
            snapped = (
                self.min_val + round((clamped - self.min_val) / self.inc_val) * self.inc_val
            )
            return min(max(snapped, self.min_val), self.max_val)
        return clamped

    def _piecewise_segments(self):
        if self.piecewise_mode == "exposure":
            b1 = min(max(10000.0, self.min_val), self.max_val)
            b2 = min(max(100000.0, b1), self.max_val)
            return (
                (0.0, 0.40, self.min_val, b1),
                (0.40, 0.70, b1, b2),
                (0.70, 1.00, b2, self.max_val),
            )
        if self.piecewise_mode == "fps":
            b1 = min(max(200.0, self.min_val), self.max_val)
            b2 = min(max(5000.0, b1), self.max_val)
            return (
                (0.0, 0.30, self.min_val, b1),
                (0.30, 0.70, b1, b2),
                (0.70, 1.00, b2, self.max_val),
            )
        return ((0.0, 1.00, self.min_val, self.max_val),)

    def _val_to_fraction(self, val):
        if not self.piecewise_mode:
            span = max(self.max_val - self.min_val, 1e-9)
            return min(max((val - self.min_val) / span, 0.0), 1.0)

        for t0, t1, v0, v1 in self._piecewise_segments():
            if val <= v1 or t1 >= 1.0:
                if v1 <= v0 or t1 <= t0:
                    return t0
                frac_in_seg = min(max((val - v0) / (v1 - v0), 0.0), 1.0)
                return t0 + frac_in_seg * (t1 - t0)
        return 1.0

    def _fraction_to_val(self, frac):
        frac = min(max(float(frac), 0.0), 1.0)
        if not self.piecewise_mode:
            return self.min_val + frac * (self.max_val - self.min_val)

        for t0, t1, v0, v1 in self._piecewise_segments():
            if frac <= t1 or t1 >= 1.0:
                if t1 <= t0:
                    return v0
                seg_ratio = min(max((frac - t0) / (t1 - t0), 0.0), 1.0)
                return v0 + seg_ratio * (v1 - v0)
        return self.max_val

    def set_bounds_and_value(self, cur_val, min_val, max_val, inc_val=None):
        self._block = True
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        if inc_val is not None and float(inc_val) > 0:
            self.inc_val = float(inc_val)

        snapped = self._snap_to_step(cur_val)
        pos = int(round(self._val_to_fraction(snapped) * self.steps))
        self.slider.setValue(max(0, min(self.steps, pos)))
        self._update_labels(snapped)
        self._block = False

    def current_value(self):
        raw_val = self._fraction_to_val(self.slider.value() / float(self.steps))
        return self._snap_to_step(raw_val)

    def _update_labels(self, val):
        fmt = f"{{:.{self.decimals}f}}"
        self.lbl_value.setText(f"{fmt.format(val)} {self.unit}")
        self.lbl_range.setText(
            f"Range: [{fmt.format(self.min_val)}, {fmt.format(self.max_val)}] {self.unit}"
        )

    def _on_slider_moved(self, _pos):
        val = self.current_value()
        self._update_labels(val)
        if not self._block:
            self.value_changed.emit(self.param_name, val)


class AspectRatioPreviewLabel(QLabel):
    """QLabel that scales a stored QPixmap to maximize size inside its container
    while strictly preserving the image's original aspect ratio.
    """

    def __init__(self, text="N/A", parent=None):
        super().__init__(text, parent)
        self._source_pixmap = None
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)

    def set_source_rgb(self, rgb_u8):
        if rgb_u8 is None:
            self._source_pixmap = None
            self.clear()
            self.setText("N/A")
            return
        rgb_cont = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
        h, w = rgb_cont.shape[:2]
        bytes_per_line = int(rgb_cont.strides[0])
        qimg = QImage(rgb_cont.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self._source_pixmap = QPixmap.fromImage(qimg.copy())
        self._refresh_scaled_pixmap()

    def _refresh_scaled_pixmap(self):
        if self._source_pixmap is None or self._source_pixmap.isNull():
            return
        target_w = max(1, self.width() - 4)
        target_h = max(1, self.height() - 4)
        scaled = self._source_pixmap.scaled(
            target_w,
            target_h,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        super().setPixmap(scaled)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh_scaled_pixmap()


class ReflectancePlaceholderCanvas(QWidget):
    """Spectral curve widget with dynamic aspect ratio, wavelength mapping, cursor, and local peak."""

    CURVE_COLOR = "#696969"

    def __init__(self, aspect_ratio=0.72, min_height=220, max_height=520, parent=None):
        super().__init__(parent)
        self.aspect_ratio = float(aspect_ratio)
        self.min_height = int(min_height)
        self.max_height = int(max_height)
        self._plotting_active = False
        self._is_na_state = True
        self._curve_line = None
        self._wave_coeffs = None
        self._last_bands = None
        self._last_mean_dn = None
        self._last_x_vals = None

        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(260)

        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(0)

        fig = Figure(figsize=(5.2, 3.0), dpi=100)
        fig.patch.set_facecolor("#FFFFFF")
        self.canvas = FigureCanvas(fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.ax = fig.add_subplot(111)

        grid.addWidget(self.canvas, 0, 0)

        self.info_box = QFrame(self)
        self.info_box.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.info_box.setStyleSheet(
            "QFrame { background-color: rgba(255, 255, 255, 225); "
            "border: 1px solid #888888; border-radius: 2px; }"
        )
        box_lay = QVBoxLayout(self.info_box)
        box_lay.setContentsMargins(6, 2, 6, 2)
        box_lay.setSpacing(1)

        cursor_row = QHBoxLayout()
        cursor_row.setContentsMargins(0, 0, 0, 0)
        cursor_row.setSpacing(3)
        self.lbl_cursor_prefix = QLabel("Cursor:")
        self.lbl_cursor_prefix.setStyleSheet(
            "QLabel { color: #000000; font-size: 10px; font-weight: bold; "
            "background: transparent; border: none; }"
        )
        self.lbl_cursor_val = QLabel("N/A")
        self.lbl_cursor_val.setStyleSheet(
            f"QLabel {{ color: {self.CURVE_COLOR}; font-size: 10px; font-weight: bold; "
            "background: transparent; border: none; }}"
        )
        cursor_row.addWidget(self.lbl_cursor_prefix)
        cursor_row.addWidget(self.lbl_cursor_val)

        peak_row = QHBoxLayout()
        peak_row.setContentsMargins(0, 0, 0, 0)
        peak_row.setSpacing(3)
        self.lbl_peak_prefix = QLabel("Peak:")
        self.lbl_peak_prefix.setStyleSheet(
            "QLabel { color: #000000; font-size: 10px; font-weight: bold; "
            "background: transparent; border: none; }"
        )
        self.lbl_peak_val = QLabel("N/A")
        self.lbl_peak_val.setStyleSheet(
            f"QLabel {{ color: {self.CURVE_COLOR}; font-size: 10px; font-weight: bold; "
            "background: transparent; border: none; }}"
        )
        peak_row.addWidget(self.lbl_peak_prefix)
        peak_row.addWidget(self.lbl_peak_val)

        box_lay.addLayout(cursor_row)
        box_lay.addLayout(peak_row)

        grid.addWidget(self.info_box, 0, 0, alignment=Qt.AlignRight | Qt.AlignTop)
        self.info_box.setContentsMargins(0, 4, 6, 0)

        self.canvas.mpl_connect("motion_notify_event", self._on_mpl_motion)
        self.canvas.mpl_connect("axes_leave_event", self._on_mpl_leave)
        self.show_na()

    def is_wavelength_mapped(self):
        return self._wave_coeffs is not None

    def get_wavelength_coeffs(self):
        return None if self._wave_coeffs is None else self._wave_coeffs.copy()

    def set_wavelength_coeffs(self, coeffs):
        self._wave_coeffs = None if coeffs is None else np.asarray(coeffs, dtype=np.float64)
        self._curve_line = None
        if self._plotting_active and not self._is_na_state:
            self.canvas.draw_idle()
        else:
            self.show_na()

    def _x_label(self):
        return "Wavelength (nm)" if self.is_wavelength_mapped() else "Band Index (Pixel Width)"

    def _title_text(self):
        if self.is_wavelength_mapped():
            return "Intensity / DN vs. Wavelength (nm)"
        return "Intensity / DN vs. Band Index"

    def _transform_x(self, band_indices):
        if not self.is_wavelength_mapped():
            return np.asarray(band_indices, dtype=np.float64)
        return np.polyval(self._wave_coeffs, np.asarray(band_indices, dtype=np.float64))

    def _format_x_val(self, x_val):
        if self.is_wavelength_mapped():
            return f"{float(x_val):.2f} nm"
        return str(int(round(float(x_val))))

    def set_plotting_active(self, active):
        self._plotting_active = bool(active)
        if not self._plotting_active:
            self.reset_readouts()

    def reset_readouts(self):
        self.lbl_cursor_val.setText("N/A")
        self.lbl_peak_val.setText("N/A")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        w = event.size().width()
        if w > 0:
            raw_h = int(round(w * self.aspect_ratio))
            target_h = max(self.min_height, min(self.max_height, raw_h))
            if self.height() != target_h:
                self.setFixedHeight(target_h)

    def show_na(self):
        self._plotting_active = False
        self.ax.clear()
        self._curve_line = None
        self._is_na_state = True
        self._last_bands = None
        self._last_mean_dn = None
        self._last_x_vals = None
        self.reset_readouts()
        self.ax.set_title(self._title_text(), fontsize=10, fontweight="bold")
        self.ax.set_xlabel(self._x_label(), fontsize=9)
        self.ax.set_ylabel("Mean Intensity / DN", fontsize=9)
        x_default = self._transform_x(np.array([SPEC_COL_START, SPEC_COL_END], dtype=np.float64))
        self.ax.set_xlim(float(np.min(x_default)), float(np.max(x_default)))
        self.ax.set_ylim(0.0, 1.0)
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.grid(False)
        self.ax.text(
            0.5,
            0.5,
            "N/A",
            transform=self.ax.transAxes,
            ha="center",
            va="center",
            fontsize=18,
            fontweight="bold",
            color="#777777",
        )
        self.canvas.figure.tight_layout()
        self.canvas.draw()

    def update_spectrum(self, band_indices, mean_dn):
        if band_indices is None or mean_dn is None or len(mean_dn) == 0:
            return

        bands_arr = np.asarray(band_indices, dtype=np.float64)
        dn_arr = np.asarray(mean_dn, dtype=np.float64)
        x_vals = self._transform_x(bands_arr)

        self._last_bands = bands_arr
        self._last_mean_dn = dn_arr
        self._last_x_vals = x_vals

        if self._is_na_state or self._curve_line is None:
            self.ax.clear()
            self._is_na_state = False
            self.ax.set_title(self._title_text(), fontsize=10, fontweight="bold")
            self.ax.set_xlabel(self._x_label(), fontsize=9)
            self.ax.set_ylabel("Mean Intensity / DN", fontsize=9)
            self.ax.set_xlim(float(np.min(x_vals)), float(np.max(x_vals)))
            self.ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
            (self._curve_line,) = self.ax.plot(
                x_vals, dn_arr, color=self.CURVE_COLOR, linewidth=1.6
            )
            self.canvas.figure.tight_layout()
        else:
            self._curve_line.set_data(x_vals, dn_arr)
            self.ax.set_xlim(float(np.min(x_vals)), float(np.max(x_vals)))

        y_min = float(np.min(dn_arr))
        y_max = float(np.max(dn_arr))
        if y_max <= y_min:
            y_max = y_min + 1.0
        pad = max(1.0, 0.08 * (y_max - y_min))
        self.ax.set_ylim(max(0.0, y_min - pad), y_max + pad)
        self.canvas.draw_idle()

    def _compute_local_peak_x(self, cursor_x):
        if (
            self._last_bands is None
            or self._last_mean_dn is None
            or self._last_x_vals is None
            or len(self._last_mean_dn) == 0
        ):
            return None

        nearest_idx = int(np.argmin(np.abs(self._last_x_vals - cursor_x)))
        center_band = float(self._last_bands[nearest_idx])

        win_mask = (self._last_bands >= (center_band - PEAK_WINDOW_HALF_WIDTH)) & (
            self._last_bands <= (center_band + PEAK_WINDOW_HALF_WIDTH)
        )
        if not np.any(win_mask):
            return float(self._last_x_vals[nearest_idx])

        win_x = self._last_x_vals[win_mask]
        win_dn = self._last_mean_dn[win_mask]
        peak_pos = int(np.argmax(win_dn))
        return float(win_x[peak_pos])

    def _on_mpl_motion(self, event):
        if not self._plotting_active or self._is_na_state:
            self.reset_readouts()
            return
        if event.inaxes != self.ax or event.xdata is None:
            self.reset_readouts()
            return

        x_min, x_max = self.ax.get_xlim()
        lo, hi = min(x_min, x_max), max(x_min, x_max)
        x_cur = max(lo, min(hi, float(event.xdata)))
        self.lbl_cursor_val.setText(self._format_x_val(x_cur))

        peak_x = self._compute_local_peak_x(x_cur)
        if peak_x is not None:
            self.lbl_peak_val.setText(self._format_x_val(peak_x))
        else:
            self.lbl_peak_val.setText("N/A")

    def _on_mpl_leave(self, _event):
        self.reset_readouts()


class PixelPreviewLabel(QLabel):
    """Live preview QLabel reporting pixel indices (Height, Width) on cursor move."""

    pixel_hovered = pyqtSignal(object, object)
    pixel_left = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self._frame_h = None
        self._frame_w = None

    def set_frame_dimensions(self, h, w):
        self._frame_h = int(h) if h and h > 0 else None
        self._frame_w = int(w) if w and w > 0 else None

    def clear_frame_dimensions(self):
        self._frame_h = None
        self._frame_w = None

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        if not self._frame_h or not self._frame_w:
            self.pixel_hovered.emit(None, None)
            return

        pm = self.pixmap()
        if pm is None or pm.isNull():
            self.pixel_hovered.emit(None, None)
            return

        lbl_w = self.width()
        lbl_h = self.height()
        pm_w = pm.width()
        pm_h = pm.height()
        if lbl_w <= 0 or lbl_h <= 0 or pm_w <= 0 or pm_h <= 0:
            self.pixel_hovered.emit(None, None)
            return

        x0 = (lbl_w - pm_w) / 2.0
        y0 = (lbl_h - pm_h) / 2.0
        px = event.x() - x0
        py = event.y() - y0

        if px < 0 or py < 0 or px >= pm_w or py >= pm_h:
            self.pixel_hovered.emit(None, None)
            return

        col_idx = int((px / float(pm_w)) * self._frame_w)
        row_idx = int((py / float(pm_h)) * self._frame_h)
        col_idx = max(0, min(self._frame_w - 1, col_idx))
        row_idx = max(0, min(self._frame_h - 1, row_idx))
        self.pixel_hovered.emit(row_idx, col_idx)

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.pixel_left.emit()


class MainHSIWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("spectrU Acquire")
        self.resize(1440, 860)

        self.cam = None
        self.grab_thread = None
        self.detected_devices = []
        self.spectru_detected = False
        self.is_camera_open = False
        self.is_plotting_active = False
        self.staged_params = {}
        self.datacube_save_dir = ""
        self.preview_cube_path = ""
        self.last_log_message = None
        self._no_conn_logged = False

        self.cube_total_lines = 100
        self.cube_frequency_s = 0.02
        self.cube_current_lines = 0
        self.cube_is_collecting = False
        self._scan_progress_block_active = False

        self._build_ui()
        self._set_readout_na()
        self._reset_pixel_coord_na()

        self.usb_timer = QTimer(self)
        self.usb_timer.timeout.connect(self._poll_usb_connection)
        self.usb_timer.start(1000)
        self._poll_usb_connection()

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        tab_bar = QFrame()
        tab_bar.setStyleSheet(
            "QFrame { background-color: #F2F2F2; border-bottom: 1px solid #000000; }"
        )
        tab_layout = QHBoxLayout(tab_bar)
        tab_layout.setContentsMargins(6, 4, 6, 4)
        tab_layout.setSpacing(4)

        self.tab_buttons = []
        for idx, name in enumerate(["Main Screen", "Tab 2", "Tab 3"]):
            btn = QPushButton(name)
            btn.setCheckable(True)
            btn.setChecked(idx == 0)
            btn.setFixedHeight(28)
            btn.clicked.connect(lambda _checked, i=idx: self._switch_tab(i))
            self._style_tab_button(btn, idx == 0)
            tab_layout.addWidget(btn)
            self.tab_buttons.append(btn)

        tab_layout.addStretch()
        root_layout.addWidget(tab_bar)

        self.stack = QStackedWidget()
        root_layout.addWidget(self.stack, stretch=1)

        self.stack.addWidget(self._build_main_screen())
        self.stack.addWidget(self._build_placeholder_tab("Tab 2 - Reserved for Future Deployment"))
        self.stack.addWidget(self._build_placeholder_tab("Tab 3 - Reserved for Future Deployment"))

    def _style_tab_button(self, btn, active):
        if active:
            btn.setStyleSheet(
                "QPushButton { background-color: #FFFFFF; color: #000000; "
                "border: 1px solid #000000; padding: 2px 12px; font-weight: bold; }"
            )
        else:
            btn.setStyleSheet(
                "QPushButton { background-color: #E0E0E0; color: #222222; "
                "border: 1px solid #000000; padding: 2px 12px; }"
            )

    def _switch_tab(self, index):
        self.stack.setCurrentIndex(index)
        for i, btn in enumerate(self.tab_buttons):
            self._style_tab_button(btn, i == index)

    def _build_placeholder_tab(self, text):
        page = QWidget()
        lay = QVBoxLayout(page)
        lbl = QLabel(text)
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet("font-size: 16px; color: #555555;")
        lay.addWidget(lbl)
        return page

    def _build_main_screen(self):
        page = QWidget()
        grid = QGridLayout(page)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(0)
        grid.setColumnStretch(0, 14)
        grid.setColumnStretch(1, 48)
        grid.setColumnStretch(2, 38)
        grid.setRowStretch(0, 1)

        # Left Panel (14%)
        left_panel = QFrame()
        left_panel.setStyleSheet(
            "QFrame { background-color: #FAFAFA; border-right: 1px solid #000000; }"
        )
        left_outer = QVBoxLayout(left_panel)
        left_outer.setContentsMargins(0, 0, 0, 0)
        left_outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(6, 6, 6, 6)
        scroll_layout.setSpacing(8)

        adj_box = QFrame()
        adj_box.setStyleSheet("QFrame { border: 1px solid #000000; background-color: #FFFFFF; }")
        adj_lay = QVBoxLayout(adj_box)
        adj_lay.setContentsMargins(6, 6, 6, 6)
        adj_lay.setSpacing(4)

        lbl_adj_hdr = QLabel("▼ Image Adjustment")
        lbl_adj_hdr.setStyleSheet("font-weight: bold; font-size: 11px; border: none;")
        adj_lay.addWidget(lbl_adj_hdr)

        self.slider_exposure = ParameterSliderRow(
            "ExposureTime", "us", decimals=1, steps=2000, piecewise_mode="exposure"
        )
        self.slider_gain = ParameterSliderRow(
            "Gain", "dB", decimals=2, steps=1000, piecewise_mode=None
        )
        self.slider_fps = ParameterSliderRow(
            "AcquisitionFrameRate", "fps", decimals=2, steps=2000, piecewise_mode="fps"
        )

        self.slider_exposure.set_bounds_and_value(20354.0, 4.0, 9993615.0, 1.0)
        self.slider_gain.set_bounds_and_value(4.06, 0.0, 11.13, 0.01)
        self.slider_fps.set_bounds_and_value(49.0, 0.1, 100000.0, 0.01)

        for s in (self.slider_exposure, self.slider_gain, self.slider_fps):
            s.setStyleSheet("border: none;")
            s.value_changed.connect(self._on_param_slid)
            adj_lay.addWidget(s)

        self.btn_update_params = QPushButton("Update Parameters")
        self.btn_update_params.setFixedHeight(28)
        self.btn_update_params.setStyleSheet(
            "QPushButton { background-color: #EAEAEA; border: 1px solid #000000; "
            "font-weight: bold; font-size: 11px; }"
        )
        self.btn_update_params.clicked.connect(self._on_update_parameters)
        adj_lay.addWidget(self.btn_update_params)

        scroll_layout.addWidget(adj_box)

        ctrl_box = QFrame()
        ctrl_box.setStyleSheet("QFrame { border: 1px solid #000000; background-color: #FFFFFF; }")
        ctrl_lay = QVBoxLayout(ctrl_box)
        ctrl_lay.setContentsMargins(6, 6, 6, 6)
        ctrl_lay.setSpacing(6)

        lbl_ctrl_hdr = QLabel("▼ Camera Control")
        lbl_ctrl_hdr.setStyleSheet("font-weight: bold; font-size: 11px; border: none;")
        ctrl_lay.addWidget(lbl_ctrl_hdr)

        self.btn_detect = QPushButton("Detect Camera")
        self.btn_open = QPushButton("Open Camera")
        self.btn_close = QPushButton("Close Camera")

        for b in (self.btn_detect, self.btn_open, self.btn_close):
            b.setFixedHeight(28)
            b.setStyleSheet(
                "QPushButton { background-color: #EAEAEA; border: 1px solid #000000; "
                "font-weight: bold; font-size: 11px; }"
            )
            ctrl_lay.addWidget(b)

        self.btn_open.setEnabled(False)
        self.btn_close.setEnabled(False)

        self.btn_detect.clicked.connect(self._on_detect_camera)
        self.btn_open.clicked.connect(self._on_open_camera)
        self.btn_close.clicked.connect(self._on_close_camera)

        scroll_layout.addWidget(ctrl_box)

        spec_box = QFrame()
        spec_box.setStyleSheet("QFrame { border: 1px solid #000000; background-color: #FFFFFF; }")
        spec_lay = QVBoxLayout(spec_box)
        spec_lay.setContentsMargins(6, 6, 6, 6)
        spec_lay.setSpacing(6)

        lbl_spec_hdr = QLabel("▼ Spectral Observation")
        lbl_spec_hdr.setStyleSheet("font-weight: bold; font-size: 11px; border: none;")
        spec_lay.addWidget(lbl_spec_hdr)

        self.btn_plot_on = QPushButton("Plotting On")
        self.btn_plot_off = QPushButton("Plotting Off")

        for b in (self.btn_plot_on, self.btn_plot_off):
            b.setFixedHeight(28)
            b.setStyleSheet(
                "QPushButton { background-color: #EAEAEA; border: 1px solid #000000; "
                "font-weight: bold; font-size: 11px; }"
            )
            spec_lay.addWidget(b)

        self.btn_plot_on.clicked.connect(self._on_plotting_on)
        self.btn_plot_off.clicked.connect(self._on_plotting_off)

        scroll_layout.addWidget(spec_box)

        save_box = QFrame()
        save_box.setStyleSheet("QFrame { border: 1px solid #000000; background-color: #FFFFFF; }")
        save_lay = QVBoxLayout(save_box)
        save_lay.setContentsMargins(6, 6, 6, 6)
        save_lay.setSpacing(6)

        lbl_save_hdr = QLabel("▼ Saved datacube location")
        lbl_save_hdr.setStyleSheet("font-weight: bold; font-size: 11px; border: none;")
        save_lay.addWidget(lbl_save_hdr)

        path_row = QHBoxLayout()
        path_row.setContentsMargins(0, 0, 0, 0)
        path_row.setSpacing(4)

        self.txt_datacube_dir = QLineEdit()
        self.txt_datacube_dir.setReadOnly(True)
        self.txt_datacube_dir.setFixedHeight(24)
        self.txt_datacube_dir.setStyleSheet(
            "QLineEdit { background-color: #FFFFFF; color: #000000; "
            "border: 1px solid #000000; font-size: 10px; padding: 0px 4px; }"
        )

        self.btn_browse_datacube_dir = QPushButton("...")
        self.btn_browse_datacube_dir.setFixedSize(24, 24)
        self.btn_browse_datacube_dir.setStyleSheet(
            "QPushButton { background-color: #EAEAEA; border: 1px solid #000000; "
            "font-weight: bold; font-size: 11px; padding: 0px; }"
        )
        self.btn_browse_datacube_dir.clicked.connect(self._on_select_datacube_location)

        path_row.addWidget(self.txt_datacube_dir, stretch=1)
        path_row.addWidget(self.btn_browse_datacube_dir)
        save_lay.addLayout(path_row)

        scroll_layout.addWidget(save_box)

        scan_box = QFrame()
        scan_box.setStyleSheet("QFrame { border: 1px solid #000000; background-color: #FFFFFF; }")
        scan_lay = QVBoxLayout(scan_box)
        scan_lay.setContentsMargins(6, 6, 6, 6)
        scan_lay.setSpacing(6)

        lbl_scan_hdr = QLabel("▼ Datacube Scan")
        lbl_scan_hdr.setStyleSheet("font-weight: bold; font-size: 11px; border: none;")
        scan_lay.addWidget(lbl_scan_hdr)

        scan_form = QFormLayout()
        scan_form.setContentsMargins(0, 0, 0, 0)
        scan_form.setHorizontalSpacing(4)
        scan_form.setVerticalSpacing(4)

        self.spin_cube_lines = QSpinBox()
        self.spin_cube_lines.setRange(1, 100000)
        self.spin_cube_lines.setValue(self.cube_total_lines)
        self.spin_cube_lines.setStyleSheet(
            "QSpinBox { background-color: #FFFFFF; border: 1px solid #000000; font-size: 10px; }"
        )

        self.spin_cube_freq = QDoubleSpinBox()
        self.spin_cube_freq.setRange(0.001, 60.0)
        self.spin_cube_freq.setDecimals(3)
        self.spin_cube_freq.setSingleStep(0.01)
        self.spin_cube_freq.setValue(self.cube_frequency_s)
        self.spin_cube_freq.setSuffix(" s")
        self.spin_cube_freq.setStyleSheet(
            "QDoubleSpinBox { background-color: #FFFFFF; border: 1px solid #000000; font-size: 10px; }"
        )

        lbl_lines = QLabel("Line Scan:")
        lbl_lines.setStyleSheet("font-size: 10px; border: none;")
        lbl_freq = QLabel("Frequency:")
        lbl_freq.setStyleSheet("font-size: 10px; border: none;")

        scan_form.addRow(lbl_lines, self.spin_cube_lines)
        scan_form.addRow(lbl_freq, self.spin_cube_freq)
        scan_lay.addLayout(scan_form)

        scan_btn_row = QHBoxLayout()
        scan_btn_row.setContentsMargins(0, 0, 0, 0)
        scan_btn_row.setSpacing(4)

        self.btn_cube_start = QPushButton("Start")
        self.btn_cube_stop = QPushButton("Force Stop")
        self.btn_cube_stop.setEnabled(False)

        for b in (self.btn_cube_start, self.btn_cube_stop):
            b.setFixedHeight(26)
            b.setStyleSheet(
                "QPushButton { background-color: #EAEAEA; border: 1px solid #000000; "
                "font-weight: bold; font-size: 10px; }"
            )
            scan_btn_row.addWidget(b)

        self.btn_cube_start.clicked.connect(self._on_cube_start)
        self.btn_cube_stop.clicked.connect(self._on_cube_force_stop)
        scan_lay.addLayout(scan_btn_row)

        scroll_layout.addWidget(scan_box)

        prev_sel_box = QFrame()
        prev_sel_box.setStyleSheet(
            "QFrame { border: 1px solid #000000; background-color: #FFFFFF; }"
        )
        prev_sel_lay = QVBoxLayout(prev_sel_box)
        prev_sel_lay.setContentsMargins(6, 6, 6, 6)
        prev_sel_lay.setSpacing(6)

        lbl_prev_sel_hdr = QLabel("▼ Preview datacube")
        lbl_prev_sel_hdr.setStyleSheet("font-weight: bold; font-size: 11px; border: none;")
        prev_sel_lay.addWidget(lbl_prev_sel_hdr)

        prev_path_row = QHBoxLayout()
        prev_path_row.setContentsMargins(0, 0, 0, 0)
        prev_path_row.setSpacing(4)

        self.txt_preview_cube = QLineEdit()
        self.txt_preview_cube.setReadOnly(True)
        self.txt_preview_cube.setFixedHeight(24)
        self.txt_preview_cube.setStyleSheet(
            "QLineEdit { background-color: #FFFFFF; color: #000000; "
            "border: 1px solid #000000; font-size: 10px; padding: 0px 4px; }"
        )

        self.btn_browse_preview_cube = QPushButton("...")
        self.btn_browse_preview_cube.setFixedSize(24, 24)
        self.btn_browse_preview_cube.setStyleSheet(
            "QPushButton { background-color: #EAEAEA; border: 1px solid #000000; "
            "font-weight: bold; font-size: 11px; padding: 0px; }"
        )
        self.btn_browse_preview_cube.clicked.connect(self._on_select_preview_datacube)

        prev_path_row.addWidget(self.txt_preview_cube, stretch=1)
        prev_path_row.addWidget(self.btn_browse_preview_cube)
        prev_sel_lay.addLayout(prev_path_row)

        scroll_layout.addWidget(prev_sel_box)
        scroll_layout.addStretch()

        scroll.setWidget(scroll_content)
        left_outer.addWidget(scroll)
        grid.addWidget(left_panel, 0, 0)

        # Center Panel (48%)
        center_panel = QFrame()
        center_panel.setStyleSheet(
            "QFrame { background-color: #FFFFFF; border-right: 1px solid #000000; }"
        )
        center_lay = QVBoxLayout(center_panel)
        center_lay.setContentsMargins(0, 0, 0, 0)
        center_lay.setSpacing(0)

        self.preview_container = QFrame()
        self.preview_container.setStyleSheet(
            "QFrame { background-color: #111111; border: none; }"
        )
        preview_lay = QGridLayout(self.preview_container)
        preview_lay.setContentsMargins(0, 0, 0, 0)
        preview_lay.setSpacing(0)

        self.video_label = PixelPreviewLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.video_label.setStyleSheet("background-color: #111111; border: none;")
        self.video_label.pixel_hovered.connect(self._on_pixel_hovered)
        self.video_label.pixel_left.connect(self._reset_pixel_coord_na)
        preview_lay.addWidget(self.video_label, 0, 0)

        self.pixel_coord_label = QLabel("Height: N/A | Width: N/A")
        self.pixel_coord_label.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.pixel_coord_label.setStyleSheet(
            "QLabel { color: #FFFFFF; font-size: 9px; font-weight: 300; "
            "background-color: transparent; padding: 0px 6px 4px 0px; border: none; }"
        )
        preview_lay.addWidget(
            self.pixel_coord_label, 0, 0, alignment=Qt.AlignRight | Qt.AlignBottom
        )

        center_lay.addWidget(self.preview_container, stretch=2)

        readout_bar = QFrame()
        readout_bar.setFixedHeight(44)
        readout_bar.setStyleSheet(
            "QFrame { background-color: #F7F7F7; border-top: 1px solid #000000; "
            "border-bottom: 1px solid #000000; }"
        )
        readout_lay = QHBoxLayout(readout_bar)
        readout_lay.setContentsMargins(4, 2, 4, 2)
        readout_lay.setSpacing(0)

        self.readout_labels = {}
        fields = [
            ("format", "Format"),
            ("width", "Width"),
            ("height", "Height"),
            ("gain", "Gain"),
            ("exposure", "Exposure"),
            ("acq_fps", "AcqFPS"),
            ("res_fps", "ResFPS"),
        ]
        for idx, (key, title) in enumerate(fields):
            cell = QFrame()
            cell_border = (
                "border-right: 1px solid #000000;" if idx < len(fields) - 1 else "border: none;"
            )
            cell.setStyleSheet(f"QFrame {{ {cell_border} background: transparent; }}")
            c_lay = QVBoxLayout(cell)
            c_lay.setContentsMargins(3, 1, 3, 1)
            c_lay.setSpacing(0)

            t_lbl = QLabel(title)
            t_lbl.setAlignment(Qt.AlignCenter)
            t_lbl.setStyleSheet(
                "font-size: 9px; font-weight: bold; color: #333333; border: none;"
            )

            v_lbl = QLabel("N/A")
            v_lbl.setAlignment(Qt.AlignCenter)
            v_lbl.setStyleSheet("font-size: 10px; color: #000000; border: none;")

            c_lay.addWidget(t_lbl)
            c_lay.addWidget(v_lbl)
            readout_lay.addWidget(cell, stretch=1)
            self.readout_labels[key] = v_lbl

        center_lay.addWidget(readout_bar)

        log_panel = QFrame()
        log_panel.setStyleSheet("QFrame { background-color: #FFFFFF; border: none; }")
        log_lay = QVBoxLayout(log_panel)
        log_lay.setContentsMargins(6, 4, 6, 6)
        log_lay.setSpacing(2)

        lbl_log = QLabel("Log")
        lbl_log.setStyleSheet("font-weight: bold; font-size: 11px; border: none;")
        log_lay.addWidget(lbl_log)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setStyleSheet(
            "QTextEdit { background-color: #FCFCFC; border: 1px solid #000000; "
            "font-family: Consolas, monospace; font-size: 11px; }"
        )
        log_lay.addWidget(self.log_box)

        center_lay.addWidget(log_panel, stretch=1)
        grid.addWidget(center_panel, 0, 1)

        # Right Panel (38%)
        right_panel = QFrame()
        right_panel.setStyleSheet("QFrame { background-color: #FFFFFF; border: none; }")
        right_lay = QVBoxLayout(right_panel)
        right_lay.setContentsMargins(8, 8, 8, 8)
        right_lay.setSpacing(8)

        self.plot_canvas = ReflectancePlaceholderCanvas(
            aspect_ratio=0.72, min_height=220, max_height=520
        )
        right_lay.addWidget(self.plot_canvas, stretch=3)

        wave_box = QFrame()
        wave_box.setStyleSheet(
            "QFrame { border: 1px solid #000000; background-color: #F9F9F9; }"
        )
        wave_lay = QVBoxLayout(wave_box)
        wave_lay.setContentsMargins(8, 6, 8, 6)
        wave_lay.setSpacing(5)

        top_wave_row = QHBoxLayout()
        top_wave_row.setSpacing(6)

        lbl_wave_title = QLabel("Wavelength Mapping")
        lbl_wave_title.setStyleSheet("font-weight: bold; font-size: 11px; border: none;")
        top_wave_row.addWidget(lbl_wave_title)

        self.combo_wave_mode = QComboBox()
        self.combo_wave_mode.addItems(
            ["2-Pair Linear", "3-Pair Polynomial", "6-Pair Least-Squares"]
        )
        self.combo_wave_mode.setStyleSheet(
            "QComboBox { background-color: #FFFFFF; border: 1px solid #000000; "
            "font-size: 10px; padding: 1px 4px; }"
        )
        self.combo_wave_mode.currentTextChanged.connect(self._on_wave_mode_changed)
        top_wave_row.addWidget(self.combo_wave_mode, stretch=1)

        self.btn_mapping = QPushButton("Mapping")
        self.btn_mapping.setFixedHeight(22)
        self.btn_mapping.setStyleSheet(
            "QPushButton { background-color: #EAEAEA; border: 1px solid #000000; "
            "font-weight: bold; font-size: 10px; padding: 0px 8px; }"
        )
        self.btn_mapping.clicked.connect(self._on_apply_wavelength_mapping)
        top_wave_row.addWidget(self.btn_mapping)

        self.btn_reset_mapping = QPushButton("Reset")
        self.btn_reset_mapping.setFixedHeight(22)
        self.btn_reset_mapping.setStyleSheet(
            "QPushButton { background-color: #F2F2F2; border: 1px solid #000000; "
            "font-size: 10px; padding: 0px 6px; }"
        )
        self.btn_reset_mapping.clicked.connect(self._on_reset_wavelength_mapping)
        top_wave_row.addWidget(self.btn_reset_mapping)

        wave_lay.addLayout(top_wave_row)

        self.wave_pairs_container = QWidget()
        self.wave_pairs_container.setStyleSheet("border: none; background: transparent;")
        self.wave_pairs_grid = QGridLayout(self.wave_pairs_container)
        self.wave_pairs_grid.setContentsMargins(0, 0, 0, 0)
        self.wave_pairs_grid.setHorizontalSpacing(6)
        self.wave_pairs_grid.setVerticalSpacing(3)

        self.wave_pair_rows = []
        for idx in range(6):
            lbl_pair = QLabel(f"P{idx + 1}:")
            lbl_pair.setStyleSheet("font-size: 10px; font-weight: bold; border: none;")

            txt_x = QLineEdit()
            txt_x.setPlaceholderText("x (px)")
            txt_x.setFixedHeight(20)
            txt_x.setStyleSheet(
                "QLineEdit { background-color: #FFFFFF; border: 1px solid #777777; "
                "font-size: 10px; padding: 0px 3px; }"
            )

            lbl_lam = QLabel("λ:")
            lbl_lam.setStyleSheet("font-size: 10px; border: none;")

            txt_lam = QLineEdit()
            txt_lam.setPlaceholderText("nm")
            txt_lam.setFixedHeight(20)
            txt_lam.setStyleSheet(
                "QLineEdit { background-color: #FFFFFF; border: 1px solid #777777; "
                "font-size: 10px; padding: 0px 3px; }"
            )

            self.wave_pair_rows.append((lbl_pair, txt_x, lbl_lam, txt_lam))

        wave_lay.addWidget(self.wave_pairs_container)
        self._rebuild_wave_pair_inputs(self.combo_wave_mode.currentText())

        right_lay.addWidget(wave_box, stretch=0)

        cube_prev_box = QFrame()
        cube_prev_box.setStyleSheet(
            "QFrame { border: 1px solid #000000; background-color: #F9F9F9; }"
        )
        cube_prev_lay = QVBoxLayout(cube_prev_box)
        cube_prev_lay.setContentsMargins(8, 6, 8, 6)
        cube_prev_lay.setSpacing(4)

        lbl_cube_prev = QLabel("Cube Preview")
        lbl_cube_prev.setStyleSheet("font-weight: bold; font-size: 11px; border: none;")
        cube_prev_lay.addWidget(lbl_cube_prev)

        self.lbl_cube_preview = AspectRatioPreviewLabel("N/A")
        self.lbl_cube_preview.setMinimumHeight(110)
        self.lbl_cube_preview.setStyleSheet(
            "QLabel { background-color: #1A1A1A; color: #BBBBBB; "
            "border: 1px solid #555555; font-size: 11px; }"
        )
        cube_prev_lay.addWidget(self.lbl_cube_preview, stretch=1)

        right_lay.addWidget(cube_prev_box, stretch=1)
        grid.addWidget(right_panel, 0, 2)

        return page

    def _pair_count_for_mode(self, mode_label):
        if mode_label == "2-Pair Linear":
            return 2
        if mode_label == "3-Pair Polynomial":
            return 3
        return 6

    def _rebuild_wave_pair_inputs(self, mode_label):
        while self.wave_pairs_grid.count():
            item = self.wave_pairs_grid.takeAt(0)
            if item.widget() is not None:
                item.widget().setParent(None)

        count = self._pair_count_for_mode(mode_label)
        cols_per_row = 2 if count == 6 else 1

        for i in range(6):
            lbl_pair, txt_x, lbl_lam, txt_lam = self.wave_pair_rows[i]
            visible = i < count
            for w in (lbl_pair, txt_x, lbl_lam, txt_lam):
                w.setVisible(visible)
            if not visible:
                continue

            if cols_per_row == 2:
                grid_r = i // 2
                grid_c = (i % 2) * 4
            else:
                grid_r = i
                grid_c = 0

            self.wave_pairs_grid.addWidget(lbl_pair, grid_r, grid_c)
            self.wave_pairs_grid.addWidget(txt_x, grid_r, grid_c + 1)
            self.wave_pairs_grid.addWidget(lbl_lam, grid_r, grid_c + 2)
            self.wave_pairs_grid.addWidget(txt_lam, grid_r, grid_c + 3)

    def _on_wave_mode_changed(self, mode_label):
        self._rebuild_wave_pair_inputs(mode_label)

    def _on_apply_wavelength_mapping(self):
        mode_label = self.combo_wave_mode.currentText()
        count = self._pair_count_for_mode(mode_label)

        xs = []
        lambdas = []
        for i in range(count):
            _, txt_x, _, txt_lam = self.wave_pair_rows[i]
            raw_x = txt_x.text().strip()
            raw_l = txt_lam.text().strip()
            if not raw_x or not raw_l:
                self.last_log_message = None
                self._append_log_once_per_action(
                    f"Wavelength mapping failed: fill pair P{i + 1} (x and nm)"
                )
                return
            try:
                xs.append(float(raw_x))
                lambdas.append(float(raw_l))
            except ValueError:
                self.last_log_message = None
                self._append_log_once_per_action(
                    f"Wavelength mapping failed: invalid number in pair P{i + 1}"
                )
                return

        coeffs, err_msg = fit_wavelength_coeffs(mode_label, xs, lambdas)
        if err_msg:
            self.last_log_message = None
            self._append_log_once_per_action(err_msg)
            return

        self.plot_canvas.set_wavelength_coeffs(coeffs)
        self.last_log_message = None
        self._append_log_once_per_action(f"Wavelength mapping applied ({mode_label})")

    def _on_reset_wavelength_mapping(self):
        self.plot_canvas.set_wavelength_coeffs(None)
        self.last_log_message = None
        self._append_log_once_per_action("Wavelength mapping reset to band index")

    def _on_select_datacube_location(self):
        start_dir = self.datacube_save_dir if self.datacube_save_dir else ""
        selected_dir = QFileDialog.getExistingDirectory(
            self,
            "Select Saved Datacube Location",
            start_dir,
        )
        if not selected_dir:
            return

        normalized = os.path.normpath(selected_dir)
        self.datacube_save_dir = normalized
        self.txt_datacube_dir.setText(normalized)
        self.last_log_message = None
        self._append_log_once_per_action(f"Saved datacube location: {normalized}")

    def _on_select_preview_datacube(self):
        start_dir = (
            os.path.dirname(self.preview_cube_path)
            if self.preview_cube_path
            else (self.datacube_save_dir if self.datacube_save_dir else "")
        )
        selected_file, _ = QFileDialog.getOpenFileName(
            self,
            "Select Datacube for Preview",
            start_dir,
            "NumPy Datacube (*.npz);;All Files (*)",
        )
        if not selected_file:
            return

        self._load_cube_preview_from_path(selected_file, log_prefix="Preview loaded")

    def _on_cube_update_value(self):
        self.cube_total_lines = int(self.spin_cube_lines.value())
        self.cube_frequency_s = float(self.spin_cube_freq.value())

    def _update_single_line_scan_log(self, current, total):
        line_text = f"{current}/{total}"
        self.last_log_message = line_text

        doc = self.log_box.document()
        if not self._scan_progress_block_active or doc.isEmpty():
            self._scan_progress_block_active = True
            self.log_box.append(line_text)
        else:
            cursor = self.log_box.textCursor()
            cursor.movePosition(cursor.End)
            cursor.select(cursor.LineUnderCursor)
            cursor.removeSelectedText()
            cursor.insertText(line_text)

    def _on_cube_start(self):
        self.last_log_message = None
        if not self.is_camera_open or self.grab_thread is None:
            self._append_log_once_per_action("Open the camera first")
            return
        if self.cube_is_collecting:
            return

        self._on_cube_update_value()
        base_dir = Path(self.datacube_save_dir) if self.datacube_save_dir else Path.cwd()
        try:
            self.grab_thread.start_cube_scan(
                self.cube_total_lines, self.cube_frequency_s, base_dir
            )
        except Exception as exc:
            self._append_log_once_per_action(f"Failed to initialize datacube stream: {exc}")
            return

        self.cube_current_lines = 0
        self.cube_is_collecting = True
        self.btn_cube_start.setEnabled(False)
        self.btn_cube_stop.setEnabled(True)

        self._scan_progress_block_active = True
        self._update_single_line_scan_log(0, self.cube_total_lines)

    def _on_cube_force_stop(self):
        if not self.cube_is_collecting:
            return
        if self.grab_thread is not None:
            live_count = self.grab_thread.get_current_scan_count()
            if live_count > self.cube_current_lines:
                self.cube_current_lines = live_count
            self.grab_thread.stop_cube_scan(force=True)

    def _on_cube_scan_progress(self, current, total):
        if not self.cube_is_collecting:
            return
        self.cube_current_lines = current
        self.cube_total_lines = total
        self._update_single_line_scan_log(current, total)

    def _load_cube_preview_from_path(self, filepath, log_prefix="Preview loaded"):
        """Load a .npz datacube into the Cube Preview widget, update the path box,
        and log the rendered dimensions and color mode (RGB mapped vs. grayscale).
        """
        normalized = os.path.normpath(str(filepath))
        self.preview_cube_path = normalized
        self.txt_preview_cube.setText(normalized)

        preview_rgb, mode_label, err_msg = build_2d_preview_from_npz(normalized)
        self.last_log_message = None
        if err_msg or preview_rgb is None:
            self.lbl_cube_preview.set_source_rgb(None)
            self._append_log_once_per_action(err_msg or "Failed to render datacube preview")
            return False

        self.lbl_cube_preview.set_source_rgb(preview_rgb)
        h_img, w_img = preview_rgb.shape[:2]
        self._append_log_once_per_action(
            f"{log_prefix} ({w_img}x{h_img}, {mode_label}): {os.path.basename(normalized)}"
        )
        return True
    
    def _finalize_and_save_cube(self, writer, captured_count, target_count, completed_normally):
        self.cube_is_collecting = False
        self.btn_cube_start.setEnabled(self.is_camera_open)
        self.btn_cube_stop.setEnabled(False)

        self.cube_current_lines = captured_count

        if self._scan_progress_block_active:
            self._update_single_line_scan_log(captured_count, target_count)
            self._scan_progress_block_active = False

        status = "Scan completed" if completed_normally else "Scan force-stopped"
        saved_path, final_count = (
            writer.finalize(
                wave_coeffs=self.plot_canvas.get_wavelength_coeffs(),
                metadata={
                    "calibration_mode": self.combo_wave_mode.currentText(),
                    "frequency_s": self.cube_frequency_s,
                    "completed_normally": completed_normally,
                },
            )
            if writer is not None
            else (None, 0)
        )

        self.last_log_message = None
        if saved_path is not None and final_count > 0:
            self._append_log_once_per_action(
                f"{status}: saved {final_count}/{target_count} lines to {saved_path.name} ({saved_path})"
            )
            self._load_cube_preview_from_path(saved_path, log_prefix="Auto-preview")
        else:
            self._append_log_once_per_action(
                f"{status}: 0/{target_count} lines captured (not saved)"
            )

    def _on_plotting_on(self):
        if not self.is_camera_open:
            self.last_log_message = None
            self._append_log_once_per_action("Open the camera first")
            return

        if not self.is_plotting_active:
            self.is_plotting_active = True
            self.plot_canvas.set_plotting_active(True)
            if self.grab_thread is not None:
                self.grab_thread.set_plotting_enabled(True)
            self.last_log_message = None
            self._append_log_once_per_action("Plotting is activated")

    def _on_plotting_off(self):
        self.is_plotting_active = False
        self.plot_canvas.set_plotting_active(False)
        if self.grab_thread is not None:
            self.grab_thread.set_plotting_enabled(False)
        self.plot_canvas.show_na()
        self.last_log_message = None
        self._append_log_once_per_action("Plotting is deactivated")

    def _reset_pixel_coord_na(self):
        self.pixel_coord_label.setText("Height: N/A | Width: N/A")

    def _on_pixel_hovered(self, row_idx, col_idx):
        if not self.is_camera_open or row_idx is None or col_idx is None:
            self._reset_pixel_coord_na()
            return
        self.pixel_coord_label.setText(f"Height: {row_idx} | Width: {col_idx}")

    def _append_log_once_per_action(self, msg):
        if msg == self.last_log_message:
            return
        self._scan_progress_block_active = False
        self.last_log_message = msg
        self.log_box.append(msg)

    def _set_readout_na(self):
        for lbl in self.readout_labels.values():
            lbl.setText("N/A")

    def _poll_usb_connection(self):
        devs = enum_usb_devices()
        if not devs:
            if not self._no_conn_logged:
                self._no_conn_logged = True
                self.last_log_message = None
                self._append_log_once_per_action("No connection")
        else:
            self._no_conn_logged = False

    def _on_detect_camera(self):
        self.last_log_message = None
        devs = enum_usb_devices()
        self.detected_devices = devs
        if not devs:
            self._no_conn_logged = True
            self.spectru_detected = False
            self.btn_open.setEnabled(False)
            self._append_log_once_per_action("No connection")
            return

        self._no_conn_logged = False
        first_model = devs[0]["model"]
        self.spectru_detected = TARGET_MODEL_NAME.lower() in first_model.lower()
        self.btn_open.setEnabled(self.spectru_detected and not self.is_camera_open)

        if self.spectru_detected:
            self._append_log_once_per_action("Camera Detected - spectrU 410mc")
        else:
            self._append_log_once_per_action("Camera Detected - Not spectrU camera")

    def _on_param_slid(self, param_name, val):
        self.staged_params[param_name] = val

    def _sync_sliders_from_camera(self, cam):
        exp_b = get_float_bounds(cam, "ExposureTime", default_inc=1.0)
        if exp_b:
            self.slider_exposure.set_bounds_and_value(*exp_b)
        gain_b = get_float_bounds(cam, "Gain", default_inc=0.01)
        if gain_b:
            self.slider_gain.set_bounds_and_value(*gain_b)
        fps_b = get_float_bounds(cam, "AcquisitionFrameRate", default_inc=0.01)
        if fps_b:
            self.slider_fps.set_bounds_and_value(*fps_b)

    def _on_open_camera(self):
        self.last_log_message = None
        if not self.spectru_detected:
            self._on_detect_camera()
            if not self.spectru_detected:
                return

        devs = enum_usb_devices()
        if not devs:
            self._no_conn_logged = True
            self.spectru_detected = False
            self.btn_open.setEnabled(False)
            self._append_log_once_per_action("No connection")
            return

        cam = MvCamera()
        dev_info = devs[0]["raw_info"]
        if cam.MV_CC_CreateHandle(dev_info) != 0:
            self._append_log_once_per_action("CreateHandle failed")
            return

        if cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0) != 0:
            cam.MV_CC_DestroyHandle()
            self._append_log_once_per_action("OpenDevice failed (check MVS)")
            return

        cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)

        if self.staged_params:
            self._apply_staged_params_to_handle(cam)
        self._sync_sliders_from_camera(cam)

        self.cam = cam
        self.is_camera_open = True
        self.is_plotting_active = False
        self.cube_is_collecting = False
        self.cube_current_lines = 0
        self.plot_canvas.show_na()
        self.btn_open.setEnabled(False)
        self.btn_close.setEnabled(True)
        self.btn_cube_start.setEnabled(True)
        self.btn_cube_stop.setEnabled(False)

        self.grab_thread = GrabThread(self.cam)
        self.grab_thread.set_plotting_enabled(False)
        self.grab_thread.frame_ready.connect(self._on_frame_ready)
        self.grab_thread.telemetry_ready.connect(self._on_telemetry_ready)
        self.grab_thread.error_occurred.connect(self._append_log_once_per_action)
        self.grab_thread.cube_scan_progress.connect(self._on_cube_scan_progress)
        self.grab_thread.cube_scan_finished.connect(self._finalize_and_save_cube)
        self.grab_thread.start()

        self._append_log_once_per_action("Camera Opened")

    def _apply_staged_params_to_handle(self, cam):
        if "ExposureTime" in self.staged_params:
            cam.MV_CC_SetFloatValue("ExposureTime", float(self.staged_params["ExposureTime"]))
        if "Gain" in self.staged_params:
            cam.MV_CC_SetFloatValue("Gain", float(self.staged_params["Gain"]))
        if "AcquisitionFrameRate" in self.staged_params:
            cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", True)
            cam.MV_CC_SetFloatValue(
                "AcquisitionFrameRate", float(self.staged_params["AcquisitionFrameRate"])
            )

    def _on_update_parameters(self):
        self.last_log_message = None
        if self.is_camera_open:
            self._append_log_once_per_action("Please close the camera first")
            return

        self.staged_params = {
            "ExposureTime": self.slider_exposure.current_value(),
            "Gain": self.slider_gain.current_value(),
            "AcquisitionFrameRate": self.slider_fps.current_value(),
        }

        if not self.spectru_detected:
            self._append_log_once_per_action("Parameters staged (detect camera first)")
            return

        devs = enum_usb_devices()
        if not devs:
            self._no_conn_logged = True
            self._append_log_once_per_action("No connection")
            return

        cam = MvCamera()
        if cam.MV_CC_CreateHandle(devs[0]["raw_info"]) == 0:
            if cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0) == 0:
                self._apply_staged_params_to_handle(cam)
                self._sync_sliders_from_camera(cam)
                cam.MV_CC_CloseDevice()
            cam.MV_CC_DestroyHandle()

        self._append_log_once_per_action("Parameters Updated")

    def _on_close_camera(self):
        self.last_log_message = None
        self.is_plotting_active = False
        self.cube_is_collecting = False
        self._scan_progress_block_active = False

        if self.grab_thread is not None:
            self.grab_thread.set_plotting_enabled(False)
            self.grab_thread.stop()
            self.grab_thread = None

        if self.cam is not None:
            self.cam.MV_CC_CloseDevice()
            self.cam.MV_CC_DestroyHandle()
            self.cam = None

        self.is_camera_open = False
        self.btn_close.setEnabled(False)
        self.btn_open.setEnabled(self.spectru_detected)
        self.btn_cube_start.setEnabled(False)
        self.btn_cube_stop.setEnabled(False)
        self.video_label.clear_frame_dimensions()
        self.video_label.clear()
        self._set_readout_na()
        self._reset_pixel_coord_na()
        self.plot_canvas.set_plotting_active(False)
        self.plot_canvas.show_na()
        self._append_log_once_per_action("Camera Closed")

    def _on_frame_ready(self, disp_img, full_h, full_w, spec_payload):
        if not self.is_camera_open:
            return
        self.video_label.set_frame_dimensions(full_h, full_w)

        if self.is_plotting_active and spec_payload is not None:
            bands, mean_dn = spec_payload
            self.plot_canvas.update_spectrum(bands, mean_dn)

        disp_cont = np.ascontiguousarray(disp_img)
        if disp_cont.ndim == 2:
            qimg = QImage(
                disp_cont.data,
                disp_cont.shape[1],
                disp_cont.shape[0],
                int(disp_cont.strides[0]),
                QImage.Format_Grayscale8,
            )
        else:
            rgb = np.ascontiguousarray(cv2.cvtColor(disp_cont, cv2.COLOR_BGR2RGB))
            qimg = QImage(
                rgb.data,
                rgb.shape[1],
                rgb.shape[0],
                int(rgb.strides[0]),
                QImage.Format_RGB888,
            )

        pixmap = QPixmap.fromImage(qimg.copy())
        target_size = self.video_label.size()
        if target_size.width() > 1 and target_size.height() > 1:
            pixmap = pixmap.scaled(target_size, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(pixmap)

    def _on_telemetry_ready(self, info):
        if not self.is_camera_open:
            return
        for k, val in info.items():
            if k in self.readout_labels:
                self.readout_labels[k].setText(val)

    def closeEvent(self, event):
        self.usb_timer.stop()
        if self.is_camera_open:
            self._on_close_camera()
        event.accept()


def main():
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("spectru.acquire.v1")
    app = QApplication(sys.argv)
    ico_path = resource_path("spectru_aqui_ico.ico")
    if os.path.exists(ico_path):
        app.setWindowIcon(QIcon(ico_path))

    splash = create_pil_splash(app, "spectru_aqui_png.png", max_width=420)
    win = MainHSIWindow()
    win.show()
    if splash is not None:
        splash.finish(win)
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()