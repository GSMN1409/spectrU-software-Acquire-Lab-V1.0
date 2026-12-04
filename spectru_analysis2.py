"""
spectrU Studio - Hyperspectral Datacube Analysis Software (PyQt5)
------------------------------------------------------------------
Standalone analysis companion for datacubes acquired by spectru410.py.
Supports uncompressed (ZIP_STORED) and standard .npz datacubes with
automatic detection of calibrated wavelengths (nm) vs. raw band indices.

Tabs:
  1. Basic Analysis:
     - 1-band Grayscale & 3-band False-Color RGB spatial image synthesis
     - Interactive Single-Pixel click & Box-ROI drag spectral extraction
     - White/Dark reference calibration (external cubes or in-scene White ROI)
     - Savitzky-Golay (SG) spectral smoothing
     - 2D Spectral Index Mapping (NDVI, Normalized Difference, Simple Ratio)
     - CSV spectrum export
  2. Advanced Analysis:
     - Principal Component Analysis (Explained Variance, Loadings, 2D & 3D Scatter)
     - Unsupervised Classification (K-Means & Spectral Angle Mapper) with 2D class map
     - Export of classification maps and PCA results
"""

import csv
import io
import os
import struct
import sys
import zipfile
from pathlib import Path

import ctypes
from PIL import Image
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import QSplashScreen

import cv2
import numpy as np
from PyQt5.QtCore import QPoint, QRect, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# ---------------------------------------------------------------------------
# Datacube I/O & Spectral Math Utilities
# ---------------------------------------------------------------------------

def _parse_npy_header(header_bytes):
    """Parse a v1.0/v2.0 .npy header and return (shape, dtype, total_header_bytes)."""
    if len(header_bytes) < 10 or header_bytes[:6] != b"\x93NUMPY":
        raise ValueError("Invalid .npy magic header")
    major = header_bytes[6]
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


def open_datacube_file(filepath):
    """Load a hyperspectral datacube (.npz) and return a structured dictionary:
      {
        'path': Path,
        'cube': 3D array/memmap (lines, height_roi, bands),
        'axis_values': 1D float64 array (wavelengths_nm if calibrated else band_indices),
        'is_calibrated': bool,
        'axis_unit': 'nm' or 'band',
        'band_indices': 1D float64 array,
        'wavelengths_nm': 1D float64 array or None,
        'metadata': dict,
      }
    """
    path = Path(filepath)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower()
    if ext != ".npz":
        raise ValueError(f"Unsupported file format '{ext}'. Expected '.npz'.")

    with zipfile.ZipFile(path, mode="r") as zf:
        names = set(zf.namelist())
        if "cube.npy" not in names:
            raise ValueError("Invalid datacube: archive is missing 'cube.npy'")

        def _read_member(member_name):
            if member_name not in names:
                return None
            with zf.open(member_name, "r") as mf:
                return np.load(io.BytesIO(mf.read()), allow_pickle=False)

        wavelengths = _read_member("wavelengths_nm.npy")
        band_indices = _read_member("band_indices.npy")

        metadata = {}
        for mname in sorted(names):
            if mname.startswith("meta_") and mname.endswith(".npy"):
                key = mname[5:-4]
                val_arr = _read_member(mname)
                if val_arr is not None:
                    metadata[key] = val_arr.item() if val_arr.ndim == 0 else val_arr.tolist()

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

            cube = np.memmap(path, dtype=dtype, mode="r", offset=data_offset, shape=shape)
        else:
            with np.load(path, allow_pickle=False) as data:
                cube = data["cube"]

    if cube.ndim != 3 or min(cube.shape) <= 0:
        raise ValueError(f"Invalid datacube shape {cube.shape}; expected non-empty 3D array.")

    num_bands = cube.shape[2]
    if band_indices is None or len(band_indices) != num_bands:
        band_indices = np.arange(num_bands, dtype=np.float64)
    else:
        band_indices = np.asarray(band_indices, dtype=np.float64)

    is_calibrated = (
        wavelengths is not None
        and np.asarray(wavelengths).ndim == 1
        and len(wavelengths) == num_bands
        and np.all(np.isfinite(wavelengths))
        and float(np.max(wavelengths)) > float(np.min(wavelengths))
    )
    if is_calibrated:
        wavelengths_nm = np.asarray(wavelengths, dtype=np.float64)
        axis_values = wavelengths_nm
        axis_unit = "nm"
    else:
        wavelengths_nm = None
        axis_values = band_indices
        axis_unit = "band"

    return {
        "path": path,
        "cube": cube,
        "axis_values": axis_values,
        "is_calibrated": is_calibrated,
        "axis_unit": axis_unit,
        "band_indices": band_indices,
        "wavelengths_nm": wavelengths_nm,
        "metadata": metadata,
    }


def savitzky_golay_1d_or_2d(y, window_length=11, polyorder=2):
    """Pure-NumPy Savitzky-Golay smoothing along the last axis.
    Supports 1D (bands,) or 2D (N_samples, bands) arrays cleanly without external SciPy.
    """
    arr = np.asarray(y, dtype=np.float64)
    n_bands = arr.shape[-1]
    win = int(window_length)
    if win % 2 == 0:
        win += 1
    win = max(3, min(win, n_bands if n_bands % 2 == 1 else n_bands - 1))
    order = max(1, min(int(polyorder), win - 1))
    half = win // 2

    # Build Savitzky-Golay convolution kernel (row 0 of pseudoinverse of Vandermonde)
    x = np.arange(-half, half + 1, dtype=np.float64)
    vander = np.vander(x, N=order + 1, increasing=True)
    pinv = np.linalg.pinv(vander)
    kernel = pinv[0]  # smoothing weights

    # Pad ends using edge reflection to avoid boundary drop-off
    pad_width = [(0, 0)] * (arr.ndim - 1) + [(half, half)]
    padded = np.pad(arr, pad_width=pad_width, mode="edge")

    if arr.ndim == 1:
        return np.convolve(padded, kernel, mode="valid")

    # Vectorized sliding window dot product for 2D (N, bands)
    from numpy.lib.stride_tricks import sliding_window_view

    windows = sliding_window_view(padded, window_shape=win, axis=-1)
    return np.einsum("...k,k->...", windows, kernel)


def normalize_channel_u8(arr_2d, p_low=2.0, p_high=98.0):
    """Percentile stretch a 2D float/uint array into uint8 [0, 255]."""
    arr = np.asarray(arr_2d, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    lo = float(np.percentile(finite, p_low))
    hi = float(np.percentile(finite, p_high))
    if hi <= lo:
        hi = lo + 1e-6
    norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    norm = np.nan_to_num(norm, nan=0.0, posinf=1.0, neginf=0.0)
    return (norm * 255.0).astype(np.uint8)


def nearest_band_index(axis_values, target_val):
    """Return integer band index closest to target_val along axis_values."""
    return int(np.argmin(np.abs(np.asarray(axis_values, dtype=np.float64) - float(target_val))))


# ---------------------------------------------------------------------------
# Interactive Spatial Image Widget (Supports Single-Pixel Click & Box ROI Drag)
# ---------------------------------------------------------------------------

class InteractiveSpatialCanvas(QLabel):
    """Displays a 2D spatial image (H_roi x N_lines) preserving aspect ratio,
    allowing users to click a single pixel or click-and-drag a rectangular ROI.
    Coordinates reported in image space: (row_y in [0..H_roi-1], col_x in [0..N_lines-1]).
    """

    pixel_clicked = pyqtSignal(int, int)
    roi_selected = pyqtSignal(int, int, int, int)  # r0, c0, r1, c1 (inclusive bounds)
    cursor_moved = pyqtSignal(object, object)

    def __init__(self, placeholder_text="Load a datacube (.npz) to begin", parent=None):
        super().__init__(placeholder_text, parent)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMouseTracking(True)
        self.setStyleSheet(
            "QLabel { background-color: #141414; color: #AAAAAA; "
            "border: 1px solid #333333; font-size: 12px; }"
        )

        self._base_rgb = None
        self._img_h = 0
        self._img_w = 0
        self._mode = "pixel"  # "pixel" or "roi"
        self._dragging = False
        self._drag_start_img = None
        self._drag_curr_img = None
        self._saved_overlays = []  # list of dicts: {'type': 'pixel'|'roi', 'coords': ..., 'color': (r,g,b), 'label': str}

    def set_selection_mode(self, mode):
        self._mode = "roi" if mode == "roi" else "pixel"
        self._dragging = False
        self._drag_start_img = None
        self._drag_curr_img = None
        self.update()

    def set_overlays(self, overlays):
        self._saved_overlays = list(overlays)
        self.update()

    def set_image_rgb(self, rgb_u8):
        if rgb_u8 is None:
            self._base_rgb = None
            self._img_h = 0
            self._img_w = 0
            self.clear()
            self.setText("Load a datacube (.npz) to begin")
            return
        self._base_rgb = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
        self._img_h, self._img_w = self._base_rgb.shape[:2]
        self.setText("")
        self.update()

    def _compute_target_rect(self):
        """Return QRect inside widget where the aspect-preserved image is drawn."""
        if self._base_rgb is None or self._img_h <= 0 or self._img_w <= 0:
            return QRect()
        avail_w = max(1, self.width() - 8)
        avail_h = max(1, self.height() - 8)
        scale = min(avail_w / float(self._img_w), avail_h / float(self._img_h))
        draw_w = max(1, int(round(self._img_w * scale)))
        draw_h = max(1, int(round(self._img_h * scale)))
        x0 = (self.width() - draw_w) // 2
        y0 = (self.height() - draw_h) // 2
        return QRect(x0, y0, draw_w, draw_h)

    def _widget_to_image_coords(self, pos):
        rect = self._compute_target_rect()
        if rect.isEmpty():
            return None
        px = pos.x() - rect.x()
        py = pos.y() - rect.y()
        if px < 0 or py < 0 or px >= rect.width() or py >= rect.height():
            return None
        col = int((px / float(rect.width())) * self._img_w)
        row = int((py / float(rect.height())) * self._img_h)
        col = max(0, min(self._img_w - 1, col))
        row = max(0, min(self._img_h - 1, row))
        return row, col

    def _image_to_widget_point(self, row, col, rect):
        wx = rect.x() + ((col + 0.5) / float(self._img_w)) * rect.width()
        wy = rect.y() + ((row + 0.5) / float(self._img_h)) * rect.height()
        return int(round(wx)), int(round(wy))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._base_rgb is not None:
            coords = self._widget_to_image_coords(event.pos())
            if coords is not None:
                if self._mode == "pixel":
                    self.pixel_clicked.emit(coords[0], coords[1])
                else:
                    self._dragging = True
                    self._drag_start_img = coords
                    self._drag_curr_img = coords
                    self.update()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        coords = self._widget_to_image_coords(event.pos())
        if coords is None:
            self.cursor_moved.emit(None, None)
        else:
            self.cursor_moved.emit(coords[0], coords[1])
            if self._dragging and self._mode == "roi":
                self._drag_curr_img = coords
                self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._dragging:
            self._dragging = False
            coords = self._widget_to_image_coords(event.pos()) or self._drag_curr_img
            if self._drag_start_img is not None and coords is not None:
                r0 = min(self._drag_start_img[0], coords[0])
                r1 = max(self._drag_start_img[0], coords[0])
                c0 = min(self._drag_start_img[1], coords[1])
                c1 = max(self._drag_start_img[1], coords[1])
                self._drag_start_img = None
                self._drag_curr_img = None
                self.update()
                self.roi_selected.emit(r0, c0, r1, c1)
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event):
        self.cursor_moved.emit(None, None)
        super().leaveEvent(event)

    def paintEvent(self, event):
        if self._base_rgb is None:
            super().paintEvent(event)
            return

        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#141414"))

        rect = self._compute_target_rect()
        if rect.isEmpty():
            painter.end()
            return

        qimg = QImage(
            self._base_rgb.data,
            self._img_w,
            self._img_h,
            int(self._base_rgb.strides[0]),
            QImage.Format_RGB888,
        )
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        painter.drawImage(rect, qimg)

        # Draw saved ROIs / pixel markers
        for item in self._saved_overlays:
            r, g, b = item.get("color", (255, 220, 0))
            pen = QPen(QColor(r, g, b), 2)
            painter.setPen(pen)
            if item["type"] == "pixel":
                row, col = item["coords"]
                wx, wy = self._image_to_widget_point(row, col, rect)
                painter.drawLine(wx - 6, wy, wx + 6, wy)
                painter.drawLine(wx, wy - 6, wx, wy + 6)
                painter.drawEllipse(QPoint(wx, wy), 4, 4)
            elif item["type"] == "roi":
                r0, c0, r1, c1 = item["coords"]
                wx0 = rect.x() + int(round((c0 / float(self._img_w)) * rect.width()))
                wy0 = rect.y() + int(round((r0 / float(self._img_h)) * rect.height()))
                wx1 = rect.x() + int(round(((c1 + 1) / float(self._img_w)) * rect.width()))
                wy1 = rect.y() + int(round(((r1 + 1) / float(self._img_h)) * rect.height()))
                painter.drawRect(QRect(wx0, wy0, max(2, wx1 - wx0), max(2, wy1 - wy0)))

        # Draw active drag rectangle
        if self._dragging and self._drag_start_img and self._drag_curr_img:
            r0 = min(self._drag_start_img[0], self._drag_curr_img[0])
            r1 = max(self._drag_start_img[0], self._drag_curr_img[0])
            c0 = min(self._drag_start_img[1], self._drag_curr_img[1])
            c1 = max(self._drag_start_img[1], self._drag_curr_img[1])
            wx0 = rect.x() + int(round((c0 / float(self._img_w)) * rect.width()))
            wy0 = rect.y() + int(round((r0 / float(self._img_h)) * rect.height()))
            wx1 = rect.x() + int(round(((c1 + 1) / float(self._img_w)) * rect.width()))
            wy1 = rect.y() + int(round(((r1 + 1) / float(self._img_h)) * rect.height()))
            pen = QPen(QColor(0, 255, 180), 2, Qt.DashLine)
            painter.setPen(pen)
            painter.drawRect(QRect(wx0, wy0, max(2, wx1 - wx0), max(2, wy1 - wy0)))

        painter.end()


# ---------------------------------------------------------------------------
# Background Worker for Tab 2 (PCA & Classification)
# ---------------------------------------------------------------------------

class AdvancedAnalysisWorker(QThread):
    """Runs heavy multivariate analysis (PCA / K-Means / SAM) in a worker thread
    so the PyQt5 GUI stays responsive.
    """

    finished_ok = pyqtSignal(dict)
    failed = pyqtSignal(str)
    progress_msg = pyqtSignal(str)

    def __init__(self, params, parent=None):
        super().__init__(parent)
        self.params = params

    def run(self):
        try:
            cube = self.params["cube"]  # (lines, h_roi, bands)
            white_spec = self.params.get("white_spec")  # (bands,) or None
            dark_spec = self.params.get("dark_spec")  # (bands,) or None
            use_reflectance = self.params.get("use_reflectance", False)
            use_sg = self.params.get("use_sg", False)
            sg_win = self.params.get("sg_win", 11)
            sg_poly = self.params.get("sg_poly", 2)
            spatial_stride = max(1, int(self.params.get("spatial_stride", 2)))
            n_components = max(2, int(self.params.get("n_components", 5)))
            n_clusters = max(2, int(self.params.get("n_clusters", 4)))
            cls_method = self.params.get("cls_method", "K-Means")
            snv_norm = self.params.get("snv_norm", False)

            n_lines, h_roi, n_bands = cube.shape
            self.progress_msg.emit(
                f"Extracting subsampled cube (stride={spatial_stride})..."
            )

            # Subsample spatial grid: shape (sub_lines, sub_h, n_bands)
            sub_cube = np.asarray(
                cube[::spatial_stride, ::spatial_stride, :], dtype=np.float32
            )
            sub_l, sub_h, _ = sub_cube.shape
            flat = sub_cube.reshape((-1, n_bands))  # (N_pix, n_bands)

            # Optional White/Dark calibration
            if use_reflectance and white_spec is not None:
                w_vec = np.asarray(white_spec, dtype=np.float32)
                d_vec = (
                    np.asarray(dark_spec, dtype=np.float32)
                    if dark_spec is not None
                    else np.zeros_like(w_vec)
                )
                denom = np.where((w_vec - d_vec) > 1e-6, (w_vec - d_vec), 1.0)
                flat = (flat - d_vec) / denom

            # Optional Savitzky-Golay smoothing
            if use_sg:
                self.progress_msg.emit("Applying Savitzky-Golay spectral smoothing...")
                flat = savitzky_golay_1d_or_2d(flat, window_length=sg_win, polyorder=sg_poly).astype(
                    np.float32
                )

            # Optional SNV (Standard Normal Variate) per pixel spectrum
            if snv_norm:
                mean_p = np.mean(flat, axis=1, keepdims=True)
                std_p = np.std(flat, axis=1, keepdims=True)
                std_p = np.where(std_p > 1e-6, std_p, 1.0)
                flat = (flat - mean_p) / std_p

            # --- 1. Principal Component Analysis via SVD ---
            self.progress_msg.emit("Running PCA (SVD decomposition)...")
            mean_spec = np.mean(flat, axis=0, keepdims=True)
            centered = flat - mean_spec

            k_max = min(n_components, centered.shape[0] - 1, centered.shape[1])
            k_max = max(2, k_max)

            # Economy SVD on centered matrix
            u, s, vt = np.linalg.svd(centered, full_matrices=False)
            total_var = float(np.sum(s ** 2))
            if total_var <= 0:
                total_var = 1.0
            explained_ratio = (s[:k_max] ** 2) / total_var

            scores = u[:, :k_max] * s[:k_max]  # (N_pix, k_max)
            loadings = vt[:k_max, :]  # (k_max, n_bands)

            # --- 2. Unsupervised Classification ---
            self.progress_msg.emit(f"Running {cls_method} classification (K={n_clusters})...")
            n_pix = flat.shape[0]
            k_cls = min(n_clusters, max(2, n_pix))
            rng = np.random.default_rng(42)

            if cls_method == "Spectral Angle Mapper (SAM)":
                # Normalize each spectrum to unit L2 norm for cosine / spectral angle clustering
                norms = np.linalg.norm(flat, axis=1, keepdims=True)
                norms = np.where(norms > 1e-6, norms, 1.0)
                unit_flat = flat / norms

                init_idx = rng.choice(n_pix, size=k_cls, replace=False)
                centroids = unit_flat[init_idx].copy()
                labels = np.zeros(n_pix, dtype=np.int32)

                for _ in range(25):
                    cos_sim = np.clip(unit_flat @ centroids.T, -1.0, 1.0)
                    angles = np.arccos(cos_sim)
                    new_labels = np.argmin(angles, axis=1).astype(np.int32)
                    if np.array_equal(new_labels, labels):
                        break
                    labels = new_labels
                    for c in range(k_cls):
                        mask = labels == c
                        if np.any(mask):
                            mean_vec = np.mean(unit_flat[mask], axis=0)
                            nrm = np.linalg.norm(mean_vec)
                            centroids[c] = mean_vec / (nrm if nrm > 1e-6 else 1.0)
            else:
                # K-Means clustering in PCA score space (fast & noise-robust)
                feat = scores[:, : min(k_max, 6)]
                init_idx = rng.choice(n_pix, size=k_cls, replace=False)
                centers = feat[init_idx].copy()
                labels = np.zeros(n_pix, dtype=np.int32)

                for _ in range(30):
                    # Squared Euclidean distance
                    dists = (
                        np.sum(feat ** 2, axis=1, keepdims=True)
                        + np.sum(centers ** 2, axis=1)
                        - 2.0 * (feat @ centers.T)
                    )
                    new_labels = np.argmin(dists, axis=1).astype(np.int32)
                    if np.array_equal(new_labels, labels):
                        break
                    labels = new_labels
                    for c in range(k_cls):
                        mask = labels == c
                        if np.any(mask):
                            centers[c] = np.mean(feat[mask], axis=0)

            # Compute mean spectrum per cluster in original spectral units
            cluster_spectra = np.zeros((k_cls, n_bands), dtype=np.float32)
            cluster_counts = np.zeros(k_cls, dtype=np.int64)
            for c in range(k_cls):
                mask = labels == c
                cluster_counts[c] = int(np.sum(mask))
                if cluster_counts[c] > 0:
                    cluster_spectra[c] = np.mean(flat[mask], axis=0)

            # Reshape labels to spatial map (height_roi, lines) matching preview orientation
            class_map_sub = labels.reshape((sub_l, sub_h)).T  # (sub_h, sub_l)

            self.finished_ok.emit(
                {
                    "scores": scores,
                    "loadings": loadings,
                    "explained_ratio": explained_ratio,
                    "labels": labels,
                    "class_map": class_map_sub,
                    "cluster_spectra": cluster_spectra,
                    "cluster_counts": cluster_counts,
                    "sub_shape": (sub_h, sub_l),
                    "stride": spatial_stride,
                    "cls_method": cls_method,
                }
            )
        except Exception as exc:
            self.failed.emit(str(exc))


def resource_path(relative_path):
    """Resolve asset paths in both normal Python runs and PyInstaller --onefile bundles."""
    base_path = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, relative_path)


def create_pil_splash(app, png_name="spectru_ana_png.png", max_width=420):
    """Load and resize spectru_ana_png.png with Pillow and show a frameless splash screen."""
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

# ---------------------------------------------------------------------------
# Main Application Window
# ---------------------------------------------------------------------------

class SpectruAnalysisWindow(QMainWindow):
    ROI_PALETTE = [
        (255, 82, 82),
        (64, 196, 255),
        (105, 240, 174),
        (255, 215, 64),
        (224, 64, 251),
        (255, 138, 101),
        (178, 255, 89),
        (24, 255, 255),
    ]

    CLUSTER_PALETTE = np.array(
        [
            [46, 125, 50],    # Forest Green
            [211, 47, 47],    # Crimson Red
            [25, 118, 210],   # Cobalt Blue
            [251, 192, 45],   # Amber Yellow
            [123, 31, 162],   # Purple
            [0, 151, 167],    # Cyan Teal
            [245, 124, 0],    # Orange
            [121, 85, 72],    # Brown
            [194, 24, 91],    # Magenta
            [96, 125, 139],   # Slate
        ],
        dtype=np.uint8,
    )

    def __init__(self):
        super().__init__()
        self.setWindowTitle("spectrU Lab")
        self.resize(1520, 900)

        self.cube_data = None
        self.white_ref_spec = None  # 1D array (bands,)
        self.dark_ref_spec = None   # 1D array (bands,)
        self.white_ref_source = "None"
        self.dark_ref_source = "None"

        # List of sampled ROIs: {'id': int, 'type': 'pixel'|'roi', 'coords': tuple,
        #                        'label': str, 'color': (r,g,b), 'raw_spec': 1D float64}
        self.sampled_rois = []
        self._next_roi_id = 1
        self._capture_white_from_next_roi = False

        self.pca_result = None
        self.worker = None

        self._build_ui()
        self._log("Ready. Load a .npz datacube to start Basic or Advanced Analysis.")

    # -----------------------------------------------------------------------
    # UI Construction
    # -----------------------------------------------------------------------

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        root_lay = QVBoxLayout(root)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(0)

        # Top Bar: Cube Loader + Tab Switcher
        top_bar = QFrame()
        top_bar.setStyleSheet(
            "QFrame { background-color: #EFEFEF; border-bottom: 1px solid #222222; }"
        )
        top_lay = QHBoxLayout(top_bar)
        top_lay.setContentsMargins(8, 5, 8, 5)
        top_lay.setSpacing(8)

        self.tab_buttons = []
        for idx, title in enumerate(["1. Basic Analysis", "2. Advanced Analysis"]):
            btn = QPushButton(title)
            btn.setCheckable(True)
            btn.setChecked(idx == 0)
            btn.setFixedHeight(30)
            btn.clicked.connect(lambda _c, i=idx: self._switch_tab(i))
            self._style_tab_btn(btn, idx == 0)
            top_lay.addWidget(btn)
            self.tab_buttons.append(btn)

        sep = QFrame()
        sep.setFrameShape(QFrame.VLine)
        sep.setStyleSheet("color: #888888;")
        top_lay.addWidget(sep)

        self.btn_load_cube = QPushButton("Load Datacube (.npz)...")
        self.btn_load_cube.setFixedHeight(30)
        self.btn_load_cube.setStyleSheet(
            "QPushButton { background-color: #2B5B84; color: #FFFFFF; font-weight: bold; "
            "border: 1px solid #1A3A54; padding: 0px 12px; font-size: 11px; }"
            "QPushButton:hover { background-color: #366F9E; }"
        )
        self.btn_load_cube.clicked.connect(self._on_load_datacube)
        top_lay.addWidget(self.btn_load_cube)

        self.lbl_active_cube = QLabel("No datacube loaded")
        self.lbl_active_cube.setStyleSheet(
            "QLabel { font-size: 11px; font-weight: bold; color: #222222; border: none; }"
        )
        top_lay.addWidget(self.lbl_active_cube, stretch=1)

        self.lbl_cube_specs = QLabel("Shape: -- | Spectral Axis: --")
        self.lbl_cube_specs.setStyleSheet(
            "QLabel { font-size: 11px; color: #444444; border: none; }"
        )
        top_lay.addWidget(self.lbl_cube_specs)

        root_lay.addWidget(top_bar)

        # Main Stack (Tab 1 & Tab 2)
        self.stack = QStackedWidget()
        root_lay.addWidget(self.stack, stretch=1)

        self.stack.addWidget(self._build_basic_tab())
        self.stack.addWidget(self._build_advanced_tab())

        # Bottom Status Log
        log_frame = QFrame()
        log_frame.setFixedHeight(96)
        log_frame.setStyleSheet(
            "QFrame { background-color: #FAFAFA; border-top: 1px solid #222222; }"
        )
        log_lay = QVBoxLayout(log_frame)
        log_lay.setContentsMargins(8, 3, 8, 4)
        log_lay.setSpacing(2)

        lbl_log = QLabel("Activity Log")
        lbl_log.setStyleSheet("font-weight: bold; font-size: 10px; border: none;")
        log_lay.addWidget(lbl_log)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setStyleSheet(
            "QTextEdit { background-color: #FFFFFF; border: 1px solid #888888; "
            "font-family: Consolas, monospace; font-size: 11px; }"
        )
        log_lay.addWidget(self.log_box)
        root_lay.addWidget(log_frame)

    def _style_tab_btn(self, btn, active):
        if active:
            btn.setStyleSheet(
                "QPushButton { background-color: #FFFFFF; color: #000000; "
                "border: 1px solid #222222; padding: 0px 14px; font-weight: bold; font-size: 11px; }"
            )
        else:
            btn.setStyleSheet(
                "QPushButton { background-color: #DCDCDC; color: #333333; "
                "border: 1px solid #666666; padding: 0px 14px; font-size: 11px; }"
            )

    def _switch_tab(self, idx):
        self.stack.setCurrentIndex(idx)
        for i, b in enumerate(self.tab_buttons):
            self._style_tab_btn(b, i == idx)

    def _log(self, msg):
        self.log_box.append(msg)

    # -----------------------------------------------------------------------
    # TAB 1: BASIC ANALYSIS UI
    # -----------------------------------------------------------------------

    def _build_basic_tab(self):
        page = QWidget()
        main_lay = QHBoxLayout(page)
        main_lay.setContentsMargins(6, 6, 6, 6)
        main_lay.setSpacing(6)

        # --- Left Controls Column (Scrollable & Dynamically Resizable) ---
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setMinimumWidth(140)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        left_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        left_scroll.setFrameShape(QFrame.StyledPanel)
        left_scroll.setStyleSheet(
            "QScrollArea { background-color: #FAFAFA; border: 1px solid #999999; }"
        )

        left_widget = QWidget()
        left_widget.setMinimumWidth(285)
        left_lay = QVBoxLayout(left_widget)
        left_lay.setContentsMargins(6, 6, 6, 6)
        left_lay.setSpacing(8)

        # 1. Image Band Reconstruction Card
        grp_img = QGroupBox("1. 2D Image Band Synthesis")
        grp_img.setStyleSheet("QGroupBox { font-weight: bold; font-size: 11px; }")
        img_lay = QVBoxLayout(grp_img)
        img_lay.setSpacing(5)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Display Mode:"))
        self.combo_img_mode = QComboBox()
        self.combo_img_mode.addItems(["False-Color RGB (3 Bands)", "Single-Band Grayscale"])
        self.combo_img_mode.currentIndexChanged.connect(self._on_img_mode_changed)
        mode_row.addWidget(self.combo_img_mode, stretch=1)
        img_lay.addLayout(mode_row)

        self.band_form = QFormLayout()
        self.band_form.setSpacing(4)

        self.spin_band_r = QDoubleSpinBox()
        self.spin_band_g = QDoubleSpinBox()
        self.spin_band_b = QDoubleSpinBox()
        self.spin_band_gray = QDoubleSpinBox()

        for sb in (self.spin_band_r, self.spin_band_g, self.spin_band_b, self.spin_band_gray):
            sb.setDecimals(2)
            sb.setRange(0.0, 10000.0)
            sb.setSingleStep(5.0)

        self.lbl_r = QLabel("Red Band:")
        self.lbl_g = QLabel("Green Band:")
        self.lbl_b = QLabel("Blue Band:")
        self.lbl_gray = QLabel("Gray Band:")

        self.band_form.addRow(self.lbl_r, self.spin_band_r)
        self.band_form.addRow(self.lbl_g, self.spin_band_g)
        self.band_form.addRow(self.lbl_b, self.spin_band_b)
        self.band_form.addRow(self.lbl_gray, self.spin_band_gray)
        img_lay.addLayout(self.band_form)

        self.btn_render_img = QPushButton("Render 2D Image")
        self.btn_render_img.setFixedHeight(26)
        self.btn_render_img.clicked.connect(self._render_spatial_image)
        img_lay.addWidget(self.btn_render_img)

        self._on_img_mode_changed(0)
        left_lay.addWidget(grp_img)

        # 2. Pixel / ROI Spectral Sampling Card
        grp_roi = QGroupBox("2. Pixel & ROI Spectral Extraction")
        grp_roi.setStyleSheet("QGroupBox { font-weight: bold; font-size: 11px; }")
        roi_lay = QVBoxLayout(grp_roi)
        roi_lay.setSpacing(5)

        tool_row = QHBoxLayout()
        self.btn_mode_pixel = QPushButton("Single Pixel Pick")
        self.btn_mode_roi = QPushButton("Box ROI Drag")
        for b in (self.btn_mode_pixel, self.btn_mode_roi):
            b.setCheckable(True)
            b.setFixedHeight(25)
        self.btn_mode_pixel.setChecked(True)
        self.btn_mode_pixel.clicked.connect(lambda: self._set_sampling_tool("pixel"))
        self.btn_mode_roi.clicked.connect(lambda: self._set_sampling_tool("roi"))
        tool_row.addWidget(self.btn_mode_pixel)
        tool_row.addWidget(self.btn_mode_roi)
        roi_lay.addLayout(tool_row)

        self.chk_keep_rois = QCheckBox("Overlay multiple pixels / ROIs on plot")
        self.chk_keep_rois.setChecked(True)
        roi_lay.addWidget(self.chk_keep_rois)

        roi_btn_row = QHBoxLayout()
        self.btn_clear_rois = QPushButton("Clear Samples")
        self.btn_export_csv = QPushButton("Export Spectra CSV")
        self.btn_clear_rois.clicked.connect(self._clear_all_rois)
        self.btn_export_csv.clicked.connect(self._export_spectra_csv)
        roi_btn_row.addWidget(self.btn_clear_rois)
        roi_btn_row.addWidget(self.btn_export_csv)
        roi_lay.addLayout(roi_btn_row)

        left_lay.addWidget(grp_roi)

        # 3. Radiometric Calibration (White & Dark Reference)
        grp_cal = QGroupBox("3. Reflectance Calibration (White / Dark)")
        grp_cal.setStyleSheet("QGroupBox { font-weight: bold; font-size: 11px; }")
        cal_lay = QVBoxLayout(grp_cal)
        cal_lay.setSpacing(5)

        self.chk_apply_reflectance = QCheckBox("Normalize Spectra to Reflectance (R)")
        self.chk_apply_reflectance.stateChanged.connect(self._refresh_spectral_plot)
        cal_lay.addWidget(self.chk_apply_reflectance)

        w_row = QHBoxLayout()
        self.btn_load_white = QPushButton("White Cube...")
        self.btn_roi_white = QPushButton("Pick White ROI")
        self.btn_load_white.clicked.connect(self._on_load_white_cube)
        self.btn_roi_white.clicked.connect(self._on_arm_white_roi_pick)
        w_row.addWidget(self.btn_load_white)
        w_row.addWidget(self.btn_roi_white)
        cal_lay.addLayout(w_row)

        d_row = QHBoxLayout()
        self.btn_load_dark = QPushButton("Dark Cube...")
        self.btn_clear_cal = QPushButton("Clear Refs")
        self.btn_load_dark.clicked.connect(self._on_load_dark_cube)
        self.btn_clear_cal.clicked.connect(self._on_clear_calibration)
        d_row.addWidget(self.btn_load_dark)
        d_row.addWidget(self.btn_clear_cal)
        cal_lay.addLayout(d_row)

        self.lbl_cal_status = QLabel("White: None | Dark: None (0)")
        self.lbl_cal_status.setWordWrap(True)
        self.lbl_cal_status.setStyleSheet("font-size: 10px; color: #444444;")
        cal_lay.addWidget(self.lbl_cal_status)

        left_lay.addWidget(grp_cal)

        # 4. Savitzky-Golay Smoothing
        grp_sg = QGroupBox("4. Savitzky-Golay (SG) Smoothing")
        grp_sg.setStyleSheet("QGroupBox { font-weight: bold; font-size: 11px; }")
        sg_lay = QVBoxLayout(grp_sg)
        sg_lay.setSpacing(4)

        self.chk_sg_enable = QCheckBox("Enable SG Spectral Smoothing")
        self.chk_sg_enable.stateChanged.connect(self._refresh_spectral_plot)
        sg_lay.addWidget(self.chk_sg_enable)

        sg_form = QFormLayout()
        self.spin_sg_win = QSpinBox()
        self.spin_sg_win.setRange(5, 101)
        self.spin_sg_win.setSingleStep(2)
        self.spin_sg_win.setValue(15)
        self.spin_sg_win.valueChanged.connect(self._refresh_spectral_plot)

        self.spin_sg_poly = QSpinBox()
        self.spin_sg_poly.setRange(1, 5)
        self.spin_sg_poly.setValue(2)
        self.spin_sg_poly.valueChanged.connect(self._refresh_spectral_plot)

        sg_form.addRow("Window (odd):", self.spin_sg_win)
        sg_form.addRow("Poly Order:", self.spin_sg_poly)
        sg_lay.addLayout(sg_form)

        left_lay.addWidget(grp_sg)

        # 5. Spectral Index Mapping (NDVI / Normalized Difference)
        grp_idx = QGroupBox("5. Spectral Index Mapping (2D Map)")
        grp_idx.setStyleSheet("QGroupBox { font-weight: bold; font-size: 11px; }")
        idx_lay = QVBoxLayout(grp_idx)
        idx_lay.setSpacing(4)

        idx_form = QFormLayout()
        self.combo_index_formula = QComboBox()
        self.combo_index_formula.addItems(
            ["Normalized Diff: (B2 - B1) / (B2 + B1)", "Simple Ratio: B2 / B1"]
        )
        self.spin_idx_b1 = QDoubleSpinBox()
        self.spin_idx_b2 = QDoubleSpinBox()
        for sb in (self.spin_idx_b1, self.spin_idx_b2):
            sb.setDecimals(2)
            sb.setRange(0.0, 10000.0)
            sb.setSingleStep(5.0)

        self.combo_idx_cmap = QComboBox()
        self.combo_idx_cmap.addItems(["RdYlGn", "viridis", "jet", "coolwarm", "gray"])

        idx_form.addRow("Formula:", self.combo_index_formula)
        idx_form.addRow("Band 1 (Red/Ref):", self.spin_idx_b1)
        idx_form.addRow("Band 2 (NIR/Sig):", self.spin_idx_b2)
        idx_form.addRow("Colormap:", self.combo_idx_cmap)
        idx_lay.addLayout(idx_form)

        self.btn_compute_index = QPushButton("Compute Index Map")
        self.btn_compute_index.setFixedHeight(26)
        self.btn_compute_index.clicked.connect(self._on_compute_spectral_index)
        idx_lay.addWidget(self.btn_compute_index)

        left_lay.addWidget(grp_idx)
        left_lay.addStretch()

        left_scroll.setWidget(left_widget)

        # --- 3-Pane Horizontal Splitter (Left Controls | Center Image | Right Plots) ---
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_scroll)

        # Center Panel: Interactive 2D Spatial Reconstruction
        center_box = QFrame()
        center_box.setStyleSheet("QFrame { background-color: #FFFFFF; border: 1px solid #999999; }")
        c_lay = QVBoxLayout(center_box)
        c_lay.setContentsMargins(6, 6, 6, 6)
        c_lay.setSpacing(4)

        c_hdr = QHBoxLayout()
        lbl_spatial_title = QLabel("Spatial Reconstruction (Click Pixel or Drag Box ROI)")
        lbl_spatial_title.setStyleSheet("font-weight: bold; font-size: 11px; border: none;")
        self.lbl_spatial_cursor = QLabel("Row: -- | Line: --")
        self.lbl_spatial_cursor.setStyleSheet("font-size: 10px; color: #333333; border: none;")
        c_hdr.addWidget(lbl_spatial_title)
        c_hdr.addStretch()
        c_hdr.addWidget(self.lbl_spatial_cursor)
        c_lay.addLayout(c_hdr)

        self.spatial_canvas = InteractiveSpatialCanvas()
        self.spatial_canvas.pixel_clicked.connect(self._on_spatial_pixel_clicked)
        self.spatial_canvas.roi_selected.connect(self._on_spatial_roi_selected)
        self.spatial_canvas.cursor_moved.connect(self._on_spatial_cursor_moved)
        c_lay.addWidget(self.spatial_canvas, stretch=1)

        splitter.addWidget(center_box)

        # Right Panel: Top = Spectral Curve Plot, Bottom = Spectral Index Map
        right_splitter = QSplitter(Qt.Vertical)

        # Top Right: Spectral Curve Plot
        spec_box = QFrame()
        spec_box.setStyleSheet("QFrame { background-color: #FFFFFF; border: 1px solid #999999; }")
        s_lay = QVBoxLayout(spec_box)
        s_lay.setContentsMargins(4, 4, 4, 4)
        s_lay.setSpacing(2)

        self.fig_spec = Figure(figsize=(5.5, 3.2), dpi=100)
        self.canvas_spec = FigureCanvas(self.fig_spec)
        self.toolbar_spec = NavigationToolbar(self.canvas_spec, spec_box)
        self.ax_spec = self.fig_spec.add_subplot(111)
        s_lay.addWidget(self.toolbar_spec)
        s_lay.addWidget(self.canvas_spec, stretch=1)
        self._init_empty_spec_plot()

        right_splitter.addWidget(spec_box)

        # Bottom Right: 2D Spectral Index Map
        idx_box = QFrame()
        idx_box.setStyleSheet("QFrame { background-color: #FFFFFF; border: 1px solid #999999; }")
        i_lay = QVBoxLayout(idx_box)
        i_lay.setContentsMargins(4, 4, 4, 4)
        i_lay.setSpacing(2)

        self.fig_index = Figure(figsize=(5.5, 2.8), dpi=100)
        self.canvas_index = FigureCanvas(self.fig_index)
        self.toolbar_index = NavigationToolbar(self.canvas_index, idx_box)
        self.ax_index = self.fig_index.add_subplot(111)
        self._index_cbar = None
        i_lay.addWidget(self.toolbar_index)
        i_lay.addWidget(self.canvas_index, stretch=1)
        self._init_empty_index_plot()

        right_splitter.addWidget(idx_box)
        right_splitter.setSizes([440, 340])

        splitter.addWidget(right_splitter)
        splitter.setSizes([310, 560, 580])

        main_lay.addWidget(splitter, stretch=1)
        return page

    # -----------------------------------------------------------------------
    # TAB 2: ADVANCED ANALYSIS UI (PCA & Classification)
    # -----------------------------------------------------------------------

    def _build_advanced_tab(self):
        page = QWidget()
        main_lay = QHBoxLayout(page)
        main_lay.setContentsMargins(6, 6, 6, 6)
        main_lay.setSpacing(6)

        # Left Controls Column
        ctrl_panel = QFrame()
        ctrl_panel.setFixedWidth(300)
        ctrl_panel.setStyleSheet("QFrame { background-color: #FAFAFA; border: 1px solid #999999; }")
        c_lay = QVBoxLayout(ctrl_panel)
        c_lay.setContentsMargins(8, 8, 8, 8)
        c_lay.setSpacing(8)

        grp_prep = QGroupBox("1. Pre-Processing Pipeline")
        grp_prep.setStyleSheet("QGroupBox { font-weight: bold; font-size: 11px; }")
        prep_lay = QVBoxLayout(grp_prep)
        prep_lay.setSpacing(5)

        self.chk_adv_reflectance = QCheckBox("Use Active White/Dark Calibration")
        self.chk_adv_reflectance.setChecked(True)
        self.chk_adv_sg = QCheckBox("Apply Active SG Smoothing")
        self.chk_adv_sg.setChecked(True)
        self.chk_adv_snv = QCheckBox("Apply SNV (Standard Normal Variate)")
        self.chk_adv_snv.setChecked(False)

        prep_lay.addWidget(self.chk_adv_reflectance)
        prep_lay.addWidget(self.chk_adv_sg)
        prep_lay.addWidget(self.chk_adv_snv)

        stride_form = QFormLayout()
        self.spin_adv_stride = QSpinBox()
        self.spin_adv_stride.setRange(1, 16)
        self.spin_adv_stride.setValue(2)
        self.spin_adv_stride.setToolTip("Spatial subsampling step (2 = 4x faster, 1 = full resolution)")
        stride_form.addRow("Spatial Stride:", self.spin_adv_stride)
        prep_lay.addLayout(stride_form)
        c_lay.addWidget(grp_prep)

        grp_pca = QGroupBox("2. PCA & Classification Settings")
        grp_pca.setStyleSheet("QGroupBox { font-weight: bold; font-size: 11px; }")
        pca_form = QFormLayout(grp_pca)
        pca_form.setSpacing(5)

        self.spin_pca_comps = QSpinBox()
        self.spin_pca_comps.setRange(3, 15)
        self.spin_pca_comps.setValue(5)

        self.combo_cls_method = QComboBox()
        self.combo_cls_method.addItems(["K-Means (PCA Space)", "Spectral Angle Mapper (SAM)"])

        self.spin_cls_clusters = QSpinBox()
        self.spin_cls_clusters.setRange(2, 10)
        self.spin_cls_clusters.setValue(4)

        pca_form.addRow("PCA Components:", self.spin_pca_comps)
        pca_form.addRow("Classifier:", self.combo_cls_method)
        pca_form.addRow("Num Classes (K):", self.spin_cls_clusters)
        c_lay.addWidget(grp_pca)

        self.btn_run_advanced = QPushButton("Run PCA & Classification")
        self.btn_run_advanced.setFixedHeight(32)
        self.btn_run_advanced.setStyleSheet(
            "QPushButton { background-color: #2E7D32; color: #FFFFFF; font-weight: bold; "
            "border: 1px solid #1B5E20; font-size: 11px; }"
            "QPushButton:hover { background-color: #388E3C; }"
        )
        self.btn_run_advanced.clicked.connect(self._on_run_advanced_analysis)
        c_lay.addWidget(self.btn_run_advanced)

        # PC Axis Selectors for 2D & 3D Scatter Plots
        grp_view = QGroupBox("3. PC Scatter & Loadings View")
        grp_view.setStyleSheet("QGroupBox { font-weight: bold; font-size: 11px; }")
        view_form = QFormLayout(grp_view)
        view_form.setSpacing(5)

        self.combo_pc_x = QComboBox()
        self.combo_pc_y = QComboBox()
        self.combo_pc_z = QComboBox()
        for cb, default_idx in ((self.combo_pc_x, 0), (self.combo_pc_y, 1), (self.combo_pc_z, 2)):
            cb.addItems([f"PC{i + 1}" for i in range(5)])
            cb.setCurrentIndex(default_idx)
            cb.currentIndexChanged.connect(self._refresh_advanced_plots)

        view_form.addRow("X-Axis PC:", self.combo_pc_x)
        view_form.addRow("Y-Axis PC:", self.combo_pc_y)
        view_form.addRow("3D Z-Axis PC:", self.combo_pc_z)
        c_lay.addWidget(grp_view)

        self.btn_export_cls = QPushButton("Export Class Map & PCA (.npz)...")
        self.btn_export_cls.setFixedHeight(26)
        self.btn_export_cls.clicked.connect(self._export_advanced_results)
        c_lay.addWidget(self.btn_export_cls)

        c_lay.addStretch()
        main_lay.addWidget(ctrl_panel)

        # Right 2x2 Analytical Grid
        grid_container = QWidget()
        grid = QGridLayout(grid_container)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)

        # Top-Left: PCA Spectral Loadings + Explained Variance
        self.fig_loadings = Figure(figsize=(4.8, 3.2), dpi=100)
        self.canvas_loadings = FigureCanvas(self.fig_loadings)
        self.ax_loadings = self.fig_loadings.add_subplot(111)
        grid.addWidget(self._wrap_mpl_card(self.canvas_loadings, self.fig_loadings), 0, 0)

        # Top-Right: 2D PC-Pair Scatter Plot
        self.fig_pca2d = Figure(figsize=(4.8, 3.2), dpi=100)
        self.canvas_pca2d = FigureCanvas(self.fig_pca2d)
        self.ax_pca2d = self.fig_pca2d.add_subplot(111)
        grid.addWidget(self._wrap_mpl_card(self.canvas_pca2d, self.fig_pca2d), 0, 1)

        # Bottom-Left: Interactive 3D PC Scatter Plot
        self.fig_pca3d = Figure(figsize=(4.8, 3.2), dpi=100)
        self.canvas_pca3d = FigureCanvas(self.fig_pca3d)
        self.ax_pca3d = self.fig_pca3d.add_subplot(111, projection="3d")
        grid.addWidget(self._wrap_mpl_card(self.canvas_pca3d, self.fig_pca3d), 1, 0)

        # Bottom-Right: 2D Spatial Classification Map
        self.fig_clsmap = Figure(figsize=(4.8, 3.2), dpi=100)
        self.canvas_clsmap = FigureCanvas(self.fig_clsmap)
        self.ax_clsmap = self.fig_clsmap.add_subplot(111)
        grid.addWidget(self._wrap_mpl_card(self.canvas_clsmap, self.fig_clsmap), 1, 1)

        main_lay.addWidget(grid_container, stretch=1)
        self._init_empty_advanced_plots()
        return page

    def _wrap_mpl_card(self, canvas, _fig):
        frame = QFrame()
        frame.setStyleSheet("QFrame { background-color: #FFFFFF; border: 1px solid #999999; }")
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(0)
        tb = NavigationToolbar(canvas, frame)
        lay.addWidget(tb)
        lay.addWidget(canvas, stretch=1)
        return frame

    # -----------------------------------------------------------------------
    # Datacube Loading & Band Range Configuration
    # -----------------------------------------------------------------------

    def _on_load_datacube(self):
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Open Hyperspectral Datacube",
            "",
            "NumPy Datacube (*.npz);;All Files (*)",
        )
        if not selected:
            return

        try:
            info = open_datacube_file(selected)
        except Exception as exc:
            self._log(f"[Error] Failed to load datacube: {exc}")
            return

        self.cube_data = info
        self.sampled_rois.clear()
        self._next_roi_id = 1
        self.spatial_canvas.set_overlays([])
        self.pca_result = None

        shape = info["cube"].shape
        axis = info["axis_values"]
        unit = info["axis_unit"]
        lo, hi = float(np.min(axis)), float(np.max(axis))

        self.lbl_active_cube.setText(info["path"].name)
        cal_tag = (
            f"Calibrated ({lo:.1f} – {hi:.1f} nm)"
            if info["is_calibrated"]
            else f"Uncalibrated Bands (0 – {shape[2] - 1})"
        )
        self.lbl_cube_specs.setText(
            f"Shape: {shape[0]} lines × {shape[1]} height × {shape[2]} bands | {cal_tag}"
        )

        # Configure spinboxes to match cube spectral modality
        for sb in (
            self.spin_band_r,
            self.spin_band_g,
            self.spin_band_b,
            self.spin_band_gray,
            self.spin_idx_b1,
            self.spin_idx_b2,
        ):
            sb.setRange(lo, hi)
            sb.setSuffix(f" {unit}")
            sb.setDecimals(1 if info["is_calibrated"] else 0)
            sb.setSingleStep(5.0 if info["is_calibrated"] else 1.0)

        if info["is_calibrated"]:
            # Default RGB near 660 nm (R), 550 nm (G), 470 nm (B) clamped to available span
            self.spin_band_r.setValue(min(hi, max(lo, 660.0 if hi >= 660.0 else lo + 0.8 * (hi - lo))))
            self.spin_band_g.setValue(min(hi, max(lo, 550.0 if hi >= 550.0 else lo + 0.5 * (hi - lo))))
            self.spin_band_b.setValue(min(hi, max(lo, 470.0 if hi >= 470.0 else lo + 0.2 * (hi - lo))))
            self.spin_band_gray.setValue(min(hi, max(lo, 750.0 if hi >= 750.0 else 0.5 * (lo + hi))))
            # Default NDVI bands: Red (~670 nm) & NIR (~800 nm)
            self.spin_idx_b1.setValue(min(hi, max(lo, 670.0 if hi >= 670.0 else lo + 0.45 * (hi - lo))))
            self.spin_idx_b2.setValue(min(hi, max(lo, 800.0 if hi >= 800.0 else lo + 0.80 * (hi - lo))))
        else:
            self.spin_band_r.setValue(round(lo + 0.80 * (hi - lo)))
            self.spin_band_g.setValue(round(lo + 0.50 * (hi - lo)))
            self.spin_band_b.setValue(round(lo + 0.20 * (hi - lo)))
            self.spin_band_gray.setValue(round(0.50 * (lo + hi)))
            self.spin_idx_b1.setValue(round(lo + 0.45 * (hi - lo)))
            self.spin_idx_b2.setValue(round(lo + 0.80 * (hi - lo)))

        self._render_spatial_image()
        self._init_empty_spec_plot()
        self._init_empty_index_plot()
        self._init_empty_advanced_plots()
        self._log(f"Loaded datacube: {info['path']} | {cal_tag}")

    # -----------------------------------------------------------------------
    # Tab 1: Spatial Image Rendering & ROI Sampling
    # -----------------------------------------------------------------------

    def _on_img_mode_changed(self, idx):
        is_rgb = idx == 0
        for w in (self.lbl_r, self.spin_band_r, self.lbl_g, self.spin_band_g, self.lbl_b, self.spin_band_b):
            w.setVisible(is_rgb)
        self.lbl_gray.setVisible(not is_rgb)
        self.spin_band_gray.setVisible(not is_rgb)

    def _render_spatial_image(self):
        if self.cube_data is None:
            return
        cube = self.cube_data["cube"]
        axis = self.cube_data["axis_values"]
        unit = self.cube_data["axis_unit"]

        if self.combo_img_mode.currentIndex() == 0:
            ir = nearest_band_index(axis, self.spin_band_r.value())
            ig = nearest_band_index(axis, self.spin_band_g.value())
            ib = nearest_band_index(axis, self.spin_band_b.value())
            r_u8 = normalize_channel_u8(cube[:, :, ir].T)
            g_u8 = normalize_channel_u8(cube[:, :, ig].T)
            b_u8 = normalize_channel_u8(cube[:, :, ib].T)
            rgb = np.stack([r_u8, g_u8, b_u8], axis=-1)
            self.spatial_canvas.set_image_rgb(rgb)
            self._log(
                f"Rendered RGB image using R={axis[ir]:.1f}, G={axis[ig]:.1f}, B={axis[ib]:.1f} ({unit})"
            )
        else:
            igray = nearest_band_index(axis, self.spin_band_gray.value())
            gray_u8 = normalize_channel_u8(cube[:, :, igray].T)
            rgb = np.stack([gray_u8, gray_u8, gray_u8], axis=-1)
            self.spatial_canvas.set_image_rgb(rgb)
            self._log(f"Rendered Grayscale image using band {axis[igray]:.1f} ({unit})")

    def _set_sampling_tool(self, mode):
        self.btn_mode_pixel.setChecked(mode == "pixel")
        self.btn_mode_roi.setChecked(mode == "roi")
        self.spatial_canvas.set_selection_mode(mode)

    def _on_spatial_cursor_moved(self, row, line_idx):
        if row is None or line_idx is None:
            self.lbl_spatial_cursor.setText("Row: -- | Line: --")
        else:
            self.lbl_spatial_cursor.setText(f"Row: {row} | Line: {line_idx}")

    def _on_spatial_pixel_clicked(self, row, line_idx):
        if self.cube_data is None:
            return
        cube = self.cube_data["cube"]
        # Image orientation has row -> spatial height (dim 1), line_idx -> scan line (dim 0)
        raw_spec = np.asarray(cube[line_idx, row, :], dtype=np.float64)

        if self._capture_white_from_next_roi:
            self._capture_white_from_next_roi = False
            self.white_ref_spec = raw_spec
            self.white_ref_source = f"Pixel (r={row}, l={line_idx})"
            self._update_cal_status_label()
            self.chk_apply_reflectance.setChecked(True)
            self._refresh_spectral_plot()
            self._log(f"Set White Reference from {self.white_ref_source}")
            return

        if not self.chk_keep_rois.isChecked():
            self.sampled_rois.clear()

        color = self.ROI_PALETTE[(self._next_roi_id - 1) % len(self.ROI_PALETTE)]
        entry = {
            "id": self._next_roi_id,
            "type": "pixel",
            "coords": (row, line_idx),
            "label": f"P{self._next_roi_id} (r={row}, l={line_idx})",
            "color": color,
            "raw_spec": raw_spec,
        }
        self._next_roi_id += 1
        self.sampled_rois.append(entry)
        self.spatial_canvas.set_overlays(self.sampled_rois)
        self._refresh_spectral_plot()

    def _on_spatial_roi_selected(self, r0, c0, r1, c1):
        if self.cube_data is None:
            return
        cube = self.cube_data["cube"]
        # Sub-cube slice: lines [c0:c1+1], spatial rows [r0:r1+1]
        patch = np.asarray(cube[c0 : c1 + 1, r0 : r1 + 1, :], dtype=np.float64)
        mean_spec = np.mean(patch, axis=(0, 1))
        n_pix = (c1 - c0 + 1) * (r1 - r0 + 1)

        if self._capture_white_from_next_roi:
            self._capture_white_from_next_roi = False
            self.white_ref_spec = mean_spec
            self.white_ref_source = f"ROI [{r0}:{r1}, {c0}:{c1}] ({n_pix} px)"
            self._update_cal_status_label()
            self.chk_apply_reflectance.setChecked(True)
            self._refresh_spectral_plot()
            self._log(f"Set White Reference from {self.white_ref_source}")
            return

        if not self.chk_keep_rois.isChecked():
            self.sampled_rois.clear()

        color = self.ROI_PALETTE[(self._next_roi_id - 1) % len(self.ROI_PALETTE)]
        entry = {
            "id": self._next_roi_id,
            "type": "roi",
            "coords": (r0, c0, r1, c1),
            "label": f"ROI{self._next_roi_id} [{r0}:{r1}, {c0}:{c1}]",
            "color": color,
            "raw_spec": mean_spec,
        }
        self._next_roi_id += 1
        self.sampled_rois.append(entry)
        self.spatial_canvas.set_overlays(self.sampled_rois)
        self._refresh_spectral_plot()

    def _clear_all_rois(self):
        self.sampled_rois.clear()
        self._next_roi_id = 1
        self.spatial_canvas.set_overlays([])
        self._init_empty_spec_plot()
        self._log("Cleared all sampled pixels and ROIs.")

    # -----------------------------------------------------------------------
    # Tab 1: Calibration, SG Smoothing, Spectral Curve & Export
    # -----------------------------------------------------------------------

    def _on_load_white_cube(self):
        if self.cube_data is None:
            self._log("Load a target datacube first before loading a White Reference.")
            return
        selected, _ = QFileDialog.getOpenFileName(
            self, "Select White Reference Datacube (.npz)", "", "NumPy Datacube (*.npz)"
        )
        if not selected:
            return
        try:
            w_info = open_datacube_file(selected)
            if w_info["cube"].shape[2] != self.cube_data["cube"].shape[2]:
                raise ValueError("Band count mismatch between target cube and white reference.")
            self.white_ref_spec = np.mean(
                np.asarray(w_info["cube"], dtype=np.float64), axis=(0, 1)
            )
            self.white_ref_source = w_info["path"].name
            self._update_cal_status_label()
            self.chk_apply_reflectance.setChecked(True)
            self._refresh_spectral_plot()
            self._log(f"Loaded White Reference cube: {self.white_ref_source}")
        except Exception as exc:
            self._log(f"[Error] White reference load failed: {exc}")

    def _on_load_dark_cube(self):
        if self.cube_data is None:
            self._log("Load a target datacube first before loading a Dark Reference.")
            return
        selected, _ = QFileDialog.getOpenFileName(
            self, "Select Dark Current Datacube (.npz)", "", "NumPy Datacube (*.npz)"
        )
        if not selected:
            return
        try:
            d_info = open_datacube_file(selected)
            if d_info["cube"].shape[2] != self.cube_data["cube"].shape[2]:
                raise ValueError("Band count mismatch between target cube and dark reference.")
            self.dark_ref_spec = np.mean(
                np.asarray(d_info["cube"], dtype=np.float64), axis=(0, 1)
            )
            self.dark_ref_source = d_info["path"].name
            self._update_cal_status_label()
            self._refresh_spectral_plot()
            self._log(f"Loaded Dark Reference cube: {self.dark_ref_source}")
        except Exception as exc:
            self._log(f"[Error] Dark reference load failed: {exc}")

    def _on_arm_white_roi_pick(self):
        if self.cube_data is None:
            return
        self._capture_white_from_next_roi = True
        self._set_sampling_tool("roi")
        self._log("Drag a Box ROI (or click a pixel) on the white reference region in the image...")

    def _on_clear_calibration(self):
        self.white_ref_spec = None
        self.dark_ref_spec = None
        self.white_ref_source = "None"
        self.dark_ref_source = "None"
        self._capture_white_from_next_roi = False
        self.chk_apply_reflectance.setChecked(False)
        self._update_cal_status_label()
        self._refresh_spectral_plot()
        self._log("Cleared White and Dark calibration references.")

    def _update_cal_status_label(self):
        self.lbl_cal_status.setText(
            f"White: {self.white_ref_source} | Dark: {self.dark_ref_source}"
        )

    def _process_single_spectrum(self, raw_spec):
        spec = np.asarray(raw_spec, dtype=np.float64)
        if self.chk_apply_reflectance.isChecked() and self.white_ref_spec is not None:
            dark = (
                self.dark_ref_spec
                if self.dark_ref_spec is not None
                else np.zeros_like(self.white_ref_spec)
            )
            denom = np.where((self.white_ref_spec - dark) > 1e-6, self.white_ref_spec - dark, 1.0)
            spec = (spec - dark) / denom

        if self.chk_sg_enable.isChecked():
            spec = savitzky_golay_1d_or_2d(
                spec,
                window_length=self.spin_sg_win.value(),
                polyorder=self.spin_sg_poly.value(),
            )
        return spec

    def _init_empty_spec_plot(self):
        self.ax_spec.clear()
        self.ax_spec.set_title("Extracted Spectral Signatures", fontsize=10, fontweight="bold")
        self.ax_spec.set_xlabel("Wavelength (nm) / Band Index", fontsize=9)
        self.ax_spec.set_ylabel("Intensity (DN)", fontsize=9)
        self.ax_spec.grid(True, linestyle="--", alpha=0.5)
        self.ax_spec.text(
            0.5,
            0.5,
            "Click pixel or drag ROI on left image",
            transform=self.ax_spec.transAxes,
            ha="center",
            va="center",
            color="#777777",
        )
        self.fig_spec.tight_layout()
        self.canvas_spec.draw_idle()

    def _refresh_spectral_plot(self):
        if self.cube_data is None or not self.sampled_rois:
            self._init_empty_spec_plot()
            return

        axis = self.cube_data["axis_values"]
        is_cal_wl = self.cube_data["is_calibrated"]
        is_refl = self.chk_apply_reflectance.isChecked() and self.white_ref_spec is not None

        self.ax_spec.clear()
        for entry in self.sampled_rois:
            y_vals = self._process_single_spectrum(entry["raw_spec"])
            r, g, b = entry["color"]
            hex_col = f"#{r:02x}{g:02x}{b:02x}"
            self.ax_spec.plot(axis, y_vals, label=entry["label"], color=hex_col, linewidth=1.6)

        self.ax_spec.set_title(
            "Reflectance Spectra" if is_refl else "Raw Intensity Spectra",
            fontsize=10,
            fontweight="bold",
        )
        self.ax_spec.set_xlabel("Wavelength (nm)" if is_cal_wl else "Band Index", fontsize=9)
        self.ax_spec.set_ylabel("Reflectance (0–1)" if is_refl else "Mean Intensity (DN)", fontsize=9)
        self.ax_spec.set_xlim(float(np.min(axis)), float(np.max(axis)))
        self.ax_spec.grid(True, linestyle="--", alpha=0.5)
        self.ax_spec.legend(loc="best", fontsize=8)
        self.fig_spec.tight_layout()
        self.canvas_spec.draw_idle()

    def _export_spectra_csv(self):
        if self.cube_data is None or not self.sampled_rois:
            self._log("No sampled spectra to export.")
            return
        save_path, _ = QFileDialog.getSaveFileName(
            self, "Export Extracted Spectra", "extracted_spectra.csv", "CSV Files (*.csv)"
        )
        if not save_path:
            return

        axis = self.cube_data["axis_values"]
        axis_header = "wavelength_nm" if self.cube_data["is_calibrated"] else "band_index"
        headers = [axis_header] + [e["label"] for e in self.sampled_rois]
        columns = [axis] + [self._process_single_spectrum(e["raw_spec"]) for e in self.sampled_rois]

        with open(save_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for row_idx in range(len(axis)):
                writer.writerow([float(col[row_idx]) for col in columns])

        self._log(f"Exported {len(self.sampled_rois)} spectra to {save_path}")

    # -----------------------------------------------------------------------
    # Tab 1: Spectral Index Mapping (NDVI / Normalized Diff / Ratio)
    # -----------------------------------------------------------------------

    def _init_empty_index_plot(self):
        if self._index_cbar is not None:
            try:
                self._index_cbar.remove()
            except Exception:
                pass
            self._index_cbar = None
        self.ax_index.clear()
        self.ax_index.set_title("2D Spectral Index Map", fontsize=10, fontweight="bold")
        self.ax_index.text(
            0.5,
            0.5,
            "Select Band 1 & Band 2 and click 'Compute Index Map'",
            transform=self.ax_index.transAxes,
            ha="center",
            va="center",
            color="#777777",
        )
        self.ax_index.set_xticks([])
        self.ax_index.set_yticks([])
        self.fig_index.tight_layout()
        self.canvas_index.draw_idle()

    def _on_compute_spectral_index(self):
        if self.cube_data is None:
            return
        cube = self.cube_data["cube"]
        axis = self.cube_data["axis_values"]
        unit = self.cube_data["axis_unit"]

        i1 = nearest_band_index(axis, self.spin_idx_b1.value())
        i2 = nearest_band_index(axis, self.spin_idx_b2.value())

        b1 = np.asarray(cube[:, :, i1].T, dtype=np.float32)
        b2 = np.asarray(cube[:, :, i2].T, dtype=np.float32)

        # Apply White/Dark calibration to the two selected bands if enabled
        if self.chk_apply_reflectance.isChecked() and self.white_ref_spec is not None:
            d1 = float(self.dark_ref_spec[i1]) if self.dark_ref_spec is not None else 0.0
            d2 = float(self.dark_ref_spec[i2]) if self.dark_ref_spec is not None else 0.0
            w1 = max(float(self.white_ref_spec[i1]) - d1, 1e-6)
            w2 = max(float(self.white_ref_spec[i2]) - d2, 1e-6)
            b1 = (b1 - d1) / w1
            b2 = (b2 - d2) / w2

        if self.combo_index_formula.currentIndex() == 0:
            denom = b2 + b1
            idx_map = np.where(np.abs(denom) > 1e-6, (b2 - b1) / denom, 0.0)
            idx_map = np.clip(idx_map, -1.0, 1.0)
            vmin, vmax = -1.0, 1.0
            formula_str = f"NormDiff ({axis[i2]:.1f}, {axis[i1]:.1f} {unit})"
        else:
            idx_map = np.where(np.abs(b1) > 1e-6, b2 / b1, 0.0)
            vmin, vmax = float(np.percentile(idx_map, 2)), float(np.percentile(idx_map, 98))
            if vmax <= vmin:
                vmax = vmin + 1.0
            formula_str = f"Ratio ({axis[i2]:.1f} / {axis[i1]:.1f} {unit})"

        if self._index_cbar is not None:
            try:
                self._index_cbar.remove()
            except Exception:
                pass
            self._index_cbar = None

        self.ax_index.clear()
        im = self.ax_index.imshow(
            idx_map,
            cmap=self.combo_idx_cmap.currentText(),
            aspect="auto",
            vmin=vmin,
            vmax=vmax,
        )
        self.ax_index.set_title(formula_str, fontsize=10, fontweight="bold")
        self.ax_index.set_xlabel("Scan Line", fontsize=8)
        self.ax_index.set_ylabel("Spatial Row", fontsize=8)
        self._index_cbar = self.fig_index.colorbar(im, ax=self.ax_index, fraction=0.046, pad=0.04)
        self.fig_index.tight_layout()
        self.canvas_index.draw_idle()
        self._log(f"Computed 2D spectral index map: {formula_str}")

    # -----------------------------------------------------------------------
    # Tab 2: Advanced Analysis (PCA & Classification)
    # -----------------------------------------------------------------------

    def _init_empty_advanced_plots(self):
        for ax, title in (
            (self.ax_loadings, "PCA Spectral Loadings & Variance"),
            (self.ax_pca2d, "2D PC-Pair Score Scatter"),
            (self.ax_pca3d, "3D PC Score Scatter"),
            (self.ax_clsmap, "Spatial Classification Map"),
        ):
            ax.clear()
            ax.set_title(title, fontsize=9, fontweight="bold")
        self.fig_loadings.tight_layout()
        self.fig_pca2d.tight_layout()
        self.fig_pca3d.tight_layout()
        self.fig_clsmap.tight_layout()
        self.canvas_loadings.draw_idle()
        self.canvas_pca2d.draw_idle()
        self.canvas_pca3d.draw_idle()
        self.canvas_clsmap.draw_idle()

    def _on_run_advanced_analysis(self):
        if self.cube_data is None:
            self._log("Load a datacube first before running PCA & Classification.")
            return
        if self.worker is not None and self.worker.isRunning():
            return

        n_comps = self.spin_pca_comps.value()
        for cb, def_i in ((self.combo_pc_x, 0), (self.combo_pc_y, 1), (self.combo_pc_z, 2)):
            cb.blockSignals(True)
            cb.clear()
            cb.addItems([f"PC{i + 1}" for i in range(n_comps)])
            cb.setCurrentIndex(min(def_i, n_comps - 1))
            cb.blockSignals(False)

        self.btn_run_advanced.setEnabled(False)
        params = {
            "cube": self.cube_data["cube"],
            "white_spec": self.white_ref_spec,
            "dark_spec": self.dark_ref_spec,
            "use_reflectance": self.chk_adv_reflectance.isChecked(),
            "use_sg": self.chk_adv_sg.isChecked(),
            "sg_win": self.spin_sg_win.value(),
            "sg_poly": self.spin_sg_poly.value(),
            "snv_norm": self.chk_adv_snv.isChecked(),
            "spatial_stride": self.spin_adv_stride.value(),
            "n_components": n_comps,
            "n_clusters": self.spin_cls_clusters.value(),
            "cls_method": self.combo_cls_method.currentText(),
        }

        self.worker = AdvancedAnalysisWorker(params)
        self.worker.progress_msg.connect(self._log)
        self.worker.finished_ok.connect(self._on_advanced_finished)
        self.worker.failed.connect(self._on_advanced_failed)
        self.worker.start()

    def _on_advanced_failed(self, err_msg):
        self.btn_run_advanced.setEnabled(True)
        self._log(f"[Error] Advanced analysis failed: {err_msg}")

    def _on_advanced_finished(self, result):
        self.btn_run_advanced.setEnabled(True)
        self.pca_result = result
        ev = result["explained_ratio"] * 100.0
        ev_str = ", ".join(f"PC{i + 1}:{v:.1f}%" for i, v in enumerate(ev[:4]))
        self._log(f"PCA & {result['cls_method']} completed | Explained Variance: {ev_str}")
        self._refresh_advanced_plots()

    def _refresh_advanced_plots(self):
        if self.pca_result is None or self.cube_data is None:
            return

        res = self.pca_result
        axis = self.cube_data["axis_values"]
        is_cal_wl = self.cube_data["is_calibrated"]
        scores = res["scores"]
        loadings = res["loadings"]
        ev = res["explained_ratio"] * 100.0
        labels = res["labels"]
        class_map = res["class_map"]
        k_cls = len(res["cluster_counts"])

        ix = min(self.combo_pc_x.currentIndex(), scores.shape[1] - 1)
        iy = min(self.combo_pc_y.currentIndex(), scores.shape[1] - 1)
        iz = min(self.combo_pc_z.currentIndex(), scores.shape[1] - 1)

        # 1. Spectral Loadings Plot (first 3 PCs)
        self.ax_loadings.clear()
        for p_idx in range(min(3, loadings.shape[0])):
            self.ax_loadings.plot(
                axis,
                loadings[p_idx],
                label=f"PC{p_idx + 1} ({ev[p_idx]:.1f}%)",
                linewidth=1.4,
            )
        self.ax_loadings.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
        self.ax_loadings.set_title("PCA Spectral Loadings", fontsize=9, fontweight="bold")
        self.ax_loadings.set_xlabel("Wavelength (nm)" if is_cal_wl else "Band Index", fontsize=8)
        self.ax_loadings.set_ylabel("Loading Weight", fontsize=8)
        self.ax_loadings.grid(True, linestyle="--", alpha=0.4)
        self.ax_loadings.legend(fontsize=8)
        self.fig_loadings.tight_layout()
        self.canvas_loadings.draw_idle()

        # Subsample scatter points if > 6000 for snappy 2D/3D interaction
        n_pts = scores.shape[0]
        if n_pts > 6000:
            step = max(1, n_pts // 6000)
            sc_sub = scores[::step]
            lb_sub = labels[::step]
        else:
            sc_sub = scores
            lb_sub = labels

        pt_colors = self.CLUSTER_PALETTE[lb_sub % len(self.CLUSTER_PALETTE)] / 255.0

        # 2. 2D PC-Pair Scatter Plot
        self.ax_pca2d.clear()
        self.ax_pca2d.scatter(
            sc_sub[:, ix], sc_sub[:, iy], c=pt_colors, s=6, alpha=0.65, edgecolors="none"
        )
        self.ax_pca2d.set_title(
            f"2D Score Scatter: PC{ix + 1} vs PC{iy + 1}", fontsize=9, fontweight="bold"
        )
        self.ax_pca2d.set_xlabel(f"PC{ix + 1} ({ev[ix]:.1f}%)", fontsize=8)
        self.ax_pca2d.set_ylabel(f"PC{iy + 1} ({ev[iy]:.1f}%)", fontsize=8)
        self.ax_pca2d.grid(True, linestyle="--", alpha=0.4)
        self.fig_pca2d.tight_layout()
        self.canvas_pca2d.draw_idle()

        # 3. 3D PC Scatter Plot
        self.ax_pca3d.clear()
        self.ax_pca3d.scatter(
            sc_sub[:, ix],
            sc_sub[:, iy],
            sc_sub[:, iz],
            c=pt_colors,
            s=6,
            alpha=0.65,
            depthshade=True,
        )
        self.ax_pca3d.set_title(
            f"3D Score Scatter: PC{ix + 1} / PC{iy + 1} / PC{iz + 1}",
            fontsize=9,
            fontweight="bold",
        )
        self.ax_pca3d.set_xlabel(f"PC{ix + 1}", fontsize=8)
        self.ax_pca3d.set_ylabel(f"PC{iy + 1}", fontsize=8)
        self.ax_pca3d.set_zlabel(f"PC{iz + 1}", fontsize=8)
        self.fig_pca3d.tight_layout()
        self.canvas_pca3d.draw_idle()

        # 4. 2D Spatial Classification Map
        self.ax_clsmap.clear()
        rgb_cls = self.CLUSTER_PALETTE[class_map % len(self.CLUSTER_PALETTE)]
        self.ax_clsmap.imshow(rgb_cls, aspect="auto")
        self.ax_clsmap.set_title(
            f"{res['cls_method']} Map (K={k_cls})", fontsize=9, fontweight="bold"
        )
        self.ax_clsmap.set_xlabel("Scan Line (subsampled)", fontsize=8)
        self.ax_clsmap.set_ylabel("Spatial Row (subsampled)", fontsize=8)
        self.fig_clsmap.tight_layout()
        self.canvas_clsmap.draw_idle()

    def _export_advanced_results(self):
        if self.pca_result is None or self.cube_data is None:
            self._log("Run PCA & Classification first before exporting.")
            return
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export PCA & Classification Results",
            "pca_classification_results.npz",
            "NumPy Archive (*.npz)",
        )
        if not save_path:
            return

        res = self.pca_result
        np.savez(
            save_path,
            axis_values=self.cube_data["axis_values"],
            pca_loadings=res["loadings"],
            pca_explained_ratio=res["explained_ratio"],
            class_map=res["class_map"],
            cluster_spectra=res["cluster_spectra"],
            cluster_counts=res["cluster_counts"],
            spatial_stride=np.array(res["stride"], dtype=np.int32),
        )
        self._log(f"Exported PCA loadings and classification map to {save_path}")


def main():
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("spectru.lab.v1")
    app = QApplication(sys.argv)
    ico_path = resource_path("spectru_ana_ico.ico")
    if os.path.exists(ico_path):
        app.setWindowIcon(QIcon(ico_path))

    splash = create_pil_splash(app, "spectru_ana_png.png", max_width=420)
    win = SpectruAnalysisWindow()
    win.show()
    if splash is not None:
        splash.finish(win)
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()