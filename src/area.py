"""Optional CPU prescale for an axis-aligned GNM face crop on Windows."""

from __future__ import annotations

import ctypes as ct
import sys
import threading
from pathlib import Path

import cv2
import numpy as np


def _load():
    if sys.platform != "win32":
        return None
    path = Path(__file__).resolve().parents[1] / "native/gnm_area.dll"
    try:
        resizer = ct.CDLL(str(path)).gnm_resize_bgr_v1
    except (OSError, AttributeError):
        return None
    resizer.argtypes = (
        ct.c_void_p,
        *[ct.c_int] * 3,
        ct.c_void_p,
        *[ct.c_int] * 4,
        ct.c_double,
    )
    resizer.restype = ct.c_int
    return resizer


_resize = _load()
_scratch = threading.local()


def available():
    return _resize is not None


def _prescale_buffer(rh, rw, x, y, matrix):
    """Reuse only when the entire bilinear footprint is in the written region."""
    count = rh * rw * 3
    # A cropped-out row or column must never supply pixels from a previous
    # face. Keep a one-pixel guard for subpixel rounding and replicated edges.
    if (
        count > 8 * 1024**2
        or matrix[0, 1] != 0 or matrix[1, 0] != 0
        or not (matrix[0, 0] > 0 and matrix[1, 1] > 0)
        or (x and matrix[0, 0] * (x + 1) + matrix[0, 2] > 0)
        or (y and matrix[1, 1] * (y + 1) + matrix[1, 2] > 0)
    ):
        return np.zeros((rh, rw, 3), dtype=np.uint8)
    # GLR and GMR run on separate threads. The affine result is always a
    # new image, so this workspace can be reused immediately after warping.
    buf = getattr(_scratch, "pixels", None)
    if buf is None or buf.size < count:
        block = 256 * 1024
        buf = _scratch.pixels = np.empty(((count + block - 1) // block) * block, dtype=np.uint8)
    return buf[:count].reshape(rh, rw, 3)


def crop(bgr, roi, mode, pad):
    """Return a BGR crop or defer to the original GNM implementation.

    Caller has already checked the destination origin and border mode.
    Both camera and file pipelines can be inside this function concurrently.
    """
    if _resize is None:
        return None
    h, w = bgr.shape[:2]
    scale = 2.0 * roi.roi_scale
    if not (
        bgr.dtype == np.uint8
        and bgr.shape[2:] == (3,)
        and bgr.strides[1:] == (3, 1)
        and 3 * w <= bgr.strides[0] <= 2**31 - 1
        and 128 <= min(w, h) <= max(w, h) <= 4096
        and 0.25 < scale < 0.976
    ):
        return None
    # Integer ratios use a separate rounding path in OpenCV.
    step = 1.0 / scale
    if abs(step - round(step)) <= 1e-6:
        return None
    rw, rh = round(w * scale), round(h * scale)
    source = roi.source_rectangle
    x = max(0, int((source.left - pad) * scale))
    y = max(0, int((source.top - pad) * scale))
    if x >= rw or y >= rh:
        return None
    # Keep the global sampling grid, including the bilinear footprint.
    # Only pixels above or to the left of the padded crop are skipped.
    matrix = roi.source_to_roi_transform @ np.diag([step, step, 1.0])
    reduced = _prescale_buffer(rh, rw, x, y, matrix)
    if not _resize(
        bgr.ctypes.data, w, h, bgr.strides[0], reduced.ctypes.data, rw, rh, x, y, scale
    ):
        return None
    return cv2.warpAffine(
        reduced, matrix, roi.destination_size, flags=cv2.INTER_LINEAR, borderMode=mode
    )
