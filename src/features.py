"""Forensic feature extraction (Objective 1).

Three kinds of clues are computed from an RGB image:

* ELA (Error Level Analysis): re-save the image as JPEG and look at the
  difference. Parts that were pasted in or edited often re-compress
  differently from the rest of the photo.
* Noise residual (SRM filters): remove the image content with high-pass
  filters and keep the sensor/processing noise. Pasted regions often have
  a different noise pattern.
* Edge map (Canny): shows sharp boundaries. Used for visual inspection in
  the app, not as a model input.

All functions work on the image at its native resolution. Never resize an
image before calling them: resizing blurs away the pixel-level traces.
"""
from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

# Input modes the models can be trained on. Each gives a 3-channel array.
MODES = ("rgb", "ela", "noise")

ELA_QUALITY = 90      # JPEG quality used to re-save for ELA
ELA_SCALE = 15.0      # amplification: a difference of 17/255 already saturates
SRM_CLIP = 3.0        # SRM residuals are truncated to [-3, 3] (pixel units)

# Three classic SRM high-pass kernels (Fridrich & Kodovsky 2012; used in RGB-N).
_SRM_KERNELS = np.stack([
    np.array([[0, 0, 0, 0, 0],
              [0, -1, 2, -1, 0],
              [0, 2, -4, 2, 0],
              [0, -1, 2, -1, 0],
              [0, 0, 0, 0, 0]], dtype=np.float32) / 4.0,
    np.array([[-1, 2, -2, 2, -1],
              [2, -6, 8, -6, 2],
              [-2, 8, -12, 8, -2],
              [2, -6, 8, -6, 2],
              [-1, 2, -2, 2, -1]], dtype=np.float32) / 12.0,
    np.array([[0, 0, 0, 0, 0],
              [0, 0, 0, 0, 0],
              [0, 1, -2, 1, 0],
              [0, 0, 0, 0, 0],
              [0, 0, 0, 0, 0]], dtype=np.float32) / 2.0,
])

# Per-mode normalisation applied after the raw feature (see normalize()).
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_rgb(path_or_file) -> Image.Image:
    """Open an image file (path or file-like) as 8-bit RGB without resizing."""
    img = Image.open(path_or_file)
    img.load()
    if img.mode == "I;16" or img.mode == "I":
        # 16-bit TIFFs: scale down to 8 bit
        arr = np.asarray(img, dtype=np.float32)
        arr = (arr / max(arr.max(), 1.0) * 255.0).astype(np.uint8)
        img = Image.fromarray(arr)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    """Save as JPEG in memory and load it back."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    return out.convert("RGB")


def ela(img: Image.Image, quality: int = ELA_QUALITY, scale: float = ELA_SCALE) -> np.ndarray:
    """Error Level Analysis. Returns float32 HxWx3 in [0, 1]."""
    img = img.convert("RGB")
    resaved = jpeg_roundtrip(img, quality)
    a = np.asarray(img, dtype=np.float32)
    b = np.asarray(resaved, dtype=np.float32)
    diff = np.abs(a - b) / 255.0
    return np.clip(diff * scale, 0.0, 1.0).astype(np.float32)


def noise_residual(img: Image.Image) -> np.ndarray:
    """SRM noise residual of the grey image. Returns float32 HxWx3 in [-1, 1]."""
    gray = np.asarray(img.convert("L"), dtype=np.float32)  # 0..255 scale
    out = np.empty(gray.shape + (3,), dtype=np.float32)
    for i, k in enumerate(_SRM_KERNELS):
        r = cv2.filter2D(gray, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
        out[..., i] = np.clip(r, -SRM_CLIP, SRM_CLIP) / SRM_CLIP
    return out


def edge_map(img: Image.Image, low: int = 100, high: int = 200) -> np.ndarray:
    """Canny edge map. Returns uint8 HxW with values 0 or 255."""
    gray = np.asarray(img.convert("L"), dtype=np.uint8)
    return cv2.Canny(gray, low, high)


def raw_feature(img: Image.Image, mode: str) -> np.ndarray:
    """Feature array before normalisation (HxWx3 float32).

    rgb: [0, 1], ela: [0, 1], noise: [-1, 1]. Zero means "no signal" for ela
    and noise, which is why padding uses zeros.
    """
    if mode == "rgb":
        return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    if mode == "ela":
        return ela(img)
    if mode == "noise":
        return noise_residual(img)
    raise ValueError(f"Unknown mode '{mode}'. Choose from {MODES}.")


def normalize(feat: np.ndarray, mode: str) -> np.ndarray:
    """Normalise a raw feature array for the network (HxWx3 float32)."""
    if mode == "rgb":
        return (feat - _IMAGENET_MEAN) / _IMAGENET_STD
    if mode == "ela":
        return (feat - 0.5) / 0.5
    if mode == "noise":
        return feat  # already centred on 0 in [-1, 1]
    raise ValueError(f"Unknown mode '{mode}'. Choose from {MODES}.")


# ---------- helpers for display in the app ----------

def ela_to_display(feat: np.ndarray) -> np.ndarray:
    """ELA array -> uint8 RGB image, stretched so details are visible."""
    m = float(np.percentile(feat, 99.5)) or 1.0
    return (np.clip(feat / m, 0, 1) * 255).astype(np.uint8)


def noise_to_display(feat: np.ndarray) -> np.ndarray:
    """Noise residual -> uint8 grey image (mean absolute residual)."""
    mag = np.abs(feat).mean(axis=2)
    m = float(np.percentile(mag, 99.5)) or 1.0
    return (np.clip(mag / m, 0, 1) * 255).astype(np.uint8)
