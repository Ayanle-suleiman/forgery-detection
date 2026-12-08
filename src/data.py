"""Dataset and augmentation.

Folder layout (made by prepare_casia.py or synth.py):

    ROOT/<split>/authentic/*.jpg      label 0
    ROOT/<split>/tampered/*.jpg       label 1
    ROOT/<split>/masks/<stem>.png     optional, white = edited pixels

If ROOT/<split> does not exist, ROOT itself is used (handy for a flat
cross-dataset test folder such as the output of synth.py without --splits).

Key ideas (see README "design decisions"):
* No resizing. Training uses random crops at native resolution;
  evaluation uses the full image.
* RandomJPEG re-compresses training images at a random quality, so the CNN
  cannot just learn "this file was compressed differently".
* The forensic feature (ELA / noise) is computed on the whole image BEFORE
  cropping, because JPEG works on an 8x8 grid that cropping would shift.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from features import load_rgb, jpeg_roundtrip, raw_feature, normalize, MODES

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def resolve_split_dir(root: str | Path, split: str | None) -> Path:
    root = Path(root)
    if split and (root / split).is_dir():
        return root / split
    if (root / "authentic").is_dir() or (root / "tampered").is_dir():
        return root
    raise FileNotFoundError(
        f"Could not find '{split}/authentic' or 'authentic/' under {root}. "
        "Run prepare_casia.py or synth.py first.")


def list_samples(folder: Path) -> list[tuple[Path, int]]:
    out = []
    for cls, y in (("authentic", 0), ("tampered", 1)):
        d = folder / cls
        if d.is_dir():
            out += [(p, y) for p in sorted(d.iterdir()) if p.suffix.lower() in IMG_EXTS]
    return out


def read_types(folder: Path) -> dict[str, str]:
    """Forgery type per file name, from labels.csv written by synth.py (if any)."""
    f = folder / "labels.csv"
    if not f.exists():
        return {}
    with open(f, newline="") as fh:
        return {Path(r["file"]).name: r["type"] for r in csv.DictReader(fh)}


class RandomJPEG:
    """With probability p, re-save the image as JPEG at a random quality."""

    def __init__(self, p: float = 0.5, qmin: int = 70, qmax: int = 100):
        self.p, self.qmin, self.qmax = p, qmin, qmax

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            return jpeg_roundtrip(img, random.randint(self.qmin, self.qmax))
        return img


def pad_to(feat: np.ndarray, h: int, w: int, mask: np.ndarray | None = None):
    """Zero-pad (bottom/right) so the array is at least h x w."""
    ph, pw = max(0, h - feat.shape[0]), max(0, w - feat.shape[1])
    if ph or pw:
        feat = np.pad(feat, ((0, ph), (0, pw), (0, 0)))
        if mask is not None:
            mask = np.pad(mask, ((0, ph), (0, pw)))
    return feat, mask


def random_crop(feat: np.ndarray, size: int, mask: np.ndarray | None = None,
                focus_prob: float = 0.7) -> np.ndarray:
    """Random size x size crop. If a mask is given, usually centre the crop on an
    edited pixel, so the crop really contains the forgery."""
    feat, mask = pad_to(feat, size, size, mask)
    h, w = feat.shape[:2]
    if mask is not None and mask.any() and random.random() < focus_prob:
        ys, xs = np.nonzero(mask)
        k = random.randrange(len(ys))
        y = int(np.clip(ys[k] - size // 2 + random.randint(-size // 4, size // 4), 0, h - size))
        x = int(np.clip(xs[k] - size // 2 + random.randint(-size // 4, size // 4), 0, w - size))
    else:
        y = random.randint(0, h - size)
        x = random.randint(0, w - size)
    return feat[y:y + size, x:x + size]


def center_crop_max(feat: np.ndarray, max_side: int) -> np.ndarray:
    """Centre-crop (never resize) so that both sides are <= max_side."""
    h, w = feat.shape[:2]
    ch, cw = min(h, max_side), min(w, max_side)
    y, x = (h - ch) // 2, (w - cw) // 2
    return feat[y:y + ch, x:x + cw]


def to_tensor(feat: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(feat.transpose(2, 0, 1))).float()


class ForgeryDataset(Dataset):
    """Returns (tensor CxHxW, label float, path string)."""

    def __init__(self, root: str | Path, split: str | None, mode: str = "ela", train: bool = False,
                 crop: int = 256, jpeg_prob: float = 0.5, max_side: int = 1024,
                 max_images: int | None = None, seed: int = 0):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.folder = resolve_split_dir(root, split)
        self.samples = list_samples(self.folder)
        if not self.samples:
            raise FileNotFoundError(f"No images found in {self.folder}")
        if max_images and len(self.samples) > max_images:
            rng = random.Random(seed)
            self.samples = rng.sample(self.samples, max_images)
        self.types = read_types(self.folder)
        self.mode, self.train, self.crop, self.max_side = mode, train, crop, max_side
        self.jpeg = RandomJPEG(jpeg_prob) if train and jpeg_prob > 0 else None
        self.mask_dir = self.folder / "masks"

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def labels(self) -> list[int]:
        return [y for _, y in self.samples]

    def _mask(self, path: Path) -> np.ndarray | None:
        m = self.mask_dir / (path.stem + ".png")
        if not m.exists():
            return None
        return np.asarray(Image.open(m).convert("L")) > 127

    def __getitem__(self, i: int):
        path, y = self.samples[i]
        img = load_rgb(path)
        if self.train:
            if self.jpeg is not None:
                img = self.jpeg(img)
            mask = self._mask(path) if y == 1 else None
            if mask is not None and mask.shape != (img.height, img.width):
                mask = None
            flip = random.random() < 0.5
            feat = raw_feature(img, self.mode)
            if flip:   # flip AFTER the feature so the JPEG grid is not disturbed
                feat = feat[:, ::-1]
                mask = mask[:, ::-1] if mask is not None else None
            feat = random_crop(feat, self.crop, mask)
        else:
            feat = center_crop_max(raw_feature(img, self.mode), self.max_side)
            feat, _ = pad_to(feat, 32, 32)   # networks need at least 32x32
        feat = normalize(feat, self.mode)
        return to_tensor(feat), torch.tensor(float(y)), str(path)
