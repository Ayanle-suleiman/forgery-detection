"""Load a trained checkpoint and analyse one image (used by app.py).

The image is analysed at full resolution (no resizing). Very large photos
(more pixels than --max-pixels) are split into overlapping tiles; the image
score is the highest tile score, because one edited tile is enough to make
the photo tampered.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from features import load_rgb, raw_feature, normalize, ela, noise_residual, edge_map
from gradcam import GradCAM, normalise_cam, region_box
from model import build_model


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    """Returns (model in eval mode, checkpoint dict)."""
    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except TypeError:                     # very old PyTorch without weights_only
        ckpt = torch.load(path, map_location=device)
    cfg = ckpt["config"]
    model = build_model(cfg["arch"], pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, ckpt


def _tiles(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


@dataclass
class Result:
    prob: float                    # probability the image is tampered
    threshold: float
    cam: np.ndarray                # HxW, 0..1
    box: tuple | None              # (x, y, w, h) of the suspicious region
    n_tiles: int
    seconds: float
    extra: dict = field(default_factory=dict)

    @property
    def is_tampered(self) -> bool:
        return self.prob >= self.threshold

    @property
    def confidence(self) -> float:
        return self.prob if self.is_tampered else 1 - self.prob


class Detector:
    def __init__(self, ckpt_path: str | Path, device: str | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model, self.ckpt = load_checkpoint(ckpt_path, self.device)
        self.config = self.ckpt["config"]
        self.mode = self.config["mode"]
        self.threshold = float(self.ckpt.get("threshold", 0.5))
        self.val_metrics = self.ckpt.get("val_metrics", {})
        self.cam = GradCAM(self.model)

    def analyse(self, img: Image.Image, threshold: float | None = None, max_pixels: int = 2048 * 2048,
                tile: int = 1024, overlap: int = 256, box_threshold: float = 0.5) -> Result:
        t0 = time.time()
        thr = self.threshold if threshold is None else float(threshold)
        feat = normalize(raw_feature(img, self.mode), self.mode)
        h, w = feat.shape[:2]
        x_full = torch.from_numpy(np.ascontiguousarray(feat.transpose(2, 0, 1))).float()

        if h * w <= max_pixels:
            windows = [(0, 0, h, w)]
        else:
            stride = tile - overlap
            windows = [(y, x, min(tile, h), min(tile, w))
                       for y in _tiles(h, tile, stride) for x in _tiles(w, tile, stride)]

        cam_full = np.zeros((h, w), np.float32)
        best_logit = -np.inf
        for (y, x, th, tw) in windows:
            xt = x_full[:, y:y + th, x:x + tw].unsqueeze(0).to(self.device)
            if th < 32 or tw < 32:   # tiny image: pad so the network can run
                xt = torch.nn.functional.pad(xt, (0, max(0, 32 - tw), 0, max(0, 32 - th)))
            logit, cam = self.cam(xt)
            cam = cam[:th, :tw]
            cam_full[y:y + th, x:x + tw] = np.maximum(cam_full[y:y + th, x:x + tw], cam)
            best_logit = max(best_logit, logit)
        prob = float(1 / (1 + np.exp(-best_logit)))
        cam_n = normalise_cam(cam_full)
        box = region_box(cam_n, rel_threshold=box_threshold)
        return Result(prob=prob, threshold=thr, cam=cam_n, box=box, n_tiles=len(windows),
                      seconds=time.time() - t0)


def forensic_views(img: Image.Image) -> dict[str, np.ndarray]:
    """Raw forensic clue arrays for display: ELA, noise residual, edges."""
    return {"ela": ela(img), "noise": noise_residual(img), "edges": edge_map(img)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyse images from the command line.")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--threshold", type=float, default=None)
    args = ap.parse_args()
    det = Detector(args.ckpt)
    for p in args.images:
        r = det.analyse(load_rgb(p), args.threshold)
        verdict = "TAMPERED" if r.is_tampered else "authentic"
        print(f"{p}: {verdict}  P(tampered)={r.prob:.3f}  threshold={r.threshold:.3f}  box={r.box}")


if __name__ == "__main__":
    main()
