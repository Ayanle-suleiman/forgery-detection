"""Grad-CAM heatmap and suspicious-region box (Objective 3).

Grad-CAM (Selvaraju et al., 2017) weights each channel of the last feature
block by how much it pushes the "tampered" logit up, then sums them. The
result shows WHERE THE MODEL LOOKED when it decided. It is a coarse map, not
a pixel-perfect outline of the edit.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None):
        self.model = model
        self.target_layer = target_layer if target_layer is not None else model.target_layer
        self._act: torch.Tensor | None = None
        self._grad: torch.Tensor | None = None
        self._handle = self.target_layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self._act = output
        if output.requires_grad:
            output.register_hook(self._save_grad)

    def _save_grad(self, grad: torch.Tensor) -> None:
        self._grad = grad

    def remove(self) -> None:
        self._handle.remove()

    def __call__(self, x: torch.Tensor) -> tuple[float, np.ndarray]:
        """x: 1xCxHxW. Returns (tampered logit, cam HxW float32, not normalised)."""
        self.model.eval()
        self._act, self._grad = None, None
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)   # makes sure the graph reaches the hooked layer
            logit = self.model(x)
            self.model.zero_grad(set_to_none=True)
            logit.sum().backward()
        act, grad = self._act.detach(), self._grad.detach()
        weights = grad.mean(dim=(2, 3), keepdim=True)               # 1xKx1x1
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))       # 1x1xhxw
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        return float(logit.detach().item()), cam[0, 0].cpu().numpy().astype(np.float32)


def normalise_cam(cam: np.ndarray) -> np.ndarray:
    cam = np.maximum(cam, 0)
    m = float(cam.max())
    return cam / m if m > 0 else cam


def overlay_heatmap(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a 0..1 heatmap (HxW) over an RGB uint8 image."""
    heat = cv2.applyColorMap((np.clip(cam, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.clip(rgb.astype(np.float32) * (1 - alpha) + heat.astype(np.float32) * alpha, 0, 255).astype(np.uint8)


def region_box(cam: np.ndarray, rel_threshold: float = 0.5, min_area_frac: float = 0.002):
    """Bounding box (x, y, w, h) of the strongest connected hot area, or None."""
    if cam.max() <= 0:
        return None
    binary = (cam >= rel_threshold * cam.max()).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return None
    # pick the component with the highest total heat, not just the biggest
    best, best_score = None, -1.0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area_frac * cam.size:
            continue
        score = float(cam[lab == i].sum())
        if score > best_score:
            best, best_score = (int(x), int(y), int(w), int(h)), score
    return best


def draw_box(rgb: np.ndarray, box, color=(255, 40, 40), thickness: int | None = None) -> np.ndarray:
    out = rgb.copy()
    if box is None:
        return out
    x, y, w, h = box
    t = thickness or max(2, round(min(rgb.shape[:2]) / 200))
    cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), color, t)
    return out
