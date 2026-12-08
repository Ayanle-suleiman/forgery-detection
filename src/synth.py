"""Synthetic forgery generator: copy-move, splicing and removal, with masks.

Takes a folder of real (unedited) photos and makes:

    OUT/authentic/*.jpg          real photos, re-saved once as JPEG
    OUT/tampered/*.jpg           forged photos, re-saved once as JPEG
    OUT/masks/<stem>.png         white = edited pixels (tampered images only)
    OUT/labels.csv               file, label, type, source, quality

With --splits 0.7,0.15,0.15 the same layout is made inside OUT/train,
OUT/val and OUT/test, and each source photo is used in one split only
(so the test set never shares a photo with the training set).

Authentic and tampered images go through exactly the same JPEG save with the
same random quality range, so the file format cannot give the answer away.
Images are never resized; very large photos are cropped (not scaled) to
--max-side.

Example:
    python src/synth.py --src my_photos --out data/synthetic --n 1500
    python src/synth.py --src my_photos --out data/synth_train --n 3000 --splits 0.7,0.15,0.15
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from features import load_rgb

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
TYPES = ("copy_move", "splicing", "removal")


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS and p.is_file())


# ---------------------------------------------------------------- shapes

def random_shape_mask(h: int, w: int, area_frac: float, rng: np.random.Generator,
                      center: tuple[int, int] | None = None) -> np.ndarray:
    """A random ellipse, rectangle or polygon covering about area_frac of the image."""
    mask = np.zeros((h, w), np.uint8)
    area = area_frac * h * w
    aspect = rng.uniform(0.5, 2.0)
    rh = math.sqrt(area / aspect)          # full height of bounding box
    rw = area / rh                          # full width
    rh, rw = min(rh, h * 0.9), min(rw, w * 0.9)
    if center is None:
        cy = int(rng.uniform(rh / 2, h - rh / 2))
        cx = int(rng.uniform(rw / 2, w - rw / 2))
    else:
        cy, cx = center
    kind = rng.choice(["ellipse", "rect", "poly"])
    if kind == "ellipse":
        cv2.ellipse(mask, (cx, cy), (max(int(rw / 2), 2), max(int(rh / 2), 2)),
                    float(rng.uniform(0, 180)), 0, 360, 255, -1)
    elif kind == "rect":
        cv2.rectangle(mask, (int(cx - rw / 2), int(cy - rh / 2)),
                      (int(cx + rw / 2), int(cy + rh / 2)), 255, -1)
    else:
        n = int(rng.integers(5, 10))
        angles = np.sort(rng.uniform(0, 2 * np.pi, n))
        radii = rng.uniform(0.6, 1.0, n)
        pts = np.stack([cx + np.cos(angles) * radii * rw / 2,
                        cy + np.sin(angles) * radii * rh / 2], axis=1).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)
    return mask


def soft_alpha(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Feather the mask edge so the paste is not a hard cut (float 0..1)."""
    k = int(rng.choice([1, 3, 5, 7]))
    a = mask.astype(np.float32) / 255.0
    if k > 1:
        a = cv2.GaussianBlur(a, (k, k), 0)
    return a


def blend(base: np.ndarray, top: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = alpha[..., None]
    return np.clip(base * (1 - a) + top * a, 0, 255).astype(np.uint8)


def affine_to(src_center, dst_center, angle, scale) -> np.ndarray:
    """2x3 matrix that rotates/scales around src_center and moves it to dst_center."""
    m = cv2.getRotationMatrix2D((float(src_center[0]), float(src_center[1])), angle, scale)
    m[0, 2] += dst_center[0] - src_center[0]
    m[1, 2] += dst_center[1] - src_center[1]
    return m


def mask_center(mask: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    return float(xs.mean()), float(ys.mean())   # (x, y)


# ---------------------------------------------------------------- forgeries

def copy_move(img: np.ndarray, rng: np.random.Generator):
    h, w = img.shape[:2]
    src_mask = random_shape_mask(h, w, rng.uniform(0.02, 0.12), rng)
    sx, sy = mask_center(src_mask)
    ys, xs = np.nonzero(src_mask)
    bh, bw = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    # pick a target centre far enough away that the copy does not sit on itself
    for _ in range(50):
        tx = rng.uniform(bw / 2, w - bw / 2)
        ty = rng.uniform(bh / 2, h - bh / 2)
        if abs(tx - sx) > bw * 0.8 or abs(ty - sy) > bh * 0.8:
            break
    m = affine_to((sx, sy), (tx, ty), rng.uniform(-15, 15), rng.uniform(0.85, 1.15))
    moved = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    tmask = cv2.warpAffine(src_mask, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    out = blend(img.astype(np.float32), moved.astype(np.float32), soft_alpha(tmask, rng))
    return out, tmask


def splicing(img: np.ndarray, donor: np.ndarray, rng: np.random.Generator):
    h, w = img.shape[:2]
    dh, dw = donor.shape[:2]
    frac = rng.uniform(0.02, 0.15) * (h * w) / (dh * dw)
    d_mask = random_shape_mask(dh, dw, min(frac, 0.5), rng)
    dx, dy = mask_center(d_mask)
    ys, xs = np.nonzero(d_mask)
    bh, bw = min(ys.max() - ys.min() + 1, h - 2), min(xs.max() - xs.min() + 1, w - 2)
    tx = rng.uniform(bw / 2, w - bw / 2)
    ty = rng.uniform(bh / 2, h - bh / 2)
    m = affine_to((dx, dy), (tx, ty), rng.uniform(-10, 10), rng.uniform(0.9, 1.1))
    pasted = cv2.warpAffine(donor, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    tmask = cv2.warpAffine(d_mask, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    # small colour change so the paste matches the scene a bit better
    pasted = np.clip(pasted.astype(np.float32) * rng.uniform(0.9, 1.1) + rng.uniform(-10, 10), 0, 255)
    out = blend(img.astype(np.float32), pasted, soft_alpha(tmask, rng))
    return out, tmask


def removal(img: np.ndarray, rng: np.random.Generator):
    h, w = img.shape[:2]
    mask = random_shape_mask(h, w, rng.uniform(0.01, 0.06), rng)
    method = cv2.INPAINT_TELEA if rng.random() < 0.5 else cv2.INPAINT_NS
    out = cv2.inpaint(img, mask, int(rng.integers(3, 8)), method)
    return out, mask


# ---------------------------------------------------------------- main

def random_crop_max(img: np.ndarray, max_side: int, rng: np.random.Generator) -> np.ndarray:
    """Crop (never resize) so that both sides are <= max_side."""
    h, w = img.shape[:2]
    ch, cw = min(h, max_side), min(w, max_side)
    y = int(rng.integers(0, h - ch + 1))
    x = int(rng.integers(0, w - cw + 1))
    return img[y:y + ch, x:x + cw]


def save_jpeg(arr: np.ndarray, path: Path, quality: int) -> None:
    Image.fromarray(arr).save(path, format="JPEG", quality=int(quality))


def generate(sources: list[Path], out: Path, n: int, types: list[str], rng: np.random.Generator,
             qmin: int, qmax: int, max_side: int, min_side: int, start_index: int = 0) -> int:
    for sub in ("authentic", "tampered", "masks"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rows = []
    n_auth = n // 2
    n_tp = n - n_auth
    jobs = ["authentic"] * n_auth + [types[i % len(types)] for i in range(n_tp)]
    rng.shuffle(jobs)
    cache: dict[Path, np.ndarray] = {}

    def get(p: Path) -> np.ndarray:
        if p not in cache:
            if len(cache) > 64:
                cache.clear()
            cache[p] = np.asarray(load_rgb(p))
        return cache[p]

    idx = start_index
    made = 0
    attempts = 0
    while made < len(jobs) and attempts < len(jobs) * 5:
        attempts += 1
        job = jobs[made]
        src = sources[int(rng.integers(len(sources)))]
        img = random_crop_max(get(src), max_side, rng)
        if min(img.shape[:2]) < min_side:
            continue
        q = int(rng.integers(qmin, qmax + 1))
        idx += 1
        if job == "authentic":
            name = f"au_{idx:05d}.jpg"
            save_jpeg(np.ascontiguousarray(img), out / "authentic" / name, q)
            rows.append([f"authentic/{name}", 0, "authentic", src.name, q])
        else:
            img = np.ascontiguousarray(img)
            if job == "copy_move":
                fake, mask = copy_move(img, rng)
            elif job == "splicing":
                if len(sources) < 2:
                    raise SystemExit("Splicing needs at least 2 source photos.")
                donor_path = src
                while donor_path == src:
                    donor_path = sources[int(rng.integers(len(sources)))]
                donor = np.ascontiguousarray(random_crop_max(get(donor_path), max_side, rng))
                fake, mask = splicing(img, donor, rng)
            else:
                fake, mask = removal(img, rng)
            if (mask > 127).sum() < 64:     # edit fell outside the image; try again
                idx -= 1
                continue
            name = f"tp_{job}_{idx:05d}.jpg"
            save_jpeg(fake, out / "tampered" / name, q)
            Image.fromarray(((mask > 127) * 255).astype(np.uint8)).save(out / "masks" / (Path(name).stem + ".png"))
            rows.append([f"tampered/{name}", 1, job, src.name, q])
        made += 1

    with open(out / "labels.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "label", "type", "source", "quality"])
        wr.writerows(rows)
    print(f"  {out}: {sum(r[1] == 0 for r in rows)} authentic, {sum(r[1] == 1 for r in rows)} tampered")
    return idx


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder of real, unedited photos")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--n", type=int, default=1500, help="total images (half authentic, half tampered)")
    ap.add_argument("--types", default="copy_move,splicing,removal",
                    help="comma list from: copy_move, splicing, removal")
    ap.add_argument("--splits", default=None,
                    help="e.g. 0.7,0.15,0.15 to write train/val/test sub-folders")
    ap.add_argument("--quality", default="75,95", help="JPEG quality range min,max")
    ap.add_argument("--max-side", type=int, default=1024, help="crop (not resize) photos larger than this")
    ap.add_argument("--min-side", type=int, default=128, help="skip photos smaller than this")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    types = [t.strip() for t in args.types.split(",") if t.strip()]
    for t in types:
        if t not in TYPES:
            raise SystemExit(f"Unknown type '{t}'. Choose from {TYPES}.")
    qmin, qmax = (int(x) for x in args.quality.split(","))
    rng = np.random.default_rng(args.seed)
    sources = list_images(Path(args.src))
    if not sources:
        raise SystemExit(f"No images found in {args.src}")
    print(f"Found {len(sources)} source photos")
    out = Path(args.out)

    if args.splits is None:
        generate(sources, out, args.n, types, rng, qmin, qmax, args.max_side, args.min_side)
        return

    ratios = [float(x) for x in args.splits.split(",")]
    if len(ratios) != 3 or abs(sum(ratios) - 1) > 1e-6:
        raise SystemExit("--splits needs three numbers that add up to 1, e.g. 0.7,0.15,0.15")
    if len(sources) < 6:
        raise SystemExit("--splits needs at least 6 source photos (2 per split for splicing)")
    order = rng.permutation(len(sources))
    n_val = max(2, round(ratios[1] * len(sources)))
    n_test = max(2, round(ratios[2] * len(sources)))
    n_train = len(sources) - n_val - n_test
    groups = {
        "train": [sources[i] for i in order[:n_train]],
        "val": [sources[i] for i in order[n_train:n_train + n_val]],
        "test": [sources[i] for i in order[n_train + n_val:]],
    }
    idx = 0
    for (split, srcs), r in zip(groups.items(), ratios):
        idx = generate(srcs, out / split, max(2, round(args.n * r)), types, rng,
                       qmin, qmax, args.max_side, args.min_side, start_index=idx)


if __name__ == "__main__":
    main()
