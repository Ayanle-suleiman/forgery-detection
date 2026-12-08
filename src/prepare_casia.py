"""Split CASIA v2 into train / val / test folders.

Input:  the CASIA v2 folders Au/ (authentic) and Tp/ (tampered).
Output:
    OUT/train/authentic, OUT/train/tampered
    OUT/val/authentic,   OUT/val/tampered
    OUT/test/authentic,  OUT/test/tampered
    OUT/split.csv        which file went where

No leakage between splits: CASIA tampered files are named after the authentic
photos they were made from, e.g. Tp_D_CNN_M_N_ani00057_ani00055_11149.jpg was
made from Au_ani_00057 and Au_ani_00055. Images that share a source photo are
kept together in the same split, so the test set never contains a photo whose
original (or sibling forgery) was seen during training.

Example:
    python src/prepare_casia.py --au CASIA2/Au --tp CASIA2/Tp --out data/casia2
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
_AU_RE = re.compile(r"Au_([a-z]{3})_(\d+)", re.IGNORECASE)
_TP_KEY_RE = re.compile(r"(?<![A-Za-z])([a-z]{3})(\d{5})", re.IGNORECASE)


def list_images(folder: Path) -> list[Path]:
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
    return files


def is_readable(p: Path) -> bool:
    try:
        with Image.open(p) as im:
            im.verify()
        return True
    except Exception:
        return False


def source_keys(p: Path, label: int) -> list[str]:
    """Return the CASIA source-photo ids an image is linked to (e.g. ['ani00057'])."""
    name = p.stem
    if label == 0:
        m = _AU_RE.search(name)
        return [f"{m.group(1).lower()}{int(m.group(2)):05d}"] if m else []
    keys = []
    for cat, num in _TP_KEY_RE.findall(name):
        keys.append(f"{cat.lower()}{num}")
    return keys[:2]


class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--au", required=True, help="CASIA v2 Au/ folder")
    ap.add_argument("--tp", required=True, help="CASIA v2 Tp/ folder")
    ap.add_argument("--out", required=True, help="output folder, e.g. data/casia2")
    ap.add_argument("--val", type=float, default=0.15, help="validation fraction")
    ap.add_argument("--test", type=float, default=0.15, help="test fraction")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--link", action="store_true", help="make symlinks instead of copying files")
    ap.add_argument("--no-verify", action="store_true", help="skip the check that every file opens")
    args = ap.parse_args()

    items: list[tuple[Path, int]] = []
    for folder, label in ((Path(args.au), 0), (Path(args.tp), 1)):
        if not folder.is_dir():
            raise SystemExit(f"Folder not found: {folder}")
        files = list_images(folder)
        print(f"{folder}: {len(files)} image files")
        items += [(p, label) for p in files]

    if not args.no_verify:
        good = [(p, y) for p, y in items if is_readable(p)]
        bad = len(items) - len(good)
        if bad:
            print(f"Skipping {bad} unreadable files")
        items = good

    # ---- group images that share a source photo (union-find)
    uf = UnionFind()
    item_key: list[str] = []
    for i, (p, y) in enumerate(items):
        keys = source_keys(p, y)
        if not keys:
            keys = [f"__file{i}"]          # no id in the name: its own group
        for k in keys[1:]:
            uf.union(keys[0], k)
        item_key.append(keys[0])
    groups: dict[str, list[int]] = defaultdict(list)
    for i, k in enumerate(item_key):
        groups[uf.find(k)].append(i)
    group_list = list(groups.values())
    print(f"{len(items)} images in {len(group_list)} source groups "
          f"(largest group: {max(len(g) for g in group_list)} images)")

    # ---- assign whole groups to splits, biggest first, to the split that most needs images
    rng = random.Random(args.seed)
    rng.shuffle(group_list)
    group_list.sort(key=len, reverse=True)
    targets = {"train": 1 - args.val - args.test, "val": args.val, "test": args.test}
    if min(targets.values()) <= 0:
        raise SystemExit("--val and --test must be > 0 and add up to less than 1")
    counts = {s: 0 for s in targets}
    assign: dict[int, str] = {}
    total = len(items)
    for g in group_list:
        split = max(targets, key=lambda s: targets[s] * total - counts[s])
        for i in g:
            assign[i] = split
        counts[split] += len(g)

    # ---- write files
    out = Path(args.out)
    for s in targets:
        for c in ("authentic", "tampered"):
            (out / s / c).mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (p, y) in enumerate(items):
        split = assign[i]
        cls = "tampered" if y == 1 else "authentic"
        dst = out / split / cls / p.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if args.link:
            os.symlink(p.resolve(), dst)
        else:
            shutil.copy2(p, dst)
        rows.append([str(dst.relative_to(out)), y, split, str(p)])
    with open(out / "split.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "label", "split", "original_path"])
        wr.writerows(rows)

    print("\nSplit     authentic  tampered  total   share")
    for s in targets:
        a = sum(1 for r in rows if r[2] == s and r[1] == 0)
        t = sum(1 for r in rows if r[2] == s and r[1] == 1)
        print(f"{s:<9} {a:>9} {t:>9} {a + t:>6}   {(a + t) / total:.1%}")
    print(f"\nDone. Data written to {out}")


if __name__ == "__main__":
    main()
