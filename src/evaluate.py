"""Evaluate a checkpoint on one or more datasets (test set + cross-dataset).

For every dataset it reports AUC, accuracy, precision, recall, F1 and the
confusion matrix, both at the threshold chosen on validation data and at 0.5.
If the folder has a labels.csv from synth.py, it also reports how many
tampered images of each forgery type (copy-move, splicing, removal) were caught.

Output goes to runs/<name>/eval/:
    <dataset>.json, <dataset>_confusion.png, <dataset>_predictions.csv,
    roc.png (all datasets on one plot), summary.csv

Example (cross-dataset test):
    python src/evaluate.py --ckpt runs/effnet_ela/best.pt --data data/casia2 data/synthetic
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import ForgeryDataset
from inference import load_checkpoint
from metrics import compute_metrics, plot_confusion, plot_roc
from train import autocast, pick_device


def dataset_name(path: str) -> str:
    p = Path(path)
    return p.name or p.resolve().name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="path to best.pt")
    ap.add_argument("--data", required=True, nargs="+", help="one or more dataset folders")
    ap.add_argument("--split", default="test", help="sub-folder to use if it exists (default: test)")
    ap.add_argument("--threshold", type=float, default=None, help="override the saved threshold")
    ap.add_argument("--max-side", type=int, default=1024, help="centre-crop larger images to this")
    ap.add_argument("--max-images", type=int, default=None, help="evaluate only N images per dataset")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None, help="output folder (default: <ckpt folder>/eval)")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(line_buffering=True)   # show progress live (Colab, logs)
    except AttributeError:
        pass

    device = pick_device(args.device)
    model, ckpt = load_checkpoint(args.ckpt, device)
    cfg = ckpt["config"]
    thr = args.threshold if args.threshold is not None else float(ckpt.get("threshold", 0.5))
    out = Path(args.out) if args.out else Path(args.ckpt).resolve().parent / "eval"
    out.mkdir(parents=True, exist_ok=True)
    amp = device.type == "cuda"
    print(f"Model {cfg['arch']} | mode {cfg['mode']} | trained on {cfg.get('data')} | threshold {thr:.3f}")

    summary, curves = [], {}
    names_seen: dict[str, int] = {}
    for path in args.data:
        name = dataset_name(path)
        if name in names_seen:                         # two folders with the same name
            names_seen[name] += 1
            name = f"{name}_{names_seen[name]}"
        else:
            names_seen[name] = 1
        ds = ForgeryDataset(path, args.split, cfg["mode"], train=False, max_side=args.max_side,
                            max_images=args.max_images)
        dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.workers)
        probs, labels, paths = [], [], []
        model.eval()
        with torch.no_grad():
            for x, y, p in dl:
                with autocast(device, amp):
                    logit = model(x.to(device))
                probs.append(torch.sigmoid(logit.float()).item())
                labels.append(int(y.item()))
                paths.append(p[0])

        m = compute_metrics(labels, probs, thr)
        m05 = compute_metrics(labels, probs, 0.5)
        result = {"dataset": str(path), "folder_used": str(ds.folder), "at_threshold": m, "at_0.5": m05}

        if ds.types:   # per forgery type (synthetic data)
            per_type: dict[str, list[int]] = {}
            for p, y, pr in zip(paths, labels, probs):
                t = ds.types.get(Path(p).name)
                if t and y == 1:
                    per_type.setdefault(t, []).append(int(pr >= thr))
            result["detected_by_type"] = {t: {"n": len(v), "recall": sum(v) / len(v)} for t, v in per_type.items()}

        with open(out / f"{name}.json", "w") as f:
            json.dump(result, f, indent=2)
        with open(out / f"{name}_predictions.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["file", "label", "prob_tampered", "predicted"])
            for p, y, pr in zip(paths, labels, probs):
                wr.writerow([p, y, f"{pr:.6f}", int(pr >= thr)])
        plot_confusion(m["confusion"], out / f"{name}_confusion.png", title=f"{name} (threshold {thr:.2f})")
        curves[name] = (labels, probs)

        auc_txt = f"{m['auc']:.4f}" if m["auc"] == m["auc"] else "n/a"
        print(f"\n== {name}  ({ds.folder}, {len(ds)} images)")
        print(f"   AUC {auc_txt} | acc {m['accuracy']:.3f} | precision {m['precision']:.3f} "
              f"| recall {m['recall']:.3f} | F1 {m['f1']:.3f} | balanced acc {m['balanced_accuracy']:.3f}")
        print(f"   confusion [[TN, FP], [FN, TP]] = {m['confusion']}")
        for t, v in result.get("detected_by_type", {}).items():
            print(f"   {t:<10} caught {v['recall']:.1%} of {v['n']}")
        summary.append({"dataset": name, "n": m["n"], "auc": m["auc"], "accuracy": m["accuracy"],
                        "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                        "balanced_accuracy": m["balanced_accuracy"], "threshold": thr})

    with open(out / "summary.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        wr.writeheader()
        wr.writerows(summary)
    plot_roc(curves, out / "roc.png", title=f"ROC: {cfg['arch']} ({cfg['mode']})")
    print(f"\nSaved results in {out}")


if __name__ == "__main__":
    main()
