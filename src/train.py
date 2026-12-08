"""Train a forgery classifier (Objective 2).

Saves into runs/<name>/:
    best.pt            weights + settings of the epoch with the best validation AUC
    last.pt            weights of the last epoch
    metrics.json       validation metrics of the best epoch
    history.json/.csv  per-epoch numbers
    history.png        loss and validation curves
    confusion_val.png  validation confusion matrix of the best epoch

Examples:
    python src/train.py --data data/casia2 --arch simple_cnn --mode ela --epochs 20 --name baseline_cnn
    python src/train.py --data data/casia2 --arch efficientnet_b0 --mode ela --epochs 12 --name effnet_ela
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import sys
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import ForgeryDataset
from features import MODES
from metrics import compute_metrics, best_threshold, plot_confusion, plot_history
from model import ARCHS, build_model, count_params

ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init(worker_id: int) -> None:
    s = torch.initial_seed() % 2 ** 32
    random.seed(s + worker_id)
    np.random.seed((s + worker_id) % 2 ** 32)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device: torch.device, enabled: bool):
    """Mixed precision on CUDA only; a no-op elsewhere (works on old and new PyTorch)."""
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):      # PyTorch < 2.3
        return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.no_grad()
def predict_loader(model, loader, device, amp: bool):
    """Return (probabilities, labels, mean loss) for a loader of full images."""
    model.eval()
    probs, labels, losses = [], [], []
    loss_fn = nn.BCEWithLogitsLoss()
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device)
        with autocast(device, amp):
            logit = model(x)
        logit = logit.float()
        losses.append(loss_fn(logit, y).item())
        probs.append(torch.sigmoid(logit).cpu())
        labels.append(y.cpu())
    return torch.cat(probs).numpy(), torch.cat(labels).numpy().astype(int), float(np.mean(losses))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with train/ and val/ (e.g. data/casia2)")
    ap.add_argument("--arch", default="efficientnet_b0", choices=ARCHS)
    ap.add_argument("--mode", default="ela", choices=MODES, help="network input: ela, noise or rgb")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None, help="default: 1e-3 for simple_cnn, 3e-4 for pretrained")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--crop", type=int, default=256, help="training crop size (no resizing)")
    ap.add_argument("--jpeg-prob", type=float, default=0.5, help="probability of RandomJPEG (0 = off)")
    ap.add_argument("--val-max-side", type=int, default=1024, help="validation images are centre-cropped to this")
    ap.add_argument("--patience", type=int, default=5, help="early stopping: epochs without AUC gain")
    ap.add_argument("--no-pretrained", action="store_true", help="do not load ImageNet weights")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ap.add_argument("--max-train", type=int, default=None, help="use only N training images (quick tests)")
    ap.add_argument("--max-val", type=int, default=None, help="use only N validation images (quick tests)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", required=True, help="run name; output goes to runs/<name>/")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(line_buffering=True)   # show progress live (Colab, logs)
    except AttributeError:
        pass

    set_seed(args.seed)
    device = pick_device(args.device)
    amp = device.type == "cuda"
    out = Path(args.runs_dir) / args.name
    out.mkdir(parents=True, exist_ok=True)
    lr = args.lr or (1e-3 if args.arch == "simple_cnn" else 3e-4)

    train_ds = ForgeryDataset(args.data, "train", args.mode, train=True, crop=args.crop,
                              jpeg_prob=args.jpeg_prob, max_images=args.max_train, seed=args.seed)
    val_ds = ForgeryDataset(args.data, "val", args.mode, train=False, max_side=args.val_max_side,
                            max_images=args.max_val, seed=args.seed)
    if train_ds.folder == val_ds.folder:
        raise SystemExit(f"{args.data} needs separate train/ and val/ folders.")
    n_pos = sum(train_ds.labels)
    n_neg = len(train_ds) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise SystemExit("Training set needs both authentic and tampered images.")
    print(f"Device: {device} | train {len(train_ds)} ({n_neg} authentic / {n_pos} tampered) "
          f"| val {len(val_ds)}")

    pin = device.type == "cuda"
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=len(train_ds) > args.batch_size,
                          num_workers=args.workers, pin_memory=pin, worker_init_fn=worker_init,
                          persistent_workers=args.workers > 0)
    # validation uses full images of different sizes -> batch size 1
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.workers, pin_memory=pin,
                        persistent_workers=args.workers > 0)

    model = build_model(args.arch, pretrained=not args.no_pretrained).to(device)
    print(f"Model: {args.arch} ({count_params(model) / 1e6:.2f} M parameters), input mode: {args.mode}, "
          f"lr {lr}, ImageNet weights: {'yes' if model.pretrained_loaded else 'no'}")

    # pos_weight balances the classes (CASIA v2 has more authentic than tampered images)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / n_pos, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    scaler = make_scaler(amp)

    config = {
        "arch": args.arch, "mode": args.mode, "crop": args.crop, "jpeg_prob": args.jpeg_prob,
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": lr, "seed": args.seed,
        "data": str(args.data), "pretrained": bool(getattr(model, "pretrained_loaded", False)), "name": args.name,
        "n_train": len(train_ds), "n_val": len(val_ds),
    }
    history: list[dict] = []
    best_auc, best_epoch, bad_epochs = -1.0, 0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        run_loss, n_seen = 0.0, 0
        for x, y, _ in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast(device, amp):
                logit = model(x)
            loss = loss_fn(logit.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item() * len(y)
            n_seen += len(y)
        sched.step()
        train_loss = run_loss / max(n_seen, 1)

        probs, labels, val_loss = predict_loader(model, val_dl, device, amp)
        m = compute_metrics(labels, probs, 0.5)
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_auc": m["auc"],
               "val_acc": m["accuracy"], "val_f1": m["f1"], "lr": opt.param_groups[0]["lr"],
               "time_s": time.time() - t0}
        history.append(row)
        auc_txt = f"{m['auc']:.4f}" if m["auc"] == m["auc"] else "n/a"
        print(f"Epoch {epoch:>3}/{args.epochs} | train loss {train_loss:.4f} | val loss {val_loss:.4f} "
              f"| val AUC {auc_txt} | acc {m['accuracy']:.3f} | F1@0.5 {m['f1']:.3f} | {row['time_s']:.0f}s")

        state = {"model": model.state_dict(), "config": config, "epoch": epoch}
        torch.save(state, out / "last.pt")
        auc = m["auc"] if m["auc"] == m["auc"] else -val_loss   # if AUC undefined, use loss
        if auc > best_auc:
            best_auc, best_epoch, bad_epochs = auc, epoch, 0
            thr = best_threshold(labels, probs)
            mt = compute_metrics(labels, probs, thr)
            state["threshold"] = float(thr)
            state["val_metrics"] = {k: v for k, v in mt.items() if k != "confusion"}
            torch.save(state, out / "best.pt")
            metrics = {"best_epoch": epoch, "threshold": float(thr),
                       "val_at_threshold": mt, "val_at_0.5": m, "config": config}
            with open(out / "metrics.json", "w") as f:
                json.dump(metrics, f, indent=2)
            plot_confusion(mt["confusion"], out / "confusion_val.png",
                           title=f"Validation, epoch {epoch} (threshold {thr:.2f})")
            print(f"           new best -> saved best.pt (threshold {thr:.3f}, "
                  f"acc {mt['accuracy']:.3f}, F1 {mt['f1']:.3f})")
        else:
            bad_epochs += 1

        with open(out / "history.json", "w") as f:
            json.dump(history, f, indent=2)
        with open(out / "history.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            wr.writeheader()
            wr.writerows(history)
        plot_history(history, out / "history.png", title=f"{args.name} ({args.arch}, {args.mode})")

        if bad_epochs >= args.patience:
            print(f"Early stopping: no AUC gain for {args.patience} epochs.")
            break

    print(f"\nBest epoch {best_epoch}, val AUC {best_auc:.4f}. Files saved in {out}")


if __name__ == "__main__":
    main()
