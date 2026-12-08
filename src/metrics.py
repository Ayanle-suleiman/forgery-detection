"""Metrics and plots shared by train.py and evaluate.py."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def compute_metrics(labels, probs, threshold: float = 0.5) -> dict:
    """Binary metrics. Positive class = tampered (1)."""
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, dtype=float)
    pred = (probs >= threshold).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    n = len(labels)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    auc = float(roc_auc_score(labels, probs)) if len(set(labels.tolist())) == 2 else float("nan")
    return {
        "n": n, "threshold": float(threshold), "auc": auc,
        "accuracy": (tp + tn) / n if n else 0.0,
        "precision": precision, "recall": recall, "f1": f1, "specificity": spec,
        "balanced_accuracy": (recall + spec) / 2,
        "confusion": [[tn, fp], [fn, tp]],
    }


def best_threshold(labels, probs) -> float:
    """Threshold that maximises Youden's J (recall + specificity - 1) on validation data."""
    labels = np.asarray(labels).astype(int)
    if len(set(labels.tolist())) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(labels, probs)
    j = tpr - fpr
    t = float(thr[int(np.argmax(j))])
    if not math.isfinite(t):
        t = 0.5
    return float(min(max(t, 1e-6), 1 - 1e-6))


def plot_confusion(cm, path: str | Path, title: str = "Confusion matrix") -> None:
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.2, 3.8), dpi=120)
    ax.imshow(cm, cmap="Blues")
    names = ["Authentic", "Tampered"]
    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    total = cm.sum() or 1
    for i in range(2):
        for j in range(2):
            v = cm[i, j]
            ax.text(j, i, f"{v}\n({v / total:.1%})", ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black", fontsize=10)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_history(history: list[dict], path: str | Path, title: str = "") -> None:
    ep = [h["epoch"] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), dpi=120)
    a1.plot(ep, [h["train_loss"] for h in history], "o-", label="train loss")
    a1.plot(ep, [h["val_loss"] for h in history], "s-", label="validation loss")
    a1.set_xlabel("epoch")
    a1.set_ylabel("loss")
    a1.legend()
    a1.grid(alpha=0.3)
    a2.plot(ep, [h["val_auc"] for h in history], "o-", label="val AUC")
    a2.plot(ep, [h["val_acc"] for h in history], "s-", label="val accuracy")
    a2.plot(ep, [h["val_f1"] for h in history], "^-", label="val F1 (0.5)")
    a2.set_xlabel("epoch")
    a2.set_ylim(0, 1.02)
    a2.legend()
    a2.grid(alpha=0.3)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_roc(curves: dict[str, tuple], path: str | Path, title: str = "ROC curve") -> None:
    """curves: {name: (labels, probs)}"""
    fig, ax = plt.subplots(figsize=(4.8, 4.4), dpi=120)
    for name, (labels, probs) in curves.items():
        if len(set(np.asarray(labels).tolist())) < 2:
            continue
        fpr, tpr, _ = roc_curve(labels, probs)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(labels, probs):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
