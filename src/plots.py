"""Result plots for the classifier phase: training curves and confusion matrix.

Separated from viz.py (which handles image grids) so each module stays focused.
All figures save at 300 DPI for crisp inclusion in the Word report.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from . import config


def plot_training_curves(history: dict, title: str = "",
                         save_path: Optional[Path] = None):
    """Side-by-side loss and accuracy curves (train vs. validation)."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))

    ax_loss.plot(epochs, history["train_loss"], label="train")
    ax_loss.plot(epochs, history["val_loss"], label="validation")
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("loss")
    ax_loss.set_title("Loss")
    ax_loss.legend()

    ax_acc.plot(epochs, history["train_acc"], label="train")
    ax_acc.plot(epochs, history["val_acc"], label="validation")
    ax_acc.set_xlabel("epoch")
    ax_acc.set_ylabel("accuracy")
    ax_acc.set_title("Accuracy")
    ax_acc.legend()

    # Mark the early-stopping best epoch if present.
    best = history.get("best_epoch")
    if best:
        for ax in (ax_loss, ax_acc):
            ax.axvline(best, color="grey", linestyle="--", linewidth=1,
                       label=f"best (ep {best})")

    if title:
        fig.suptitle(title, fontsize=13)
    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def latent_scatter(embedding_2d: np.ndarray, labels: np.ndarray,
                   class_names=None, title: str = "",
                   save_path: Optional[Path] = None):
    """2D scatter of latent vectors (e.g. t-SNE output), coloured by denomination.

    ``embedding_2d`` is (N, 2); ``labels`` are class indices in the pinned order.
    """
    names = class_names or [f"Rs {c}" for c in config.CLASS_NAMES]
    fig, ax = plt.subplots(figsize=(7, 6))
    cmap = plt.get_cmap("tab10")
    for idx, name in enumerate(names):
        mask = labels == idx
        ax.scatter(embedding_2d[mask, 0], embedding_2d[mask, 1],
                   s=6, alpha=0.5, color=cmap(idx), label=name)
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    ax.set_title(title or "Latent space (2D projection)")
    ax.legend(markerscale=2, fontsize=8, loc="best")
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_confusion_matrix(cm: np.ndarray, class_names=None, title: str = "",
                          normalize: bool = False, save_path: Optional[Path] = None):
    """Confusion-matrix heatmap with cell annotations.

    Rows are true denominations, columns are predictions (both in the pinned
    ascending order). ``normalize=True`` shows per-true-class proportions, which
    reads more fairly under class imbalance.
    """
    names = class_names or [f"Rs {c}" for c in config.CLASS_NAMES]
    mat = cm.astype("float")
    if normalize:
        row_sums = mat.sum(axis=1, keepdims=True)
        mat = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(mat, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title or ("Confusion matrix" + (" (normalized)" if normalize else "")))

    thresh = mat.max() / 2.0 if mat.max() > 0 else 0.5
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            txt = f"{mat[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if mat[i, j] > thresh else "black")

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig
