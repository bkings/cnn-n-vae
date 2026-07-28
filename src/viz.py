"""Plotting helpers for the data-preparation notebook (and later phases).

These produce the figures that go into the report: a before/after grid showing
what the preprocessing does to a raw photo, and a labelled grid of a real
training batch. Figures are saved at 300 DPI so they stay crisp in the Word
document (Style/Format marks).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import torch
from PIL import Image

from . import config, data


def _to_display(img: torch.Tensor) -> torch.Tensor:
    """CHW tensor -> HWC, clamped to [0,1] for imshow."""
    return img.permute(1, 2, 0).clamp(0, 1)


def denormalize(img: torch.Tensor, mean, std) -> torch.Tensor:
    """Undo Normalize(mean, std) so normalised tensors are viewable."""
    mean = torch.as_tensor(mean).view(-1, 1, 1)
    std = torch.as_tensor(std).view(-1, 1, 1)
    return img * std + mean


def raw_vs_processed_grid(directory: Path, img_size: Optional[int] = None,
                          save_path: Optional[Path] = None):
    """One column per denomination: raw photo (top) vs squashed square (bottom).

    Picks the first image of each class. Illustrates the resize/aspect-squash
    step for the report's data-preparation section.
    """
    ds = data._make_folder(directory)
    tfm = data.base_transform(img_size)

    # First sample path for each class, in canonical order.
    first_path = {}
    for path, target in ds.samples:
        name = ds.classes[target]
        first_path.setdefault(name, path)

    names = [c for c in config.CLASS_NAMES if c in first_path]
    n = len(names)
    fig, axes = plt.subplots(2, n, figsize=(2.0 * n, 4.4))

    row_labels = ["raw photo", f"{img_size or config.IMG_SIZE}px input"]
    for col, name in enumerate(names):
        raw = Image.open(first_path[name]).convert("RGB")
        proc = tfm(raw)

        axes[0, col].imshow(raw)
        axes[0, col].set_title(f"Rs {name}", fontsize=10)
        axes[1, col].imshow(_to_display(proc))
        # Hide ticks but keep the axes so the leftmost column can show a label.
        for row in (0, 1):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])

    for row in (0, 1):
        axes[row, 0].set_ylabel(row_labels[row], fontsize=10)
    fig.suptitle("Raw photo vs. preprocessed input (squash-resize to square)",
                 fontsize=12)
    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def batch_grid(images: torch.Tensor, targets: torch.Tensor, ncol: int = 8,
               mean=None, std=None, save_path: Optional[Path] = None):
    """Show up to ncol*4 images from a batch with their denomination labels.

    If mean/std are given the images are de-normalised first (classifier batch);
    omit them for VAE batches that are already in [0,1].
    """
    n = min(len(images), ncol * 4)
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(1.5 * ncol, 1.6 * nrow))
    axes = axes.reshape(nrow, ncol)

    for i in range(nrow * ncol):
        ax = axes[i // ncol, i % ncol]
        ax.axis("off")
        if i >= n:
            continue
        img = images[i]
        if mean is not None and std is not None:
            img = denormalize(img, mean, std)
        ax.imshow(_to_display(img))
        ax.set_title(f"Rs {config.IDX_TO_CLASS[int(targets[i])]}", fontsize=8)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def reconstruction_grid(originals: torch.Tensor, recons: torch.Tensor,
                        n: int = 8, title: str = "",
                        save_path: Optional[Path] = None):
    """Two rows: original inputs (top) vs. VAE reconstructions (bottom).

    Both are expected in [0,1] (the VAE pipeline is un-normalised), so no
    de-normalisation is needed.
    """
    n = min(n, len(originals))
    fig, axes = plt.subplots(2, n, figsize=(1.5 * n, 3.4))
    axes = axes.reshape(2, n)
    for i in range(n):
        axes[0, i].imshow(_to_display(originals[i]))
        axes[1, i].imshow(_to_display(recons[i]))
        for row in (0, 1):
            axes[row, i].set_xticks([])
            axes[row, i].set_yticks([])
    axes[0, 0].set_ylabel("original", fontsize=10)
    axes[1, 0].set_ylabel("reconstruction", fontsize=10)
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def interpolation_strip(frames: torch.Tensor, title: str = "",
                        save_path: Optional[Path] = None):
    """One row of decoded frames along a latent walk (left -> right)."""
    n = len(frames)
    fig, axes = plt.subplots(1, n, figsize=(1.4 * n, 1.7))
    for i in range(n):
        axes[i].imshow(_to_display(frames[i]))
        axes[i].set_xticks([])
        axes[i].set_yticks([])
    axes[0].set_ylabel("start", fontsize=9)
    axes[-1].yaxis.set_label_position("right")
    axes[-1].set_ylabel("end", fontsize=9)
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig
