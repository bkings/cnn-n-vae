"""Model definitions for Phase 2 — denomination classification.

Two architectures are defined to answer "why convolutional?"
argument concretely rather than by assertion:

* ``MLPBaseline`` -- flattens the image and learns dense layers only. It has no
  notion of spatial structure: every pixel is an independent input, so a note
  shifted or rotated a few pixels looks like a completely different vector.
* ``SimpleCNN`` -- convolutional blocks that share weights across the image and
  pool locally, giving translation tolerance and far fewer parameters per unit
  of spatial reach. This is the inductive bias that varied, in-the-wild banknote
  photos actually need.

Both output raw logits over the 7 denominations; the loss (weighted
cross-entropy) applies the softmax internally.
"""

from __future__ import annotations

from typing import Optional

import torch.nn as nn

from . import config


class MLPBaseline(nn.Module):
    """Flatten -> dense -> dense -> logits. Deliberately spatial-structure-blind."""

    def __init__(self, img_size: Optional[int] = None,
                 num_classes: Optional[int] = None, p_drop: float = 0.3):
        super().__init__()
        s = img_size or config.IMG_SIZE
        n_classes = num_classes or config.NUM_CLASSES
        in_features = 3 * s * s

        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p_drop),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p_drop),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """Conv -> BatchNorm -> ReLU -> MaxPool: one downsampling stage."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    """Four conv blocks + a dense head. Compact enough to train on a laptop GPU.

    Four 2x pooling stages shrink the feature map by 16x, so the input side must
    be divisible by 16 (64 -> 4x4, 96 -> 6x6 both work).
    """

    def __init__(self, img_size: Optional[int] = None,
                 num_classes: Optional[int] = None, p_drop: float = 0.4):
        super().__init__()
        s = img_size or config.IMG_SIZE
        n_classes = num_classes or config.NUM_CLASSES
        if s % 16 != 0:
            raise ValueError(f"IMG_SIZE must be divisible by 16 for 4 pools; got {s}")

        self.features = nn.Sequential(
            _conv_block(3, 32),     # s   -> s/2
            _conv_block(32, 64),    # s/2 -> s/4
            _conv_block(64, 128),   # s/4 -> s/8
            _conv_block(128, 256),  # s/8 -> s/16
        )
        feat_side = s // 16
        flat = 256 * feat_side * feat_side

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p_drop),
            nn.Linear(flat, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p_drop),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters (for the architecture comparison table)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
