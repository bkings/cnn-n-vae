"""Data pipeline shared by the CNN and the VAE.

Responsibilities
----------------
* A small ImageFolder subclass that pins the denomination-ordered class map
  and quietly tolerates the dataset's real-world messiness (mixed-case
  extensions, stray .DS_Store files).
* The transforms: a plain [0,1] pipeline for the VAE/eval side, and an
  augmented, normalised pipeline for training the classifier.
* One seeded, stratified train/test split carved out of the provided train/
  folder, cached to disk so every run and every model sees the same hold-out.
* Helpers for inverse-frequency class weights and dataset channel statistics.
* DataLoader builders for the classifier and the VAE.

Nothing here trains a model; it only prepares data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder

from . import config

# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
# The dataset mixes lowercase .jpg, uppercase .JPG and a few .jpeg files. A
# naive "*.jpg" glob would silently drop ~135 images, so we accept the whole
# JPEG family case-insensitively. This predicate also excludes the .DS_Store
# files that macOS leaves next to the class folders.
_VALID_SUFFIXES = (".jpg", ".jpeg")


def _is_valid_image(path: str) -> bool:
    return path.lower().endswith(_VALID_SUFFIXES)


class NepaliNoteFolder(ImageFolder):
    """ImageFolder with a fixed, denomination-ordered class mapping.

    Overriding ``find_classes`` is the documented torchvision hook for taking
    control of the class -> index assignment. We map by ascending denomination
    (5 -> 0 ... 1000 -> 6) instead of the default lexicographic sort.
    """

    def find_classes(self, directory: str):  # noqa: D401 (torchvision signature)
        present = {p.name for p in Path(directory).iterdir() if p.is_dir()}
        missing = [c for c in config.CLASS_NAMES if c not in present]
        if missing:
            raise FileNotFoundError(
                f"Expected denomination folders {missing} not found in {directory}"
            )
        classes = list(config.CLASS_NAMES)
        class_to_idx = {c: i for i, c in enumerate(classes)}
        return classes, class_to_idx


def _make_folder(directory: Path, transform=None) -> NepaliNoteFolder:
    return NepaliNoteFolder(
        str(directory), transform=transform, is_valid_file=_is_valid_image
    )


# --------------------------------------------------------------------------- #
# Transforms
# --------------------------------------------------------------------------- #
# Banknotes are ~2:1 rectangles; we squash-resize to a square. The distortion
# is uniform across the dataset (so it is learnable) and keeps the whole note
# in frame, which matters here because many photos are full-scene shots where
# the note is off-centre. This is noted as an honest limitation in the report.
def base_transform(img_size: Optional[int] = None) -> transforms.Compose:
    """[0,1] pipeline used by the VAE and by all evaluation paths."""
    s = img_size or config.IMG_SIZE
    return transforms.Compose(
        [
            transforms.Resize((s, s)),
            transforms.ToTensor(),  # HWC uint8 -> CHW float in [0,1]
        ]
    )


def classifier_train_transform(mean, std, img_size: Optional[int] = None):
    """Augmented + normalised pipeline for training the classifier only."""
    s = img_size or config.IMG_SIZE
    return transforms.Compose(
        [
            transforms.Resize((s, s)),
            transforms.RandomRotation(15),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def classifier_eval_transform(mean, std, img_size: Optional[int] = None):
    """Deterministic normalised pipeline for validation/test of the classifier."""
    s = img_size or config.IMG_SIZE
    return transforms.Compose(
        [
            transforms.Resize((s, s)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


# --------------------------------------------------------------------------- #
# Counts
# --------------------------------------------------------------------------- #
def class_counts(directory: Path) -> dict[str, int]:
    """Per-class image count for a split, in canonical denomination order."""
    ds = _make_folder(directory)
    counts = {c: 0 for c in config.CLASS_NAMES}
    for _, target in ds.samples:
        counts[ds.classes[target]] += 1
    return counts


# --------------------------------------------------------------------------- #
# Seeded, stratified train/test split (carved from the provided train/ folder)
# --------------------------------------------------------------------------- #
_SPLIT_FILE = "train_test_split.json"


def make_stratified_split(save: bool = True):
    """Return (train_idx, test_idx, base_dataset).

    The split is stratified by denomination and seeded, then cached to
    artifacts/splits/. A cached file is reused verbatim so the hold-out never
    changes between runs or between the CNN and the VAE.
    """
    base_ds = _make_folder(config.TRAIN_DIR)  # no transform: we only need targets
    targets = base_ds.targets

    cache = config.SPLITS_DIR / _SPLIT_FILE
    if cache.exists():
        with open(cache) as fh:
            payload = json.load(fh)
        return payload["train_idx"], payload["test_idx"], base_ds

    indices = list(range(len(targets)))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=config.TEST_FRACTION,
        random_state=config.SEED,
        stratify=targets,
    )

    if save:
        config.ensure_dirs()
        with open(cache, "w") as fh:
            json.dump(
                {
                    "train_idx": train_idx,
                    "test_idx": test_idx,
                    "seed": config.SEED,
                    "test_fraction": config.TEST_FRACTION,
                    "n_train": len(train_idx),
                    "n_test": len(test_idx),
                },
                fh,
            )
    return train_idx, test_idx, base_ds


def subset_targets(base_ds: NepaliNoteFolder, indices) -> list[int]:
    """Class indices for a subset (used for class weights / per-class counts)."""
    return [base_ds.targets[i] for i in indices]


# --------------------------------------------------------------------------- #
# Class weights & dataset statistics
# --------------------------------------------------------------------------- #
def compute_class_weights(targets) -> torch.Tensor:
    """Inverse-frequency weights (normalised to mean 1) for weighted CE loss.

    The 5-rupee class is the minority (~1,499 train images vs ~2,600-3,200 for
    the others); up-weighting it stops the classifier from ignoring it.
    """
    counts = torch.zeros(config.NUM_CLASSES)
    for t in targets:
        counts[t] += 1
    if (counts == 0).any():
        raise ValueError("A class has zero samples; cannot compute weights.")
    weights = counts.sum() / (config.NUM_CLASSES * counts)
    return weights


def compute_mean_std(dataset, batch_size: int = 256, num_workers: Optional[int] = None):
    """Per-channel mean/std over a dataset in [0,1] (single streaming pass).

    Computed on the *training subset* only, using the plain [0,1] transform, so
    the classifier's Normalize step reflects the real data rather than generic
    ImageNet constants. The VAE keeps raw [0,1] inputs (sigmoid + BCE/MSE).
    """
    nw = config.NUM_WORKERS if num_workers is None else num_workers
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=nw)

    n_pixels = 0
    channel_sum = torch.zeros(3)
    channel_sq = torch.zeros(3)
    for imgs, _ in loader:
        b, _, h, w = imgs.shape
        n_pixels += b * h * w
        channel_sum += imgs.sum(dim=[0, 2, 3])
        channel_sq += (imgs ** 2).sum(dim=[0, 2, 3])

    mean = channel_sum / n_pixels
    var = channel_sq / n_pixels - mean ** 2
    std = var.clamp_min(1e-12).sqrt()
    return mean, std


# --------------------------------------------------------------------------- #
# DataLoader builders
# --------------------------------------------------------------------------- #
def _loader_kwargs() -> dict:
    """Common DataLoader options.

    With workers we keep them alive between epochs (``persistent_workers``) and
    let each pre-fetch a couple of batches, which matters a lot here because the
    per-epoch cost is dominated by decoding large JPEGs, not by the model.
    """
    kwargs = dict(num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY)
    if config.NUM_WORKERS > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 4
    return kwargs


def get_classifier_loaders(mean, std, batch_size: Optional[int] = None,
                           img_size: Optional[int] = None):
    """train / val / test loaders for the CNN + MLP baseline.

    Augmentation is applied to the training subset only. The test subset is
    built from a *second* ImageFolder over the same train/ directory carrying
    the deterministic eval transform, then Subset by the held-out indices --
    this is how we give the same folder two different transforms.
    """
    bs = batch_size or config.BATCH_SIZE
    train_idx, test_idx, _ = make_stratified_split()

    train_full = _make_folder(config.TRAIN_DIR,
                              classifier_train_transform(mean, std, img_size))
    eval_full = _make_folder(config.TRAIN_DIR,
                             classifier_eval_transform(mean, std, img_size))
    val_full = _make_folder(config.VALIDATE_DIR,
                            classifier_eval_transform(mean, std, img_size))

    train_ds = Subset(train_full, train_idx)
    test_ds = Subset(eval_full, test_idx)

    common = _loader_kwargs()
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, **common)
    val_loader = DataLoader(val_full, batch_size=bs, shuffle=False, **common)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, **common)
    return train_loader, val_loader, test_loader


def get_vae_loaders(batch_size: Optional[int] = None, img_size: Optional[int] = None):
    """train / val / test loaders for the VAE (plain [0,1], no augmentation)."""
    bs = batch_size or config.BATCH_SIZE
    train_idx, test_idx, _ = make_stratified_split()

    base = base_transform(img_size)
    train_full = _make_folder(config.TRAIN_DIR, base)
    val_full = _make_folder(config.VALIDATE_DIR, base)

    train_ds = Subset(train_full, train_idx)
    test_ds = Subset(train_full, test_idx)

    common = _loader_kwargs()
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, **common)
    val_loader = DataLoader(val_full, batch_size=bs, shuffle=False, **common)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, **common)
    return train_loader, val_loader, test_loader
