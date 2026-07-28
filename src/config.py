"""Central configuration.

Everything that the CNN (Phase 2) and the VAE (Phase 3) must agree on lives
here: where the data is, the canonical class ordering, the image size, the
random seed, and the compute device. Keeping it in one place is what makes the
whole pipeline reproducible and keeps the two models honestly comparable.
"""

from __future__ import annotations

from pathlib import Path

import torch

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
# This file lives at   MyFolder/Code/src/config.py
#   parents[0] -> src   parents[1] -> Code   parents[2] -> MyFolder
_SRC_DIR = Path(__file__).resolve().parent
CODE_DIR = _SRC_DIR.parent
PROJECT_ROOT = CODE_DIR.parent

# The dataset is nested one level deeper than a plain train/validate layout:
# Dataset/dataset2/{train,validate}/<denomination>/*.jpg
DATA_ROOT = PROJECT_ROOT / "Dataset" / "dataset2"
TRAIN_DIR = DATA_ROOT / "train"
VALIDATE_DIR = DATA_ROOT / "validate"

# Output locations (created on demand by data.py / the notebooks).
ARTIFACTS_DIR = CODE_DIR / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
SPLITS_DIR = ARTIFACTS_DIR / "splits"
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"

# --------------------------------------------------------------------------- #
# Classes
# --------------------------------------------------------------------------- #
# The folders on disk are bare integers ("5", "10", ... "1000"). torchvision's
# ImageFolder sorts class folders *lexicographically*, which would give the
# nonsensical mapping 10->0, 100->1, 1000->2, 20->3, 5->4, ... . We pin an
# explicit ascending-denomination order instead so label indices are readable
# and stable everywhere (confusion matrices, latent-space colours, etc.).
CLASS_NAMES = ["5", "10", "20", "50", "100", "500", "1000"]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {i: name for name, i in CLASS_TO_IDX.items()}

# --------------------------------------------------------------------------- #
# Preprocessing / training defaults
# --------------------------------------------------------------------------- #
IMG_SIZE = 64          # canonical square size (96 kept as a later ablation)
SEED = 42
TEST_FRACTION = 0.15   # stratified hold-out carved from the provided train/
BATCH_SIZE = 64
LATENT_DIM = 128       # VAE bottleneck dimensionality (Phase 3/4); raised from
                       # 64 -> 128 to sharpen reconstructions (capacity-limited,
                       # not KL-limited). dim-64 figures archived as *_lat64.png.

# Data loading is I/O-bound here (decoding large JPEGs every epoch), so use a
# healthy number of workers. 8 matches the performance-core count on this M4
# Pro; drop to 0 if the notebook ever hangs on a DataLoader. pin_memory is a
# CUDA-only optimisation so it stays off on MPS.
NUM_WORKERS = 8
PIN_MEMORY = False

# --------------------------------------------------------------------------- #
# Device
# --------------------------------------------------------------------------- #
def get_device() -> torch.device:
    """Prefer Apple's Metal (MPS) backend, fall back to CPU with a clear note."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = get_device()


def ensure_dirs() -> None:
    """Create the artifact directories if they do not yet exist."""
    for d in (ARTIFACTS_DIR, FIGURES_DIR, SPLITS_DIR, MODELS_DIR, METRICS_DIR):
        d.mkdir(parents=True, exist_ok=True)
