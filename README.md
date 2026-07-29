# Nepali Banknote Denomination — CNN Classification & Convolutional VAE

A coursework project that applies two neural approaches to images of Nepali banknotes
across the seven circulating denominations (Rs 5, 10, 20, 50, 100, 500, 1000):

1. **Supervised** — a Convolutional Neural Network (CNN) for denomination classification,
   with a multilayer perceptron (MLP) as a baseline.
2. **Unsupervised** — a Convolutional Variational Autoencoder (VAE) that learns a compact
   latent representation and reconstructs the notes without labels.

The two are then compared by training a simple classifier on the VAE's latent vectors and
measuring how much denomination structure the unsupervised model captured on its own.

## Dataset

Nepali Currency Dataset (author: uashutoshk), hosted on Kaggle:
https://www.kaggle.com/datasets/uashutoshk/nepali-currency-dataset

~18,800 training and ~3,800 validation JPG images across seven denomination-labelled
folders, captured under varied real-world conditions.

The code expects the data at `../Dataset/dataset2/` relative to this folder:

```
Dataset/dataset2/
├── train/      # subfolders named 5, 10, 20, 50, 100, 500, 1000
└── validate/   # same seven subfolders
```

If your data lives elsewhere, edit `DATA_ROOT` in `src/config.py`.

## Requirements

- Python 3.13 (3.11/3.12 also fine)
- PyTorch + torchvision, NumPy, scikit-learn, matplotlib, Pillow, JupyterLab
- Runs on the Apple Silicon MPS (Metal) GPU backend if available, otherwise CPU.

Exact pinned versions are in `requirements.txt`.

## Setup

Using [uv](https://github.com/astral-sh/uv):

```bash
uv venv --python 3.13
uv pip install torch torchvision numpy matplotlib scikit-learn pillow jupyterlab ipykernel
```

Or with plain `pip`:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Verify the backend:

```bash
python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
```

## How to run

Launch Jupyter and run the notebooks in order — each builds on artefacts saved by the
previous one:

```bash
uv run jupyter lab      # then open notebooks/ and Run All
```

| Notebook | Produces / does |
|---|---|
| `01_data_preparation.ipynb` | Verifies counts, builds the seeded stratified train/test split, computes class weights and channel statistics, saves sample grids. |
| `02_cnn_classifier.ipynb` | Trains the MLP baseline and the CNN; saves models, training curves, confusion matrices, metrics. |
| `03_conv_vae.ipynb` | Trains the VAE across a β sweep; saves reconstructions, the 2D latent map, interpolations, and latent vectors. |
| `03b_vae_reconstruction_diagnostic.ipynb` | Ranks reconstructions by error to diagnose why they are soft. |
| `04_latent_comparison.ipynb` | Trains simple probes on the frozen VAE latents and compares them to the CNN. |
| `05_leakage_audit.ipynb` | Perceptual-hash audit of near-duplicate train/test leakage and its effect on accuracy. |

Outputs are written to `artifacts/` (`models/`, `figures/`, `metrics/`, `splits/`, `latents/`).

## Project structure

```
src/
├── config.py        # paths, class ordering, seed, image size, device
├── data.py          # dataset, transforms, stratified split, class weights, loaders
├── models.py        # MLP baseline + CNN
├── engine.py        # training loop, early stopping, evaluation
├── vae.py           # convolutional VAE + beta-weighted ELBO loss
├── vae_engine.py    # VAE training, latent extraction, reconstruction
├── latent_probe.py  # classifiers on frozen VAE latents (the comparison)
├── leakage.py       # perceptual hashing for the leakage audit
├── viz.py, plots.py # figure helpers
notebooks/           # 01–05, one per phase
artifacts/           # generated outputs (models, figures, metrics)
```

## Results (summary)

Evaluated on a held-out test set carved from `train/` and on the provided independent
`validate/` folder.

| Model | Test accuracy | Validation accuracy |
|---|---|---|
| MLP baseline | 74.2% | ~56% |
| CNN | 99.2% | 94.4% |
| Best classifier on VAE latents (β=4, MLP probe) | 81.8% | 56.4% |

Notes:
- The CNN clearly beats the MLP baseline while using fewer parameters.
- A perceptual-hash audit found near-duplicate leakage to be present but minor (removing
  near-duplicates changed test accuracy by ~0.1%); the gap between the same-source test
  (99%) and independent validation (94%) reflects a distribution difference between the two
  folders rather than leakage. The independent validation figures are the more trustworthy
  estimate of generalisation.
- VAE reconstructions are intentionally soft: with unaligned, in-the-wild photos a compact
  latent cannot capture the whole scene. The VAE's value here is representation learning,
  which the latent-probe comparison quantifies.

## Reproducibility

Random seeds are fixed (`SEED` in `src/config.py`) and the train/test split indices are
cached to `artifacts/splits/`, so runs and both models see the same hold-out.

## Attribution

The architectures are standard published techniques: the CNN (LeCun et al., 1998) and the
Variational Autoencoder (Kingma & Welling, 2013; β-VAE, Higgins et al., 2017). Built with
PyTorch and scikit-learn. The dataset is credited above.
