"""Training / inference helpers for the Convolutional VAE.

Kept separate from ``engine.py`` because the VAE has no labels and a three-part
loss (total / reconstruction / KL) that we log independently to read the beta
sweep. Also provides the latent-extraction, reconstruction and interpolation
utilities the Phase 3 figures and the Phase 4 latent classifier depend on.
"""

from __future__ import annotations

import copy
import time
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from . import config, vae as vae_mod


def train_one_epoch(model, loader, optimizer, device, beta):
    model.train()
    tot = rec = kl = 0.0
    n = 0
    for x, _ in loader:
        x = x.to(device)
        optimizer.zero_grad()
        recon, mu, logvar = model(x)
        loss, r, k = vae_mod.vae_loss(recon, x, mu, logvar, beta)
        loss.backward()
        optimizer.step()

        bs = x.size(0)
        tot += loss.item() * bs
        rec += r.item() * bs
        kl += k.item() * bs
        n += bs
    return tot / n, rec / n, kl / n


@torch.no_grad()
def evaluate(model, loader, device, beta):
    model.eval()
    tot = rec = kl = 0.0
    n = 0
    for x, _ in loader:
        x = x.to(device)
        recon, mu, logvar = model(x)
        loss, r, k = vae_mod.vae_loss(recon, x, mu, logvar, beta)
        bs = x.size(0)
        tot += loss.item() * bs
        rec += r.item() * bs
        kl += k.item() * bs
        n += bs
    return tot / n, rec / n, kl / n


def fit(model, train_loader, val_loader, optimizer, device, beta: float,
        max_epochs: int = 20, patience: int = 5, min_delta: float = 1e-2,
        verbose: bool = True):
    """Train the VAE with early stopping on the validation total loss (neg ELBO).

    Returns a history dict with per-epoch total/reconstruction/KL for both train
    and validation. Best-validation weights are restored at the end.
    """
    model.to(device)
    history = {k: [] for k in ("train_total", "train_recon", "train_kl",
                               "val_total", "val_recon", "val_kl")}

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_no_improve = 0

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        tr = train_one_epoch(model, train_loader, optimizer, device, beta)
        va = evaluate(model, val_loader, device, beta)
        dt = time.time() - t0

        for key, val in zip(("train_total", "train_recon", "train_kl"), tr):
            history[key].append(val)
        for key, val in zip(("val_total", "val_recon", "val_kl"), va):
            history[key].append(val)

        improved = va[0] < best_val - min_delta
        if improved:
            best_val = va[0]
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if verbose:
            flag = "  <- best" if improved else ""
            print(f"[beta={beta}] epoch {epoch:02d}/{max_epochs} | "
                  f"train total {tr[0]:.1f} (rec {tr[1]:.1f}, kl {tr[2]:.1f}) | "
                  f"val total {va[0]:.1f} (rec {va[1]:.1f}, kl {va[2]:.1f}) | "
                  f"{dt:.1f}s{flag}")

        if epochs_no_improve >= patience:
            if verbose:
                print(f"[beta={beta}] early stopping at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    history["best_val_total"] = best_val
    if verbose:
        print(f"[beta={beta}] restored best weights from epoch {best_epoch} "
              f"(val total {best_val:.1f})")
    return history


@torch.no_grad()
def encode_dataset(model, loader, device):
    """Return (mu, labels) over a loader as numpy arrays.

    The posterior mean mu is used as the deterministic latent representation
    (standard for downstream tasks) -- this feeds the latent map and the Phase 4
    latent classifier.
    """
    model.to(device)
    model.eval()
    mus, labels = [], []
    for x, y in loader:
        mu, _ = model.encode(x.to(device))
        mus.append(mu.cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(mus), np.concatenate(labels)


@torch.no_grad()
def per_image_recon_error(model, loader, device):
    """Per-image reconstruction BCE (summed over pixels), in loader order.

    Uses the deterministic decode(mu). Ranking images by this error is a
    data-driven way to separate the images the VAE handles well (typically
    clean, note-dominant shots) from those it blurs (cluttered/held/rotated
    scenes) -- evidence that the blur is driven by scene variability.
    """
    model.to(device)
    model.eval()
    errs = []
    for x, _ in loader:
        x = x.to(device)
        mu, _ = model.encode(x)
        recon = model.decode(mu)
        e = F.binary_cross_entropy(recon, x, reduction="none")
        errs.append(e.view(x.size(0), -1).sum(1).cpu().numpy())
    return np.concatenate(errs)


@torch.no_grad()
def reconstruct(model, images, device):
    """Reconstruct a batch of images (deterministic: uses mu, not a sample)."""
    model.to(device)
    model.eval()
    x = images.to(device)
    mu, logvar = model.encode(x)
    recon = model.decode(mu)
    return recon.cpu()


@torch.no_grad()
def interpolate(model, img_a, img_b, device, steps: int = 8):
    """Decode a linear walk in latent space from img_a to img_b.

    Interpolating between the two posterior means and decoding each point shows
    whether the latent space is smooth (gradual morph) or fragmented (abrupt
    jumps) -- a qualitative probe of latent quality.
    """
    model.to(device)
    model.eval()
    mu_a, _ = model.encode(img_a.unsqueeze(0).to(device))
    mu_b, _ = model.encode(img_b.unsqueeze(0).to(device))
    alphas = torch.linspace(0, 1, steps, device=device).view(-1, 1)
    zs = (1 - alphas) * mu_a + alphas * mu_b
    return model.decode(zs).cpu()
