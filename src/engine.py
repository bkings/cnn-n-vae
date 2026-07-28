"""Training / evaluation engine shared by the classifiers (and reusable later).

Kept framework-plain on purpose: an explicit epoch loop, weighted-loss support,
early stopping on validation loss with best-weight restoration, and a predict
helper that returns plain numpy arrays for scikit-learn metrics. Nothing here is
model-specific, so the same ``fit`` drives both the MLP and the CNN.
"""

from __future__ import annotations

import copy
import random
import time
from typing import Optional

import numpy as np
import torch

from . import config


def set_seed(seed: Optional[int] = None) -> None:
    """Seed Python / NumPy / Torch so training runs are reproducible."""
    s = config.SEED if seed is None else seed
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        running_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return running_loss / total, correct / total


def fit(model, train_loader, val_loader, criterion, optimizer, device,
        max_epochs: int = 40, patience: int = 6, min_delta: float = 1e-4,
        verbose: bool = True):
    """Train with early stopping on validation loss.

    Returns a history dict (train/val loss and accuracy per epoch). The model is
    left holding the best-validation weights, not the last-epoch weights.
    """
    model.to(device)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_no_improve = 0

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        dt = time.time() - t0

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        improved = va_loss < best_val - min_delta
        if improved:
            best_val = va_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if verbose:
            flag = "  <- best" if improved else ""
            print(f"epoch {epoch:02d}/{max_epochs} | "
                  f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
                  f"val loss {va_loss:.4f} acc {va_acc:.4f} | "
                  f"{dt:.1f}s{flag}")

        if epochs_no_improve >= patience:
            if verbose:
                print(f"early stopping at epoch {epoch} "
                      f"(no val improvement for {patience} epochs)")
            break

    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    history["best_val_loss"] = best_val
    if verbose:
        print(f"restored best weights from epoch {best_epoch} "
              f"(val loss {best_val:.4f})")
    return history


@torch.no_grad()
def predict(model, loader, device):
    """Return (y_true, y_pred, y_prob) as numpy arrays for sklearn metrics."""
    model.to(device)
    model.eval()
    all_true, all_pred, all_prob = [], [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        all_true.append(y.numpy())
        all_pred.append(logits.argmax(1).cpu().numpy())
        all_prob.append(probs.cpu().numpy())
    return (np.concatenate(all_true),
            np.concatenate(all_pred),
            np.concatenate(all_prob))
