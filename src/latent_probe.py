"""Phase 4 — probing the VAE latent space with simple classifiers.

The question is how much denomination-discriminative structure the *unsupervised*
VAE captured. We answer it by training lightweight classifiers on the frozen
latent vectors (the posterior means saved in Phase 3) and comparing their test
accuracy to the pixel-based CNN:

* a **logistic-regression** probe measures *linear* separability of the latent
  space (the standard "linear probe" for representation quality), and
* a small **MLP** probe measures whether the structure is there but non-linear.

Both are deliberately simple: the point is to read the representation, not to
build the best possible classifier. Features are standardised (fit on train only)
before fitting.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from . import config


def load_latents(beta) -> dict:
    """Load the saved latent arrays for a given beta (train/test/val + labels)."""
    path = config.ARTIFACTS_DIR / "latents" / f"latents_beta{beta}.npz"
    data = np.load(path)
    return {k: data[k] for k in data.files}


def make_probe(kind: str = "logreg", seed=None):
    seed = config.SEED if seed is None else seed
    if kind == "logreg":
        # Multinomial logistic regression = a linear separability probe.
        return LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
    if kind == "mlp":
        # One hidden layer: a modest non-linear probe.
        return MLPClassifier(hidden_layer_sizes=(128,), max_iter=300,
                             early_stopping=True, random_state=seed)
    raise ValueError(f"unknown probe kind: {kind}")


def train_probe(train_mu, train_y, kind: str = "logreg", seed=None):
    """Fit a scaler + probe on the training latents. Returns (scaler, clf)."""
    scaler = StandardScaler().fit(train_mu)
    clf = make_probe(kind, seed)
    clf.fit(scaler.transform(train_mu), train_y)
    return scaler, clf


def eval_probe(scaler, clf, mu, y):
    """Return (accuracy, predictions) for a fitted probe on some latents."""
    pred = clf.predict(scaler.transform(mu))
    return accuracy_score(y, pred), pred
