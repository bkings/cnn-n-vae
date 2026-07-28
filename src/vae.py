"""Convolutional Variational Autoencoder (Phase 3).

Architecture follows the standard VAE recipe (Kingma & Welling, 2013,
"Auto-Encoding Variational Bayes"): a convolutional encoder emits the parameters
of an approximate posterior q(z|x) = N(mu, sigma^2), a latent sample is drawn via
the reparameterization trick z = mu + sigma * eps, and a transposed-convolution
decoder maps z back to an image.

The loss is the negative ELBO with a tunable KL weight beta (beta-VAE, Higgins et
al. 2017): larger beta pushes the posterior towards the unit-Gaussian prior,
which smooths and disentangles the latent space at the cost of blurrier
reconstructions. Sweeping beta is the deliberate modification documented for the
Algorithm-Modifications marks.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config


def _enc_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """Stride-2 conv that halves spatial size. 4x4 kernels keep it clean."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


def _dec_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """Stride-2 transposed conv that doubles spatial size."""
    return nn.Sequential(
        nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class ConvVAE(nn.Module):
    """Symmetric conv encoder / transposed-conv decoder with a Gaussian latent.

    Four stride-2 stages take the image from s to s/16, so (like the CNN) the
    input side must be divisible by 16. The decoder mirrors that back to s.
    """

    def __init__(self, img_size: Optional[int] = None,
                 latent_dim: Optional[int] = None, in_ch: int = 3):
        super().__init__()
        s = img_size or config.IMG_SIZE
        self.latent_dim = latent_dim or config.LATENT_DIM
        if s % 16 != 0:
            raise ValueError(f"IMG_SIZE must be divisible by 16; got {s}")
        self.feat_side = s // 16
        self.base_ch = 256
        flat = self.base_ch * self.feat_side * self.feat_side

        self.encoder = nn.Sequential(
            _enc_block(in_ch, 32),   # s   -> s/2
            _enc_block(32, 64),      # s/2 -> s/4
            _enc_block(64, 128),     # s/4 -> s/8
            _enc_block(128, 256),    # s/8 -> s/16
        )
        self.fc_mu = nn.Linear(flat, self.latent_dim)
        self.fc_logvar = nn.Linear(flat, self.latent_dim)

        self.fc_decode = nn.Linear(self.latent_dim, flat)
        self.decoder = nn.Sequential(
            _dec_block(256, 128),    # s/16 -> s/8
            _dec_block(128, 64),     # s/8  -> s/4
            _dec_block(64, 32),      # s/4  -> s/2
            nn.ConvTranspose2d(32, in_ch, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),            # s/2  -> s, outputs in (0,1) for BCE
        )

    def encode(self, x):
        h = self.encoder(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        """z = mu + sigma * eps, eps ~ N(0, I). Sampling is stochastic in train."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.fc_decode(z).view(-1, self.base_ch, self.feat_side, self.feat_side)
        return self.decoder(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss(recon, x, mu, logvar, beta: float = 1.0):
    """Negative ELBO with KL weight beta, averaged per image.

    Reconstruction uses pixel-wise binary cross-entropy (the Bernoulli-likelihood
    choice for [0,1] images); KL has the closed form for a Gaussian posterior
    against a unit-Gaussian prior. Returns (total, reconstruction, KL) so the
    two terms can be logged separately -- essential for reading the beta sweep.
    """
    batch = x.size(0)
    recon_loss = F.binary_cross_entropy(recon, x, reduction="sum") / batch
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch
    total = recon_loss + beta * kld
    return total, recon_loss, kld


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
