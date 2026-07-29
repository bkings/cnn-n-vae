"""Near-duplicate detection via perceptual hashing (difference hash / dHash).

Used to audit train/test leakage: this in-the-wild dataset likely contains
near-identical burst shots of the same physical note, and a random split can put
such near-duplicates on both sides, inflating same-source test accuracy. Hashing
every image and measuring, for each test image, the Hamming distance to its
nearest training image lets us quantify that leakage and re-report accuracy on
the leakage-free portion.

dHash is robust to mild changes in scale, brightness and compression (it encodes
the sign of horizontal intensity gradients on a tiny grayscale thumbnail), which
is exactly what we want for spotting re-shoots of the same note.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

# Popcount lookup table for 0..255, for fast vectorised Hamming distances.
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def dhash(path: str, hash_size: int = 8) -> np.uint64:
    """64-bit difference hash of an image, as a single uint64."""
    img = Image.open(path)
    # draft speeds up JPEG decode by decoding at reduced scale first.
    try:
        img.draft("L", (hash_size * 4, hash_size * 4))
    except Exception:
        pass
    img = img.convert("L").resize((hash_size + 1, hash_size))
    a = np.asarray(img, dtype=np.int16)          # (hash_size, hash_size+1)
    diff = a[:, 1:] > a[:, :-1]                    # (hash_size, hash_size) bool
    packed = np.packbits(diff.flatten())           # 8 bytes
    return packed.view(">u8")[0]


def hash_paths(paths, log_every: int = 2000) -> np.ndarray:
    """dHash a list of image paths -> uint64 array (same order)."""
    out = np.empty(len(paths), dtype=np.uint64)
    for i, p in enumerate(paths):
        out[i] = dhash(p)
        if log_every and (i + 1) % log_every == 0:
            print(f"  hashed {i + 1}/{len(paths)}")
    return out


def nearest_hamming(queries: np.ndarray, refs: np.ndarray):
    """For each query hash, the (min distance, argmin index) to the reference set.

    Vectorised over refs with a byte-wise popcount table; loops over queries.
    """
    qb = queries.astype(np.uint64).view(np.uint8).reshape(-1, 8)
    rb = refs.astype(np.uint64).view(np.uint8).reshape(-1, 8)
    min_dist = np.empty(len(queries), dtype=np.int32)
    arg = np.empty(len(queries), dtype=np.int64)
    for i in range(len(queries)):
        d = _POPCOUNT[rb ^ qb[i]].sum(axis=1)      # (R,) Hamming distances
        j = int(d.argmin())
        arg[i] = j
        min_dist[i] = int(d[j])
    return min_dist, arg
