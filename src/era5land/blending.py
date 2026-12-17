"""Full-domain maps from patches (ADR 0017, Q26): the domain tiled by 256-px patches at
half-patch stride, each patch weighted by a Hann (sin²) window, the overlap normalized by
the weights. The delivered model's maps are made this way, and so are the paper's figures.
"""

import numpy as np


def domain_origins(shape, patch=256, stride=128) -> np.ndarray:
    """Top-left corners of patches tiling the whole grid, `stride` apart, the last row and
    column of patches flush with the far edges."""

    def starts(n):
        return np.unique(np.append(np.arange(0, n - patch + 1, stride), n - patch))

    rows, cols = starts(shape[0]), starts(shape[1])
    return np.stack(np.meshgrid(rows, cols, indexing="ij"), axis=-1).reshape(-1, 2)


def _window(patch):
    """sin² of the pixel centres: never zero, so the domain's edge pixels keep a weight,
    and at half-patch stride overlapping windows sum to one."""
    w = np.sin(np.pi * (np.arange(patch) + 0.5) / patch) ** 2
    return np.outer(w, w)


def blend(patches, origins, shape) -> np.ndarray:
    """Overlap-add of per-patch fields `[n, C, p, p]` into the domain `[C, H, W]`, each
    patch weighted by a Hann (sin²) window and the sum normalized by the weights."""
    patches = np.asarray(patches, dtype="float64")
    n, c, p, _ = patches.shape
    w = _window(p)
    total, weight = np.zeros((c, *shape)), np.zeros(shape)
    for (r, col), x in zip(origins, patches):
        total[:, r : r + p, col : col + p] += w * x
        weight[r : r + p, col : col + p] += w
    return (total / weight).astype("float32")
