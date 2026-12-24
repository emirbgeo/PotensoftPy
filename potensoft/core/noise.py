"""Noise generator (Noise_generator.m).

The MATLAB tool used ``imnoise`` from the Image Processing Toolbox for the
Gaussian, Poisson and speckle options.  ``imnoise`` treats double data as an
image in [0, 1]: it clips the output to [0, 1] (destroying any gravity or
magnetic grid) and scales Poisson counts by 1e12.  These versions operate in
data units with no clipping.  A seed makes results reproducible.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .grid import Grid

NOISE_TYPES = {
    "normal": "Normally distributed random noise",
    "uniform": "Uniformly distributed random noise",
    "gaussian": "Gaussian white noise (mean, variance)",
    "poisson": "Poisson noise",
    "speckle": "Multiplicative (speckle) noise",
}


def make_noise(shape, kind: str = "normal", scale: float = 1.0, mean: float = 0.0,
               variance: float = 0.04, data: Optional[np.ndarray] = None,
               seed: Optional[int] = None) -> np.ndarray:
    """Return a noise array of ``shape``.

    * normal:   scale * N(0, 1)                      (MATLAB: scale*randn)
    * uniform:  scale * U(0, 1)                      (MATLAB: scale*rand)
    * gaussian: N(mean, variance)
    * poisson:  Poisson(data * scale) / scale - data (requires data >= 0); ``scale``
                is counts per data unit
    * speckle:  data * U with zero mean and ``variance`` (imnoise 'speckle')
    """
    rng = np.random.default_rng(seed)
    if kind == "normal":
        return scale * rng.standard_normal(shape)
    if kind == "uniform":
        return scale * rng.random(shape)
    if kind == "gaussian":
        return mean + np.sqrt(variance) * rng.standard_normal(shape)
    if data is None:
        raise ValueError(f"{kind} noise needs the data")
    if kind == "poisson":
        if np.nanmin(data) < 0:
            raise ValueError("Poisson noise needs non-negative data (shift the grid first)")
        lam = np.nan_to_num(data) * scale
        return rng.poisson(lam) / scale - np.nan_to_num(data)
    if kind == "speckle":
        n = (rng.random(shape) - 0.5) * np.sqrt(12.0 * variance)
        return np.nan_to_num(data) * n
    raise ValueError(f"unknown noise type {kind!r}")


def add_noise(grid: Grid, kind: str = "normal", scale: float = 1.0, mean: float = 0.0,
              variance: float = 0.04, seed: Optional[int] = None):
    """Return (noisy Grid, noise Grid)."""
    n = make_noise(grid.shape, kind, scale, mean, variance, grid.z, seed)
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    noisy = grid.z + n
    return grid.copy(z=noisy, name=f"{base}_noisy"), grid.copy(z=n, name=f"{base}_noise")
