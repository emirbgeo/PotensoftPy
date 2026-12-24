"""Spatial-domain convolution filters (Potensoft menu "Spatial Domain Filters").

Filtering follows MATLAB ``imfilter`` semantics on the grid array (row 0 =
southern row), so kernels are written exactly as in the MATLAB files:

* ``operation`` 'conv' (Potensoft default) or 'corr'
* ``boundary``  'zero' (MATLAB default 0), 'replicate', 'symmetric', 'circular'
* the kernel centre is floor((size+1)/2) as in MATLAB, also for even sizes.
* the default boundary for grids is 'replicate': MATLAB's zero boundary pulled
  the edges of any grid with a non-zero mean towards zero (edge artefacts).

Corrections against the MATLAB kernels (docs/BUG_REPORT.md):
* low-pass kernels are normalised by their sum (MATLAB scaled the data by 5 to 20);
* 'High Pass 2' and 'Laplacian 3' had typos that broke their symmetry;
* the North, Northeast, Northwest and East gradient directional kernels did not
  sum to zero; they are now the 180 degree rotations of S, SW, SE and W;
* previews used a different high-pass kernel from the one written to the
  output grid; now one kernel is used for both.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy import ndimage

from .fft import fill_blanks
from .grid import Grid

BOUNDARIES = {"zero": "constant", "replicate": "nearest", "symmetric": "reflect", "circular": "wrap"}
BOUNDARY_LABELS = {"zero": "Default (zero)", "replicate": "Replicate", "symmetric": "Symmetric", "circular": "Circular"}


@dataclass(frozen=True)
class KernelPreset:
    key: str
    title: str
    group: str
    kernel: tuple
    normalize: bool = False
    legacy: str = ""

    @property
    def array(self) -> np.ndarray:
        return np.array(self.kernel, dtype=float)


def _k(*rows):
    return tuple(tuple(r) for r in rows)


PRESETS: Dict[str, KernelPreset] = {}


def _add(key, title, group, kernel, normalize=False, legacy=""):
    PRESETS[key] = KernelPreset(key, title, group, kernel, normalize, legacy)


LP, HP, O1, O2, SD, GD, EM = ("Low Pass Filters", "High Pass Filters", "Order1 Derivative Filters",
                              "Order2 Derivative Filters", "Shift and Difference Filters",
                              "Gradient Directional Filters", "Embossing Filters")

_add("lp_gaussian", "Gaussian", LP, _k([1, 2, 1], [2, 4, 2], [1, 2, 1]), True, "spatial_lp_gaussian.m")
_add("lp_average", "Averaging", LP, _k([0, 1, 0], [1, 1, 1], [0, 1, 0]), True, "spatial_lp_averaging.m")
_add("lp_1", "Low Pass 1", LP, _k([1, 1, 1], [1, 2, 1], [1, 1, 1]), True, "spatial_lp_lp1.m")
_add("lp_2", "Low Pass 2", LP, _k([1, 1, 1], [1, 4, 1], [1, 1, 1]), True, "spatial_lp_lp2.m")
_add("lp_3", "Low Pass 3", LP, _k([1, 1, 1], [1, 12, 1], [1, 1, 1]), True, "spatial_lp_lp3.m")

_add("hp_mean", "Mean Removal", HP, _k([-1, -1, -1], [-1, 9, -1], [-1, -1, -1]), False, "spatial_hp_mean.m")
_add("hp_1", "High Pass 1", HP, _k([0, -1, 0], [-1, 5, -1], [0, -1, 0]), False, "spatial_hp_hp1.m")
_add("hp_2", "High Pass 2", HP, _k([1, -2, 1], [-2, 5, -2], [1, -2, 1]), False, "spatial_hp_hp2.m")

_add("sobel_row", "Sobel Row Detector", O1, _k([1, 0, -1], [2, 0, -2], [1, 0, -1]), False, "spatial_or1_sobelrow.m")
_add("sobel_col", "Sobel Column Detector", O1, _k([-1, -2, -1], [0, 0, 0], [1, 2, 1]), False, "spatial_or1_sobelcol.m")
_add("prewitt_row", "Prewitt Row Detector", O1, _k([1, 0, -1], [1, 0, -1], [1, 0, -1]), False, "spatial_or1_prewittrow.m")
_add("prewitt_col", "Prewitt Column Detector", O1, _k([-1, -1, -1], [0, 0, 0], [1, 1, 1]), False, "spatial_or1_prewittcol.m")
_add("roberts_row", "Roberts Row Detector", O1, _k([-1, 0, 0], [0, 1, 0], [0, 0, 0]), False, "spatial_or1_robertsrow.m")
_add("roberts_col", "Roberts Column Detector", O1, _k([0, 0, -1], [0, 1, 0], [0, 0, 0]), False, "spatial_or1_robertscol.m")

_add("lap_1", "Laplacian 1", O2, _k([0, -1, 0], [-1, 4, -1], [0, -1, 0]), False, "spatial_or2_laplacian1.m")
_add("lap_2", "Laplacian 2", O2, _k([-1, -1, -1], [-1, 8, -1], [-1, -1, -1]), False, "spatial_or2_laplacian2.m")
_add("lap_3", "Laplacian 3", O2, _k([1, -2, 1], [-2, 4, -2], [1, -2, 1]), False, "spatial_or2_laplacian3.m")
_add("lap_4", "Laplacian 4", O2, _k([-1, 0, -1], [0, 4, 0], [-1, 0, -1]), False, "spatial_or2_laplacian4.m")

_add("sd_horizontal", "Horizontal", SD, _k([0, -1, 0], [0, 1, 0], [0, 0, 0]), False, "spatial_sd_horizontal.m")
_add("sd_vertical", "Vertical", SD, _k([0, 0, 0], [-1, 1, 0], [0, 0, 0]), False, "spatial_sd_vertical.m")

_add("grad_east", "East", GD, _k([-1, 1, 1], [-1, -2, 1], [-1, 1, 1]), False, "spatial_grad_east.m")
_add("grad_southeast", "SouthEast", GD, _k([-1, -1, 1], [-1, -2, 1], [1, 1, 1]), False, "spatial_grad_southeast.m")
_add("grad_south", "South", GD, _k([-1, -1, -1], [1, -2, 1], [1, 1, 1]), False, "spatial_grad_south.m")
_add("grad_southwest", "Southwest", GD, _k([1, -1, -1], [1, -2, -1], [1, 1, 1]), False, "spatial_grad_southwest.m")
_add("grad_west", "West", GD, _k([1, 1, -1], [1, -2, -1], [1, 1, -1]), False, "spatial_grad_west.m")
_add("grad_northwest", "Northwest", GD, _k([1, 1, 1], [1, -2, -1], [1, -1, -1]), False, "spatial_grad_northwest.m")
_add("grad_north", "North", GD, _k([1, 1, 1], [1, -2, 1], [-1, -1, -1]), False, "spatial_grad_north.m")
_add("grad_northeast", "Northeast", GD, _k([1, 1, 1], [-1, -2, 1], [-1, -1, 1]), False, "spatial_grad_northeast.m")

_add("emb_east", "East", EM, _k([-1, 0, 1], [-1, 1, 1], [-1, 0, 1]), False, "spatial_embos_east.m")
_add("emb_southeast", "SouthEast", EM, _k([-1, -1, 0], [-1, 1, 1], [0, 1, 1]), False, "spatial_embos_southeast.m")
_add("emb_south", "South", EM, _k([-1, -1, -1], [0, 1, 0], [1, 1, 1]), False, "spatial_embos_south.m")
_add("emb_southwest", "Southwest", EM, _k([0, -1, -1], [1, 1, -1], [1, 1, 0]), False, "spatial_embos_southwest.m")
_add("emb_west", "West", EM, _k([1, 0, -1], [1, 1, -1], [1, 0, -1]), False, "spatial_embos_west.m")
_add("emb_northwest", "Northwest", EM, _k([1, 1, 0], [1, 1, -1], [0, -1, -1]), False, "spatial_embos_northwest.m")
_add("emb_north", "North", EM, _k([1, 1, 1], [0, 1, 0], [-1, -1, -1]), False, "spatial_embos_north.m")
_add("emb_northeast", "Northeast", EM, _k([0, 1, 1], [-1, 1, 1], [-1, -1, 0]), False, "spatial_embos_northeast.m")


def imfilter(z: np.ndarray, kernel: np.ndarray, boundary: str = "zero", operation: str = "conv") -> np.ndarray:
    """MATLAB ``imfilter`` equivalent for 2D float arrays."""
    k = np.asarray(kernel, dtype=float)
    if k.ndim != 2:
        raise ValueError("kernel must be 2D")
    if boundary not in BOUNDARIES:
        raise ValueError(f"boundary must be one of {list(BOUNDARIES)}")
    if operation not in ("conv", "corr"):
        raise ValueError("operation must be 'conv' or 'corr'")
    if operation == "conv":
        k = k[::-1, ::-1]
    origin = [(n - 1) // 2 - n // 2 for n in k.shape]   # MATLAB centre floor((n+1)/2)
    return ndimage.correlate(np.asarray(z, dtype=float), k, mode=BOUNDARIES[boundary],
                             cval=0.0, origin=origin)


def convolve_grid(grid: Grid, kernel, boundary: str = "replicate", operation: str = "conv",
                  normalize: bool = False, name_suffix: str = "conv") -> Grid:
    """Filter a grid with an arbitrary kernel (spatial_user_defined.m and all presets)."""
    k = np.asarray(kernel, dtype=float)
    if normalize:
        s = k.sum()
        if abs(s) > 1e-12:
            k = k / s
    filled, mask = fill_blanks(grid.z)
    out = imfilter(filled, k, boundary, operation)
    if mask.any():
        out[mask] = np.nan
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    return grid.copy(z=out, name=f"{base}_{name_suffix}")


def apply_preset(grid: Grid, key: str, boundary: str = "replicate", operation: str = "conv",
                 normalize=None) -> Grid:
    p = PRESETS[key]
    norm = p.normalize if normalize is None else normalize
    return convolve_grid(grid, p.array, boundary, operation, norm, key)
