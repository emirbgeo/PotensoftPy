"""Wiener filtering (wiener.m, wienerFilter.m), wavelet decomposition (wavelet_decon.m)
and radial sun shading (sun_shading.m, circlesun.m).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import fft as sfft
from scipy import signal

from .fft import fill_blanks
from .grid import Grid


# ============================================================================ Wiener
def wiener_deconvolution(y: np.ndarray, h: np.ndarray, sigma: float, gamma: float, alpha: float) -> np.ndarray:
    """Exact port of wienerFilter.m (regularised inverse filter for a known blur ``h``).

    sigma = noise standard deviation, gamma = maximum inverse gain,
    alpha = 1 Wiener ... 0 pure inverse.
    """
    n1, n2 = y.shape
    Yf = sfft.fft2(y)
    Hf = sfft.fft2(h, s=(n1, n2))
    Pyf = np.abs(Yf) ** 2 / n1 ** 2
    sHf = Hf * (np.abs(Hf) > 0) + (1.0 / gamma) * (np.abs(Hf) == 0)
    iHf = 1.0 / sHf
    iHf = iHf * (np.abs(Hf) * gamma > 1) + gamma * np.abs(sHf) * iHf * (np.abs(sHf) * gamma <= 1)
    Pyf = Pyf * (Pyf > sigma ** 2) + sigma ** 2 * (Pyf <= sigma ** 2)
    Gf = iHf * (Pyf - sigma ** 2) / (Pyf - (1 - alpha) * sigma ** 2)
    return np.real(sfft.ifft2(Gf * Yf))


def wiener_restore(grid: Grid, sigma: float = 1.0, gamma: float = 10.0, alpha: float = 1.0,
                   blur_size: int = 10, blur_normalization: float = 16.0, demo_blur: bool = True):
    """Potensoft's Wiener tool.

    The MATLAB GUI first *blurred* the input with a ``blur_size`` box kernel
    divided by 16 and then deconvolved it; i.e. it demonstrated image
    restoration rather than filtering the data.  ``demo_blur=True`` keeps that
    behaviour; with ``demo_blur=False`` the input itself is deconvolved with the
    same kernel (useful when the data really are blurred by that kernel).
    Returns (restored Grid, blurred Grid or None).
    """
    filled, mask = fill_blanks(grid.z)
    h = np.ones((blur_size, blur_size)) / blur_normalization
    blurred = None
    y = filled
    if demo_blur:
        n1, n2 = filled.shape
        y = np.real(sfft.ifft2(sfft.fft2(h, s=(n1, n2)) * sfft.fft2(filled)))
        blurred = y
    out = wiener_deconvolution(y, h, sigma, gamma, alpha)
    if mask.any():
        out[mask] = np.nan
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    b = grid.copy(z=blurred, name=f"{base}_blurred") if blurred is not None else None
    return grid.copy(z=out, name=f"{base}_wiener"), b


def wiener_smooth(grid: Grid, size: int = 5, noise: Optional[float] = None) -> Grid:
    """Adaptive (local statistics) Wiener noise filter, scipy.signal.wiener.

    This is the usual meaning of a "Wiener filter" for noisy grids and is added
    next to Potensoft's deconvolution tool.
    """
    filled, mask = fill_blanks(grid.z)
    out = signal.wiener(filled, mysize=size, noise=noise)
    if mask.any():
        out[mask] = np.nan
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    return grid.copy(z=out, name=f"{base}_wiener{size}")


# ============================================================================ wavelets
WAVELETS = ("db1", "db2", "db3", "db4", "sym4", "coif1")


def wavelet_decomposition(grid: Grid, level: int = 1, wavelet: str = "db1") -> dict:
    """2D discrete wavelet decomposition at ``level`` (wavedec2/appcoef2/detcoef2).

    Returns approximation, horizontal, vertical and diagonal coefficient grids
    and the 'wavelet analytic signal' sqrt(H^2 + V^2 + D^2) used by Potensoft,
    each on its own (coarser) grid covering the same area.  Also returns the
    full-resolution reconstructions of the approximation and of the details,
    which are easier to interpret than the coefficient arrays.
    """
    import pywt

    filled, mask = fill_blanks(grid.z)
    maxlev = pywt.dwt_max_level(min(filled.shape), pywt.Wavelet(wavelet).dec_len)
    if level < 1 or level > max(maxlev, 1):
        raise ValueError(f"level must be between 1 and {max(maxlev, 1)} for this grid and wavelet")
    coeffs = pywt.wavedec2(filled, wavelet, level=level, mode="symmetric")
    A = coeffs[0]
    H, V, D = coeffs[1]
    asig = np.sqrt(H ** 2 + V ** 2 + D ** 2)

    def coarse(arr, suffix):
        ny, nx = arr.shape
        g = Grid(arr, grid.xmin, grid.xmax, grid.ymin, grid.ymax,
                 name=f"{(grid.name or 'grid').rsplit('.', 1)[0]}_{suffix}")
        return g if ny >= 2 and nx >= 2 else None

    # full resolution reconstructions
    zero = [np.zeros_like(c) if not isinstance(c, tuple) else tuple(np.zeros_like(x) for x in c) for c in coeffs]
    approx_only = [coeffs[0]] + [tuple(np.zeros_like(x) for x in c) for c in coeffs[1:]]
    rec_a = pywt.waverec2(approx_only, wavelet, mode="symmetric")[:filled.shape[0], :filled.shape[1]]
    detail = filled - rec_a
    base = (grid.name or "grid").rsplit(".", 1)[0]
    del zero
    out = {
        "coefficients": coarse(A, f"wavelet_a{level}"),
        "horizontal": coarse(H, f"wavelet_h{level}"),
        "vertical": coarse(V, f"wavelet_v{level}"),
        "diagonal": coarse(D, f"wavelet_d{level}"),
        "analytic_signal": coarse(asig, f"wavelet_as{level}"),
        "approximation_full": grid.copy(z=np.where(mask, np.nan, rec_a), name=f"{base}_wavelet_approx{level}"),
        "detail_full": grid.copy(z=np.where(mask, np.nan, detail), name=f"{base}_wavelet_detail{level}"),
    }
    return out


# ============================================================================ sun shading
def radial_sunshading(grid: Grid, elevation: float, light_x: float, light_y: float,
                      use_map_units: bool = True) -> Grid:
    """Radial sun shading from a point light (circlesun.m).

    The light sits at (light_x, light_y) in map coordinates; every node is lit
    from the azimuth pointing away from that location at elevation ``elevation``
    degrees.  The MATLAB code used per-cell gradients (``gradient(z)`` without
    spacing); ``use_map_units=False`` reproduces that scaling.
    """
    z, mask = fill_blanks(grid.z)
    if use_map_units:
        dzdy, dzdx = np.gradient(z, grid.dy, grid.dx)
    else:
        dzdy, dzdx = np.gradient(z)
    t = np.tan(np.radians(90.0 - elevation))
    X, Y = grid.meshgrid()
    # MATLAB: Azi = atan2(dx1, dy1) - pi with dx1 = column offset, dy1 = row offset
    col = (X - light_x) / grid.dx
    row = (Y - light_y) / grid.dy
    azi = np.arctan2(col, row) - np.pi
    top = 1.0 - dzdx * np.cos(azi) * t - dzdy * np.sin(azi) * t
    bottom = np.sqrt(1.0 + dzdx ** 2 + dzdy ** 2) + np.sqrt(1.0 + t * t)
    out = top / bottom
    if mask.any():
        out[mask] = np.nan
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    return grid.copy(z=out, name=f"{base}_sunshade")


def hillshade(grid: Grid, azimuth: float = 315.0, elevation: float = 45.0, exaggeration: float = 1.0) -> Grid:
    """Standard directional hillshade (0..1), added as a companion to radial sun shading."""
    z, mask = fill_blanks(grid.z)
    dzdy, dzdx = np.gradient(z * exaggeration, grid.dy, grid.dx)
    az = np.radians(azimuth)
    el = np.radians(elevation)
    # light vector (east, north, up) dotted with the unit surface normal (-p, -q, 1)
    shade = (-dzdx * np.sin(az) * np.cos(el) - dzdy * np.cos(az) * np.cos(el) + np.sin(el))
    shade = shade / np.sqrt(1.0 + dzdx ** 2 + dzdy ** 2)
    out = np.clip(shade, 0, 1)
    if mask.any():
        out[mask] = np.nan
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    return grid.copy(z=out, name=f"{base}_hillshade")
