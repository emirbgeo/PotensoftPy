"""Radially averaged power spectrum (calcrad2.m, pergram2.m, fcoef1.m, smooth_data.m).

The MATLAB code binned a half-plane periodogram by integer wavenumber index,
drew an image on the active axes as a side effect and printed the array size
to the console.  This version bins |F|^2 on the true radial frequency of the
DFT grid and returns frequencies in cycles per unit, as shown in the filter
dialogs ("Wavenumber (1 / k-unit)").
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft

from .fft import DEFAULT_PADDING, Padding, fill_blanks, pad_array, wavenumbers
from .grid import Grid


def radial_spectrum(grid: Grid, nbins: int = None, padding: Padding = None, window: bool = True):
    """Return (f, P) where f is radial frequency (cycles/unit) and P the mean power.

    ``window`` applies a 2D Hann taper to reduce leakage when no padding is used.
    Empty bins are dropped.
    """
    filled, _ = fill_blanks(grid.z)
    data = filled - filled.mean()
    if padding is not None:
        data, _ = pad_array(data, padding)
    elif window:
        wy = np.hanning(data.shape[0])
        wx = np.hanning(data.shape[1])
        data = data * wy[:, None] * wx[None, :]
    P = np.abs(sfft.fft2(data)) ** 2 / data.size
    KX, KY, K = wavenumbers(data.shape, grid.dx, grid.dy)
    f = K / (2 * np.pi)
    fmax = min(1 / (2 * grid.dx), 1 / (2 * grid.dy))
    n = nbins or max(8, min(data.shape) // 2)
    edges = np.linspace(0, fmax, n + 1)
    idx = np.digitize(f.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < n)
    s = np.bincount(idx[ok], weights=P.ravel()[ok], minlength=n)
    c = np.bincount(idx[ok], minlength=n)
    centres = 0.5 * (edges[1:] + edges[:-1])
    keep = c > 0
    return centres[keep], s[keep] / c[keep]


def moving_average(y, width: int = 5):
    """5-point moving average with shrinking windows at the ends (smooth_data.m / MATLAB smooth)."""
    y = np.asarray(y, dtype=float)
    n = y.size
    if n < 3 or width < 3:
        return y.copy()
    width = width if width % 2 else width + 1
    half = width // 2
    out = np.empty(n)
    for i in range(n):
        h = min(half, i, n - 1 - i)
        out[i] = y[i - h:i + h + 1].mean()
    return out


def depth_from_slope(f, logP):
    """Spector and Grant (1970) depth from the slope of ln(P) versus angular wavenumber.

    ln P ~ -2 h k  with k = 2 pi f, so h = -slope / (4 pi) when fitting ln P against f.
    """
    f = np.asarray(f, dtype=float)
    logP = np.asarray(logP, dtype=float)
    ok = np.isfinite(logP)
    slope, intercept = np.polyfit(f[ok], logP[ok], 1)
    return -slope / (4 * np.pi), slope, intercept


# ============================================================================ 2-D spectrum maps
def spectrum_maps(grid: Grid, padding: Padding = None):
    """Amplitude and power spectrum maps, log10(|F| / N + 1) and log10(|F|^2 / N + 1).

    The axes are the frequencies fx (east) and fy (north) in cycles per unit,
    zero at the centre.  ``padding`` None uses a Hann window.  Returns (amplitude, power) grids.
    """
    filled, _ = fill_blanks(grid.z)
    data = filled - filled.mean()
    if padding is not None:
        data, _ = pad_array(data, padding)
    else:
        data = data * np.hanning(data.shape[0])[:, None] * np.hanning(data.shape[1])[None, :]
    F = np.fft.fftshift(sfft.fft2(data))
    n = grid.z.size
    amp = np.log10(np.abs(F) / n + 1.0)
    powr = np.log10(np.abs(F) ** 2 / n + 1.0)
    ny, nx = data.shape
    fx = np.fft.fftshift(np.fft.fftfreq(nx, grid.dx))
    fy = np.fft.fftshift(np.fft.fftfreq(ny, grid.dy))
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    a = Grid(amp, fx[0], fx[-1], fy[0], fy[-1], name=f"{base}_amplitude_spectrum")
    p = Grid(powr, fx[0], fx[-1], fy[0], fy[-1], name=f"{base}_power_spectrum")
    return a, p


def autocorrelation_map(grid: Grid, max_lag_fraction: float = 0.5) -> Grid:
    """Normalised 2-D autocorrelation (1 at zero lag), lags in length units.

    Computed with zero padding to twice the size, so it is the linear (not
    circular) autocorrelation of the mean-removed data: lags do not wrap around
    the grid.  The usual (biased) estimator
    is used: all lags are divided by the zero-lag sum, which keeps the map
    between -1 and 1 and damps the poorly sampled large lags.  Blank nodes
    take no part.
    """
    filled, mask = fill_blanks(grid.z)
    d = np.where(mask, 0.0, filled - filled[~mask].mean())
    w = (~mask).astype(float)
    ny, nx = d.shape
    shape = (2 * ny, 2 * nx)
    Fd = sfft.fft2(d, shape)
    Fw = sfft.fft2(w, shape)
    num = np.fft.fftshift(sfft.ifft2(np.abs(Fd) ** 2).real)
    cnt = np.fft.fftshift(sfft.ifft2(np.abs(Fw) ** 2).real)
    c0 = num[ny, nx]
    ac = np.where(cnt > 0.5, num / c0 if c0 > 0 else num, np.nan)
    my = max(1, int(round(max_lag_fraction * (ny - 1))))
    mx = max(1, int(round(max_lag_fraction * (nx - 1))))
    out = ac[ny - my:ny + my + 1, nx - mx:nx + mx + 1]
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    return Grid(out, -mx * grid.dx, mx * grid.dx, -my * grid.dy, my * grid.dy, name=f"{base}_autocorrelation")
