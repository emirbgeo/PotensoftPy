"""Shared FFT machinery: wavenumbers, edge padding, blank filling, filtering.

Every frequency-domain routine in PotensoftPy goes through :func:`apply_filter`,
so the wavenumber grid is built in exactly one place, from ``numpy.fft.fftfreq``.
This removes the two wavenumber bugs found in the MATLAB original (a
``linspace`` grid offset by half a bin, and an index scheme one bin low on half
the spectrum).  See docs/BUG_REPORT.md.

Wavenumbers are angular (radians per length unit):  k = 2*pi*f.
Axis 0 is north (y), axis 1 is east (x).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
from scipy import fft as sfft
from scipy import ndimage

PAD_METHODS = ("cubic", "legacy", "ramp", "taper", "mirror", "edge", "zero", "none")
PAD_LABELS = {
    "cubic": "Smooth cubic edge merge, overshoot controlled (recommended)",
    "legacy": "Potensoft size (next power of two) with cubic edge merge",
    "ramp": "Linear ramps to the east and north, square, next power of two of 1.2 n",
    "taper": "Mirror + cosine taper to zero",
    "mirror": "Mirror (even reflection)",
    "edge": "Repeat edge values",
    "zero": "Zeros (after mean removal)",
    "none": "No padding",
}


@dataclass
class Padding:
    """How a grid is extended before the FFT."""

    method: str = "cubic"
    fraction: float = 0.5    # pad on each side as a fraction of the grid size
    minimum: int = 8         # at least this many cells on each side
    blank_fill: str = "polyharmonic"   # how blank (NaN) nodes are filled first: polyharmonic | nearest
    slope_smoothing: float = 0.0       # 'cubic' only: standard deviation (cells) of a Gaussian that smooths the
                                       # edge slopes along the edge; 0 = slopes of the last two nodes, unsmoothed

    def __post_init__(self):
        if self.method not in PAD_METHODS:
            raise ValueError(f"Unknown padding method {self.method!r}; use one of {PAD_METHODS}")
        from .inpaint import FILL_METHODS
        if self.blank_fill not in FILL_METHODS:
            raise ValueError(f"Unknown blank fill {self.blank_fill!r}; use one of {FILL_METHODS}")


DEFAULT_PADDING = Padding()

# Operators that divide by the direction factor of a field or a magnetisation (reduction to the pole and to the
# equator, pseudo gravity, component conversions) amplify a narrow fan of wavenumbers perpendicular to the
# declination.  A wide bridge between the edges, and noise in the slopes it starts from, put energy exactly there,
# so these operators use a narrow bridge whose slopes are smoothed along the edge (docs/EDGE_EFFECTS.md, section E).
DIRECTION_PADDING = Padding(fraction=0.25, slope_smoothing=4.0)


# ----------------------------------------------------------------------------- wavenumbers
def wavenumbers(shape: Tuple[int, int], dx: float, dy: float, shifted: bool = False):
    """Return (KX, KY, K) angular wavenumber arrays for an FFT of ``shape``.

    ``KX`` varies along axis 1 (east), ``KY`` along axis 0 (north).
    Unshifted (natural FFT) order unless ``shifted`` is True.
    """
    ny, nx = shape
    kx = 2 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(ny, d=dy)
    if shifted:
        kx = np.fft.fftshift(kx)
        ky = np.fft.fftshift(ky)
    KX, KY = np.meshgrid(kx, ky)
    return KX, KY, np.hypot(KX, KY)


def nyquist(dx: float) -> float:
    """Nyquist frequency in cycles per length unit (what Potensoft displayed in 'Hz')."""
    return 1.0 / (2.0 * dx)


# ----------------------------------------------------------------------------- blanks
def fill_blanks(z: np.ndarray, smooth_iterations: int = 0):
    """Fill NaN nodes with the nearest valid value (optionally relaxed by Laplace smoothing).

    Returns (filled, mask) where ``mask`` is True at the originally blank nodes.
    """
    z = np.asarray(z, dtype=float)
    mask = ~np.isfinite(z)
    if not mask.any():
        return z.copy(), mask
    if mask.all():
        raise ValueError("Grid contains no valid data")
    idx = ndimage.distance_transform_edt(mask, return_distances=False, return_indices=True)
    filled = z[tuple(idx)]
    for _ in range(int(smooth_iterations)):
        avg = ndimage.uniform_filter(filled, size=3, mode="nearest")
        filled[mask] = avg[mask]
    return filled, mask


# ----------------------------------------------------------------------------- padding
def _fast_even(n: int) -> int:
    m = sfft.next_fast_len(n, real=False)
    while m % 2:
        m = sfft.next_fast_len(m + 1, real=False)
    return m


def _cubic_hermite(v_end, v_start, s_end, s_start, gap):
    """Cubic p(t), t = 1..gap, with p(0)=v_end, p(L)=v_start, p'(0)=s_end, p'(L)=s_start, L = gap+1."""
    L = gap + 1.0
    t = np.arange(1, gap + 1, dtype=float)
    a2 = (3 * (v_start - v_end) - (2 * s_end + s_start) * L) / L ** 2
    a3 = (2 * (v_end - v_start) + (s_end + s_start) * L) / L ** 3
    return v_end[:, None] + s_end[:, None] * t + a2[:, None] * t ** 2 + a3[:, None] * t ** 3


def _damped_hermite(v_end, v_start, s_end, s_start, gap, amp):
    """Smoothstep between the end values plus exponentially damped slope terms.

    Matches values and slopes at both ends but its excursion is bounded by
    about ``amp`` whatever the edge slopes are.
    """
    L = gap + 1.0
    t = np.arange(1, gap + 1, dtype=float)
    u = t / L
    h = 3 * u ** 2 - 2 * u ** 3
    lam_max = 0.25 * L

    def lam(s):
        return np.minimum(lam_max, np.e * amp / np.maximum(np.abs(s), 1e-300))[:, None]
    return (v_end[:, None] + (v_start - v_end)[:, None] * h
            + s_end[:, None] * t * np.exp(-t / lam(s_end))
            - s_start[:, None] * (L - t) * np.exp(-(L - t) / lam(s_start)))


def _bridge(v_end, v_start, s_end, s_start, gap, data_range, adaptive):
    pc = _cubic_hermite(v_end, v_start, s_end, s_start, gap)
    if not adaptive:
        return pc
    lo = np.minimum(v_end, v_start)[:, None]
    hi = np.maximum(v_end, v_start)[:, None]
    overshoot = np.max(np.maximum(pc - hi, lo - pc), axis=1)
    w = np.clip((overshoot / data_range - 0.25) / 0.25, 0.0, 1.0)[:, None]
    if not np.any(w > 0):
        return pc
    pd = _damped_hermite(v_end, v_start, s_end, s_start, gap, 0.25 * data_range)
    return (1.0 - w) * pc + w * pd


def _edge_slopes(a: np.ndarray, smoothing: float):
    """Slope per node at the last and at the first column of ``a``.  With ``smoothing`` > 0 the central slope of
    the three outermost nodes, smoothed along the edge by a Gaussian of that standard deviation (cells)."""
    if smoothing <= 0 or a.shape[1] < 3:
        return a[:, -1] - a[:, -2], a[:, 1] - a[:, 0]
    s_end = 0.5 * (a[:, -1] - a[:, -3])
    s_start = 0.5 * (a[:, 2] - a[:, 0])
    return (ndimage.gaussian_filter1d(s_end, smoothing, mode="nearest"),
            ndimage.gaussian_filter1d(s_start, smoothing, mode="nearest"))


def legacy_taper(g: np.ndarray, ny_pad: int, nx_pad: int, r0: int, c0: int,
                 adaptive: bool = False, slope_smoothing: float = 0.0) -> np.ndarray:
    """Corrected, vectorised port of Potensoft's ``taper2d.m``.

    The data is placed at offset (r0, c0) and each row, then each column, is
    continued periodically with a cubic matching the opposite edge's value and
    slope.  Corrections: the cubic spans the whole gap (the original left a
    row/column of zeros when the padding was odd) and corners are bridged
    instead of copied.

    ``adaptive=True`` (used by the default 'cubic' padding) replaces the cubic
    by a damped version on rows whose cubic would overshoot the data range by
    more than a quarter of it.  With noisy or oscillating edges the MATLAB
    taper2d filled the padding with values five to six times the data
    amplitude, and a plain cubic over the wider padding used here would reach
    about twenty times; that energy leaks into the filtered result.

    ``slope_smoothing`` > 0 smooths the edge slopes along the edge (see :class:`Padding`).
    """
    nr, nc = g.shape
    gt = np.zeros((ny_pad, nx_pad))
    gt[r0:r0 + nr, c0:c0 + nc] = g
    rng = float(np.ptp(g)) or 1.0
    gapc = nx_pad - nc
    if gapc > 0:
        b = _bridge(g[:, -1], g[:, 0], *_edge_slopes(g, slope_smoothing), gapc, rng, adaptive)
        right = nx_pad - (c0 + nc)
        gt[r0:r0 + nr, c0 + nc:] = b[:, :right]
        gt[r0:r0 + nr, :c0] = b[:, right:]
    gapr = ny_pad - nr
    if gapr > 0:
        cols = gt[r0:r0 + nr, :]          # data rows, already bridged along x
        b = _bridge(cols[-1], cols[0], *_edge_slopes(cols.T, slope_smoothing), gapr, rng, adaptive).T
        bottom = ny_pad - (r0 + nr)
        gt[r0 + nr:, :] = b[:bottom]
        gt[:r0, :] = b[bottom:]
    return gt


def ramp_augment(z: np.ndarray) -> np.ndarray:
    """Augmentation by linear ramps: bands to the north and east.

    The grid grows to a square of 2^nextpow2(1.2 max(nrow, ncol)); every column,
    then every row, continues with a straight line from its last value back
    towards its first, so the extended grid is continuous when repeated.  A
    simple method for comparison; the default cubic padding also matches the
    slopes and is the better choice.
    """
    ny, nx = z.shape
    n = int(max(2 ** np.ceil(np.log2(ny * 1.2)), 2 ** np.ceil(np.log2(nx * 1.2))))
    out = np.zeros((n, n))
    out[:ny, :nx] = z
    if n > ny:
        k = np.arange(1, n - ny + 1, dtype=float)
        step = (z[0, :] - z[-1, :]) / (n - ny + 1)
        out[ny:, :nx] = z[-1, :][None, :] + step[None, :] * k[:, None]
    if n > nx:
        k = np.arange(1, n - nx + 1, dtype=float)
        step = (out[:, 0] - out[:, nx - 1]) / (n - nx + 1)
        out[:, nx:] = out[:, nx - 1][:, None] + step[:, None] * k[None, :]
    return out


def pad_array(z: np.ndarray, padding: Padding = DEFAULT_PADDING):
    """Pad ``z`` (no NaN, mean already removed) for the FFT.

    Returns (padded, (r0, c0)) where (r0, c0) is the offset of the data block.
    """
    ny, nx = z.shape
    method = padding.method
    if method == "none":
        return z.copy(), (0, 0)
    if method == "legacy":
        # Potensoft: square grid of the next power of two of the largest side.
        n = int(2 ** np.ceil(np.log2(max(ny, nx))))
        if n == max(ny, nx):
            n *= 2  # the original then had no padding at all; always pad here
        r0, c0 = (n - ny) // 2, (n - nx) // 2
        return legacy_taper(z, n, n, r0, c0), (r0, c0)
    if method == "ramp":
        return ramp_augment(z), (0, 0)

    py = max(int(np.ceil(padding.fraction * ny)), padding.minimum)
    px = max(int(np.ceil(padding.fraction * nx)), padding.minimum)
    NY, NX = _fast_even(ny + 2 * py), _fast_even(nx + 2 * px)
    top, left = (NY - ny) // 2, (NX - nx) // 2
    bottom, right = NY - ny - top, NX - nx - left
    widths = ((top, bottom), (left, right))
    if method == "cubic":
        return legacy_taper(z, NY, NX, top, left, adaptive=True,
                            slope_smoothing=padding.slope_smoothing), (top, left)
    if method == "zero":
        out = np.pad(z, widths, mode="constant")
    elif method == "edge":
        out = np.pad(z, widths, mode="edge")
    else:  # mirror / taper
        out = np.pad(z, widths, mode="symmetric")
        if method == "taper":
            def ramp(n_before, n_data, n_after):
                w = np.ones(n_before + n_data + n_after)
                if n_before:
                    t = np.arange(n_before)[::-1] + 1
                    w[:n_before] = 0.5 * (1 + np.cos(np.pi * t / (n_before + 1)))
                if n_after:
                    t = np.arange(n_after) + 1
                    w[n_before + n_data:] = 0.5 * (1 + np.cos(np.pi * t / (n_after + 1)))
                return w
            wy = ramp(top, ny, bottom)
            wx = ramp(left, nx, right)
            out = out * wy[:, None] * wx[None, :]
    return out, (top, left)


# ----------------------------------------------------------------------------- filtering
FilterFunc = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def apply_filter(z: np.ndarray, dx: float, dy: float, response: FilterFunc,
                 padding: Padding = DEFAULT_PADDING, keep_mean: bool = True,
                 blank_policy: str = "restore") -> np.ndarray:
    """Filter ``z`` with the frequency response ``response(KX, KY, K)``.

    * NaN nodes are filled before the FFT (``padding.blank_fill``: smooth
      polyharmonic surface by default, see :mod:`potensoft.core.inpaint`) and
      blanked again afterwards (``blank_policy='restore'``) or left filled
      (``'fill'``).
    * The mean is removed first; afterwards ``H(0) * mean`` is added back,
      which is exact for any linear filter.
    """
    from .inpaint import fill as _fill
    filled, mask = _fill(z, padding.blank_fill)
    mean = float(filled.mean())
    data = filled - mean
    padded, (r0, c0) = pad_array(data, padding)
    KX, KY, K = wavenumbers(padded.shape, dx, dy)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = np.asarray(response(KX, KY, K), dtype=complex)
    H = np.where(np.isfinite(H), H, 0.0)
    spec = sfft.fft2(padded)
    out = sfft.ifft2(spec * H).real[r0:r0 + z.shape[0], c0:c0 + z.shape[1]]
    if keep_mean:
        h0 = H[0, 0].real
        out = out + h0 * mean
    if blank_policy == "restore" and mask.any():
        out = out.copy()
        out[mask] = np.nan
    return out


def filter_response_grid(shape, dx, dy, response: FilterFunc, padding: Padding = DEFAULT_PADDING):
    """Frequency response on the padded grid, shifted for display.

    Returns (fx, fy, H) with fx, fy in cycles per unit (as Potensoft displayed).
    """
    dummy = np.zeros(shape)
    padded, _ = pad_array(dummy, padding)
    KX, KY, K = wavenumbers(padded.shape, dx, dy, shifted=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = np.asarray(response(KX, KY, K), dtype=complex)
    H = np.where(np.isfinite(H), H, 0.0)
    return KX[0] / (2 * np.pi), KY[:, 0] / (2 * np.pi), H


def impulse_response(shape, dx, dy, response: FilterFunc) -> np.ndarray:
    """Spatial-domain kernel of a filter (what Potensoft saved as '*_spatial.grd')."""
    ny, nx = shape
    KX, KY, K = wavenumbers(shape, dx, dy)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = np.asarray(response(KX, KY, K), dtype=complex)
    H = np.where(np.isfinite(H), H, 0.0)
    return np.fft.fftshift(sfft.ifft2(H).real)


def power_spectrum(z: np.ndarray, padding: Optional[Padding] = None) -> np.ndarray:
    """2D power spectrum |F|^2 (shifted), after mean removal and optional padding."""
    filled, _ = fill_blanks(z)
    data = filled - filled.mean()
    if padding is not None:
        data, _ = pad_array(data, padding)
    return np.fft.fftshift(np.abs(sfft.fft2(data)) ** 2)
