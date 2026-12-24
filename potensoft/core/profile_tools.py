"""Processing of single profiles (Profile > Profile Processing Tools).

A profile is a series of values at increasing distances.  Frequency domain
tools need equal spacing, so profiles are first resampled to their median
spacing when the spacing varies (the dialog says so).

Conventions (docs/ADDED_TOOLS.md):

* finite difference first derivative: (f(i+1) - f(i-1)) / (2 dx);
* Fourier derivatives: the zero wavenumber term is 0, since a derivative has
  no mean;
* running average: the window is centred, so nothing is shifted, and it
  shrinks at the ends;
* reduction to the pole, to the equator and pseudo gravity: the profile azimuth
  enters through cos(D - azimuth), the effective direction for a 2-D source;
* the padding 'ramp' is a straight line back to the first value, up to the next
  power of two of 1.2 n; the default padding also matches the end slopes.

The normalised full gradient (NFG) is Berezkin's method: finite Fourier sine series, downward continuation of the horizontal and
vertical gradients with Lanczos smoothing, normalisation by the mean over the
profile at each depth.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
from scipy import fft as sfft

from .fft import _bridge, _fast_even
from .transforms import G_CGS

PAD1D_METHODS = ("cubic", "ramp", "taper", "mirror", "edge", "zero", "none")
PAD1D_LABELS = {
    "cubic": "Smooth cubic end merge, 50% padding (recommended)",
    "ramp": "Linear ramp: straight line back to the first value, next power of two of 1.2 n",
    "taper": "Mirror + cosine taper to zero",
    "mirror": "Mirror (even reflection)",
    "edge": "Repeat end values",
    "zero": "Zeros (after mean removal)",
    "none": "No padding",
}


# ============================================================================ sampling
def median_spacing(s: np.ndarray) -> float:
    d = np.diff(np.asarray(s, dtype=float))
    d = d[d > 0]
    if d.size == 0:
        raise ValueError("the profile needs at least two distinct distances")
    return float(np.median(d))


def is_uniform(s: np.ndarray, rtol: float = 1e-3) -> bool:
    d = np.diff(np.asarray(s, dtype=float))
    return d.size > 0 and bool(np.all(d > 0)) and float(np.ptp(d)) <= rtol * float(np.median(d))


def to_uniform(s, v, spacing: Optional[float] = None, method: str = "linear"):
    """Resample (s, v) to equal spacing; blanks are interpolated across.

    Returns (s_new, v_new).  ``method``: linear, cubic (spline) or pchip.
    """
    s = np.asarray(s, dtype=float)
    v = np.asarray(v, dtype=float)
    order = np.argsort(s, kind="stable")
    s, v = s[order], v[order]
    keep = np.concatenate([[True], np.diff(s) > 0])
    s, v = s[keep], v[keep]
    ok = np.isfinite(v)
    if ok.sum() < 2:
        raise ValueError("the profile needs at least two valid values")
    ds = median_spacing(s) if spacing is None else float(spacing)
    if ds <= 0:
        raise ValueError("spacing must be > 0")
    n = int(np.floor((s[-1] - s[0]) / ds + 1e-9)) + 1
    sn = s[0] + ds * np.arange(n)
    return sn, interpolate(s[ok], v[ok], sn, method)


def interpolate(s, v, s_new, method: str = "linear"):
    s = np.asarray(s, dtype=float)
    v = np.asarray(v, dtype=float)
    if method == "linear" or len(s) < 4:
        return np.interp(s_new, s, v)
    if method == "cubic":
        from scipy.interpolate import CubicSpline
        return CubicSpline(s, v, bc_type="natural")(s_new)
    if method == "pchip":
        from scipy.interpolate import PchipInterpolator
        return PchipInterpolator(s, v)(s_new)
    raise ValueError("method must be linear, cubic or pchip")


# ============================================================================ padding and FFT filtering
def pad_1d(v: np.ndarray, method: str = "cubic", fraction: float = 0.5, minimum: int = 8):
    """Pad a profile (no NaN, mean removed) for the FFT.  Returns (padded, offset)."""
    v = np.asarray(v, dtype=float)
    n = v.size
    if method not in PAD1D_METHODS:
        raise ValueError(f"unknown padding {method!r}")
    if method == "none":
        return v.copy(), 0
    if method == "ramp":
        n2 = int(2 ** np.ceil(np.log2(n * 1.2)))
        k = np.arange(1, n2 - n + 1, dtype=float)
        step = (v[-1] - v[0]) / (n2 - n + 1)
        return np.concatenate([v, v[-1] - step * k]), 0
    p = max(int(np.ceil(fraction * n)), int(minimum))
    N = _fast_even(n + 2 * p)
    left = (N - n) // 2
    right = N - n - left
    if method == "cubic":
        rng = float(np.ptp(v)) or 1.0
        gap = N - n
        b = _bridge(np.array([v[-1]]), np.array([v[0]]), np.array([v[-1] - v[-2]]), np.array([v[1] - v[0]]),
                    gap, rng, True)[0]
        out = np.empty(N)
        out[left:left + n] = v
        out[left + n:] = b[:right]
        out[:left] = b[right:]
        return out, left
    if method == "zero":
        return np.pad(v, (left, right), mode="constant"), left
    if method == "edge":
        return np.pad(v, (left, right), mode="edge"), left
    out = np.pad(v, (left, right), mode="symmetric")
    if method == "taper":
        w = np.ones(N)
        t = np.arange(left)[::-1] + 1
        w[:left] = 0.5 * (1 + np.cos(np.pi * t / (left + 1)))
        t = np.arange(right) + 1
        w[left + n:] = 0.5 * (1 + np.cos(np.pi * t / (right + 1)))
        out = out * w
    return out, left


def wavenumber_1d(n: int, ds: float) -> np.ndarray:
    return 2 * np.pi * np.fft.fftfreq(n, d=ds)


def filter_1d(v: np.ndarray, ds: float, response: Callable[[np.ndarray], np.ndarray], padding: str = "cubic",
              keep_mean: bool = True) -> np.ndarray:
    """Apply H(k) to an equally spaced profile; k angular wavenumber (rad / unit, signed)."""
    v = np.asarray(v, dtype=float)
    mean = float(v.mean())
    data = v - mean
    padded, off = pad_1d(data, padding)
    k = wavenumber_1d(padded.size, ds)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = np.asarray(response(k), dtype=complex)
    H = np.where(np.isfinite(H), H, 0.0)
    if not keep_mean:
        H[0] = 0.0          # as the grid tools: no constant is added (for RTP and pseudo fields H(0) is undefined)
    out = sfft.ifft(sfft.fft(padded) * H).real[off:off + v.size]
    if keep_mean:
        out = out + H[0].real * mean
    return out


# ============================================================================ magnetic reductions along a profile
def profile_theta(inc: float, dec: float, azimuth: float):
    """Theta(k) = sin I + i cos I cos(D - azimuth) sgn(k) for a profile of the given azimuth (deg from north)."""
    I = np.radians(inc)
    c = np.cos(I) * np.cos(np.radians(dec - azimuth))
    s = np.sin(I)
    return lambda k: s + 1j * c * np.sign(k)


def reduce_to_pole(v, ds, inc, dec, azimuth=0.0, mag_inc=None, mag_dec=None, padding="cubic"):
    tf = profile_theta(inc, dec, azimuth)
    tm = profile_theta(inc if mag_inc is None else mag_inc, dec if mag_dec is None else mag_dec, azimuth)
    return filter_1d(v, ds, lambda k: 1.0 / (tf(k) * tm(k)), padding, keep_mean=False)


def reduce_to_equator(v, ds, inc, dec, azimuth=0.0, mag_inc=None, mag_dec=None, padding="cubic"):
    md = dec if mag_dec is None else mag_dec
    tf = profile_theta(inc, dec, azimuth)
    tm = profile_theta(inc if mag_inc is None else mag_inc, md, azimuth)
    tf0 = profile_theta(0.0, dec, azimuth)
    tm0 = profile_theta(0.0, md, azimuth)
    return filter_1d(v, ds, lambda k: tf0(k) * tm0(k) / (tf(k) * tm(k)), padding, keep_mean=False)


def pseudo_gravity(v, ds, inc, dec, density, magnetization, azimuth=0.0, mag_inc=None, mag_dec=None,
                   padding="cubic"):
    """Pseudo gravity (mGal) from a total field profile (nT, metres); density g/cm3, magnetisation emu/cm3."""
    if density <= 0 or magnetization <= 0:
        raise ValueError("density and magnetization must be positive")
    tf = profile_theta(inc, dec, azimuth)
    tm = profile_theta(inc if mag_inc is None else mag_inc, dec if mag_dec is None else mag_dec, azimuth)
    ka = lambda k: np.abs(k)
    out = filter_1d(v, ds, lambda k: np.where(ka(k) > 0, 1.0 / (tf(k) * tm(k) * ka(k)), 0.0), padding, keep_mean=False)
    return out * (G_CGS * density / magnetization)


def pseudo_magnetic(v, ds, inc, dec, density, magnetization, azimuth=0.0, mag_inc=None, mag_dec=None,
                    padding="cubic"):
    """Pseudo magnetic total field (nT) from a gravity profile (mGal, metres)."""
    if density <= 0 or magnetization <= 0:
        raise ValueError("density and magnetization must be positive")
    tf = profile_theta(inc, dec, azimuth)
    tm = profile_theta(inc if mag_inc is None else mag_inc, dec if mag_dec is None else mag_dec, azimuth)
    out = filter_1d(v, ds, lambda k: tf(k) * tm(k) * np.abs(k), padding, keep_mean=False)
    return out * (magnetization / (G_CGS * density))


# ============================================================================ continuation and derivatives
def continuation(v, ds, distance, padding="cubic", regularization=0.0):
    """Potensoft convention: negative distance = upward, positive = downward (alpha stabilises)."""
    h = float(distance)
    a = float(regularization)

    def H(k):
        K = np.abs(k)
        if h <= 0:
            return np.exp(K * h)
        e = np.exp(K * h)
        return e / (1.0 + a * K ** 2 * e) if a > 0 else e
    return filter_1d(v, ds, H, padding)


def derivative_x(v, ds, order=1, method="fd", padding="cubic"):
    v = np.asarray(v, dtype=float)
    if method == "fft":
        return filter_1d(v, ds, lambda k: (1j * k) ** int(order), padding, keep_mean=False)
    out = v
    for _ in range(int(order)):
        out = np.gradient(out, ds)
    return out


def second_derivative_x_fd(v, ds):
    """(f(i+1) - 2 f(i) + f(i-1)) / ds^2 with the end values repeated."""
    v = np.asarray(v, dtype=float)
    p = np.concatenate([[v[0]], v, [v[-1]]])
    return (p[2:] - 2 * p[1:-1] + p[:-2]) / ds ** 2


def derivative_z(v, ds, order=1.0, padding="cubic"):
    if order <= 0:
        raise ValueError("order must be > 0")
    return filter_1d(v, ds, lambda k: np.abs(k) ** float(order), padding, keep_mean=False)


def derivative_z_hilbert(v, ds, padding="cubic"):
    """First vertical derivative as the Hilbert transform of the horizontal derivative (2-D fields)."""
    dx = derivative_x(v, ds, 1, "fd")
    return hilbert(dx, ds, padding)


def vertical_integral(v, ds, order=1.0, padding="cubic"):
    return filter_1d(v, ds, lambda k: np.where(np.abs(k) > 0, np.abs(k) ** (-float(order)), 0.0), padding,
                     keep_mean=False)


def hilbert(v, ds, padding="cubic"):
    """Hilbert transform, multiplier -i sgn(k) (imaginary part of MATLAB's hilbert)."""
    return filter_1d(v, ds, lambda k: -1j * np.sign(k), padding, keep_mean=False)


def analytic_signal(v, ds, padding="cubic", hmethod="fd"):
    """|A| = sqrt(f_x^2 + f_z^2) of a 2-D field."""
    fx = derivative_x(v, ds, 1, hmethod, padding)
    fz = derivative_z(v, ds, 1.0, padding)
    return np.hypot(fx, fz)


# ============================================================================ separation and smoothing
def polynomial_fit(s, v, order=1):
    """Least squares polynomial in distance; returns (regional, residual, r)."""
    s = np.asarray(s, dtype=float)
    v = np.asarray(v, dtype=float)
    ok = np.isfinite(v)
    if ok.sum() <= order:
        raise ValueError("too few values for this order")
    sc, ss = s[ok].mean(), max(np.ptp(s[ok]), 1e-300) / 2
    c = np.polynomial.polynomial.polyfit((s[ok] - sc) / ss, v[ok], int(order))
    reg = np.polynomial.polynomial.polyval((s - sc) / ss, c)
    r = float(np.corrcoef(v[ok], reg[ok])[0, 1]) if order > 0 and np.ptp(reg[ok]) > 0 else float("nan")
    return reg, v - reg, r


def running_average(v, window=5):
    """Centred running mean; the window shrinks symmetrically at the ends (no shift)."""
    v = np.asarray(v, dtype=float)
    w = int(window)
    if w < 1:
        raise ValueError("window must be >= 1")
    if w % 2 == 0:
        w += 1
    half = w // 2
    n = v.size
    out = np.empty(n)
    for i in range(n):
        h = min(half, i, n - 1 - i)
        seg = v[i - h:i + h + 1]
        seg = seg[np.isfinite(seg)]
        out[i] = seg.mean() if seg.size else np.nan
    return out


def statistics(s, v) -> dict:
    v = np.asarray(v, dtype=float)
    ok = np.isfinite(v)
    vv = v[ok]
    return {"points": int(v.size), "valid": int(ok.sum()), "distance min": float(np.min(s)),
            "distance max": float(np.max(s)), "spacing (median)": median_spacing(s),
            "min": float(vv.min()) if vv.size else np.nan, "max": float(vv.max()) if vv.size else np.nan,
            "sum": float(vv.sum()), "mean": float(vv.mean()) if vv.size else np.nan,
            "std": float(vv.std(ddof=1)) if vv.size > 1 else np.nan}


def power_spectrum(v, ds, window: bool = True):
    """(k, P): angular wavenumber (rad / unit) and power of a profile (mean removed, Hann window)."""
    v = np.asarray(v, dtype=float)
    d = v - v.mean()
    if window:
        d = d * np.hanning(d.size)
    F = np.fft.rfft(d)
    k = 2 * np.pi * np.fft.rfftfreq(d.size, ds)
    P = np.abs(F) ** 2 / d.size
    return k[1:], P[1:]


# ============================================================================ normalised full gradient (Berezkin)
@dataclass
class NFGResult:
    distance: np.ndarray       # x positions of the section
    depth: np.ndarray          # depths (positive down)
    nfg: np.ndarray            # (n_depth, n_x)
    harmonics: int
    max_value: float
    max_x: float
    max_depth: float


def nfg_section(s, v, harmonics: int = 30, zmax: Optional[float] = None, dz: Optional[float] = None,
                smoothing: float = 1.0, remove_line: bool = True, coefficients: str = "trapezoid") -> NFGResult:
    """Normalised full gradient section G_H(x, z) of an equally spaced profile.

    The profile (length L) is expanded in a finite sine series with
    ``harmonics`` terms, B_n = (2 / (M - 1)) sum g_j sin(pi n j / (M - 1)),
    and continued downward:

        V_x = (pi / L) sum n B_n cos(pi n x / L) exp(pi n z / L) q_n^m,
        V_z = (pi / L) sum n B_n sin(pi n x / L) exp(pi n z / L) q_n^m,
        q_n = sin(pi n / N) / (pi n / N)   (Lanczos factor, m = ``smoothing``),

    G_H(x, z) = |V| / mean over x of |V|.  The sine series assumes zero at both
    ends, so by default the straight line through the end values is removed
    first.  Closed maxima of G_H mark
    source centres; the depth of the highest closure is the classic estimate.

    ``coefficients='filon'``: B_n is the sum over samples 1 to M - 1 multiplied
    by Filon's beta factor (Aydin, 2007, used Filon's method for these
    coefficients) and the series is evaluated at x_j = j dx, j = 1..M, which
    shifts the section by one sample against the data.  An option for
    comparison with sections made that way; the default has no shift.
    """
    s = np.asarray(s, dtype=float)
    g = np.asarray(v, dtype=float)
    if not is_uniform(s):
        s, g = to_uniform(s, g)
    if not np.all(np.isfinite(g)):
        ok = np.isfinite(g)
        g = np.interp(s, s[ok], g[ok])
    M = g.size
    if M < 8:
        raise ValueError("the profile needs at least 8 samples")
    x = s - s[0]
    L = float(x[-1])
    if remove_line:
        g = g - (g[0] + (g[-1] - g[0]) * x / L)
    N = int(harmonics)
    if N < 1:
        raise ValueError("at least one harmonic")
    n = np.arange(1, N + 1, dtype=float)
    if coefficients == "filon":
        jj = np.arange(1, M, dtype=float)
        te = np.pi * n / (2.0 * (M - 1))
        be = (2.0 / te ** 3) * (te * (1 + np.cos(te) ** 2) - 2 * np.sin(te) * np.cos(te))
        B = be * (np.sin(2 * np.pi * np.outer(n, jj) / (2 * (M - 1))) @ g[:M - 1]) / (M - 1)
        xe = np.arange(1, M + 1, dtype=float) * (L / (M - 1))            # one sample to the right of the data
    elif coefficients == "trapezoid":
        j = np.arange(M, dtype=float)
        B = (2.0 / (M - 1)) * (np.sin(np.pi * np.outer(n, j) / (M - 1)) @ g)
        xe = x
    else:
        raise ValueError("coefficients must be 'trapezoid' or 'filon'")
    q = np.sinc(n / N) ** float(smoothing)        # numpy sinc(t) = sin(pi t) / (pi t)
    ds = L / (M - 1)
    if zmax is None:
        zmax = 0.5 * L
    if dz is None:
        dz = ds
    z = np.arange(0.0, float(zmax) + 0.5 * dz, float(dz))
    arg = np.pi * np.outer(n, xe) / L                      # (N, M)
    c, sn = np.cos(arg), np.sin(arg)
    out = np.empty((z.size, M))
    for i, zi in enumerate(z):
        w = (np.pi / L) * n * B * np.exp(np.pi * n * zi / L) * q
        vx = w @ c
        vz = w @ sn
        a = np.hypot(vx, vz)
        m = a.mean()
        out[i] = a / m if m > 0 else a
    k = np.unravel_index(np.nanargmax(out), out.shape)
    return NFGResult(s, z, out, N, float(out[k]), float(s[k[1]]), float(z[k[0]]))


def nfg_harmonic_scan(s, v, harmonics: Sequence[int], zmax=None, dz=None, smoothing=1.0, remove_line=True,
                      coefficients="trapezoid"):
    """Maximum NFG for each number of harmonics (the curve used to choose N)."""
    rows = []
    for N in harmonics:
        r = nfg_section(s, v, int(N), zmax, dz, smoothing, remove_line, coefficients)
        rows.append((int(N), r.max_value, r.max_x, r.max_depth))
    return np.array(rows, dtype=float)
