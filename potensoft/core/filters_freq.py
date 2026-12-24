"""Frequency-domain filters (Potensoft menu "Frequency Domain Filters").

Every filter is described by a *response* function ``H(KX, KY, K)`` built by
the ``*_response`` factories below, and applied with :func:`filter_grid`.
Cut-off frequencies are given in **cycles per length unit**, exactly as the
MATLAB GUI showed them ("Hz"); the Nyquist frequency is 1 / (2 dx).

Angles: azimuths and strikes are in degrees clockwise from north.  A linear
feature with strike phi has its spectral energy along the wavenumber azimuth
phi + 90.

MATLAB counterparts: cs_*_filter.m, tanh_*_filter.m, gaussian_*_filter.m,
butterworth_*_filter.m, butterworth_ellip*_filter.m, laplacian_lp_filter.m,
cosroll_*_filter.m, directional_*_filter.m, directional_filter.m,
dircos_*_filter.m, directional_cosine_*.m, strike.m, strike_filter.m.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List

import numpy as np

from .fft import DEFAULT_PADDING, Padding, apply_filter
from .grid import Grid

TWO_PI = 2.0 * np.pi


def _f(K):
    """Radial frequency in cycles per unit from angular wavenumber."""
    return K / TWO_PI


def _azimuth(KX, KY):
    """Wavenumber azimuth, degrees clockwise from north, in [0, 180)."""
    return np.degrees(np.arctan2(KX, KY)) % 180.0


def _angdiff(a, b):
    """Smallest absolute difference between two axial angles (period 180), degrees."""
    d = (np.asarray(a) - b) % 180.0
    return np.minimum(d, 180.0 - d)


# ============================================================================ radial filters
def ideal_lowpass_response(fc):
    return lambda KX, KY, K: (_f(K) <= fc).astype(float)


def ideal_highpass_response(fc):
    return lambda KX, KY, K: (_f(K) > fc).astype(float)


def ideal_bandpass_response(f1, f2):
    lo, hi = sorted((f1, f2))
    return lambda KX, KY, K: ((_f(K) > lo) & (_f(K) <= hi)).astype(float)


def ideal_bandstop_response(f1, f2):
    lo, hi = sorted((f1, f2))
    return lambda KX, KY, K: ((_f(K) <= lo) | (_f(K) >= hi)).astype(float)


def gaussian_lowpass_response(fc):
    """exp(-f^2 / (2 fc^2)); fc is the Gaussian standard deviation in cycles/unit."""
    return lambda KX, KY, K: np.exp(-_f(K) ** 2 / (2.0 * fc ** 2))


def gaussian_highpass_response(fc):
    return lambda KX, KY, K: 1.0 - np.exp(-_f(K) ** 2 / (2.0 * fc ** 2))


def butterworth_lowpass_response(fc, degree=8):
    """Potensoft form: 1 / (1 + (f/fc)^n).  H(fc) = 0.5."""
    return lambda KX, KY, K: 1.0 / (1.0 + (_f(K) / fc) ** degree)


def butterworth_highpass_response(fc, degree=8):
    return lambda KX, KY, K: 1.0 - 1.0 / (1.0 + (_f(K) / fc) ** degree)


def _ellipse_q(KX, KY, a, b, angle):
    """Normalised elliptical radius; the 'b' axis points along azimuth ``angle``."""
    fx, fy = _f(KX), _f(KY)
    t = np.radians(angle)
    along = fx * np.sin(t) + fy * np.cos(t)     # component along the azimuth
    across = fx * np.cos(t) - fy * np.sin(t)    # perpendicular component
    return (across / a) ** 2 + (along / b) ** 2


def butterworth_elliptic_lowpass_response(fc, angle=45.0, degree=8, minor=None):
    """Rotated elliptical Butterworth (butterworth_elliplp_filter.m).

    ``fc`` is the semi-axis along the azimuth ``angle``; ``minor`` the other
    semi-axis (cycles/unit).  Potensoft fixed the minor axis at 0.05
    cycles/sample; pass ``minor=None`` with :func:`default_minor_axis` to get it.
    """
    def resp(KX, KY, K):
        a = minor if minor is not None else fc
        return 1.0 / (1.0 + _ellipse_q(KX, KY, a, fc, angle) ** degree)
    return resp


def butterworth_elliptic_highpass_response(fc, angle=45.0, degree=8, minor=None):
    lp = butterworth_elliptic_lowpass_response(fc, angle, degree, minor)
    return lambda KX, KY, K: 1.0 - lp(KX, KY, K)


def default_minor_axis(dx):
    """Potensoft's fixed minor semi-axis: 0.05 cycles per sample."""
    return 0.05 / dx


def log_response(sigma):
    """Laplacian of Gaussian band-pass, normalised to a peak of 1 at f = sqrt(2) sigma.

    The MATLAB version applied del2() to the Gaussian *spectrum* (a Laplacian
    in the wavenumber domain), which is not a Laplacian-of-Gaussian filter.
    """
    def resp(KX, KY, K):
        q = _f(K) ** 2 / (2.0 * sigma ** 2)
        return q * np.exp(1.0 - q)
    return resp


def _tanh_window(f, fc, width):
    return 0.5 * (np.tanh(2.0 * (f + fc) / width) - np.tanh(2.0 * (f - fc) / width))


def tanh_lowpass_response(fc, width, shape="radial"):
    """Hyperbolic tangent low pass; ``width`` = transition band slope (cycles/unit).

    ``shape='separable'`` reproduces Potensoft's product of 1D windows (a square
    pass band); 'radial' (default) is isotropic.
    """
    def resp(KX, KY, K):
        if shape == "separable":
            h = _tanh_window(_f(KX), fc, width) * _tanh_window(_f(KY), fc, width)
            h0 = _tanh_window(0.0, fc, width) ** 2
        else:
            h = _tanh_window(_f(K), fc, width)
            h0 = _tanh_window(0.0, fc, width)
        return h / h0
    return resp


def tanh_highpass_response(fc, width, shape="radial"):
    lp = tanh_lowpass_response(fc, width, shape)
    return lambda KX, KY, K: 1.0 - lp(KX, KY, K)


def tanh_bandpass_response(f1, f2, width, shape="radial"):
    lo, hi = sorted((f1, f2))
    lpl = tanh_lowpass_response(lo, width, shape)
    lph = tanh_lowpass_response(hi, width, shape)

    def resp(KX, KY, K):
        h = lph(KX, KY, K) - lpl(KX, KY, K)
        m = np.max(h)
        return h / m if m > 0 else h
    return resp


def tanh_bandstop_response(f1, f2, width, shape="radial"):
    bp = tanh_bandpass_response(f1, f2, width, shape)
    return lambda KX, KY, K: 1.0 - bp(KX, KY, K)


def _cos_rolloff(f, f1, f2, degree):
    lo, hi = sorted((f1, f2))
    h = np.zeros_like(f, dtype=float)
    h[f < lo] = 1.0
    band = (f >= lo) & (f <= hi)
    if hi > lo:
        h[band] = np.cos(0.5 * np.pi * (f[band] - lo) / (hi - lo)) ** int(degree)
    return h


def cosine_rolloff_lowpass_response(f1, f2, degree=1, shape="radial"):
    """Cosine roll-off low pass: 1 below f1, cos^n ramp to 0 at f2.

    Degrees 1 to 4 are the cos, cos^2, cos^3 and cos^4 ramps that Potensoft
    wrote out with trigonometric identities.
    """
    def resp(KX, KY, K):
        if shape == "separable":
            return (_cos_rolloff(np.abs(_f(KX)), f1, f2, degree) *
                    _cos_rolloff(np.abs(_f(KY)), f1, f2, degree))
        return _cos_rolloff(_f(K), f1, f2, degree)
    return resp


def cosine_rolloff_highpass_response(f1, f2, degree=1, shape="radial"):
    lp = cosine_rolloff_lowpass_response(f1, f2, degree, shape)
    return lambda KX, KY, K: 1.0 - lp(KX, KY, K)


# ============================================================================ directional
def directional_pass_response(strike1, strike2, taper=0.0):
    """Pass linear features whose strike lies between ``strike1`` and ``strike2``.

    The wedge is defined on wavenumber azimuths strike + 90.  ``taper`` (degrees)
    softens the wedge edges with a cosine ramp (0 = sharp, as in Potensoft).
    The zero wavenumber is always passed.
    """
    a1, a2 = (strike1 + 90.0) % 180.0, (strike2 + 90.0) % 180.0
    width = (a2 - a1) % 180.0
    centre = (a1 + width / 2.0) % 180.0
    half = width / 2.0

    def resp(KX, KY, K):
        d = _angdiff(_azimuth(KX, KY), centre)
        if taper > 0:
            h = np.clip((half + taper / 2.0 - d) / taper, 0.0, 1.0)
            h = 0.5 - 0.5 * np.cos(np.pi * h)
        else:
            h = (d <= half).astype(float)
        return np.where(K == 0, 1.0, h)
    return resp


def directional_reject_response(strike1, strike2, taper=0.0):
    p = directional_pass_response(strike1, strike2, taper)
    return lambda KX, KY, K: np.where(K == 0, 1.0, 1.0 - p(KX, KY, K))


def directional_cosine_pass_response(strike, degree=2):
    """Pass features with the given strike: |cos(azimuth_k - (strike + 90))|^n."""
    def resp(KX, KY, K):
        d = np.radians(_azimuth(KX, KY) - (strike + 90.0))
        return np.where(K == 0, 1.0, np.abs(np.cos(d)) ** degree)
    return resp


def directional_cosine_reject_response(strike, degree=2):
    p = directional_cosine_pass_response(strike, degree)
    return lambda KX, KY, K: np.where(K == 0, 1.0, 1.0 - p(KX, KY, K))


def strike_filter_response(strike, height):
    """Directional smoothing that enhances features striking along ``strike``.

    H = exp(-h |k| |cos(azimuth_k - strike)|): an upward continuation of height
    ``h`` applied only to variations along the strike direction, so features
    with this strike are kept sharp across-strike while noise along them is
    smoothed.  (strike_filter.m; its wavenumber grid was off by one bin.)
    """
    if height < 0:
        raise ValueError("height must be >= 0")

    def resp(KX, KY, K):
        d = np.radians(_azimuth(KX, KY) - strike)
        return np.exp(-height * K * np.abs(np.cos(d)))
    return resp


# ============================================================================ registry
@dataclass
class FilterSpec:
    key: str
    title: str
    group: str
    factory: Callable
    params: List[dict] = field(default_factory=list)
    formula: str = ""
    legacy: str = ""


def _p(name, label, kind="freq", default=None, **kw):
    d = dict(name=name, label=label, kind=kind, default=default)
    d.update(kw)
    return d


FILTERS: Dict[str, FilterSpec] = {}


def _reg(spec: FilterSpec):
    FILTERS[spec.key] = spec


_SHAPE = _p("shape", "Shape", "choice", "radial", choices=["radial", "separable"])

_reg(FilterSpec("ideal_lp", "Low Pass Filter", "Circularly Symmetric Filters", ideal_lowpass_response,
                [_p("fc", "Cut-off frequency", default=0.25)], "H = 1 for f <= fc, else 0", "cs_lp_filter.m"))
_reg(FilterSpec("ideal_hp", "High Pass Filter", "Circularly Symmetric Filters", ideal_highpass_response,
                [_p("fc", "Cut-off frequency", default=0.25)], "H = 0 for f <= fc, else 1", "cs_hp_filter.m"))
_reg(FilterSpec("ideal_bp", "Band Pass Filter", "Circularly Symmetric Filters", ideal_bandpass_response,
                [_p("f1", "Low cut-off", default=0.15), _p("f2", "High cut-off", default=0.35)],
                "H = 1 for f1 < f <= f2", "cs_bp_filter.m"))
_reg(FilterSpec("ideal_bs", "Band Stop Filter", "Circularly Symmetric Filters", ideal_bandstop_response,
                [_p("f1", "Low cut-off", default=0.15), _p("f2", "High cut-off", default=0.35)],
                "H = 0 for f1 < f < f2", "cs_bs_filter.m"))

_reg(FilterSpec("tanh_lp", "Low Pass Filter", "Tanh Filters", tanh_lowpass_response,
                [_p("fc", "Cut-off frequency", default=0.25), _p("width", "Transition band slope", default=0.025), _SHAPE],
                "H = 0.5[tanh(2(f+fc)/w) - tanh(2(f-fc)/w)]", "tanh_lp_filter.m"))
_reg(FilterSpec("tanh_hp", "High Pass Filter", "Tanh Filters", tanh_highpass_response,
                [_p("fc", "Cut-off frequency", default=0.25), _p("width", "Transition band slope", default=0.025), _SHAPE],
                "H = 1 - tanh low pass", "tanh_hp_filter.m"))
_reg(FilterSpec("tanh_bp", "Band Pass Filter", "Tanh Filters", tanh_bandpass_response,
                [_p("f1", "Low cut-off", default=0.15), _p("f2", "High cut-off", default=0.35),
                 _p("width", "Transition band slope", default=0.025), _SHAPE],
                "H = LP(f2) - LP(f1)", "tanh_bp_filter.m"))
_reg(FilterSpec("tanh_bs", "Band Stop Filter", "Tanh Filters", tanh_bandstop_response,
                [_p("f1", "Low cut-off", default=0.15), _p("f2", "High cut-off", default=0.35),
                 _p("width", "Transition band slope", default=0.025), _SHAPE],
                "H = 1 - band pass", "tanh_bs_filter.m"))

_reg(FilterSpec("gauss_lp", "Low Pass Filter", "Gaussian Filters", gaussian_lowpass_response,
                [_p("fc", "Cut-off (standard deviation)", default=0.25)], "H = exp(-f^2 / 2fc^2)", "gaussian_lp_filter.m"))
_reg(FilterSpec("gauss_hp", "High Pass Filter", "Gaussian Filters", gaussian_highpass_response,
                [_p("fc", "Cut-off (standard deviation)", default=0.25)], "H = 1 - exp(-f^2 / 2fc^2)", "gaussian_hp_filter.m"))

_DEG15 = _p("degree", "Filter degree", "int", 8, minimum=1, maximum=15)
_reg(FilterSpec("butter_lp", "Low Pass Filter", "Butterworth Filters", butterworth_lowpass_response,
                [_p("fc", "Cut-off frequency", default=0.25), _DEG15], "H = 1 / (1 + (f/fc)^n)", "butterworth_lp_filter.m"))
_reg(FilterSpec("butter_hp", "High Pass Filter", "Butterworth Filters", butterworth_highpass_response,
                [_p("fc", "Cut-off frequency", default=0.25), _DEG15], "H = 1 - 1 / (1 + (f/fc)^n)", "butterworth_hp_filter.m"))

_reg(FilterSpec("log", "Laplacian of Gaussian Filter", "", log_response,
                [_p("sigma", "Gaussian width (sigma)", default=0.1)],
                "H = q exp(1 - q),  q = f^2 / 2 sigma^2", "laplacian_lp_filter.m"))

_DEG4 = _p("degree", "Filter degree", "int", 1, minimum=1, maximum=4)
_reg(FilterSpec("cosroll_lp", "Low Pass Filter", "Cosine Roll-off Filters", cosine_rolloff_lowpass_response,
                [_p("f1", "Low cut-off", default=0.15), _p("f2", "High cut-off", default=0.35), _DEG4, _SHAPE],
                "H = cos^n(pi/2 (f-f1)/(f2-f1)) between f1 and f2", "cosroll_lp_filter.m"))
_reg(FilterSpec("cosroll_hp", "High Pass Filter", "Cosine Roll-off Filters", cosine_rolloff_highpass_response,
                [_p("f1", "Low cut-off", default=0.15), _p("f2", "High cut-off", default=0.35), _DEG4, _SHAPE],
                "H = 1 - cosine roll-off low pass", "cosroll_hp_filter.m"))

_ANG = dict(kind="angle")
_reg(FilterSpec("dircos_reject", "Reject Direction", "Cosine Directional Filters", directional_cosine_reject_response,
                [_p("strike", "Strike to reject (deg)", default=45.0, **_ANG),
                 _p("degree", "Filter degree", "int", 2, minimum=1, maximum=3)],
                "H = 1 - |cos(az_k - strike - 90)|^n", "dircos_reject_filter.m"))
_reg(FilterSpec("dircos_pass", "Pass Direction", "Cosine Directional Filters", directional_cosine_pass_response,
                [_p("strike", "Strike to pass (deg)", default=45.0, **_ANG),
                 _p("degree", "Filter degree", "int", 2, minimum=1, maximum=3)],
                "H = |cos(az_k - strike - 90)|^n", "dircos_pass_filter.m"))
_reg(FilterSpec("dir_pass", "Pass Direction", "Directional Filters", directional_pass_response,
                [_p("strike1", "Low strike (deg)", default=110.0, **_ANG), _p("strike2", "High strike (deg)", default=145.0, **_ANG),
                 _p("taper", "Edge taper (deg)", default=0.0, **_ANG)],
                "H = 1 for wavenumbers perpendicular to strikes between the two limits, 0 elsewhere", "directional_pass_filter.m"))
_reg(FilterSpec("dir_reject", "Reject Direction", "Directional Filters", directional_reject_response,
                [_p("strike1", "Low strike (deg)", default=110.0, **_ANG), _p("strike2", "High strike (deg)", default=145.0, **_ANG),
                 _p("taper", "Edge taper (deg)", default=0.0, **_ANG)],
                "H = 0 for wavenumbers perpendicular to strikes between the two limits, 1 elsewhere", "directional_reject_filter.m"))

_reg(FilterSpec("bell_lp", "Low Pass Filter", "Butterworth Elliptic Filters", butterworth_elliptic_lowpass_response,
                [_p("fc", "Cut-off along axis", default=0.25), _p("angle", "Axis azimuth (deg)", default=45.0, **_ANG),
                 _DEG15, _p("minor", "Minor semi-axis (blank = Potensoft 0.05/dx)", default=None, optional=True)],
                "H = 1 / (1 + ((u/a)^2 + (v/b)^2)^n)", "butterworth_elliplp_filter.m"))
_reg(FilterSpec("bell_hp", "High Pass Filter", "Butterworth Elliptic Filters", butterworth_elliptic_highpass_response,
                [_p("fc", "Cut-off along axis", default=0.25), _p("angle", "Axis azimuth (deg)", default=45.0, **_ANG),
                 _DEG15, _p("minor", "Minor semi-axis (blank = Potensoft 0.05/dx)", default=None, optional=True)],
                "H = 1 - elliptic low pass", "butterworth_elliphp_filter.m"))

_reg(FilterSpec("strike", "Strike Filter", "", strike_filter_response,
                [_p("strike", "Strike to enhance (deg)", default=45.0, **_ANG),
                 _p("height", "Upward continuation distance", "length", 100.0, minimum=0.0)],
                "H = exp(-h |k| |cos(az_k - strike)|)", "strike.m / strike_filter.m"))


def build_response(key: str, grid: Grid, **params):
    """Instantiate the response of filter ``key`` for ``grid`` with ``params``."""
    spec = FILTERS[key]
    kw = {p["name"]: params.get(p["name"], p["default"]) for p in spec.params}
    if key in ("bell_lp", "bell_hp") and kw.get("minor") in (None, ""):
        kw["minor"] = default_minor_axis(grid.dx)
    return spec.factory(**kw)


def filter_grid(grid: Grid, key: str, padding: Padding = DEFAULT_PADDING, **params) -> Grid:
    """Apply registered filter ``key`` to ``grid``."""
    resp = build_response(key, grid, **params)
    z = apply_filter(grid.z, grid.dx, grid.dy, resp, padding)
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    return grid.copy(z=z, name=f"{base}_{key}")


def scaled_defaults(key: str, grid: Grid) -> dict:
    """Default parameters scaled to the grid's Nyquist frequency (Potensoft used nyq/2)."""
    nyq = 1.0 / (2.0 * grid.dx)
    out = {}
    for p in FILTERS[key].params:
        v = p["default"]
        if p["kind"] == "freq" and v is not None:
            v = v * nyq / 0.5   # defaults are written for nyq = 0.5 (dx = 1)
        if p["name"] == "width":
            v = nyq / 20.0      # Potensoft default degree = nyq/20
        if p["kind"] == "length":
            v = 5 * grid.dx
        out[p["name"]] = v
    return out
