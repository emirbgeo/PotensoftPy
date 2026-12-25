"""Potential field transformations (Potensoft menu "Gravity & Magnetic Tools" and "Derivatives").

All functions take a :class:`~potensoft.core.grid.Grid` and return a new Grid.
Conventions: x = east (axis 1), y = north (axis 0), z positive **down**.
Inclination is positive downward, declination clockwise from north (degrees).

MATLAB counterparts: upward_continuation.m, downward_continuation.m, cont.m,
dzder.m, dz_derivative.m, dz_vert.m, vert_integration.m, dx_derivative.m,
dy_derivative.m, RTP.m, reduction_pole.m, RTE.m, reduction_equator.m,
pseudo_gravity.m, pse_grav.m, pseudo_magnetic.m, pse_mag.m,
transformation_*_to_*.m, TMI_Trans.m, gravity_earth_filter.m, grav_earth.m.
"""
from __future__ import annotations

import warnings
from typing import Optional

import numpy as np

from .fft import DEFAULT_PADDING, DIRECTION_PADDING, Padding, apply_filter
from .grid import Grid
from .trend import remove_trend

G_CGS = 6.674e-8      # cm^3 g^-1 s^-2 (Potensoft used 6.670e-8)


# ============================================================================ helpers
def direction_theta(inc_deg: float, dec_deg: float):
    """Return a function giving Theta(k) = sin I + i cos I (cos D ky + sin D kx) / |k|.

    Theta is the Fourier operator of a directional derivative divided by |k|
    (Blakely, 1995).  ky is the north wavenumber, kx the east wavenumber.
    """
    I = np.radians(inc_deg)
    D = np.radians(dec_deg)
    cn, ce, cz = np.cos(I) * np.cos(D), np.cos(I) * np.sin(D), np.sin(I)

    def theta(KX, KY, K):
        with np.errstate(divide="ignore", invalid="ignore"):
            return cz + 1j * (cn * KY + ce * KX) / K
    return theta


# The direction factor has its smallest magnitude, |sin I|, for wavenumbers perpendicular to the declination, so an
# operator that divides by it amplifies those wavenumbers by up to 1 / |sin I|, and the reduction to the pole, which
# divides by the factors of the field and of the magnetisation, by up to 1 / |sin I_f sin I_m|: 4 at 30 degrees, 15 at
# 15 degrees, 132 at 5 degrees, without limit at the equator, where the field at the pole cannot be recovered.
GAIN_WARN = 10.0        # reduction to the pole of induced sources: |I| below 18.4 degrees
GAIN_REFUSE = 1000.0    # the same: |I| below 1.8 degrees


class LowInclinationWarning(UserWarning):
    """An operator that divides by the direction factor amplifies some wavenumbers strongly."""


def direction_gain(*inclinations: float) -> float:
    """Largest gain of an operator that divides by the direction factors of these inclinations (degrees)."""
    d = 1.0
    for inc in inclinations:
        d *= abs(np.sin(np.radians(inc)))
    return float("inf") if d < 1e-300 else float(1.0 / d)


def low_inclination_message(what: str, *inclinations: float) -> str:
    """The warning for these inclinations; '' where the gain is moderate."""
    g = direction_gain(*inclinations)
    if g <= GAIN_WARN:
        return ""
    return (f"{what} at this low inclination multiplies wavenumbers perpendicular to the declination by up to {g:.0f}: "
            "noise and edge effects appear as streaks along the declination. Low pass filter the grid first, or use "
            "the reduction to the equator, which is stable here.")


def _check_direction_gain(what: str, *inclinations: float) -> None:
    g = direction_gain(*inclinations)
    if g > GAIN_REFUSE:
        size = "without limit" if g > 1e9 else f"by up to {g:.0f}"
        raise ValueError(f"{what} is not possible this close to the magnetic equator: it would amplify wavenumbers "
                         f"perpendicular to the declination {size}. Use the reduction to the equator instead.")
    msg = low_inclination_message(what, *inclinations)
    if msg:
        warnings.warn(msg, LowInclinationWarning, stacklevel=3)


def _maybe_detrend(grid: Grid, detrend: bool) -> np.ndarray:
    if detrend:
        return remove_trend(grid, 1)[0].z
    return grid.z


def _out(grid: Grid, z: np.ndarray, suffix: str) -> Grid:
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    return grid.copy(z=z, name=f"{base}_{suffix}")


# ============================================================================ continuation
def upward_continuation(grid: Grid, height: float, padding: Padding = DEFAULT_PADDING) -> Grid:
    """Continue the field upward by ``height`` (> 0) length units."""
    if height < 0:
        raise ValueError("height must be >= 0 (use downward_continuation for negative values)")
    z = apply_filter(grid.z, grid.dx, grid.dy, lambda KX, KY, K: np.exp(-K * height), padding)
    return _out(grid, z, f"up{height:g}")


def downward_continuation(grid: Grid, depth: float, padding: Padding = DEFAULT_PADDING,
                          regularization: float = 0.0) -> Grid:
    """Continue the field downward by ``depth`` (> 0) length units.

    Downward continuation amplifies noise exponentially.  ``regularization``
    (alpha >= 0) applies the Tikhonov-type stabiliser
    ``H = e^{kh} / (1 + alpha k^2 e^{kh})``; alpha = 0 is the plain operator
    used by Potensoft.
    """
    if depth < 0:
        raise ValueError("depth must be >= 0")
    alpha = float(regularization)

    def resp(KX, KY, K):
        e = np.exp(K * depth)
        return e / (1.0 + alpha * K ** 2 * e) if alpha > 0 else e
    z = apply_filter(grid.z, grid.dx, grid.dy, resp, padding)
    return _out(grid, z, f"down{depth:g}")


def continuation(grid: Grid, distance: float, padding: Padding = DEFAULT_PADDING,
                 regularization: float = 0.0) -> Grid:
    """Potensoft convention (cont.m): negative distance = upward, positive = downward."""
    if distance <= 0:
        return upward_continuation(grid, -distance, padding)
    return downward_continuation(grid, distance, padding, regularization)


# ============================================================================ derivatives
def derivative_x(grid: Grid, order: int = 1, method: str = "fd", detrend: bool = False,
                 padding: Padding = DEFAULT_PADDING) -> Grid:
    """Derivative along x (east). ``method`` 'fd' (central differences, as Potensoft) or 'fft'."""
    z = _maybe_detrend(grid, detrend)
    if method == "fft":
        out = apply_filter(z, grid.dx, grid.dy, lambda KX, KY, K: (1j * KX) ** order, padding)
    else:
        out = z
        for _ in range(int(order)):
            out = np.gradient(out, grid.dx, axis=1)
    return _out(grid, out, f"dx{order}")


def derivative_y(grid: Grid, order: int = 1, method: str = "fd", detrend: bool = False,
                 padding: Padding = DEFAULT_PADDING) -> Grid:
    """Derivative along y (north). ``method`` 'fd' or 'fft'."""
    z = _maybe_detrend(grid, detrend)
    if method == "fft":
        out = apply_filter(z, grid.dx, grid.dy, lambda KX, KY, K: (1j * KY) ** order, padding)
    else:
        out = z
        for _ in range(int(order)):
            out = np.gradient(out, grid.dy, axis=0)
    return _out(grid, out, f"dy{order}")


def derivative_z(grid: Grid, order: float = 1, detrend: bool = False,
                 padding: Padding = DEFAULT_PADDING) -> Grid:
    """Vertical derivative of order ``order`` (may be fractional), z positive down: |k|^n."""
    if order <= 0:
        raise ValueError("order must be > 0")
    z = _maybe_detrend(grid, detrend)
    out = apply_filter(z, grid.dx, grid.dy, lambda KX, KY, K: K ** order, padding, keep_mean=False)
    return _out(grid, out, f"dz{order:g}")


def vertical_integration(grid: Grid, order: float = 1, detrend: bool = False,
                         padding: Padding = DEFAULT_PADDING) -> Grid:
    """Vertical integral of order ``order``: |k|^-n (the zero wavenumber is set to 0)."""
    if order <= 0:
        raise ValueError("order must be > 0")
    z = _maybe_detrend(grid, detrend)

    def resp(KX, KY, K):
        with np.errstate(divide="ignore"):
            H = np.where(K > 0, K ** (-float(order)), 0.0)
        return H
    out = apply_filter(z, grid.dx, grid.dy, resp, padding, keep_mean=False)
    return _out(grid, out, f"vi{order:g}")


def horizontal_gradient(grid: Grid, detrend: bool = False, method: str = "fd",
                        padding: Padding = DEFAULT_PADDING):
    """Return (d/dx, d/dy) grids."""
    gx = derivative_x(grid, 1, method, detrend, padding)
    gy = derivative_y(grid, 1, method, detrend, padding)
    return gx, gy


# ============================================================================ magnetic reductions
def reduction_to_pole(grid: Grid, inc: float, dec: float,
                      mag_inc: Optional[float] = None, mag_dec: Optional[float] = None,
                      detrend: bool = True, padding: Padding = DIRECTION_PADDING) -> Grid:
    """Reduce total-field anomaly to the pole: H = 1 / (Theta_m Theta_f).

    ``mag_inc``/``mag_dec`` default to the field direction (induced magnetisation,
    as in Potensoft).  Potensoft removed a first-order trend first; ``detrend``
    keeps that behaviour by default.  The mean of the result is undefined and set
    to zero.

    Near the magnetic equator the operator is unstable: it warns
    (:class:`LowInclinationWarning`) when its largest gain exceeds ``GAIN_WARN``
    and raises ValueError when it exceeds ``GAIN_REFUSE``.
    """
    _check_direction_gain("Reduction to the pole", inc, inc if mag_inc is None else mag_inc)
    tf = direction_theta(inc, dec)
    tm = direction_theta(inc if mag_inc is None else mag_inc, dec if mag_dec is None else mag_dec)
    z = _maybe_detrend(grid, detrend)
    out = apply_filter(z, grid.dx, grid.dy, lambda KX, KY, K: 1.0 / (tf(KX, KY, K) * tm(KX, KY, K)),
                       padding, keep_mean=False)
    return _out(grid, out, "rtp")


def reduction_to_equator(grid: Grid, inc: float, dec: float,
                         mag_inc: Optional[float] = None, mag_dec: Optional[float] = None,
                         detrend: bool = False, padding: Padding = DIRECTION_PADDING) -> Grid:
    """Reduce to the magnetic equator (inclination 0, same declinations).

    H = Theta_f0 Theta_m0 / (Theta_f Theta_m), never larger than one, so it is
    stable at every inclination.  A direction that is already horizontal has the
    factor 1; dividing its two factors would give 0/0 along the line of
    wavenumbers perpendicular to the declination.  When both directions are
    horizontal the grid comes back unchanged, mean included; otherwise the mean of
    the result is undefined and set to zero.  (The MATLAB RTE.m lacked the minus
    sign of (i)^2 and returned -data at the equator.)
    """
    mi = inc if mag_inc is None else mag_inc
    md = dec if mag_dec is None else mag_dec
    turned = [(direction_theta(0.0, d), direction_theta(i, d)) for i, d in ((inc, dec), (mi, md))
              if abs(np.sin(np.radians(i))) > 1e-12]
    z = _maybe_detrend(grid, detrend)

    def resp(KX, KY, K):
        H = np.ones_like(K, dtype=complex)
        for t0, t in turned:
            H = H * t0(KX, KY, K) / t(KX, KY, K)
        return H
    out = apply_filter(z, grid.dx, grid.dy, resp, padding, keep_mean=not turned)
    return _out(grid, out, "rte")


def pseudo_gravity(grid: Grid, inc: float, dec: float, density: float, magnetization: float,
                   mag_inc: Optional[float] = None, mag_dec: Optional[float] = None,
                   detrend: bool = True, padding: Padding = DIRECTION_PADDING) -> Grid:
    """Pseudo-gravity from a total-field anomaly (Poisson's relation, Baranov 1957).

    Units as in Potensoft: grid in nT with lengths in metres, ``density`` in g/cm3,
    ``magnetization`` in emu/cm3 (= "gauss"; 1 emu/cm3 = 1000 A/m).
    Result in mGal:  g = (G rho / J) * vertical_integral(RTP(T)).
    Unstable near the magnetic equator, as :func:`reduction_to_pole`.
    """
    if density <= 0 or magnetization <= 0:
        raise ValueError("density and magnetization must be positive")
    _check_direction_gain("Pseudo gravity", inc, inc if mag_inc is None else mag_inc)
    tf = direction_theta(inc, dec)
    tm = direction_theta(inc if mag_inc is None else mag_inc, dec if mag_dec is None else mag_dec)
    z = _maybe_detrend(grid, detrend)

    def resp(KX, KY, K):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(K > 0, 1.0 / (tf(KX, KY, K) * tm(KX, KY, K) * K), 0.0)
    out = apply_filter(z, grid.dx, grid.dy, resp, padding, keep_mean=False)
    out = out * (G_CGS * density / magnetization)
    return _out(grid, out, "pseudograv")


def pseudo_magnetic(grid: Grid, inc: float, dec: float, density: float, magnetization: float,
                    mag_inc: Optional[float] = None, mag_dec: Optional[float] = None,
                    detrend: bool = True, padding: Padding = DEFAULT_PADDING) -> Grid:
    """Pseudo-magnetic (total field, nT) from gravity in mGal (inverse of :func:`pseudo_gravity`)."""
    if density <= 0 or magnetization <= 0:
        raise ValueError("density and magnetization must be positive")
    tf = direction_theta(inc, dec)
    tm = direction_theta(inc if mag_inc is None else mag_inc, dec if mag_dec is None else mag_dec)
    z = _maybe_detrend(grid, detrend)
    resp = lambda KX, KY, K: tf(KX, KY, K) * tm(KX, KY, K) * K
    out = apply_filter(z, grid.dx, grid.dy, resp, padding, keep_mean=False)
    out = out * (magnetization / (G_CGS * density))
    return _out(grid, out, "pseudomag")


# ============================================================================ components
COMPONENTS = ("X", "Y", "Z", "T")
COMPONENT_LABELS = {"X": "X (north)", "Y": "Y (east)", "Z": "Z (vertical, down)", "T": "T (total field)"}


def _component_factor(comp: str, inc: float, dec: float):
    """Fourier factor R_c such that component c = R_c * Z."""
    comp = comp.upper()
    if comp == "Z":
        return lambda KX, KY, K: np.ones_like(K, dtype=complex)
    if comp == "X":
        return lambda KX, KY, K: 1j * KY / K
    if comp == "Y":
        return lambda KX, KY, K: 1j * KX / K
    if comp == "T":
        return direction_theta(inc, dec)
    raise ValueError(f"Unknown component {comp!r}; use one of {COMPONENTS}")


def component_transform(grid: Grid, source: str, target: str, inc: float = 90.0, dec: float = 0.0,
                        detrend: bool = True, padding: Padding = DIRECTION_PADDING) -> Grid:
    """Convert between magnetic field components X, Y, Z and the total field anomaly T.

    Replaces the twelve ``transformation_*_to_*.m`` routines (which discarded the
    phase of the operator with abs() and lost the sign of the wavenumbers).
    Conversions *from* X or Y are undefined where the respective wavenumber is
    zero; those spectral lines are set to zero.  Conversions from T divide by the
    direction factor of the field and are unstable near the magnetic equator.
    """
    source, target = source.upper(), target.upper()
    if source == target:
        return grid.copy(name=grid.name)
    if source == "T":
        _check_direction_gain("A conversion from the total field", inc)
    rs = _component_factor(source, inc, dec)
    rt = _component_factor(target, inc, dec)
    z = _maybe_detrend(grid, detrend)

    def resp(KX, KY, K):
        with np.errstate(divide="ignore", invalid="ignore"):
            H = rt(KX, KY, K) / rs(KX, KY, K)
        return np.where(np.isfinite(H), H, 0.0)
    out = apply_filter(z, grid.dx, grid.dy, resp, padding, keep_mean=False)
    return _out(grid, out, f"{source}to{target}")


# ============================================================================ layer filter
def layer_filter(grid: Grid, z_top: float, z_bottom: float, normalize: bool = True,
                 detrend: bool = True, padding: Padding = DEFAULT_PADDING) -> Grid:
    """'Earth gravity filter' (grav_earth.m): response of a horizontal layer.

    H(k) = (exp(-k z1) - exp(-k z2)) / k.  With ``normalize`` the response is
    divided by (z2 - z1) so that H(0) = 1, giving a depth-band filter in data
    units.  Without it the factor 2*pi*G (SI) is applied exactly as in the
    MATLAB code, i.e. the input is treated as a surface density distribution.
    """
    if z_top < 0 or z_bottom <= z_top:
        raise ValueError("require 0 <= z_top < z_bottom")
    z1, z2 = float(z_top), float(z_bottom)

    def resp(KX, KY, K):
        with np.errstate(divide="ignore", invalid="ignore"):
            H = np.where(K > 0, (np.exp(-K * z1) - np.exp(-K * z2)) / K, z2 - z1)
        if normalize:
            return H / (z2 - z1)
        return 2 * np.pi * 6.674e-11 * H
    z = _maybe_detrend(grid, detrend)
    out = apply_filter(z, grid.dx, grid.dy, resp, padding)
    return _out(grid, out, "layer")
