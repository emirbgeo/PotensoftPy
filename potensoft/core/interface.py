"""Depth of a density interface from gravity, and the gravity of an interface.

Forward: Parker (1973).  Inversion: Oldenburg (1974), the rearrangement of
Parker's series iterated to a fixed point.  Neither is a port of an earlier
program; docs/INTERFACE_INVERSION.md lists what differs from 3DINVER.M
(Gomez-Ortiz and Agarwal, 2005) and from scripts derived from it.

Conventions
-----------
* Observations lie on the plane z = 0; z and depths are positive **down**.
* The interface lies at depth ``z0 + h(x, y)``; ``z0`` is its mean (reference)
  depth and ``h`` its relief, positive where the interface is deeper.
* ``drho`` is the density below the interface minus the density above it, in
  g/cm3 (0.4 for crust over mantle, 0.3 to 0.5 for sediments over basement).
  A positive anomaly then means a shallower interface.
* Gravity in mGal; lengths in the grid's unit (metres or kilometres, given by
  ``length_unit``); frequencies in cycles per grid unit, as in every other
  filter of PotensoftPy.

With h positive down the series alternates in sign:

    F[dg] = -2 pi G drho exp(-|k| z0) sum_{n>=1} (-1)^(n+1) |k|^(n-1) / n! F[h^n]

so the even terms change sign with respect to the form written for h positive
up.  Mixing the two conventions (h added to z0 as a depth, but all terms
positive) was shown to be wrong by Gao and Sun (2019); with it the second order
correction pulls every root and every high of the interface the wrong way.

The mean of the anomaly cannot be inverted: it is removed and attributed to
the reference depth, so the interface has the mean depth ``z0`` over the
(padded) grid.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy import fft as sfft

from .fft import DEFAULT_PADDING, Padding, pad_array, wavenumbers
from .grid import Grid

G_SI = 6.67430e-11          # CODATA 2018, m3 kg-1 s-2
LENGTH_UNITS = {"m": 1.0, "km": 1000.0}
# step factors tried in turn when the plain fixed point iteration diverges (strongly nonlinear relief)
RELAXATION_STEPS = (1.0, 0.5, 0.25)


# ----------------------------------------------------------------------------- helpers
def gravity_constant(drho: float, length_unit: str = "m") -> float:
    """2 pi G drho in mGal per grid length unit of relief (the Bouguer slab factor)."""
    if length_unit not in LENGTH_UNITS:
        raise ValueError(f"length_unit must be one of {tuple(LENGTH_UNITS)}")
    return 2 * np.pi * G_SI * drho * 1000.0 * LENGTH_UNITS[length_unit] * 1e5


def cosine_lowpass(f, f_pass: float, f_cut: float):
    """1 below ``f_pass``, 0 above ``f_cut``, a half cosine in between (f in cycles per unit)."""
    f = np.asarray(f, dtype=float)
    if not (f_cut > f_pass > 0):
        raise ValueError("The cut-off frequency must be above the full pass frequency, both above zero")
    t = np.clip((f - f_pass) / (f_cut - f_pass), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * t))


def _series(h, K, weight, start: int, tol: float, max_terms: int):
    """sum_{n=start..N} (-1)^(n+1) weight K^(n-1) / n! F[h^n], N set by convergence.

    The size of term n is S_n = max |weight K^(n-1)/n! F[h^n]| (Oldenburg, 1974);
    the sum stops when S_n < tol * S_1.  Returns (sum, last n, converged).
    """
    out = np.zeros(h.shape, dtype=complex)
    hn = h.copy()
    coef = np.ones_like(K)               # K^(n-1) / n!, built recursively
    s1 = None
    prev = np.inf
    rising = 0
    for n in range(1, max_terms + 1):
        if n > 1:
            hn = hn * h
            coef = coef * K / n
        term = (weight * coef) * sfft.fft2(hn)
        size = float(np.max(np.abs(term)))
        if not np.isfinite(size):
            return out, n, False
        if n == 1:
            s1 = size if size > 0 else 1.0
        if n >= start:
            out += term if n % 2 else -term
        if n >= start and size < tol * s1:
            return out, n, True
        rising = rising + 1 if size > prev else 0
        if rising >= 3 and size > s1:     # terms keep growing: the series diverges
            return out, n, False
        prev = size
    return out, max_terms, False


# ----------------------------------------------------------------------------- forward
def interface_gravity_array(h: np.ndarray, dx: float, dy: float, z0: float, drho: float,
                            length_unit: str = "m", series_tol: float = 1e-10, max_terms: int = 200):
    """Gravity (mGal) on z = 0 of relief ``h`` about depth ``z0`` (no padding: ``h`` is taken as periodic).

    Returns (gravity, terms used, converged).  The mean of the result is zero
    (the k = 0 term of a zero mean relief); a non zero mean relief adds the
    slab value -2 pi G drho mean(h).
    """
    h = np.asarray(h, dtype=float)
    if z0 <= 0:
        raise ValueError("The reference depth z0 must be positive (below the observation plane)")
    K = wavenumbers(h.shape, dx, dy)[2]
    c = gravity_constant(drho, length_unit)
    # Expand about the middle of the depth range, zr: there |relief| <= (dmax - dmin) / 2 < zr, so the terms,
    # which grow like exp(|k| (|relief| - zr)) before they cancel, stay bounded.  About z0 they overflow the
    # digits at short wavelengths once the interface is deeper than 2 z0.  The two expansions differ only by
    # the slab between z0 and zr, added back below.
    d = z0 + h
    dmin, dmax = float(d.min()), float(d.max())
    zr = 0.5 * (dmin + dmax) if dmin > 0 else z0
    s, n, ok = _series(d - zr, K, np.exp(-K * zr), 1, series_tol, max_terms)
    return -c * sfft.ifft2(s).real - c * (zr - z0), n, ok


def interface_gravity(depth: Grid, drho: float, z0: Optional[float] = None, length_unit: str = "m",
                      padding: Padding = DEFAULT_PADDING, series_tol: float = 1e-10, max_terms: int = 200):
    """Gravity anomaly (mGal) of an interface whose depth grid (positive down) is ``depth``.

    The anomaly is relative to a flat interface at ``z0`` (default: the mean
    depth).  Blank nodes are filled for the FFT and blanked again; outside the
    grid the relief is continued by ``padding``.  Returns (Grid, report text).
    """
    from .inpaint import fill as _fill
    filled, mask = _fill(depth.z, padding.blank_fill)
    if np.nanmin(filled) <= 0:
        raise ValueError("Every depth must be positive: the interface must lie below the observation plane")
    zmean = float(filled.mean())
    zref = zmean if z0 is None else float(z0)
    padded, (r0, c0) = pad_array(filled - zmean, padding)
    pm = float(padded.mean())
    # the series converges best about the mean depth of the periodic (padded) interface
    g, n, ok = interface_gravity_array(padded - pm, depth.dx, depth.dy, zmean + pm, drho, length_unit,
                                       series_tol, max_terms)
    out = g[r0:r0 + depth.ny, c0:c0 + depth.nx]
    # level: zero mean for a flat reference at the mean depth, plus the slab between that and z0
    out = out - out.mean() - gravity_constant(drho, length_unit) * (zmean - zref)
    h0 = filled - zref
    if mask.any():
        out = out.copy()
        out[mask] = np.nan
    base = depth.name.rsplit(".", 1)[0] if depth.name else "interface"
    grid = depth.copy(z=out, name=f"{base}_gravity", units="mGal")
    text = (f"Parker series: {n} terms, {'converged' if ok else 'NOT converged (relief too large for z0?)'}; "
            f"reference depth {zref:.6g}, relief {np.min(h0):.4g} to {np.max(h0):.4g}; "
            f"anomaly {np.nanmin(out):.4g} to {np.nanmax(out):.4g} mGal")
    return grid, text


# ----------------------------------------------------------------------------- inversion
@dataclass
class InterfaceResult:
    depth: Grid                   # z0 + h, positive down, grid length unit
    forward: Grid                 # gravity of the interface, data mean added back (mGal)
    filtered: Grid                # the anomaly that was inverted: band passed, mean added back (mGal)
    misfit: Grid                  # filtered - forward (mGal)
    z0: float
    drho: float
    f_pass: float
    f_cut: float
    iterations: int
    converged: bool
    history: np.ndarray           # RMS of T(h) - h per iteration, the change a full step would make (length unit)
    terms: List[int] = field(default_factory=list)   # series terms used in each iteration
    series_ok: bool = True
    warnings: List[str] = field(default_factory=list)
    relaxation: float = 1.0           # step factor of the iteration that produced the result
    total_iterations: int = 0         # including attempts abandoned because they diverged

    def report(self) -> str:
        d = self.depth.z[np.isfinite(self.depth.z)]
        m = self.misfit.z[np.isfinite(self.misfit.z)]
        f = self.filtered.z[np.isfinite(self.filtered.z)]
        amp = float(np.exp(2 * np.pi * self.z0 * self.f_cut))
        parts = [
            f"{'Converged' if self.converged else 'Stopped without converging'} after {self.iterations} "
            f"iterations (fixed point residual {self.history[-1]:.3g}); series up to {max(self.terms or [1])} terms",
            f"depth {d.min():.4g} to {d.max():.4g} (reference {self.z0:.4g})",
            f"band: full pass above wavelength {1 / self.f_pass:.4g}, cut below {1 / self.f_cut:.4g} "
            f"(downward continuation gain at the cut-off {amp:.3g})",
            (f"misfit RMS {np.sqrt(np.mean(m ** 2)):.3g} mGal of {np.std(f):.3g} mGal inverted" if m.size and f.size
             else "misfit not available"),
        ]
        if self.relaxation < 1:
            parts.insert(1, f"step {self.relaxation:g} (the plain iteration diverged; {self.total_iterations} "
                            f"iterations in all)")
        return "; ".join(parts) + ("".join(f". WARNING: {w}" for w in self.warnings) if self.warnings else "")


def invert_interface(grid: Grid, z0: float, drho: float, f_pass: float, f_cut: float, length_unit: str = "m",
                     padding: Padding = DEFAULT_PADDING, tol: Optional[float] = None, max_iter: int = 100,
                     series_tol: float = 1e-8, max_terms: int = 60) -> InterfaceResult:
    """Depth of the interface whose gravity anomaly (mGal) is ``grid`` (Oldenburg, 1974).

    Each iteration solves

        F[h] = H(k) [ -F[dg] exp(|k| z0) / (2 pi G drho) - sum_{n>=2} (-1)^(n+1) |k|^(n-1)/n! F[h^n] ]

    with the series summed until its terms fall below ``series_tol`` of the
    first (not one more term per iteration), and stops when a full update would
    change the depth by less than ``tol`` RMS over the data area (default
    1e-4 z0).  If the plain iteration diverges, which happens when the relief is
    large compared with z0, it is restarted from the linear solution with the
    step h <- h + omega (T(h) - h), omega = 0.5 and then 0.25: the solution, a
    fixed point T(h) = h, is the same.  H is a
    half cosine low pass from ``f_pass`` to ``f_cut`` (cycles per unit): the
    downward continuation exp(|k| z0) must not reach the short wavelengths.
    The data are padded (``padding``), not tapered to zero inside the grid.
    """
    if z0 <= 0:
        raise ValueError("The reference depth z0 must be positive (below the observation plane)")
    if drho == 0:
        raise ValueError("The density contrast must not be zero")
    from .inpaint import fill as _fill
    tol = 1e-4 * z0 if tol is None else float(tol)
    filled, mask = _fill(grid.z, padding.blank_fill)
    mean = float(filled.mean())
    padded, (r0, c0) = pad_array(filled - mean, padding)
    ny, nx = grid.shape
    blk = (slice(r0, r0 + ny), slice(c0, c0 + nx))
    K = wavenumbers(padded.shape, grid.dx, grid.dy)[2]
    H = cosine_lowpass(K / (2 * np.pi), f_pass, f_cut)
    band = H > 0
    Kb = np.where(band, K, 0.0)                       # the series is only needed where H > 0
    up = np.where(band, np.exp(np.where(band, K * z0, 0.0)), 0.0)
    c = gravity_constant(drho, length_unit)
    D = sfft.fft2(padded)
    D[0, 0] = 0.0               # the mean anomaly (of the padded grid) belongs to the reference depth z0
    base = H * (-D * up / c)

    h0 = sfft.ifft2(base).real            # linear solution, the start of every attempt

    def attempt(omega):
        """Fixed point iteration h <- h + omega (T(h) - h); T is the right hand side above.

        Convergence is judged on the fixed point residual RMS(T(h) - h) over the data area, so a step
        omega < 1 does not loosen the tolerance.  Returns h, residuals, terms, converged, diverged, series_ok."""
        h, hist, nterms, ok_all = h0, [], [], True
        best = (np.inf, h0)
        for _ in range(int(max_iter)):
            with np.errstate(over="ignore", invalid="ignore"):
                S, n, ok = _series(h, Kb, 1.0, 2, series_tol, max_terms)
                T = sfft.ifft2(base - H * S).real
                res = float(np.sqrt(np.mean((T[blk] - h[blk]) ** 2)))
            ok_all &= ok
            if not (np.isfinite(res) and np.all(np.isfinite(T))) or np.max(np.abs(T[blk])) > 50 * z0:
                return best[1], hist, nterms, False, True, ok_all
            hist.append(res)
            nterms.append(n)
            if res < best[0]:
                best = (res, h)
            if res < tol:
                return T, hist, nterms, True, False, ok_all
            if len(hist) >= 4 and hist[-1] > hist[-2] > hist[-3] > hist[-4]:
                return best[1], hist, nterms, False, True, ok_all
            h = h + omega * (T - h)
        return best[1], hist, nterms, False, False, ok_all

    warn, total = [], 0
    for omega in RELAXATION_STEPS:
        h, history, terms, converged, diverged, series_ok = attempt(omega)
        total += len(terms)
        if not diverged:
            break
    if diverged:
        warn.append("the iteration diverged even with a step of %g: lower the cut-off frequency, or check the units "
                    "of the anomaly (mGal), z0 and the density contrast" % omega)
    if not series_ok:
        warn.append("Parker's series did not converge in some iterations: the relief is large compared with z0 "
                    "at the wavelengths passed")
    if not history:
        history = [np.nan]

    # forward gravity of the solution on the same padded grid, all wavenumbers
    with np.errstate(over="ignore", invalid="ignore"):
        # all wavenumbers: near the surface the terms fall like (|h| / z0)^n, so allow many
        g, nf, okf = interface_gravity_array(h, grid.dx, grid.dy, z0, drho, length_unit, max_terms=200)
    if not okf or not np.all(np.isfinite(g)):
        warn.append("the forward series of the result did not converge")
    filt = sfft.ifft2(H * D).real

    depth = z0 + h[blk]
    if np.nanmin(depth) <= 0:
        warn.append("the interface reaches the observation plane: z0 is too small for this anomaly and "
                    "contrast")
    if 1.0 / f_cut > max(grid.xmax - grid.xmin, grid.ymax - grid.ymin):
        warn.append("the cut-off wavelength is longer than the grid: almost nothing is inverted")
    fwd = g[blk] + mean
    fil = filt[blk] + mean
    mis = fil - fwd
    outs = []
    for z in (depth, fwd, fil, mis):
        z = np.array(z, dtype=float)
        if mask.any():
            z[mask] = np.nan
        outs.append(z)
    base_name = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    return InterfaceResult(
        depth=grid.copy(z=outs[0], name=f"{base_name}_interface_depth", units=length_unit),
        forward=grid.copy(z=outs[1], name=f"{base_name}_interface_forward", units="mGal"),
        filtered=grid.copy(z=outs[2], name=f"{base_name}_interface_inverted_anomaly", units="mGal"),
        misfit=grid.copy(z=outs[3], name=f"{base_name}_interface_misfit", units="mGal"),
        z0=float(z0), drho=float(drho), f_pass=float(f_pass), f_cut=float(f_cut),
        iterations=len(terms), converged=converged, history=np.asarray(history, dtype=float),
        terms=terms, series_ok=series_ok, warnings=warn, relaxation=float(omega), total_iterations=total)


# ----------------------------------------------------------------------------- defaults
def suggest_parameters(grid: Grid, gain_at_cut: float = 5.0) -> dict:
    """Starting values for the dialog: z0, f_pass, f_cut and tol, in the grid's units.

    z0 is the Spector and Grant depth of the lowest wavenumbers of the radial
    spectrum (a statistical depth to the deepest sources, a starting value
    only).  The cut-off is where the downward continuation exp(2 pi f z0)
    reaches ``gain_at_cut`` (5: wavelength 3.9 z0); full pass ends at 0.6 of it
    (wavelength 6.5 z0).  A higher gain resolves more but tends to make the
    iteration diverge on real data with large relief.
    """
    from .spectrum import depth_from_slope, radial_spectrum
    extent = max(grid.xmax - grid.xmin, grid.ymax - grid.ymin)
    step = max(grid.dx, grid.dy)
    z0 = np.nan
    try:
        f, P = radial_spectrum(grid)
        keep = (f > 0) & (P > 0)
        f, P = f[keep], P[keep]
        nlow = max(4, f.size // 6)
        if f.size >= 4:
            z0 = depth_from_slope(f[:nlow], np.log(P[:nlow]))[0]
    except Exception:       # a degenerate grid: fall back below
        pass
    if not np.isfinite(z0) or z0 <= 0:
        z0 = extent / 10
    z0 = float(np.clip(z0, 2 * step, extent / 2))
    z0 = float(f"{z0:.2g}")
    f_cut = np.log(gain_at_cut) / (2 * np.pi * z0)
    f_cut = min(f_cut, 0.5 / (2 * step))          # at most half the Nyquist frequency
    f_pass = 0.6 * f_cut
    return dict(z0=z0, f_pass=float(f"{f_pass:.3g}"), f_cut=float(f"{f_cut:.3g}"), tol=float(f"{1e-4 * z0:.2g}"))
