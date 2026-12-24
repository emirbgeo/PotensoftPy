"""Profile operations, equivalent layer, continuation and 2-D Euler.

Every operation returns new values and leaves the choice of replacing the
observed data to the caller; ``SurveyLine.return_to_original`` undoes all.

* simple free-air and Bouguer reduction  G + 0.3086 h - 0.04193 rho h
  (the slab term is 2 pi G rho h in mGal for h in m and rho in g/cm3)
* subtract median, a value, or a moving background (mean of the moving
  median and the moving mean)
* smoothing by a local quadratic fit with Gaussian weights
* spike removal (median and MAD in a moving window)
* equivalent sources under the stations (line masses for gravity, line
  dipoles along the field for magnetics), from which the field is computed
  at other heights (upward continuation, reduction to a common level), its
  horizontal and vertical derivatives and the reduction to the pole
* downward continuation pseudo-sections (field or vertical derivative)
* 2-D Euler deconvolution, (x - x0) dT/dx + (z - z0) dT/dz = N (B - T),
  solved in moving windows (Thompson, 1982)

Reference
Thompson, D. T. (1982). EULDPH: A new technique for making computer-assisted
depth estimates from magnetic data. Geophysics 47(1), 31-37.
https://doi.org/10.1190/1.1441278
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .forward import field_direction


# ============================================================================ simple operations
def free_air_bouguer(gravity, elevation, density=2.67):
    """Simple free-air plus Bouguer slab reduction (mGal), density in g/cm3 (values above 50 taken as kg/m3)."""
    rho = density / 1000.0 if density > 50 else density
    h = np.asarray(elevation, float)
    return np.asarray(gravity, float) + 0.3086 * h - 0.04193 * rho * h


def subtract_median(values):
    v = np.asarray(values, float)
    return v - np.nanmedian(v), float(np.nanmedian(v))


def moving_background(values, half_width: int = 10):
    v = np.asarray(values, float)
    n = v.size
    k = int(np.clip(half_width, 1, max(n // 3, 1)))
    out = np.empty(n)
    for i in range(n):
        w = v[max(0, i - k):min(n, i + k + 1)]
        w = w[np.isfinite(w)]
        out[i] = 0.5 * (np.median(w) + np.mean(w)) if w.size else np.nan
    return out


def smooth_local_quadratic(s, values, radius: float):
    """Local quadratic fit with Gaussian weights exp(-d^2 / 2 sigma^2), sigma = R/2, neighbours within 1.5 R."""
    s = np.asarray(s, float)
    v = np.asarray(values, float)
    out = v.copy()
    sig = radius / 2.0
    for i in range(s.size):
        d = s - s[i]
        m = (np.abs(d) <= 1.5 * radius) & np.isfinite(v)
        if m.sum() == 0:
            continue
        w = np.exp(-d[m] ** 2 / (2 * sig * sig))
        for deg in (2, 1, 0):
            if m.sum() > deg + 1 or deg == 0:
                X = np.vander(d[m], deg + 1, increasing=True)
                sw = np.sqrt(w)
                coef, *_ = np.linalg.lstsq(X * sw[:, None], v[m] * sw, rcond=None)
                out[i] = coef[0]
                break
    return out


def despike(values, half_width: int = 3, k: float = 3.0):
    """Replace values further than k robust standard deviations from the moving median."""
    v = np.asarray(values, float)
    out = v.copy()
    n = v.size
    flagged = np.zeros(n, bool)
    for i in range(n):
        w = v[max(0, i - half_width):min(n, i + half_width + 1)]
        w = w[np.isfinite(w)]
        if w.size < 3:
            continue
        med = np.median(w)
        mad = 1.4826 * np.median(np.abs(w - med))
        if mad > 0 and abs(v[i] - med) > k * mad:
            out[i] = med
            flagged[i] = True
    return out, flagged


# ============================================================================ equivalent sources
@dataclass
class EquivalentLayer:
    xs: np.ndarray        # source x
    zs: np.ndarray        # source z (down)
    q: np.ndarray         # strengths
    kind: str
    fx: float = 0.0       # field direction in the profile frame (magnetics)
    fz: float = 1.0
    misfit_rms: float = 0.0

    def _kernel(self, x, z, mx=None, mz=None, fx=None, fz=None):
        X = self.xs[None, :] - np.asarray(x, float)[:, None]
        Z = self.zs[None, :] - np.asarray(z, float)[:, None]
        r2 = X * X + Z * Z
        if self.kind == "grav":
            return Z / r2
        mx = self.fx if mx is None else mx
        mz = self.fz if mz is None else mz
        fx = self.fx if fx is None else fx
        fz = self.fz if fz is None else fz
        r = np.sqrt(r2)
        ux, uz = -X / r, -Z / r          # unit vector from source to station
        mr = mx * ux + mz * uz
        fr = fx * ux + fz * uz
        return (2.0 * mr * fr - (mx * fx + mz * fz)) / r2

    def field(self, x, z):
        return self._kernel(x, z) @ self.q

    def derivative(self, x, z, axis="x", h=None):
        x = np.asarray(x, float)
        z = np.asarray(z, float)
        h = h or 1e-3 * max(np.median(np.diff(np.sort(self.xs))), 1.0)
        if axis == "x":
            return (self.field(x + h, z) - self.field(x - h, z)) / (2 * h)
        return (self.field(x, z + h) - self.field(x, z - h)) / (2 * h)

    def rtp(self, x, z):
        """Field of the same sources magnetised and measured vertically (reduction to the pole)."""
        return self._kernel(x, z, 0.0, 1.0, 0.0, 1.0) @ self.q


def equivalent_layer(line, kind, depth=None, values=None, damping=1e-6, extra=20, growth=1.2):
    """Sources at ``depth`` (default three station spacings) below every station, plus ``extra``
    sources beyond each end with spacing growing by ``growth``."""
    s = np.asarray(line.s, float)
    v = np.asarray(line.values(kind) if values is None else values, float)
    ok = np.isfinite(v)
    from .model import station_coords
    zobs = station_coords(line, kind)[1]
    dx = line.spacing
    depth = 3 * dx if depth is None else depth
    xs = list(s)
    zs = list(zobs + depth)
    step, xl, xr = dx, s.min(), s.max()
    for _ in range(int(extra)):
        step *= growth
        xl -= step
        xr += step
        xs = [xl] + xs + [xr]
        zs = [zobs[np.argmin(s)] + depth] + zs + [zobs[np.argmax(s)] + depth]
    xs, zs = np.array(xs), np.array(zs)
    if kind == "mag":
        fx, fz = field_direction(line.obs.inclination, line.obs.declination, line.azimuth)
    else:
        fx, fz = 0.0, 1.0
    el = EquivalentLayer(xs, zs, np.zeros(xs.size), kind, fx, fz)
    K = el._kernel(s[ok], zobs[ok])
    scale = np.linalg.norm(K, 2)
    A = np.vstack([K / scale, np.sqrt(damping) * np.eye(xs.size)])
    b = np.concatenate([v[ok], np.zeros(xs.size)])
    q = np.linalg.lstsq(A, b, rcond=None)[0] / scale
    el.q = q
    el.misfit_rms = float(np.sqrt(np.mean((K @ q - v[ok]) ** 2)))
    return el


def reduce_to_level(line, kind, level_elevation: float, depth=None):
    """Field continued to a flat level."""
    el = equivalent_layer(line, kind, depth)
    z = np.full(len(line), -float(level_elevation))
    return el.field(line.s, z), el


def _zobs(line, kind):
    from .model import station_coords
    return station_coords(line, kind)[1]


def horizontal_derivative(line, kind, depth=None):
    el = equivalent_layer(line, kind, depth)
    return el.derivative(line.s, _zobs(line, kind), "x"), el


def vertical_derivative(line, kind, depth=None):
    """d/dz with z down (positive above a dense or magnetised source at the pole)."""
    el = equivalent_layer(line, kind, depth)
    return el.derivative(line.s, _zobs(line, kind), "z"), el


def reduce_to_pole(line, depth=None):
    el = equivalent_layer(line, "mag", depth)
    return el.rtp(line.s, _zobs(line, "mag")), el


# ============================================================================ FFT tools on a resampled profile
def _uniform(line, values):
    s = np.asarray(line.s, float)
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    dx = line.spacing
    n = int(round((s.max() - s.min()) / dx)) + 1
    su = np.linspace(s.min(), s.max(), max(n, 8))
    vu = np.interp(su, s[ok], v[ok])
    return su, vu


def _spectrum(vu, pad_factor=2):
    """Spectrum of a profile after removing the end-to-end trend and padding with a tapered odd
    reflection (continuous value and slope at both ends)."""
    n = vu.size
    npad = int(2 ** np.ceil(np.log2(n * pad_factor)))
    trend = np.linspace(vu[0], vu[-1], n)
    r = vu - trend
    left = (npad - n) // 2
    right = npad - n - left

    def odd(m, side):
        if m == 0:
            return np.zeros(0)
        src = r[1:m + 1] if side == "left" else r[::-1][1:m + 1]
        seg = np.zeros(m)
        seg[:src.size] = -src
        ramp = 0.5 * (1 - np.cos(np.pi * np.arange(m, 0, -1) / (m + 1)))   # 1 next to the data, 0 far away
        seg = seg * ramp
        return seg[::-1] if side == "left" else seg
    padded = np.concatenate([odd(left, "left"), r, odd(right, "right")])
    return np.fft.rfft(padded), npad, left, trend


def downward_pseudosection(line, kind, depths, normed=False, max_gain=100.0):
    """Field (or its vertical derivative, ``normed``) continued downward to each depth below the
    mean station level.  Wavenumbers whose amplification would exceed ``max_gain`` are tapered
    off with a cosine roll-off (a stability choice).
    Returns (s, depths, section) with section[i] the values at depths[i]; every row of a
    normed section is divided by its largest absolute value."""
    v = line.values(kind)
    su, vu = _uniform(line, v)
    F, npad, left, trend = _spectrum(vu)
    dx = su[1] - su[0]
    k = 2 * np.pi * np.fft.rfftfreq(npad, dx)
    rows = []
    for zd in depths:
        gain = np.exp(k * zd)
        kc = np.log(max_gain) / max(zd, 1e-9)
        roll = np.where(k <= 0.7 * kc, 1.0, np.where(k >= kc, 0.0,
                        0.5 * (1 + np.cos(np.pi * (k - 0.7 * kc) / (0.3 * kc)))))
        H = gain * roll
        if normed:
            H = H * k
        out = np.fft.irfft(F * H, npad)[left:left + su.size]
        if not normed:
            out = out + trend
        if normed:
            m = np.max(np.abs(out))
            out = out / m if m > 0 else out
        rows.append(out)
    return su, np.asarray(depths, float), np.array(rows)


def profile_derivatives(line, values):
    """dT/dx and dT/dz (z down) of a profile by FFT on an evenly resampled copy, mapped back."""
    su, vu = _uniform(line, values)
    F, npad, left, trend = _spectrum(vu)
    dx = su[1] - su[0]
    k = 2 * np.pi * np.fft.rfftfreq(npad, dx)
    tx = np.fft.irfft(F * 1j * k, npad)[left:left + su.size] + (vu[-1] - vu[0]) / max(su[-1] - su[0], 1e-300)
    tz = np.fft.irfft(F * k, npad)[left:left + su.size]
    return su, vu, tx, tz


@dataclass
class Euler2DSolutions:
    x0: np.ndarray
    z0: np.ndarray        # depth (z down, same datum as the stations)
    index: np.ndarray
    background: np.ndarray
    error: np.ndarray     # relative standard error of z0, percent
    window: np.ndarray


def euler_2d(line, kind, index: Optional[float] = 1.0, window: Optional[float] = None, auto_window=False,
             max_error: float = 15.0, indices=(0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)) -> Euler2DSolutions:
    """2-D Euler deconvolution in moving windows; ``index=None`` fits the structural index too
    (the index with the smallest residual among ``indices``)."""
    su, vu, tx, tz = profile_derivatives(line, line.values(kind))
    dx = su[1] - su[0]
    order = np.argsort(line.s)
    zo = np.interp(su, line.s[order], _zobs(line, kind)[order])
    W = window or 10 * line.spacing
    out = []

    def solve(sl, N):
        x, z, T, Tx, Tz = su[sl], zo[sl], vu[sl], tx[sl], tz[sl]
        A = np.c_[Tx, Tz, (N if N > 0 else 1.0) * np.ones_like(T)]
        b = x * Tx + z * Tz + N * T
        sol, res, rank, _ = np.linalg.lstsq(A, b, rcond=None)
        if rank < 3:
            return None
        r = b - A @ sol
        dof = max(len(b) - 3, 1)
        s2 = (r @ r) / dof
        try:
            cov = s2 * np.linalg.inv(A.T @ A)
        except np.linalg.LinAlgError:
            return None
        err = 100 * np.sqrt(max(cov[1, 1], 0)) / max(abs(sol[1] - z.mean()), 1e-9)
        return sol[0], sol[1], N, sol[2], err, float(r @ r) / max(np.sum(b * b), 1e-300)
    half0 = max(int(round(W / dx / 2)), 2)
    for i in range(su.size):
        best = None
        sizes = [half0]
        if auto_window:
            hs = float(half0)
            while len(sizes) < 20 and hs < 4 * half0:
                hs *= 1.1
                if int(round(hs)) != sizes[-1]:
                    sizes.append(int(round(hs)))
        for hw in sizes:
            sl = slice(max(0, i - hw), min(su.size, i + hw + 1))
            if sl.stop - sl.start < 5:
                continue
            for N in ([index] if index is not None else indices):
                r = solve(sl, N)
                if r is None:
                    continue
                key = r[5] if index is None else r[4]
                if best is None or key < best[0]:
                    best = (key, r, (sl.stop - sl.start) * dx)
        if best is None:
            continue
        x0, z0, N, B, err, _ = best[1]
        if err <= max_error and su.min() - W <= x0 <= su.max() + W and z0 > zo.min() - 1e-6:
            out.append((x0, z0, N, B, err, best[2]))
    if not out:
        return Euler2DSolutions(*(np.zeros(0) for _ in range(6)))
    a = np.array(out)
    return Euler2DSolutions(a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5])
