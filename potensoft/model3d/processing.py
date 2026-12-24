"""Field transformations of areal data and 3-D Euler deconvolution.

Everything works at the survey points: no gridding and no FFT, so irregular
surveys and topography are handled as they are.

Equivalent layer.  Point sources (point masses, or dipoles magnetised along
the normal field) lie ``depth`` metres below the topography, one per square
block of the survey that holds stations, at the mean position and elevation
of its stations.  The block size starts at the median distance from each
station to its nearest neighbour and grows until there are at most
``max_sources`` blocks.  The source intensities and a constant are fitted by
damped conjugate gradients for least squares (CGLS) on unit-norm columns,
with the data mean removed; iterations stop after 300 or when the residual
falls by less than 0.5 % over 10 iterations.  The layer gives the field, its
derivatives along x, y and z (central differences of the layer field with a
step of 1 % of the block size) and, for magnetic data, the field reduced to
the pole (the same layer with vertical magnetisation and field).

Automatic depth: the fit error is computed for six depths spaced
logarithmically from h/2 to the larger of 2h and three survey spacings; the
deepest depth whose error is at most max(1.5 e_min, e_min + 1 %) is chosen
(the smoothest layer that still reproduces the data).  The error held out on
every fifth station is also reported.

Euler deconvolution.  For every station the Euler equation
(x - x0) Tx + (y - y0) Ty + (z - z0) Tz = N (B - T) is written for all
stations of a window of the given radius and solved by least squares for x0,
y0, z0 and B, optionally with Huber reweighting.  With automatic windows the
radius is enlarged by 1.1 up to ten times and the solution with the smallest
error is kept.  A solution is kept if it lies within 0.95 of three window
radii of the window centre, below the topography and not deeper than
``max_depth``; its error is the mean absolute residual divided by the mean
absolute deviation of the right-hand side, in percent.

References
Reid, A. B., Allsop, J. M., Granser, H., Millett, A. J., Somerton, I. W. (1990).
  Magnetic interpretation in three dimensions using Euler deconvolution.
  Geophysics 55(1), 80-91. https://doi.org/10.1190/1.1442774
Dampney, C. N. G. (1969). The equivalent source technique. Geophysics 34(1),
  39-53. https://doi.org/10.1190/1.1439996
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ..model2d.processing import free_air_bouguer
from .forward import field_direction_3d


# ============================================================================ equivalent layer
def _point_kernel(xs, ys, zs, px, py, pz, kind, f=(0, 0, 1), m=(0, 0, 1), comp="T"):
    """Field of unit point sources at stations (z down).  Gravity: vertical attraction (arbitrary scale);
    magnetics: dipole with moment direction ``m`` projected on ``f`` ('T') or a component."""
    dx = xs[:, None] - px[None, :]
    dy = ys[:, None] - py[None, :]
    dz = zs[:, None] - pz[None, :]
    r2 = dx * dx + dy * dy + dz * dz
    r = np.sqrt(r2)
    if kind == "grav":
        return -dz / (r2 * r) * 1e6
    mx, my, mz = m
    mr = (mx * dx + my * dy + mz * dz) / r
    r3 = r2 * r
    bx = (3 * mr * dx / r - mx) / r3
    by = (3 * mr * dy / r - my) / r3
    bz = (3 * mr * dz / r - mz) / r3
    if comp == "T":
        return (bx * f[0] + by * f[1] + bz * f[2]) * 1e6
    return {"Bx": bx, "By": by, "Bz": bz}[comp] * 1e6


@dataclass
class EquivalentLayer3D:
    kind: str
    depth: float
    block: float
    px: np.ndarray
    py: np.ndarray
    pz: np.ndarray                       # z down
    weights: np.ndarray
    const: float
    f: tuple
    m: tuple
    comp: str
    fit: np.ndarray                      # layer field at the stations
    rms_error: float                     # % of the rms data spread
    mean_error: float                    # % of the data range
    holdout_error: Optional[float] = None
    iterations: int = 0
    depth_scan: List[dict] = field(default_factory=list)

    def field_at(self, x, y, z_down, m=None, f=None, comp=None):
        K = _point_kernel(np.asarray(x, float), np.asarray(y, float), np.asarray(z_down, float), self.px, self.py,
                          self.pz, self.kind, self.f if f is None else f, self.m if m is None else m,
                          self.comp if comp is None else comp)
        return K @ self.weights + self.const

    def derivatives(self, x, y, z_down):
        """dT/dx, dT/dy, dT/dz (z down) of the layer field."""
        h = 0.01 * self.block
        x, y, z = (np.asarray(v, float) for v in (x, y, z_down))
        dx = (self.field_at(x + h, y, z) - self.field_at(x - h, y, z)) / (2 * h)
        dy = (self.field_at(x, y + h, z) - self.field_at(x, y - h, z)) / (2 * h)
        dz = (self.field_at(x, y, z + h) - self.field_at(x, y, z - h)) / (2 * h)
        return dx, dy, dz

    def reduced_to_pole(self, x, y, z_down):
        return self.field_at(x, y, z_down, m=(0, 0, 1), f=(0, 0, 1), comp="T") - self.const


def source_blocks(x, y, z, max_sources: int = 4000, block: Optional[float] = None):
    """Block size and one source position per non-empty block (mean x, y and elevation)."""
    from scipy.spatial import cKDTree
    p = np.column_stack([x, y])
    uniq = np.unique(np.round(p, 3), axis=0)
    if block is None:
        if len(uniq) > 1:
            d, _ = cKDTree(uniq).query(uniq, k=2)
            block = float(np.median(d[:, 1]))
        else:
            block = 1.0
    block = max(block, 1e-3)
    while True:
        ix = np.floor((x - x.min()) / block).astype(np.int64)
        iy = np.floor((y - y.min()) / block).astype(np.int64)
        key = iy * (ix.max() + 1) + ix
        u, inv = np.unique(key, return_inverse=True)
        if u.size <= max_sources:
            break
        block *= math.sqrt(u.size / max_sources) * 1.01
    cnt = np.bincount(inv)
    sx = np.bincount(inv, weights=x) / cnt
    sy = np.bincount(inv, weights=y) / cnt
    sz = np.bincount(inv, weights=z) / cnt
    return block, sx, sy, sz


def cgls(A, b, damp=0.0, maxit=300, stall=0.005, window=10):
    """Damped CGLS: min ||A x - b||^2 + damp^2 ||x||^2; stops when the residual falls by less than
    ``stall`` over ``window`` iterations."""
    m, n = A.shape
    x = np.zeros(n)
    r = b.copy()
    s = A.T @ r
    p = s.copy()
    gamma = s @ s
    hist = [np.linalg.norm(r)]
    it = 0
    for it in range(1, maxit + 1):
        q = A @ p
        delta = q @ q + damp * damp * (p @ p)
        if delta <= 0:
            break
        alpha = gamma / delta
        x += alpha * p
        r -= alpha * q
        s = A.T @ r - damp * damp * x
        g_new = s @ s
        hist.append(np.linalg.norm(r))
        if g_new <= 1e-30 * max(gamma, 1e-300):
            break
        if len(hist) > window and hist[-1] > (1 - stall) * hist[-1 - window]:
            break
        p = s + (g_new / gamma) * p
        gamma = g_new
    return x, it


def _fit_layer(xs, ys, zs, d, px, py, pz, kind, f, m, comp, damp=1e-3, base=None):
    K = _point_kernel(xs, ys, zs, px, py, pz, kind, f, m, comp)
    if base:
        K = (K - _point_kernel(xs, ys, zs - base, px, py, pz, kind, f, m, comp)) / base
    norms = np.linalg.norm(K, axis=0)
    norms[norms == 0] = 1.0
    Ks = K / norms
    mean = float(np.mean(d))
    # constant column (scaled) together with the sources
    one = np.ones((len(d), 1)) / math.sqrt(len(d))
    A = np.hstack([Ks, one])
    sol, it = cgls(A, d - mean, damp=damp)
    w = sol[:-1] / norms
    c = mean + sol[-1] / math.sqrt(len(d))
    fit = K @ w + c
    return w, c, fit, it


def _errors(d, fit):
    r = d - fit
    spread = np.sqrt(np.mean((d - d.mean()) ** 2))
    rng = np.ptp(d)
    return (float(100 * np.sqrt(np.mean(r * r)) / spread) if spread > 0 else 0.0,
            float(100 * np.mean(np.abs(r)) / rng) if rng > 0 else 0.0)


def equivalent_layer3d(survey, kind, depth=None, auto=False, values=None, max_sources: int = 4000,
                       progress=None) -> EquivalentLayer3D:
    """Equivalent layer of a :class:`~potensoft.model3d.data.Survey3D`."""
    o = survey.obs
    d_all = np.asarray(survey.values(kind) if values is None else values, float)
    ok = np.isfinite(d_all)
    if ok.sum() < 5:
        raise ValueError("fewer than 5 stations with data")
    x, y = np.asarray(survey.x, float)[ok], np.asarray(survey.y, float)[ok]
    elev = survey.sensor_elevation(kind)[ok]
    zs = -elev
    d = d_all[ok]
    block, sx, sy, sz_elev = source_blocks(x, y, np.asarray(survey.z, float)[ok], max_sources)
    if kind == "grav":
        f = m = (0.0, 0.0, 1.0)
        comp = "gz"
        base = o.grav_base if o.grav_type == "dz" else None
    else:
        f = m = field_direction_3d(o.inclination, o.declination, 0.0)  # map frame: x east, y north
        comp = "T" if o.mag_type in ("T", "dz") else o.mag_type
        base = o.mag_base if o.mag_type == "dz" else None
    h0 = 2.0 * block if depth is None else float(depth)

    def run(h, sel=None):
        px, py, pz = sx, sy, -(sz_elev - h)
        if sel is None:
            return _fit_layer(x, y, zs, d, px, py, pz, kind, f, m, comp, base=base)
        w, c, _, it = _fit_layer(x[sel], y[sel], zs[sel], d[sel], px, py, pz, kind, f, m, comp, base=base)
        K = _point_kernel(x, y, zs, px, py, pz, kind, f, m, comp)
        if base:
            K = (K - _point_kernel(x, y, zs - base, px, py, pz, kind, f, m, comp)) / base
        return w, c, K @ w + c, it
    scan = []
    holdout = None
    if auto:
        spacing = survey.spacing
        hs = np.geomspace(h0 / 2, max(2 * h0, 3 * spacing), 6)
        for i, h in enumerate(hs):
            w, c, fit, it = run(h)
            e_rms, e_mean = _errors(d, fit)
            scan.append(dict(depth=float(h), rms_error=e_rms, mean_error=e_mean))
            if progress is not None:
                progress(i + 1, len(hs) + 1, f"depth {h:.0f} m: {e_rms:.2f} %")
        emin = min(s["rms_error"] for s in scan)
        tol = max(1.5 * emin, emin + 1.0)
        h0 = max(s["depth"] for s in scan if s["rms_error"] <= tol)
        sel = np.ones(d.size, bool)
        sel[::5] = False
        _, _, fit_h, _ = run(h0, sel)
        r = (d - fit_h)[~sel]
        spread = np.sqrt(np.mean((d - d.mean()) ** 2))
        holdout = float(100 * np.sqrt(np.mean(r * r)) / spread) if spread > 0 else 0.0
    w, c, fit, it = run(h0)
    e_rms, e_mean = _errors(d, fit)
    full = np.full(d_all.size, np.nan)
    full[ok] = fit
    return EquivalentLayer3D(kind=kind, depth=float(h0), block=float(block), px=sx, py=sy, pz=-(sz_elev - h0),
                             weights=w, const=c, f=tuple(f), m=tuple(m), comp=comp, fit=full, rms_error=e_rms,
                             mean_error=e_mean, holdout_error=holdout, iterations=it, depth_scan=scan)


def layer_products(survey, layer: EquivalentLayer3D):
    """Layer field, derivatives (map x east, y north, z down) and RTP at the stations (NaN where no data)."""
    zs = -survey.sensor_elevation(layer.kind)
    out = dict(field=layer.field_at(survey.x, survey.y, zs))
    out["dx"], out["dy"], out["dz"] = layer.derivatives(survey.x, survey.y, zs)
    if layer.kind == "mag" and layer.comp == "T":
        out["rtp"] = layer.reduced_to_pole(survey.x, survey.y, zs)
    return out


def reduce_to_pole3d(survey, layer: Optional[EquivalentLayer3D] = None, depth=None):
    o = survey.obs
    if o.mag_type in ("Bx", "By"):
        raise ValueError("reduction to the pole is not defined for X and Y component data")
    if layer is None:
        layer = equivalent_layer3d(survey, "mag", depth)
    zs = -survey.sensor_elevation("mag")
    return layer.reduced_to_pole(survey.x, survey.y, zs)


def upward_regional(survey, kind, height: float, layer: Optional[EquivalentLayer3D] = None, depth=None):
    """Field continued ``height`` metres above the sensors through the equivalent layer (a regional field
    whose removal leaves the shallow part)."""
    layer = layer or equivalent_layer3d(survey, kind, depth)
    zs = -survey.sensor_elevation(kind) - float(height)
    return layer.field_at(survey.x, survey.y, zs)


# ============================================================================ smoothing
def local_quadratic(x, y, values, radius: float, derivatives: bool = False):
    """Data smoothing: local quadratic surface through the neighbours within 1.5 R with
    Gaussian weights (sigma = R / 2); a plane or a weighted mean where there are too few neighbours.
    Returns the smoothed values (and the x, y gradient of the local surface)."""
    from scipy.spatial import cKDTree
    x, y, v = (np.asarray(a, float) for a in (x, y, values))
    ok = np.isfinite(v)
    tree = cKDTree(np.column_stack([x[ok], y[ok]]))
    xo, yo, vo = x[ok], y[ok], v[ok]
    sm = np.full(v.size, np.nan)
    gx = np.full(v.size, np.nan)
    gy = np.full(v.size, np.nan)
    sig = radius / 2.0
    for i in range(v.size):
        idx = tree.query_ball_point([x[i], y[i]], 1.5 * radius)
        if not idx:
            continue
        idx = np.asarray(idx)
        dx, dy = xo[idx] - x[i], yo[idx] - y[i]
        w = np.exp(-(dx * dx + dy * dy) / (2 * sig * sig))
        if idx.size >= 8:
            G = np.column_stack([np.ones(idx.size), dx, dy, dx * dx, dx * dy, dy * dy])
        elif idx.size >= 4:
            G = np.column_stack([np.ones(idx.size), dx, dy])
        else:
            sm[i] = np.sum(w * vo[idx]) / np.sum(w)
            continue
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(G * sw[:, None], vo[idx] * sw, rcond=None)
        sm[i] = coef[0]
        gx[i], gy[i] = coef[1], coef[2]
    if derivatives:
        return sm, gx, gy
    return sm


# ============================================================================ simple operations
def bouguer_free_air(survey, density_kgm3: float = 2670.0):
    return free_air_bouguer(survey.grav, survey.z, density_kgm3)


def subtract_incident(survey):
    return np.asarray(survey.mag, float) - survey.obs.field_nT


def subtract_value(values, value=None):
    v = np.asarray(values, float)
    return v - (np.nanmedian(v) if value is None else float(value))


# ============================================================================ Euler 3-D
@dataclass
class EulerSolutions3D:
    x: np.ndarray            # map easting
    y: np.ndarray            # map northing
    depth: np.ndarray        # m below sea level (z down); elevation = -depth
    background: np.ndarray
    index: np.ndarray
    error: np.ndarray        # percent
    radius: np.ndarray
    center: np.ndarray       # station index of the window centre
    n_points: np.ndarray

    def filtered(self, max_error=None):
        sel = np.ones(self.x.size, bool) if max_error is None else self.error <= max_error
        return EulerSolutions3D(*(getattr(self, k)[sel] for k in self.__dataclass_fields__))

    def table(self):
        return [dict(x=float(a), y=float(b), elevation=float(-c), background=float(d), index=float(e),
                     error=float(f), radius=float(g)) for a, b, c, d, e, f, g in
                zip(self.x, self.y, self.depth, self.background, self.index, self.error, self.radius)]


def _euler_window(px, py, pz, T, Tx, Ty, Tz, N, iterations, huber=1.5):
    A = np.column_stack([Tx, Ty, Tz, np.full(T.size, N)])
    b = px * Tx + py * Ty + pz * Tz + N * T
    w = np.ones(T.size)
    sol = None
    for _ in range(max(int(iterations), 1)):
        sw = np.sqrt(w)
        M = A * sw[:, None]
        try:
            sol = np.linalg.solve(M.T @ M, M.T @ (b * sw))
        except np.linalg.LinAlgError:
            return None, np.inf
        r = A @ sol - b
        s = 1.4826 * np.median(np.abs(r - np.median(r)))
        if s <= 0:
            break
        a = np.abs(r) / s
        w = np.where(a <= huber, 1.0, huber / np.maximum(a, 1e-300))
    r = A @ sol - b
    dev = np.mean(np.abs(b - b.mean()))
    err = float(100 * np.mean(np.abs(r)) / dev) if dev > 0 else np.inf
    return sol, err


def euler_3d(survey, kind, indices=(1.0,), radius: Optional[float] = None, auto: bool = False,
             iterations: int = 1, layer: Optional[EquivalentLayer3D] = None, max_depth: Optional[float] = None,
             min_points: int = 8, progress=None) -> EulerSolutions3D:
    """Euler deconvolution at every station of an areal survey."""
    from scipy.spatial import cKDTree
    layer = layer or equivalent_layer3d(survey, kind)
    zs = -survey.sensor_elevation(kind)
    T = layer.field_at(survey.x, survey.y, zs) - layer.const
    Tx, Ty, Tz = layer.derivatives(survey.x, survey.y, zs)
    x, y = np.asarray(survey.x, float), np.asarray(survey.y, float)
    ok = np.isfinite(T) & np.isfinite(Tx) & np.isfinite(Ty) & np.isfinite(Tz)
    radius = float(radius) if radius else 3.0 * survey.spacing
    if max_depth is None:
        max_depth = 1.5 * 0.25 * max(np.ptp(x), np.ptp(y))
    tree = cKDTree(np.column_stack([x[ok], y[ok]]))
    idx_ok = np.flatnonzero(ok)
    out = {k: [] for k in ("x", "y", "depth", "background", "index", "error", "radius", "center", "n_points")}
    ground = -np.asarray(survey.z, float)
    radii = [radius * 1.1 ** k for k in range(11)] if auto else [radius]
    for N in indices:
        for c in idx_ok:
            best = None
            for R in radii:
                nb = tree.query_ball_point([x[c], y[c]], R)
                if len(nb) < min_points:
                    continue
                j = idx_ok[np.asarray(nb)]
                sol, err = _euler_window(x[j], y[j], zs[j], T[j], Tx[j], Ty[j], Tz[j], float(N), iterations)
                if sol is None or not np.isfinite(err):
                    continue
                x0, y0, z0, B = sol
                lim = 0.95 * 3 * R
                if abs(x0 - x[c]) > lim or abs(y0 - y[c]) > lim:
                    continue
                if z0 <= ground[c] or z0 - ground[c] > max_depth:
                    continue
                if best is None or err < best[1]:
                    best = (sol, err, R, len(j))
            if best is None:
                continue
            (x0, y0, z0, B), err, R, npts = best
            for k, v in (("x", x0), ("y", y0), ("depth", z0), ("background", B), ("index", N), ("error", err),
                         ("radius", R), ("center", c), ("n_points", npts)):
                out[k].append(v)
        if progress is not None:
            progress(list(indices).index(N) + 1, len(indices), f"index {N:g}")
    return EulerSolutions3D(**{k: np.asarray(v, float if k not in ("center", "n_points") else int)
                               for k, v in out.items()})
