"""Cell inversion of one survey line.

The anomaly is linear in the cell properties, so every algorithm is a
sequence of bound constrained regularised least squares problems

    minimise  || W (J m + c - d) ||^2  +  lambda * Psi(m)     subject to  l <= m <= u

W holds 1 / uncertainty of each datum (0 for a rejected point), c is the DC
shift (a constant fitted with the model unless fixed) and Psi is the
stabiliser.  Algorithms:

* ``occam``: Psi = || R C W_z (m - m_ref) ||^2 + c_p || W_z (m - m_ref) ||^2
  with C the first differences between neighbouring cells (horizontal and
  vertical weights), W_z an optional depth weighting and R the norm weights
  (L2: 1; L1: IRLS; L0: minimum support).  lambda is chosen so that the
  normalised misfit reaches the target (Constable et al., 1987), or fixed,
  or at the corner of the L-curve (Hansen and O'Leary, 1993).
* ``smooth``: the same operator applied to the change of the model at each
  iteration (creeping steps); the fit improves with every iteration and the
  number of iterations (or the RMS stop) is the regularisation.
* ``marquardt``: creeping steps damped by lambda * ||dm||^2 (ridge,
  Marquardt, 1963).
* ``focused``: Occam with the difference weights R_i = e^2 / (e^2 + r_i^2)
  recomputed from the model each iteration (r_i contrast between
  neighbours, e the threshold), which keeps sharp boundaries (Portniaguine
  and Zhdanov, 1999).
* ``blocks``: one unknown per block of cells (labels from cell
  summarisation or selections), damped least squares.

Limits are honoured exactly by the solver in :mod:`.solver`.  Everything the
run used is returned in the result with misfit statistics in data units.

References
Constable, S. C., Parker, R. L., Constable, C. G. (1987). Occam's inversion.
  Geophysics 52(3), 289-300. https://doi.org/10.1190/1.1442303
Hansen, P. C., O'Leary, D. P. (1993). The use of the L-curve in the
  regularization of discrete ill-posed problems. SIAM J. Sci. Comput. 14(6),
  1487-1503. https://doi.org/10.1137/0914086
Li, Y., Oldenburg, D. W. (1998). 3-D inversion of gravity data. Geophysics
  63(1), 109-119. https://doi.org/10.1190/1.1444302
Marquardt, D. W. (1963). An algorithm for least-squares estimation of
  nonlinear parameters. J. SIAM 11(2), 431-441. https://doi.org/10.1137/0111030
Portniaguine, O., Zhdanov, M. S. (1999). Focusing geophysical inversion
  images. Geophysics 64(3), 874-887. https://doi.org/10.1190/1.1444596
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable, List, Optional

import numpy as np
import scipy.sparse as sp

from .model import DATA_UNIT, PROPERTY, LineModel, kernel
from .solver import BoxQP, smallest_feasible_bound

METHODS = {
    "occam": "Occam (smoothest model, regularised model)",
    "smooth": "Smoothness constrained (regularised steps)",
    "marquardt": "Marquardt (damped steps)",
    "focused": "Focused (sharp boundaries)",
    "blocks": "Blocks (one value per block)",
}
NORMS = {"L2": "L2 (smooth)", "L1": "L1 (blocky, sharp boundaries)", "L0": "L0 (minimum support, compact bodies)"}
TRADEOFFS = {"target": "Target misfit (from the uncertainty)", "fixed": "Fixed smoothing factor",
             "lcurve": "L-curve corner"}
REFERENCES = {"zero": "0", "start": "Start model", "previous": "Previous iteration", "median": "Median of start model"}
DC_MODES = {"invert": "Fit with the model", "median": "Automatic (median), then fixed", "fixed": "Fixed value"}
DEFAULT_UNCERTAINTY = {"grav": 0.5, "mag": 5.0}


@dataclass
class InversionSettings:
    kind: str = "grav"
    method: str = "occam"
    norm: str = "L2"
    tradeoff: str = "target"
    smoothing: float = 1.0            # smoothing factor (relative to the data/model balance) for 'fixed'
    absolute: bool = False            # smoothing is the raw lambda
    uncertainty: Optional[float] = None   # data units; None = 0.5 mGal or 5 nT
    relative_uncertainty: float = 0.0     # percent of |value|, added in quadrature
    use_point_sd: bool = True
    target_chi: float = 1.0           # target RMS of the normalised residuals
    horizontal_weight: float = 1.0
    vertical_weight: float = 1.0
    smallness: float = 1e-4           # stabiliser c_p (contrast minimisation) relative to the smoothing
    support_weight: float = 100.0     # weight of the minimum support term relative to the smoothing (L0 only);
                                      # it must dominate the smoothing, or L0 returns the smooth model
    reference: str = "zero"
    depth_beta: float = 0.0           # depth weighting exponent (0 = off; 1 suits 2-D gravity, 2 magnetics)
    depth_z0: Optional[float] = None  # m; None = half the first layer
    lower: float = -0.5
    upper: float = 0.5
    apply_limits: bool = True
    threshold: float = 0.05           # minimum support (L0) threshold e (model units)
    edge_threshold: float = 0.0       # L1 and focused threshold on neighbour contrasts; 0 = automatic,
                                      # 10 % of the 95th percentile of the contrasts of the smooth model
    robust: bool = False
    huber: float = 1.5
    iterations: int = 10
    rms_stop: Optional[float] = None
    reduction_stop: Optional[float] = None
    dc: str = "invert"
    layered_weight: float = 0.0
    layered_window: int = 5
    group_x: int = 1
    group_z: int = 1
    group_y: int = 1                  # 3-D meshes
    group_table: List = field(default_factory=list)   # 3-D: per layer (gx, gy, gz), the grouping table
    lcurve_points: int = 25
    boundaries: List = field(default_factory=list)    # polylines [(s, z_down), ...] cutting the smoothing
    boundary_weight: float = 0.01

    def to_dict(self):
        d = asdict(self)
        d["boundaries"] = [np.asarray(b, float).tolist() for b in self.boundaries]
        return d

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def sigma0(self):
        return self.uncertainty if self.uncertainty is not None else DEFAULT_UNCERTAINTY[self.kind]


@dataclass
class InversionResult:
    kind: str
    model: np.ndarray
    calc: np.ndarray                  # calculated anomaly at every station, DC included
    dc: float
    lam: float
    mu: float                         # lambda relative to the data/model balance
    history: List[dict]
    stats: dict
    messages: List[str]
    settings: dict
    seconds: float = 0.0

    def summary(self) -> dict:
        return dict(kind=self.kind, dc=self.dc, lam=self.lam, mu=self.mu, stats=self.stats, messages=self.messages,
                    settings=self.settings, history=[{k: v for k, v in h.items() if k != "model"}
                                                     for h in self.history], seconds=self.seconds)


# ============================================================================ operators
def difference_rows(mesh, wx=1.0, wz=1.0, boundaries=(), boundary_weight=0.01):
    """First differences between neighbouring cells: sparse matrix and the pair of cells of each row."""
    if hasattr(mesh, "difference_rows"):
        if boundaries:
            raise ValueError("smoothing boundaries are drawn on 2-D sections only")
        return mesh.difference_rows(wx, wz)
    nc, nl = mesh.nc, mesh.nl
    rows, cols, vals, pairs, wts = [], [], [], [], []
    r = 0
    for l in range(nl):
        for c in range(nc - 1):
            i, j = l * nc + c, l * nc + c + 1
            rows += [r, r]; cols += [i, j]; vals += [-1.0, 1.0]; pairs.append((i, j)); wts.append(wx); r += 1
    for l in range(nl - 1):
        for c in range(nc):
            i, j = l * nc + c, (l + 1) * nc + c
            rows += [r, r]; cols += [i, j]; vals += [-1.0, 1.0]; pairs.append((i, j)); wts.append(wz); r += 1
    D = sp.csr_matrix((vals, (rows, cols)), shape=(r, nc * nl))
    pairs = np.array(pairs, int)
    wts = np.sqrt(np.array(wts, float))
    if boundaries:
        xc, zc = mesh.centers
        cut = np.zeros(r, bool)
        for b in boundaries:
            b = np.asarray(b, float)
            for k in range(len(b) - 1):
                cut |= _segments_cross(xc[pairs[:, 0]], zc[pairs[:, 0]], xc[pairs[:, 1]], zc[pairs[:, 1]],
                                       b[k, 0], b[k, 1], b[k + 1, 0], b[k + 1, 1])
        wts = np.where(cut, wts * np.sqrt(boundary_weight), wts)
    return D, pairs, wts


def _segments_cross(ax, az, bx, bz, cx, cz, dx, dz):
    def orient(px, pz, qx, qz, rx, rz):
        return (qx - px) * (rz - pz) - (qz - pz) * (rx - px)
    o1 = orient(ax, az, bx, bz, cx, cz)
    o2 = orient(ax, az, bx, bz, dx, dz)
    o3 = orient(cx, cz, dx, dz, ax, az)
    o4 = orient(cx, cz, dx, dz, bx, bz)
    return (o1 * o2 < 0) & (o3 * o4 < 0)


def layered_rows(mesh, window: int):
    """Rows m_i - mean of the cells of the same layer within +-window columns."""
    if hasattr(mesh, "layered_rows"):
        return mesh.layered_rows(window)
    nc, nl = mesh.nc, mesh.nl
    w = max(int(window), 1)
    rows, cols, vals = [], [], []
    r = 0
    for l in range(nl):
        for c in range(nc):
            lo, hi = max(0, c - w), min(nc, c + w + 1)
            k = hi - lo
            for cc in range(lo, hi):
                rows.append(r); cols.append(l * nc + cc); vals.append(-1.0 / k + (1.0 if cc == c else 0.0))
            r += 1
    return sp.csr_matrix((vals, (rows, cols)), shape=(r, nc * nl))


def depth_weights(mesh, beta, z0=None):
    if not beta:
        return np.ones(mesh.n)
    d = mesh.depth_below_surface()
    if z0 is None:
        z0 = 0.5 * (mesh.depths[1] - mesh.depths[0])
    w = (np.maximum(d, 0) + z0) ** (-beta / 2.0)
    return w / w.max()


def parameterisation(lm: LineModel, kind: str, settings: InversionSettings):
    """Map from unknowns to cells: groups of cells sharing one value, fixed cells excluded."""
    mesh = lm.mesh
    p = lm.props[kind]
    free = ~p.fixed
    if settings.method == "blocks":
        labels = lm.labels
        if labels is None or labels.size != mesh.n:
            from .cellsum import blocks
            labels = blocks(mesh, p.values, contrast=0.1 * max(np.ptp(p.values), 1e-12))
        lab = np.asarray(labels, int).copy()
        if np.unique(lab[free]).size < 2:
            raise ValueError("the Blocks inversion needs a model with structure: invert with Focused or Occam "
                             "first, then make blocks with Cell summarisation")
        own = lab < 0
        lab[own] = lab.max() + 1 + np.arange(own.sum())
    elif hasattr(mesh, "group_labels"):
        lab = mesh.group_labels(settings.group_x, settings.group_y, settings.group_z, settings.group_table or None)
    else:
        l, c = mesh.layer_col(np.arange(mesh.n))
        gx, gz = max(int(settings.group_x), 1), max(int(settings.group_z), 1)
        ncg = (mesh.nc + gx - 1) // gx
        lab = (l // gz) * ncg + (c // gx)
    lab = np.where(free, lab, -1)
    uniq, inv = np.unique(lab[free], return_inverse=True)
    npar = uniq.size
    idx = np.flatnonzero(free)
    P = sp.csr_matrix((np.ones(idx.size), (idx, inv)), shape=(mesh.n, npar))
    lower = np.full(npar, -np.inf)
    upper = np.full(npar, np.inf)
    np.maximum.at(lower, inv, p.lower[idx])
    np.minimum.at(upper, inv, p.upper[idx])
    cnt = np.bincount(inv, minlength=npar)
    x0 = np.bincount(inv, weights=p.values[idx], minlength=npar) / np.maximum(cnt, 1)
    return P, lower, upper, np.clip(x0, lower, upper)


# ============================================================================ statistics
def misfit_stats(line, kind, obs, calc, sigma, active):
    r = obs - calc
    a = active & np.isfinite(r)
    ra = r[a]
    unit = DATA_UNIT[kind]
    st = dict(unit=unit, n=int(a.sum()))
    if not a.any():
        return st
    st["rms"] = float(np.sqrt(np.mean(ra ** 2)))
    i = int(np.flatnonzero(a)[np.argmax(np.abs(ra))])
    st["max_abs"] = float(abs(r[i]))
    if hasattr(line, "where"):
        st.update(line.where(i))
    else:
        st["max_at_s"] = float(line.s[i])
        st["max_at_station"] = line.station[i] if line.station else str(i)
    st["mean"] = float(np.mean(ra))
    st["chi"] = float(np.sqrt(np.mean((ra / sigma[a]) ** 2)))
    st["rms_percent_of_data_rms"] = float(100 * st["rms"] / max(np.sqrt(np.mean(obs[a] ** 2)), 1e-300))
    nz = a & (np.abs(obs) > 0)
    st["relative_percent"] = float(100 * np.mean(np.abs(r[nz] / obs[nz]))) if nz.any() else float("nan")
    st["within_uncertainty_percent"] = float(100 * np.mean(np.abs(ra) <= sigma[a]))
    return st


def saturation_stats(lm, kind, values):
    mesh = lm.mesh
    p = lm.props[kind]
    span = np.maximum(p.upper - p.lower, 1e-12)
    at_lo = (~p.fixed) & (values <= p.lower + 1e-6 * span)
    at_hi = (~p.fixed) & (values >= p.upper - 1e-6 * span)
    at = at_lo | at_hi
    st = dict(n_at_limit=int(at.sum()), n_free=int((~p.fixed).sum()), n_at_lower=int(at_lo.sum()),
              n_at_upper=int(at_hi.sum()))
    st["share_percent"] = float(100 * at.sum() / max(st["n_free"], 1))
    if at.any():
        d = mesh.depth_below_surface()[at]
        st["depth_range"] = [float(d.min()), float(d.max())]
        c = mesh.centers
        if len(c) == 2:
            st["s_range"] = [float(c[0][at].min()), float(c[0][at].max())]
    return st


# ============================================================================ the engine
class _Problem:
    """Everything that stays fixed during one run: data, weights, parameterisation, operators."""

    def __init__(self, line, lm: LineModel, st: InversionSettings):
        self.line, self.lm, self.st = line, lm, st
        kind = st.kind
        self.kind = kind
        d = line.values(kind)
        if d is None or not np.isfinite(d).any():
            raise ValueError(f"line {line.name} has no {'gravity' if kind == 'grav' else 'magnetic'} data")
        self.d = np.asarray(d, float)
        sd = line.sd(kind) if (st.use_point_sd and line.values(kind) is not None and
                               (line.grav_sd if kind == "grav" else line.mag_sd) is not None) else None
        s0 = st.sigma0()
        sigma = np.full(self.d.size, float(s0))
        if sd is not None:
            sigma = np.where(np.isfinite(sd) & (sd > 0), sd, np.where(np.isinf(sd), np.inf, sigma))
        wt = line.weight(kind) if hasattr(line, "weight") else None
        if wt is not None and st.use_point_sd:      # relative weights: sigma0 / weight
            wt = np.asarray(wt, float)
            sigma = np.where(np.isfinite(wt) & (wt > 0), sigma / np.where(wt > 0, wt, 1.0), np.inf)
        if st.relative_uncertainty:
            sigma = np.sqrt(sigma ** 2 + (st.relative_uncertainty / 100 * np.abs(self.d)) ** 2)
        self.sigma = sigma
        self.active = np.isfinite(self.d) & np.isfinite(sigma) & (sigma > 0)
        if self.active.sum() < 3:
            raise ValueError("fewer than 3 usable data points")
        self.J_all = lm.kernel(line, kind) if hasattr(lm, "kernel") else kernel(line, lm.mesh, kind)
        self.J = self.J_all[self.active]
        self.w = 1.0 / sigma[self.active]
        self.robust_w = np.ones(self.w.size)
        p = lm.props[kind]
        if st.apply_limits:
            lm.set_limits(kind, st.lower, st.upper, only_free=True)
        self.P, self.lower, self.upper, self.x_start = parameterisation(lm, kind, st)
        self.m_fixed = np.where(p.fixed, p.values, 0.0)
        self.start_cells = p.values.copy()
        mesh = lm.mesh
        self.D, self.pairs, self.dwts = difference_rows(mesh, st.horizontal_weight, st.vertical_weight,
                                                        st.boundaries, st.boundary_weight)
        self.wz = depth_weights(mesh, st.depth_beta, st.depth_z0)
        self.pair_wz = np.sqrt(self.wz[self.pairs[:, 0]] * self.wz[self.pairs[:, 1]])
        self.L = layered_rows(mesh, st.layered_window) if st.layered_weight > 0 else None
        self.dc_fixed = line.obs.dc_grav if kind == "grav" else line.obs.dc_mag

    # -------------------------------------------------------------- data side
    def system(self, dc_value=None):
        """Weighted, DC-centred A and y in parameter space."""
        J = self.J
        w = self.w * self.robust_w
        d_eff = self.d[self.active] - J @ self.m_fixed
        if self.st.dc != "invert":
            d_eff = d_eff - (self.dc_fixed if dc_value is None else dc_value)
        A = (J @ self.P) * w[:, None] if self.P.shape[1] else np.zeros((J.shape[0], 0))
        A = np.asarray(A)
        y = d_eff * w
        if self.st.dc == "invert":
            u = w / np.linalg.norm(w)
            A = A - np.outer(u, u @ A)
            y = y - u * (u @ y)
        return A, y, w, d_eff

    def dc_from(self, x):
        if self.st.dc != "invert":
            return self.dc_fixed
        w2 = (self.w * self.robust_w) ** 2
        m = self.cells(x)
        r = self.d[self.active] - self.J @ m
        return float(np.sum(w2 * r) / np.sum(w2))

    def cells(self, x):
        return np.asarray(self.P @ x).ravel() + self.m_fixed

    # -------------------------------------------------------------- model side
    def regulariser(self, ref_cells, irls_diff=None, irls_small=None, ridge=False):
        """Q and b in parameter space for (cells - ref)."""
        st = self.st
        if ridge:
            n = self.P.shape[1]
            Q = sp.identity(n, format="csr")
            ref_p = np.asarray(self.P.T @ ref_cells).ravel() / np.maximum(np.asarray(self.P.sum(axis=0)).ravel(), 1)
            return Q, ref_p.copy(), float(ref_p @ ref_p)
        rw = self.dwts * self.pair_wz
        if irls_diff is not None:
            rw = rw * np.sqrt(irls_diff)
        Dw = sp.diags(rw) @ self.D
        blocks = [Dw]
        cp = st.support_weight if st.norm == "L0" else st.smallness
        sw = np.sqrt(max(cp, 0.0)) * self.wz
        if irls_small is not None:
            sw = sw * np.sqrt(irls_small)
        if np.any(sw > 0):
            blocks.append(sp.diags(sw))
        if self.L is not None:
            blocks.append(self.L * np.sqrt(st.layered_weight))
        M = sp.vstack(blocks).tocsr()
        MP = (M @ self.P).tocsr()
        Q = (MP.T @ MP).tocsr()
        mr = M @ (ref_cells - self.m_fixed)
        b = np.asarray(MP.T @ mr).ravel()
        return Q, b, float(mr @ mr)

    def scale(self, A, Q):
        fa = float(np.einsum("ij,ij->", A, A))
        fq = float(Q.diagonal().sum())
        return fa / fq if fq > 0 else 1.0


def _lcurve(qp: BoxQP, b, c0, lams, x0):
    """Corner of the curve log(misfit) against log(model norm) over a sweep of lambda."""
    pts = []
    x = x0
    for lam in lams[::-1]:
        x = qp.solve(lam, b=b, x0=x)
        pts.append((qp.misfit(x), qp.reg_value(x, b) + c0, x.copy()))
    pts = pts[::-1]
    phid = np.log10(np.maximum([p[0] for p in pts], 1e-300))
    phim = np.log10(np.maximum([p[1] for p in pts], 1e-300))
    t = np.log10(lams)
    if len(t) < 5:
        k = int(np.argmin(phid))
    else:
        dx, dy = np.gradient(phid, t), np.gradient(phim, t)
        ddx, ddy = np.gradient(dx, t), np.gradient(dy, t)
        curv = (dx * ddy - dy * ddx) / np.maximum((dx * dx + dy * dy) ** 1.5, 1e-300)
        inner = slice(2, len(t) - 2)
        k = 2 + int(np.argmax(np.abs(curv[inner])))
    return lams[k], pts[k][2], [dict(lam=float(l), misfit=float(p[0]), model_norm=float(p[1])) for l, p in zip(lams, pts)]


def _target(qp: BoxQP, b, target, lam_lo, lam_hi, x0, messages):
    """Lambda at which the misfit reaches ``target``.  The bracket is found by stepping lambda down by
    100 from the strongest smoothing (each solve warm-started from the last, so the weakest smoothing,
    the slowest problem, is solved only when the target needs it), then refined by safeguarded
    regula falsi (Illinois) on log misfit against log lambda."""
    x_hi = qp.solve(lam_hi, b=b, x0=x0)
    f_hi = qp.misfit(x_hi)
    if f_hi <= target:
        messages.append("the target misfit is reached even with the strongest smoothing tried; "
                        "the uncertainty may be too large")
        return lam_hi, x_hi
    lam, x, f = lam_hi, x_hi, f_hi
    while True:
        lam_new = max(lam / 100.0, lam_lo)
        x_new = qp.solve(lam_new, b=b, x0=x)
        f_new = qp.misfit(x_new)
        if f_new <= target:
            break
        if lam_new <= lam_lo:
            messages.append("target misfit not reached: even the weakest smoothing leaves a larger misfit. "
                            "The limits may be too tight (see the smallest feasible limit), the mesh too shallow, "
                            "or the uncertainty too small. The best fitting model is returned.")
            return lam_new, x_new
        lam, x, f = lam_new, x_new, f_new
    a, c = np.log10(lam_new), np.log10(lam)
    fa = np.log(max(f_new, 1e-300)) - np.log(target)
    fc = np.log(f) - np.log(target)
    xa, xc = x_new, x
    if abs(f_new - target) <= 1e-4 * target:
        return lam_new, x_new
    side = 0
    mid = 0.5 * (a + c)
    for it in range(60):
        if it % 3 == 2 or not np.isfinite(fa - fc) or fc == fa:
            mid = 0.5 * (a + c)
        else:
            mid = c - fc * (c - a) / (fc - fa)
            mid = min(max(mid, a + 0.02 * (c - a)), c - 0.02 * (c - a))
        x = qp.solve(10 ** mid, b=b, x0=xa if abs(mid - a) < abs(mid - c) else xc)
        fv = qp.misfit(x)
        if abs(fv - target) <= 1e-4 * target or c - a < 1e-5:
            return 10 ** mid, x
        fm = np.log(fv) - np.log(target)
        if fm > 0:
            c, fc, xc = mid, fm, x
            if side == 1:
                fa *= 0.5
            side = 1
        else:
            a, fa, xa = mid, fm, x
            if side == -1:
                fc *= 0.5
            side = -1
    return 10 ** mid, x


def invert(line, lm: LineModel, settings: InversionSettings, progress: Optional[Callable] = None,
           cancelled: Optional[Callable] = None) -> InversionResult:
    """Invert one line's data of ``settings.kind`` for a cell model; updates ``lm`` in place."""
    t0 = time.time()
    st = settings
    kind = st.kind
    msgs: List[str] = []
    if st.dc == "median":
        if hasattr(lm, "kernel"):
            from ..model3d.model import auto_dc as _auto3
            v = _auto3(line, lm, kind)
        else:
            from .model import auto_dc
            v = auto_dc(line, lm, kind)
        if kind == "grav":
            line.obs.dc_grav = v
        else:
            line.obs.dc_mag = v
        msgs.append(f"DC shift set automatically to {v:.4g} {DATA_UNIT[kind]}")
    pb = _Problem(line, lm, st)
    if pb.P.shape[1] == 0:
        raise ValueError("every cell is fixed: nothing to invert")
    ref_start = pb.start_cells.copy()
    if st.reference == "zero":
        ref_cells = np.zeros(lm.mesh.n)
    elif st.reference == "median":
        ref_cells = np.full(lm.mesh.n, float(np.median(pb.start_cells)))
    else:
        ref_cells = ref_start.copy()
    x = pb.x_start.copy()
    N = int(pb.active.sum())
    target = (st.target_chi ** 2) * N
    method = st.method
    creeping = method in ("smooth", "marquardt", "blocks")
    iterative = (creeping or method == "focused" or st.norm in ("L1", "L0") or st.robust
                 or st.reference == "previous")
    n_it = max(int(st.iterations), 1) if iterative else 1
    history = []
    lam = mu = float("nan")
    prev_misfits = []
    irls_diff = irls_small = None
    e = max(st.threshold, 1e-12)
    e_edge = st.edge_threshold if st.edge_threshold > 0 else None
    for it in range(1, n_it + 1):
        if cancelled is not None and cancelled():
            msgs.append(f"stopped by the user after {it - 1} iterations")
            break
        A, y, w, _ = pb.system()
        cur_cells = pb.cells(x)
        if creeping or st.reference == "previous":
            ref = cur_cells
        else:
            ref = ref_cells
        ridge = method in ("marquardt", "blocks")
        Q, b, c0 = pb.regulariser(ref, irls_diff, irls_small, ridge=ridge)
        qp = BoxQP(A, y, Q, pb.lower, pb.upper)
        scale = pb.scale(A, Q)
        if st.absolute:
            lam_fixed = float(st.smoothing)
        else:
            lam_fixed = float(st.smoothing) * scale
        curve = None
        if creeping:
            if st.tradeoff == "lcurve":
                lams = scale * np.logspace(-4, 3, st.lcurve_points)
                lam, x_new, curve = _lcurve(qp, b, c0, lams, x)
            else:
                lam = lam_fixed if st.tradeoff == "fixed" or method != "blocks" else 1e-4 * scale
                x_new = qp.solve(lam, b=b, x0=x)
        else:
            if st.tradeoff == "target":
                lam, x_new = _target(qp, b, target, 1e-7 * scale, 1e5 * scale, x, msgs)
            elif st.tradeoff == "lcurve":
                lams = scale * np.logspace(-6, 4, st.lcurve_points)
                lam, x_new, curve = _lcurve(qp, b, c0, lams, x)
            else:
                lam = lam_fixed
                x_new = qp.solve(lam, b=b, x0=x)
        mu = lam / scale if scale > 0 else lam
        x = x_new
        cells = pb.cells(x)
        dc = pb.dc_from(x)
        calc = pb.J_all @ cells + dc
        stats = misfit_stats(line, kind, pb.d, calc, pb.sigma, pb.active)
        h = dict(iteration=it, lam=float(lam), mu=float(mu), rms=stats.get("rms"), chi=stats.get("chi"),
                 dc=float(dc), model=cells.copy())
        if curve is not None:
            h["lcurve"] = curve
        history.append(h)
        if progress is not None:
            progress(it, n_it, h)
        # weights for the next iteration
        if method == "focused" or st.norm == "L1":
            r = (cells[pb.pairs[:, 1]] - cells[pb.pairs[:, 0]])
            if e_edge is None:          # contrasts between neighbours are far smaller than the contrasts
                # themselves, so the threshold is taken from the first (smooth) model
                e_edge = max(0.1 * float(np.percentile(np.abs(r), 95)), 1e-12)
            if method == "focused":
                irls_diff = e_edge * e_edge / (e_edge * e_edge + r * r)
            else:
                irls_diff = e_edge / np.sqrt(r * r + e_edge * e_edge)
        if st.norm == "L0":
            irls_small = e * e / (cells * cells + e * e)
            irls_small = irls_small / irls_small.max()
        if st.robust:
            res = (pb.d[pb.active] - (pb.J @ cells + dc)) * pb.w
            a = np.abs(res)
            pb.robust_w = np.where(a <= st.huber, 1.0, np.sqrt(st.huber / np.maximum(a, 1e-300)))
        # stopping rules
        rms = stats.get("rms", np.inf)
        if st.rms_stop is not None and rms <= st.rms_stop:
            msgs.append(f"stopped at iteration {it}: RMS {rms:.4g} reached the stop value {st.rms_stop:g}")
            break
        if creeping and st.tradeoff == "target" and stats.get("chi", np.inf) <= st.target_chi:
            msgs.append(f"stopped at iteration {it}: target misfit reached")
            break
        prev_misfits.append(rms)
        if st.reduction_stop is not None and len(prev_misfits) >= 3:
            a1, a2, a3 = prev_misfits[-3:]
            if a2 > a1 * (1 + st.reduction_stop / 100) and a3 > a2 * (1 + st.reduction_stop / 100):
                msgs.append(f"stopped at iteration {it}: the misfit grew for two iterations")
                break
        if it > 1 and np.max(np.abs(cells - history[-2]["model"])) < 1e-9 * max(np.max(np.abs(cells)), 1e-12):
            break
    lm.props[kind].values = cells
    if kind == "grav":
        line.obs.dc_grav = dc
    else:
        line.obs.dc_mag = dc
    sat = saturation_stats(lm, kind, cells)
    stats["saturation"] = sat
    if e_edge is not None:
        stats["edge_threshold"] = float(e_edge)
    stats["data_rms"] = float(np.sqrt(np.mean(pb.d[pb.active] ** 2)))
    if sat["n_at_limit"]:
        lo, hi = sat.get("depth_range", [0, 0])
        msgs.append(f"{sat['n_at_limit']} of {sat['n_free']} cells ({sat['share_percent']:.1f} %) are at a limit, "
                    f"{lo:.0f} to {hi:.0f} m below the surface: the limits shape this model")
    if st.dc == "invert":
        bg = float(np.median(cells))
        msgs.append(f"DC shift {dc:.4g} {DATA_UNIT[kind]} fitted with the model. A constant shift and a uniform "
                    f"background contrast trade off strongly, so the absolute level of the model is set mostly by "
                    f"the smallness term and the limits, hardly by the data (median cell value {bg:.3g}).")
    chi = stats.get("chi", np.nan)
    if np.isfinite(chi) and chi < 0.7 * st.target_chi:
        msgs.append(f"the fit ({stats['rms']:.3g} {DATA_UNIT[kind]} RMS) is tighter than the stated uncertainty: "
                    "structure in the model may be fitting noise")
    res = InversionResult(kind=kind, model=cells, calc=calc, dc=float(dc), lam=float(lam), mu=float(mu),
                          history=history, stats=stats, messages=msgs, settings=st.to_dict(),
                          seconds=time.time() - t0)
    lm.results[kind] = res.summary()
    return res


# ============================================================================ several lines
def common_dc(survey, kind: str) -> float:
    """Median of every line's data: one DC shift for all lines, so that line models share one level.

    Fitting a DC shift per line lets each line's background float on its own
    (shift and background trade off), which shows as level jumps between
    lines in a fence diagram or a slice although the data share one datum.
    """
    vals = [np.asarray(ln.values(kind), float) for ln in survey.lines if ln.values(kind) is not None]
    if not vals:
        return 0.0
    v = np.concatenate(vals)
    return float(np.nanmedian(v))


def invert_lines(survey, models, settings: InversionSettings, names=None, same_dc: Optional[float] = None,
                 progress=None, cancelled=None):
    """Invert several lines with one set of settings.  ``same_dc``: a DC shift fixed on every line
    (None keeps each line's own DC handling as set in ``settings``)."""
    import copy as _copy
    out = {}
    names = names or [ln.name for ln in survey.lines if ln.values(settings.kind) is not None]
    for i, n in enumerate(names):
        if cancelled is not None and cancelled():
            break
        if progress is not None:
            progress(i, len(names), n)
        ln, lm = survey.line(n), models[n]
        st = _copy.deepcopy(settings)
        if same_dc is not None:
            st.dc = "fixed"
            if settings.kind == "grav":
                ln.obs.dc_grav = same_dc
            else:
                ln.obs.dc_mag = same_dc
        out[n] = invert(ln, lm, st)
    return out


# ============================================================================ diagnostics
def smallest_bound(line, lm: LineModel, kind: str, tolerance: float, pointwise=False) -> float:
    """Smallest symmetric contrast limit that can fit the line to ``tolerance`` (RMS, data units) on
    the current mesh, the DC shift removed by its median (Parker, 1974).  Run before inverting:
    limits below this value cannot fit the data."""
    d = line.values(kind)
    ok = np.isfinite(d)
    J = (lm.kernel(line, kind) if hasattr(lm, "kernel") else kernel(line, lm.mesh, kind))[ok]
    y = d[ok] - (line.obs.dc_grav if kind == "grav" else line.obs.dc_mag)
    # a constant can always be absorbed by the DC shift: centre data and columns
    J = J - J.mean(axis=0)
    y = y - y.mean()
    return smallest_feasible_bound(J, y, tolerance, pointwise=pointwise)


def bound_versus_base(line, mesh_settings, kind: str, tolerance: float, bases) -> List[dict]:
    """Smallest feasible limit for several model base depths (same first layer and layer count)."""
    import copy
    from .mesh import build_mesh, factor_for_base
    out = []
    for base in bases:
        ms = copy.deepcopy(mesh_settings)
        ms.factor = factor_for_base(ms.start_h or 0.5 * line.spacing, ms.n_layers, base)
        mesh = build_mesh(line, ms)
        lm = LineModel.new(mesh)
        out.append(dict(base=float(mesh.depths[-1]), factor=float(ms.factor),
                        bound=smallest_bound(line, lm, kind, tolerance)))
    return out


def methods_paragraph(line, lm: LineModel, res: InversionResult) -> str:
    """A short methods text generated from what the run used."""
    st = InversionSettings.from_dict(res.settings)
    mesh = lm.mesh
    prop, punit = PROPERTY[res.kind]
    unit = DATA_UNIT[res.kind]
    s = res.stats
    txt = (f"Line {line.name} ({len(line)} stations, {np.ptp(line.s) / 1000:.2f} km) was inverted for a 2-D "
           f"{prop} model on {mesh.n} cells ({mesh.nc} columns, {mesh.nl} layers, base {mesh.depths[-1]:.0f} m "
           f"below the surface")
    if mesh.settings.infinite_borders:
        txt += f", outer columns extended by {mesh.settings.edge_extension / 1000:g} km"
    txt += "). The anomaly of each cell was computed with the polygon line integral (Talwani et al., 1959). "
    txt += (f"Algorithm: {METHODS.get(st.method, st.method)}, stabiliser {st.norm}, "
            f"horizontal and vertical smoothing weights {st.horizontal_weight:g} and {st.vertical_weight:g}, "
            + (f"minimum support weight {st.support_weight:g}, threshold {st.threshold:g}" if st.norm == "L0"
               else f"smallness {st.smallness:g}"))
    if res.stats.get("edge_threshold") is not None:
        txt += (f", edge threshold {res.stats['edge_threshold']:.2g} "
                f"({'automatic' if not st.edge_threshold else 'set by the user'})")
    if st.depth_beta:
        txt += f", depth weighting exponent {st.depth_beta:g}"
    txt += f"; limits {st.lower:g} to {st.upper:g} {punit}. "
    if st.tradeoff == "target":
        txt += (f"The trade-off was chosen so that the misfit normalised by the data uncertainty "
                f"({st.sigma0():g} {unit}) reaches {st.target_chi:g} (Constable et al., 1987). ")
    elif st.tradeoff == "lcurve":
        txt += "The trade-off was taken at the corner of the L-curve (Hansen and O'Leary, 1993). "
    else:
        txt += f"The trade-off was fixed (smoothing factor {st.smoothing:g}). "
    if st.dc == "invert":
        txt += (f"A constant shift was fitted with the model ({res.dc:.3g} {unit}); it trades off against a uniform "
                f"{prop}, so only differences of {prop} within the model are determined. ")
    if "rms" in s:
        txt += (f"The final misfit is {s['rms']:.3g} {unit} RMS (largest {s['max_abs']:.3g} {unit} at "
                f"{s['max_at_s']:.0f} m)")
        sat = s.get("saturation", {})
        if sat.get("n_at_limit"):
            txt += f"; {sat['n_at_limit']} cells ({sat['share_percent']:.1f} %) reached a limit"
        txt += ". "
    txt += ("A 2-D potential field model has no depth resolution of its own: depth structure comes from the "
            "regularisation, the depth weighting and the limits.")
    return txt
