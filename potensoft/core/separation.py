"""Regional and residual separation: the finite element method and polynomial surfaces with statistics.

Finite element method (FEM)
---------------------------
The regional field is described inside one quadrilateral serendipity element
by the values at its nodes and the element shape functions (Mallick and
Sharma, 1999; applied to western Turkey by Kaftan et al., 2005)::

    g_regional(xi, eta) = sum_i N_i(xi, eta) g_i

with (xi, eta) in [-1, 1] x [-1, 1] the element coordinates of a map point.
Two elements are available:

* 8 nodes (quadratic serendipity), node 1 at the south west corner, counted
  anticlockwise: corners and edge mid points.  This is the element of
  Mallick and Sharma (1999).
* 12 nodes (cubic serendipity): corners and the third points of each edge,
  for regional fields with more curvature.

By default the nodes are the grid corners and the edge mid points, with the value
at the node.  In general

* any grid size works: node values are interpolated at the node positions;
* node values can be taken from a window around the node (mean, median or a
  local plane fit), so one noisy reading does not tilt the whole regional;
* the nodes can be moved anywhere (an isoparametric, possibly curved
  quadrilateral element), as Mallick and Sharma recommend for nodes that fall
  on a local anomaly; map points are mapped to (xi, eta) by Newton iteration;
* blank nodes are handled, and points outside the element are blanked or
  extrapolated as chosen.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .grid import Grid

# ============================================================================ reference elements
_T = 1.0 / 3.0
REFERENCE_NODES = {
    8: np.array([(-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0)], dtype=float),
    12: np.array([(-1, -1), (-_T, -1), (_T, -1), (1, -1), (1, -_T), (1, _T),
                  (1, 1), (_T, 1), (-_T, 1), (-1, 1), (-1, _T), (-1, -_T)], dtype=float),
}
NODE_MODES = {
    "node": "Value at the node",
    "plane": "Local plane fit in a window (robust, recommended for noisy data)",
    "median": "Median of a window",
    "mean": "Mean of a window",
}


def shape_functions(xi, eta, n_nodes: int = 8):
    """Shape functions N_i(xi, eta) of the 8 or 12 node serendipity element; shape (..., n_nodes)."""
    xi = np.asarray(xi, dtype=float)[..., None]
    eta = np.asarray(eta, dtype=float)[..., None]
    ref = REFERENCE_NODES[n_nodes]
    a, b = ref[:, 0], ref[:, 1]
    if n_nodes == 8:
        corner = (a != 0) & (b != 0)
        N = np.where(corner, 0.25 * (1 + xi * a) * (1 + eta * b) * (xi * a + eta * b - 1), 0.0)
        N = np.where(a == 0, 0.5 * (1 - xi ** 2) * (1 + eta * b), N)
        N = np.where(b == 0, 0.5 * (1 + xi * a) * (1 - eta ** 2), N)
        return N
    if n_nodes == 12:
        corner = (np.abs(a) == 1) & (np.abs(b) == 1)
        N = np.where(corner, (1 + xi * a) * (1 + eta * b) * (9 * (xi ** 2 + eta ** 2) - 10) / 32.0, 0.0)
        xedge = (np.abs(a) < 1) & (np.abs(b) == 1)      # nodes on the south and north edges
        yedge = (np.abs(a) == 1) & (np.abs(b) < 1)      # nodes on the west and east edges
        N = np.where(xedge, 9.0 / 32.0 * (1 + eta * b) * (1 - xi ** 2) * (1 + 9 * xi * a), N)
        N = np.where(yedge, 9.0 / 32.0 * (1 + xi * a) * (1 - eta ** 2) * (1 + 9 * eta * b), N)
        return N
    raise ValueError("the element must have 8 or 12 nodes")


def shape_derivatives(xi, eta, n_nodes: int = 8):
    """Return (dN/dxi, dN/deta), each of shape (..., n_nodes)."""
    xi = np.asarray(xi, dtype=float)[..., None]
    eta = np.asarray(eta, dtype=float)[..., None]
    ref = REFERENCE_NODES[n_nodes]
    a, b = ref[:, 0], ref[:, 1]
    if n_nodes == 8:
        corner = (a != 0) & (b != 0)
        dxi = np.where(corner, 0.25 * a * (1 + eta * b) * (2 * xi * a + eta * b), 0.0)
        deta = np.where(corner, 0.25 * b * (1 + xi * a) * (xi * a + 2 * eta * b), 0.0)
        dxi = np.where(a == 0, -xi * (1 + eta * b), dxi)
        deta = np.where(a == 0, 0.5 * b * (1 - xi ** 2), deta)
        dxi = np.where(b == 0, 0.5 * a * (1 - eta ** 2), dxi)
        deta = np.where(b == 0, -eta * (1 + xi * a), deta)
        return dxi, deta
    if n_nodes == 12:
        corner = (np.abs(a) == 1) & (np.abs(b) == 1)
        s = 9 * (xi ** 2 + eta ** 2) - 10
        dxi = np.where(corner, (1 + eta * b) * (a * s + 18 * xi * (1 + xi * a)) / 32.0, 0.0)
        deta = np.where(corner, (1 + xi * a) * (b * s + 18 * eta * (1 + eta * b)) / 32.0, 0.0)
        xedge = (np.abs(a) < 1) & (np.abs(b) == 1)
        yedge = (np.abs(a) == 1) & (np.abs(b) < 1)
        c = 9.0 / 32.0
        dxi = np.where(xedge, c * (1 + eta * b) * (-2 * xi * (1 + 9 * xi * a) + 9 * a * (1 - xi ** 2)), dxi)
        deta = np.where(xedge, c * b * (1 - xi ** 2) * (1 + 9 * xi * a), deta)
        dxi = np.where(yedge, c * a * (1 - eta ** 2) * (1 + 9 * eta * b), dxi)
        deta = np.where(yedge, c * (1 + xi * a) * (-2 * eta * (1 + 9 * eta * b) + 9 * b * (1 - eta ** 2)), deta)
        return dxi, deta
    raise ValueError("the element must have 8 or 12 nodes")


def default_nodes(xmin: float, xmax: float, ymin: float, ymax: float, n_nodes: int = 8) -> np.ndarray:
    """Node coordinates of a rectangular element covering [xmin, xmax] x [ymin, ymax]."""
    ref = REFERENCE_NODES[n_nodes]
    xc, yc = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    a, b = 0.5 * (xmax - xmin), 0.5 * (ymax - ymin)
    return np.column_stack([xc + a * ref[:, 0], yc + b * ref[:, 1]])


def parse_nodes(text: str, n_nodes: int) -> Optional[np.ndarray]:
    """Parse 'x y' pairs separated by semicolons or new lines; None for an empty text."""
    if text is None or not str(text).strip():
        return None
    parts = [p for p in str(text).replace("\n", ";").split(";") if p.strip()]
    pts = []
    for p in parts:
        vals = p.replace(",", " ").split()
        if len(vals) != 2:
            raise ValueError(f"each node needs 'x y': {p.strip()!r}")
        pts.append((float(vals[0]), float(vals[1])))
    if len(pts) != n_nodes:
        raise ValueError(f"{len(pts)} node positions given; the {n_nodes} node element needs {n_nodes}")
    return np.array(pts, dtype=float)


def format_nodes(nodes: np.ndarray) -> str:
    return "; ".join(f"{x:.6g} {y:.6g}" for x, y in np.asarray(nodes))


# ============================================================================ geometry
def map_to_element(x, y, nodes: np.ndarray, iterations: int = 30, tol: float = 1e-10):
    """Element coordinates (xi, eta) of map points by Newton iteration on the isoparametric map.

    Returns (xi, eta, converged).  Rectangular elements converge in one or
    two steps; for curved elements the start is the bilinear corner map.
    """
    nodes = np.asarray(nodes, dtype=float)
    n = len(nodes)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    shape = x.shape
    px, py = x.ravel(), y.ravel()
    # start: bilinear inverse of the corners is not closed form; use the corner bounding box
    corners = nodes[[0, 3, 6, 9]] if n == 12 else nodes[[0, 2, 4, 6]]
    cx0, cx1 = corners[:, 0].min(), corners[:, 0].max()
    cy0, cy1 = corners[:, 1].min(), corners[:, 1].max()
    xi = 2 * (px - cx0) / max(cx1 - cx0, 1e-300) - 1
    eta = 2 * (py - cy0) / max(cy1 - cy0, 1e-300) - 1
    scale = max(cx1 - cx0, cy1 - cy0, 1e-300)
    conv = np.zeros(px.shape, dtype=bool)
    for _ in range(iterations):
        N = shape_functions(xi, eta, n)
        dxi, deta = shape_derivatives(xi, eta, n)
        fx = N @ nodes[:, 0] - px
        fy = N @ nodes[:, 1] - py
        j11 = dxi @ nodes[:, 0]
        j12 = deta @ nodes[:, 0]
        j21 = dxi @ nodes[:, 1]
        j22 = deta @ nodes[:, 1]
        det = j11 * j22 - j12 * j21
        with np.errstate(divide="ignore", invalid="ignore"):
            dxi_step = (j22 * fx - j12 * fy) / det
            deta_step = (-j21 * fx + j11 * fy) / det
        bad = ~np.isfinite(dxi_step) | ~np.isfinite(deta_step)
        dxi_step[bad] = 0.0
        deta_step[bad] = 0.0
        # damp very large steps (points far outside a curved element)
        step = np.maximum(np.abs(dxi_step), np.abs(deta_step))
        damp = 1.0 / np.maximum(step, 1.0)
        xi = xi - damp * dxi_step
        eta = eta - damp * deta_step
        conv = (np.hypot(fx, fy) <= tol * scale) & ~bad
        if conv.all():
            break
    N = shape_functions(xi, eta, n)
    resid = np.hypot(N @ nodes[:, 0] - px, N @ nodes[:, 1] - py)
    conv = resid <= 1e-7 * scale
    return xi.reshape(shape), eta.reshape(shape), conv.reshape(shape)


def check_element(nodes: np.ndarray, samples: int = 25) -> float:
    """Smallest Jacobian determinant over the element divided by the largest; raise if it folds."""
    nodes = np.asarray(nodes, dtype=float)
    n = len(nodes)
    s = np.linspace(-1, 1, samples)
    XI, ETA = np.meshgrid(s, s)
    dxi, deta = shape_derivatives(XI, ETA, n)
    det = (dxi @ nodes[:, 0]) * (deta @ nodes[:, 1]) - (deta @ nodes[:, 0]) * (dxi @ nodes[:, 1])
    if not np.all(np.isfinite(det)) or det.max() <= 0:
        raise ValueError("the element nodes must run anticlockwise from the south west corner")
    if det.min() <= 0:
        raise ValueError("the element folds over itself: move the nodes so that the edges do not cross")
    return float(det.min() / det.max())


# ============================================================================ node values
def _window(grid: Grid, x: float, y: float, half: int):
    j = int(round((x - grid.xmin) / grid.dx))
    i = int(round((y - grid.ymin) / grid.dy))
    j = min(max(j, 0), grid.nx - 1)
    i = min(max(i, 0), grid.ny - 1)
    i0, i1 = max(i - half, 0), min(i + half + 1, grid.ny)
    j0, j1 = max(j - half, 0), min(j + half + 1, grid.nx)
    X, Y = grid.meshgrid()
    return X[i0:i1, j0:j1].ravel(), Y[i0:i1, j0:j1].ravel(), grid.z[i0:i1, j0:j1].ravel()


def node_values(grid: Grid, nodes: np.ndarray, mode: str = "node", window: int = 3) -> np.ndarray:
    """Field value at each node.

    ``mode`` 'node': bilinear interpolation at the node (the grid value when the
    node is on a grid node); 'mean', 'median': statistic of the valid values in
    a window of ``window`` x ``window`` cells around the node; 'plane': a least
    squares plane through that window evaluated at the node, which is not
    biased by a regional slope even where the window is one-sided (corners).
    """
    if mode not in NODE_MODES:
        raise ValueError(f"unknown node value mode {mode!r}")
    nodes = np.asarray(nodes, dtype=float)
    out = np.empty(len(nodes))
    half = max(int(window) // 2, 0)
    for k, (x, y) in enumerate(nodes):
        if not (grid.xmin - 1e-9 * abs(grid.dx) <= x <= grid.xmax + 1e-9 * abs(grid.dx)
                and grid.ymin - 1e-9 * abs(grid.dy) <= y <= grid.ymax + 1e-9 * abs(grid.dy)):
            raise ValueError(f"node {k + 1} at ({x:.6g}, {y:.6g}) lies outside the grid")
        if mode == "node":
            v = float(grid.value_at(np.array([x]), np.array([y]))[0])
            if not np.isfinite(v):
                wx, wy, wz = _window(grid, x, y, 1)
                ok = np.isfinite(wz)
                if not ok.any():
                    raise ValueError(f"node {k + 1} at ({x:.6g}, {y:.6g}) falls on blank data: move it")
                d = np.hypot(wx[ok] - x, wy[ok] - y)
                v = float(wz[ok][np.argmin(d)])
            out[k] = v
            continue
        wx, wy, wz = _window(grid, x, y, half)
        ok = np.isfinite(wz)
        if not ok.any():
            raise ValueError(f"no data in the window of node {k + 1} at ({x:.6g}, {y:.6g}): move it")
        if mode == "mean":
            out[k] = float(np.mean(wz[ok]))
        elif mode == "median":
            out[k] = float(np.median(wz[ok]))
        else:   # plane
            if ok.sum() < 3 or np.ptp(wx[ok]) == 0 or np.ptp(wy[ok]) == 0:
                out[k] = float(np.mean(wz[ok]))
            else:
                A = np.column_stack([np.ones(ok.sum()), wx[ok] - x, wy[ok] - y])
                coef, *_ = np.linalg.lstsq(A, wz[ok], rcond=None)
                out[k] = float(coef[0])
    return out


# ============================================================================ the method
@dataclass
class FEMResult:
    regional: Grid
    residual: Grid
    nodes: np.ndarray          # (n, 2) node coordinates
    values: np.ndarray         # node values used
    correlation: float         # Pearson r between the data and the regional
    quality: float             # min/max Jacobian determinant (1 for a parallelogram)
    outside: int               # grid nodes outside the element

    def report(self) -> str:
        lines = [f"FEM regional with {len(self.nodes)} nodes; correlation data/regional r = {self.correlation:.4f}"]
        if self.outside:
            lines.append(f"{self.outside} grid nodes lie outside the element")
        lines.append("node  x  y  value")
        for k, ((x, y), v) in enumerate(zip(self.nodes, self.values)):
            lines.append(f"{k + 1}  {x:.6g}  {y:.6g}  {v:.6g}")
        return "\n".join(lines)


def fem_regional(grid: Grid, n_nodes: int = 8, nodes: Optional[Sequence] = None, mode: str = "node",
                 window: int = 3, outside: str = "blank") -> FEMResult:
    """Regional field by the finite element method (Mallick and Sharma, 1999).

    ``nodes``: (n, 2) node coordinates, anticlockwise from the south west
    corner; default the grid corners and edge points.  ``outside``: 'blank' or
    'extrapolate' for grid nodes outside the element.
    """
    if n_nodes not in REFERENCE_NODES:
        raise ValueError("the element must have 8 or 12 nodes")
    if nodes is None:
        nodes = default_nodes(grid.xmin, grid.xmax, grid.ymin, grid.ymax, n_nodes)
    nodes = np.asarray(nodes, dtype=float)
    if nodes.shape != (n_nodes, 2):
        raise ValueError(f"the {n_nodes} node element needs {n_nodes} (x, y) nodes")
    quality = check_element(nodes)
    vals = node_values(grid, nodes, mode, window)
    X, Y = grid.meshgrid()
    xi, eta, conv = map_to_element(X, Y, nodes)
    inside = conv & (np.abs(xi) <= 1 + 1e-9) & (np.abs(eta) <= 1 + 1e-9)
    reg = shape_functions(xi, eta, n_nodes) @ vals
    if outside == "blank":
        reg = np.where(inside, reg, np.nan)
    elif outside == "extrapolate":
        reg = np.where(conv, reg, np.nan)
    else:
        raise ValueError("outside must be 'blank' or 'extrapolate'")
    res = grid.z - reg
    ok = np.isfinite(grid.z) & np.isfinite(reg)
    r = float(np.corrcoef(grid.z[ok], reg[ok])[0, 1]) if ok.sum() > 2 and np.ptp(reg[ok]) > 0 else float("nan")
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    return FEMResult(grid.copy(z=reg, name=f"{base}_fem_regional"), grid.copy(z=res, name=f"{base}_fem_residual"),
                     nodes, vals, r, quality, int((~inside & np.isfinite(grid.z)).sum()))


def fem_regional_profile(distance, values, n_nodes: int = 3, node_positions=None, mode: str = "node",
                         window: int = 3):
    """One dimensional finite element regional along a profile.

    ``n_nodes`` 3 (quadratic) or 4 (cubic) Lagrange element over the profile;
    node values are taken as in :func:`node_values` (window in samples).
    Returns (regional, node_positions, node_values).
    """
    s = np.asarray(distance, dtype=float)
    v = np.asarray(values, dtype=float)
    if n_nodes not in (2, 3, 4):
        raise ValueError("the profile element must have 2, 3 or 4 nodes")
    ok = np.isfinite(v)
    if ok.sum() < n_nodes:
        raise ValueError("too few valid samples")
    if node_positions is None:
        node_positions = np.linspace(s[ok].min(), s[ok].max(), n_nodes)
    node_positions = np.asarray(node_positions, dtype=float)
    if len(node_positions) != n_nodes or np.any(np.diff(node_positions) <= 0):
        raise ValueError(f"give {n_nodes} increasing node positions")
    half = max(int(window) // 2, 0)
    nv = np.empty(n_nodes)
    for k, p in enumerate(node_positions):
        if mode == "node":
            nv[k] = float(np.interp(p, s[ok], v[ok]))
            continue
        i = int(np.argmin(np.abs(s - p)))
        sel = slice(max(i - half, 0), min(i + half + 1, len(s)))
        ss, vv = s[sel], v[sel]
        g = np.isfinite(vv)
        if not g.any():
            raise ValueError(f"no data around node {k + 1}")
        if mode == "mean":
            nv[k] = vv[g].mean()
        elif mode == "median":
            nv[k] = np.median(vv[g])
        else:
            if g.sum() >= 2 and np.ptp(ss[g]) > 0:
                c = np.polyfit(ss[g] - p, vv[g], 1)
                nv[k] = c[-1]
            else:
                nv[k] = vv[g].mean()
    # Lagrange basis on the node positions
    reg = np.zeros_like(s)
    for k in range(n_nodes):
        L = np.ones_like(s)
        for m in range(n_nodes):
            if m != k:
                L *= (s - node_positions[m]) / (node_positions[k] - node_positions[m])
        reg += nv[k] * L
    return reg, node_positions, nv


# ============================================================================ polynomial with statistics
@dataclass
class TrendStats:
    r2: float           # coefficient of determination of the fit
    f: float            # F statistic of the regression
    p: float            # its p value
    r: float            # Pearson r between data and regional
    n: int
    terms: int

    def report(self) -> str:
        p = "< 1e-16" if self.p < 1e-16 else f"{self.p:.3g}"
        return (f"R^2 = {self.r2:.4f}; F = {self.f:.4g} (p {p}, {self.terms - 1} and {self.n - self.terms} d.f.); "
                f"correlation data/regional r = {self.r:.4f}")


def trend_statistics(data: np.ndarray, fitted: np.ndarray, terms: int) -> TrendStats:
    ok = np.isfinite(data) & np.isfinite(fitted)
    y, yh = data[ok], fitted[ok]
    n = int(ok.sum())
    sst = float(np.sum((y - y.mean()) ** 2))
    sse = float(np.sum((y - yh) ** 2))
    ssr = max(sst - sse, 0.0)
    r2 = ssr / sst if sst > 0 else float("nan")
    df1, df2 = terms - 1, n - terms
    if df1 > 0 and df2 > 0 and sse > 0:
        f = (ssr / df1) / (sse / df2)
        from scipy.stats import f as fdist
        p = float(fdist.sf(f, df1, df2))
    else:
        f, p = float("nan"), float("nan")
    r = float(np.corrcoef(y, yh)[0, 1]) if n > 2 and np.ptp(yh) > 0 else float("nan")
    return TrendStats(r2, f, p, r, n, terms)
