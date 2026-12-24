"""Gridding of scattered x, y, z data (grid_data.m, gridfit.m).

``gridfit`` is a Python port of John D'Errico's gridfit (BSD licence), which
Potensoft shipped: a smooth surface is fitted by least squares to the data
(interpolation equations: triangle, bilinear or nearest) plus a regulariser
(gradient, diffusion/laplacian or springs) weighted by ``smoothness``.
The scipy based methods (linear/cubic/nearest triangulation and a thin-plate
spline) are added for comparison.

Added since: inverse distance, kriging, minimum curvature, modified Shepard,
radial basis functions, moving average, polynomial regression and local
polynomial, implemented here so that no other program is needed.  Natural neighbour interpolation is not available (SciPy has no
implementation); Delaunay linear and Clough-Tocher cover the triangulation
family.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr, spsolve

from .grid import Grid

GRIDFIT_INTERP = ("triangle", "bilinear", "nearest")
GRIDFIT_REGULARIZERS = ("gradient", "diffusion", "springs")
METHODS = {
    "gridfit_triangle": "Gridfit, triangle (Potensoft default)",
    "gridfit_bilinear": "Gridfit, bilinear",
    "gridfit_nearest": "Gridfit, nearest",
    "mincurv": "Minimum curvature with tension",
    "kriging": "Ordinary kriging",
    "idw": "Inverse distance to a power",
    "shepard": "Modified Shepard",
    "rbf": "Radial basis function",
    "linear": "Delaunay linear (triangulation)",
    "cubic": "Clough-Tocher cubic",
    "nearest": "Nearest neighbour",
    "moving_average": "Moving average",
    "local_poly": "Local polynomial",
    "polynomial": "Polynomial regression",
}
RBF_KERNELS = ("thin_plate_spline", "multiquadric", "inverse_multiquadric", "gaussian", "inverse_quadratic",
               "linear", "cubic", "quintic")
VARIOGRAM_MODELS = ("spherical", "exponential", "gaussian", "linear")

# options of each method for the gridding dialog: (name, label, kind, default, minimum, maximum, choices)
METHOD_OPTIONS = {
    "gridfit_triangle": [("smoothness", "Smoothness", "float", 1.0, 1e-6, 1e6, None)],
    "gridfit_bilinear": [("smoothness", "Smoothness", "float", 1.0, 1e-6, 1e6, None)],
    "gridfit_nearest": [("smoothness", "Smoothness", "float", 1.0, 1e-6, 1e6, None)],
    "mincurv": [("tension", "Tension (0 = pure minimum curvature, 1 = harmonic)", "float", 0.25, 0.0, 1.0, None)],
    "kriging": [("model", "Variogram model", "choice", "spherical", None, None, VARIOGRAM_MODELS),
                ("neighbors", "Neighbours per node", "int", 16, 3, 200, None),
                ("nugget", "Nugget (blank = fitted)", "float", None, 0.0, None, None),
                ("range", "Range (blank = fitted)", "float", None, 0.0, None, None),
                ("sill", "Sill (blank = fitted)", "float", None, 0.0, None, None)],
    "idw": [("power", "Power", "float", 2.0, 0.1, 10.0, None),
            ("neighbors", "Neighbours per node (0 = all, up to 2000)", "int", 12, 0, 2000, None),
            ("radius", "Search radius (blank = unlimited)", "float", None, 0.0, None, None)],
    "shepard": [("nq", "Neighbours for the nodal quadratics", "int", 13, 6, 100, None),
                ("nw", "Neighbours for the weights", "int", 19, 3, 200, None)],
    "rbf": [("kernel", "Kernel", "choice", "thin_plate_spline", None, None, RBF_KERNELS),
            ("smoothness", "Smoothing (0 = exact)", "float", 0.0, 0.0, 1e6, None),
            ("neighbors", "Neighbours (0 = all points)", "int", 200, 0, 5000, None)],
    "linear": [], "cubic": [], "nearest": [],
    "moving_average": [("radius", "Search radius (blank = 2 node spacings)", "float", None, 0.0, None, None),
                       ("min_points", "Minimum number of points", "int", 1, 1, 1000, None)],
    "local_poly": [("order", "Order", "choice", 1, None, None, (1, 2)),
                   ("neighbors", "Neighbours per node", "int", 16, 4, 500, None)],
    "polynomial": [("order", "Order", "choice", 2, None, None, (0, 1, 2, 3, 4, 5, 6))],
}


def gridfit(x, y, z, xnodes, ynodes, smoothness: float = 1.0, interp: str = "triangle",
            regularizer: str = "gradient", solver: str = "normal", extend: bool = True,
            autoscale: bool = True):
    """Fit a surface z(x, y) on the nodes ``xnodes`` x ``ynodes``.

    Returns an array of shape (len(ynodes), len(xnodes)).
    """
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    z = np.asarray(z, float).ravel()
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[ok], y[ok], z[ok]
    if x.size < 3:
        raise ValueError("Insufficient data for surface estimation.")
    xnodes = np.array(xnodes, float).ravel()
    ynodes = np.array(ynodes, float).ravel()
    if np.any(np.diff(xnodes) <= 0) or np.any(np.diff(ynodes) <= 0):
        raise ValueError("xnodes and ynodes must be monotone increasing")
    if extend:
        xnodes[0] = min(xnodes[0], x.min())
        xnodes[-1] = max(xnodes[-1], x.max())
        ynodes[0] = min(ynodes[0], y.min())
        ynodes[-1] = max(ynodes[-1], y.max())
    else:
        keep = (x >= xnodes[0]) & (x <= xnodes[-1]) & (y >= ynodes[0]) & (y <= ynodes[-1])
        x, y, z = x[keep], y[keep], z[keep]
    nx, ny = xnodes.size, ynodes.size
    ngrid = nx * ny
    dx = np.diff(xnodes)
    dy = np.diff(ynodes)
    xscale = dx.mean() if autoscale else 1.0
    yscale = dy.mean() if autoscale else 1.0
    n = x.size

    # cell indices (0-based), as histc with the last node folded back
    indx = np.clip(np.searchsorted(xnodes, x, side="right") - 1, 0, nx - 2)
    indy = np.clip(np.searchsorted(ynodes, y, side="right") - 1, 0, ny - 2)
    # node numbering: MATLAB column-major ind = iy + ny*ix (0-based)
    ind = indy + ny * indx
    tx = np.clip((x - xnodes[indx]) / dx[indx], 0, 1)
    ty = np.clip((y - ynodes[indy]) / dy[indy], 0, 1)
    rows = np.arange(n)

    if interp == "triangle":
        k = tx > ty
        L = np.where(k, ny, 1)
        t1 = np.minimum(tx, ty)
        t2 = np.maximum(tx, ty)
        A = sparse.csr_matrix((np.concatenate([1 - t2, t1, t2 - t1]),
                               (np.tile(rows, 3), np.concatenate([ind, ind + ny + 1, ind + L]))),
                              shape=(n, ngrid))
    elif interp == "nearest":
        # The gridfit version shipped with Potensoft used round(1-ty) + round(1-tx)*ny,
        # which selects the *farthest* corner of the cell; the nearest node is:
        k = (np.round(ty) + np.round(tx) * ny).astype(int)
        A = sparse.csr_matrix((np.ones(n), (rows, ind + k)), shape=(n, ngrid))
    elif interp == "bilinear":
        A = sparse.csr_matrix((np.concatenate([(1 - tx) * (1 - ty), (1 - tx) * ty, tx * (1 - ty), tx * ty]),
                               (np.tile(rows, 4), np.concatenate([ind, ind + 1, ind + ny, ind + ny + 1]))),
                              shape=(n, ngrid))
    else:
        raise ValueError(f"interp must be one of {GRIDFIT_INTERP}")

    def node(i, j):  # i: x index, j: y index (0-based)
        return j + ny * i

    blocks = []
    if regularizer in ("gradient", "diffusion", "laplacian"):
        # second differences in y
        I, J = np.meshgrid(np.arange(nx), np.arange(1, ny - 1), indexing="xy")
        I, J = I.ravel(), J.ravel()
        idx = node(I, J)
        dy1 = dy[J - 1] / yscale
        dy2 = dy[J] / yscale
        vals_y = np.concatenate([-2 / (dy1 * (dy1 + dy2)), 2 / (dy1 * dy2), -2 / (dy2 * (dy1 + dy2))])
        cols_y = np.concatenate([idx - 1, idx, idx + 1])
        # second differences in x
        I2, J2 = np.meshgrid(np.arange(1, nx - 1), np.arange(ny), indexing="xy")
        I2, J2 = I2.ravel(), J2.ravel()
        idx2 = node(I2, J2)
        dx1 = dx[I2 - 1] / xscale
        dx2 = dx[I2] / xscale
        vals_x = np.concatenate([-2 / (dx1 * (dx1 + dx2)), 2 / (dx1 * dx2), -2 / (dx2 * (dx1 + dx2))])
        cols_x = np.concatenate([idx2 - ny, idx2, idx2 + ny])
        if regularizer == "gradient":
            blocks.append(sparse.csr_matrix((vals_y, (np.tile(np.arange(idx.size), 3), cols_y)),
                                            shape=(idx.size, ngrid)))
            blocks.append(sparse.csr_matrix((vals_x, (np.tile(np.arange(idx2.size), 3), cols_x)),
                                            shape=(idx2.size, ngrid)))
        else:  # diffusion / laplacian: the two operators summed per node
            Ry = sparse.csr_matrix((vals_y, (np.tile(idx, 3), cols_y)), shape=(ngrid, ngrid))
            Rx = sparse.csr_matrix((vals_x, (np.tile(idx2, 3), cols_x)), shape=(ngrid, ngrid))
            blocks.append(Ry + Rx)
    elif regularizer == "springs":
        I, J = np.meshgrid(np.arange(nx), np.arange(ny - 1), indexing="xy")
        I, J = I.ravel(), J.ravel()
        idx = node(I, J)
        s = 1.0 / (dy[J] / yscale)
        m = idx.size
        blocks.append(sparse.csr_matrix((np.concatenate([-s, s]), (np.tile(np.arange(m), 2), np.concatenate([idx, idx + 1]))),
                                        shape=(m, ngrid)))
        I, J = np.meshgrid(np.arange(nx - 1), np.arange(ny), indexing="xy")
        I, J = I.ravel(), J.ravel()
        idx = node(I, J)
        s = 1.0 / (dx[I] / xscale)
        m = idx.size
        blocks.append(sparse.csr_matrix((np.concatenate([-s, s]), (np.tile(np.arange(m), 2), np.concatenate([idx, idx + ny]))),
                                        shape=(m, ngrid)))
        I, J = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="xy")
        I, J = I.ravel(), J.ravel()
        idx = node(I, J)
        s = 1.0 / np.sqrt((dx[I] / xscale) ** 2 + (dy[J] / yscale) ** 2)
        m = idx.size
        blocks.append(sparse.csr_matrix((np.concatenate([-s, s]), (np.tile(np.arange(m), 2), np.concatenate([idx, idx + ny + 1]))),
                                        shape=(m, ngrid)))
        blocks.append(sparse.csr_matrix((np.concatenate([-s, s]), (np.tile(np.arange(m), 2), np.concatenate([idx + 1, idx + ny]))),
                                        shape=(m, ngrid)))
    else:
        raise ValueError(f"regularizer must be one of {GRIDFIT_REGULARIZERS}")

    Areg = sparse.vstack(blocks).tocsr()
    NA = abs(A).sum(axis=0).max()
    NR = abs(Areg).sum(axis=0).max()
    Afull = sparse.vstack([A, Areg * (smoothness * NA / NR)]).tocsr()
    rhs = np.concatenate([z, np.zeros(Areg.shape[0])])
    if solver == "lsqr":
        sol = lsqr(Afull, rhs, atol=1e-12, btol=1e-12, iter_lim=max(10000, ngrid))[0]
    else:  # normal equations
        AtA = (Afull.T @ Afull).tocsc()
        sol = spsolve(AtA, Afull.T @ rhs)
    # sol is in MATLAB column-major node order: index j + ny*i
    return sol.reshape(nx, ny).T


def grid_scattered(x, y, z, nx: int, ny: int, xmin=None, xmax=None, ymin=None, ymax=None,
                   method: str = "gridfit_triangle", smoothness: float = 1.0, name: str = "gridded",
                   blank_outside_hull: bool = False, **options) -> Grid:
    """Grid scattered data on a regular grid of nx by ny nodes.

    ``options`` are the method options listed in :data:`METHOD_OPTIONS`.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    z = np.asarray(z, float)
    xmin = x.min() if xmin is None else xmin
    xmax = x.max() if xmax is None else xmax
    ymin = y.min() if ymin is None else ymin
    ymax = y.max() if ymax is None else ymax
    xn = np.linspace(xmin, xmax, int(nx))
    yn = np.linspace(ymin, ymax, int(ny))
    if method.startswith("gridfit"):
        interp = method.split("_", 1)[1] if "_" in method else "triangle"
        # extend=False keeps the node positions exactly on the requested extent
        zz = gridfit(x, y, z, xn, yn, smoothness=smoothness, interp=interp, extend=False)
    elif method in ("linear", "cubic", "nearest"):
        from scipy.interpolate import griddata
        X, Y = np.meshgrid(xn, yn)
        zz = griddata((x, y), z, (X, Y), method=method)
        if method != "nearest" and np.isnan(zz).any() and not blank_outside_hull:
            zn = griddata((x, y), z, (X, Y), method="nearest")
            zz = np.where(np.isnan(zz), zn, zz)
    elif method == "rbf":
        zz = rbf_grid(x, y, z, xn, yn, options.get("kernel", "thin_plate_spline"), smoothness * 1e-3,
                      options.get("neighbors", 200))
    elif method in _EXTRA:
        ok = np.isfinite(z) & np.isfinite(x) & np.isfinite(y)
        zz = _EXTRA[method](x[ok], y[ok], z[ok], xn, yn, **options)
    else:
        raise ValueError(f"unknown method {method!r}")
    if blank_outside_hull:
        from scipy.spatial import Delaunay
        X, Y = np.meshgrid(xn, yn)
        tri = Delaunay(np.column_stack([x, y]))
        outside = tri.find_simplex(np.column_stack([X.ravel(), Y.ravel()])) < 0
        zz = zz.copy()
        zz.ravel()[outside] = np.nan
    return Grid(zz, xmin, xmax, ymin, ymax, name=name)


def detect_spacing(v):
    """Typical spacing of sorted unique coordinate values (helper for the gridding dialog)."""
    u = np.unique(np.round(np.asarray(v, float), 9))
    if u.size < 2:
        return 1.0
    d = np.diff(u)
    return float(np.median(d))



# ============================================================================ methods added to Potensoft's two
def _scaled(x, y, xn, yn):
    """Coordinates divided by one common length (keeps distances isotropic)."""
    L = max(np.ptp(x), np.ptp(y), 1e-300)
    return x / L, y / L, np.asarray(xn) / L, np.asarray(yn) / L, L


def rbf_grid(x, y, z, xn, yn, kernel: str = "thin_plate_spline", smoothing: float = 0.0, neighbors: int = 200):
    """Radial basis function interpolation (Hardy, 1971, for the multiquadric).

    Coordinates are scaled by one common length; the shape parameter of the
    multiquadric, inverse multiquadric, inverse quadratic and Gaussian kernels
    is the inverse of the mean nearest neighbour distance.
    """
    from scipy.interpolate import RBFInterpolator
    from scipy.spatial import cKDTree
    if kernel not in RBF_KERNELS:
        raise ValueError(f"unknown kernel {kernel!r}")
    ok = np.isfinite(z)
    x, y, z = np.asarray(x)[ok], np.asarray(y)[ok], np.asarray(z)[ok]
    xs, ys, xns, yns, _ = _scaled(x, y, xn, yn)
    pts = np.column_stack([xs, ys])
    kw = {}
    if kernel in ("multiquadric", "inverse_multiquadric", "inverse_quadratic", "gaussian"):
        d, _ = cKDTree(pts).query(pts, k=2)
        h = float(np.mean(d[:, 1])) or 1e-3
        kw["epsilon"] = 1.0 / h
    nb = None if not neighbors or neighbors >= len(z) else int(neighbors)
    f = RBFInterpolator(pts, z, kernel=kernel, smoothing=float(smoothing), neighbors=nb, **kw)
    X, Y = np.meshgrid(xns, yns)
    return f(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape)


def idw_grid(x, y, z, xn, yn, power: float = 2.0, neighbors: int = 12, radius=None):
    """Inverse distance to a power (Shepard, 1968): weights 1 / d^p; exact at the data points."""
    from scipy.spatial import cKDTree
    X, Y = np.meshgrid(xn, yn)
    q = np.column_stack([X.ravel(), Y.ravel()])
    tree = cKDTree(np.column_stack([x, y]))
    k = len(z) if not neighbors else min(int(neighbors), len(z))
    k = min(k, 2000)
    ub = np.inf if radius in (None, 0) else float(radius)
    d, idx = tree.query(q, k=k, distance_upper_bound=ub)
    if k == 1:
        d, idx = d[:, None], idx[:, None]
    valid = np.isfinite(d)
    idx = np.where(valid, idx, 0)
    zz = z[idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(valid, 1.0 / np.maximum(d, 1e-300) ** float(power), 0.0)
        out = np.sum(w * zz, axis=1) / np.sum(w, axis=1)
    hit = valid[:, 0] & (d[:, 0] <= 1e-12 * max(np.ptp(x), np.ptp(y), 1.0))
    out[hit] = zz[hit, 0]
    out[~valid.any(axis=1)] = np.nan
    return out.reshape(X.shape)


def moving_average_grid(x, y, z, xn, yn, radius=None, min_points: int = 1):
    """Mean of the data within ``radius`` of each node (blank with fewer than ``min_points``)."""
    from scipy.spatial import cKDTree
    X, Y = np.meshgrid(xn, yn)
    if radius in (None, 0):
        radius = 2.0 * max(abs(xn[1] - xn[0]), abs(yn[1] - yn[0]))
    tree = cKDTree(np.column_stack([x, y]))
    lists = tree.query_ball_point(np.column_stack([X.ravel(), Y.ravel()]), r=float(radius))
    out = np.full(X.size, np.nan)
    for i, l in enumerate(lists):
        if len(l) >= int(min_points) and len(l) > 0:
            out[i] = z[l].mean()
    return out.reshape(X.shape)


def polynomial_grid(x, y, z, xn, yn, order: int = 2):
    """Least squares polynomial surface of the data (Surfer's 'polynomial regression')."""
    from .trend import N_TERMS, _basis
    order = int(order)
    if order not in N_TERMS:
        raise ValueError("order must be 0 to 6")
    if len(z) < N_TERMS[order]:
        raise ValueError("not enough points for this order")
    xc, yc = x.mean(), y.mean()
    sx = max(np.ptp(x), 1e-300) / 2
    sy = max(np.ptp(y), 1e-300) / 2
    A = _basis((x - xc) / sx, (y - yc) / sy, order)
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    X, Y = np.meshgrid(xn, yn)
    return (_basis(((X - xc) / sx).ravel(), ((Y - yc) / sy).ravel(), order) @ coef).reshape(X.shape)


def local_poly_grid(x, y, z, xn, yn, order: int = 1, neighbors: int = 16):
    """Weighted local polynomial of order 1 or 2 through the nearest data of each node.

    Weights (1 - (d / R)^2)^2 with R just beyond the farthest neighbour used.
    """
    from scipy.spatial import cKDTree
    order = int(order)
    nterm = 3 if order == 1 else 6
    k = min(max(int(neighbors), nterm + 1), len(z))
    if k < nterm:
        raise ValueError("not enough points for a local polynomial")
    X, Y = np.meshgrid(xn, yn)
    q = np.column_stack([X.ravel(), Y.ravel()])
    d, idx = cKDTree(np.column_stack([x, y])).query(q, k=k)
    R = d[:, -1:] * 1.01 + 1e-300
    w = (1 - (d / R) ** 2) ** 2
    u = x[idx] - q[:, :1]
    v = y[idx] - q[:, 1:]
    s = np.maximum(np.max(np.abs(np.concatenate([u, v], axis=1)), axis=1, keepdims=True), 1e-300)
    u, v = u / s, v / s
    cols = [np.ones_like(u), u, v] + ([u * v, u ** 2, v ** 2] if order == 2 else [])
    A = np.stack(cols, axis=2) * np.sqrt(w)[:, :, None]
    b = z[idx] * np.sqrt(w)
    out = np.empty(len(q))
    for i0 in range(0, len(q), 20000):
        sl = slice(i0, i0 + 20000)
        AtA = np.einsum("nki,nkj->nij", A[sl], A[sl]) + 1e-12 * np.eye(nterm)
        Atb = np.einsum("nki,nk->ni", A[sl], b[sl])
        out[sl] = np.linalg.solve(AtA, Atb[..., None])[:, 0, 0]
    return out.reshape(X.shape)


def shepard_grid(x, y, z, xn, yn, nq: int = 13, nw: int = 19):
    """Modified quadratic Shepard method (Franke and Nielson, 1980).

    Each datum carries a quadratic nodal function fitted by weighted least
    squares to its ``nq`` nearest neighbours; the nodal functions are blended
    with the weights ((R - d)_+ / (R d))^2 over the ``nw`` nearest data.  Exact
    at the data points.
    """
    from scipy.spatial import cKDTree
    n = len(z)
    if n < 6:
        raise ValueError("the modified Shepard method needs at least 6 points")
    nq = min(int(nq), n - 1)
    nw = min(int(nw), n)
    pts = np.column_stack([x, y])
    tree = cKDTree(pts)
    # nodal quadratics Q_k(x) = z_k + a1 dx + a2 dy + a3 dx^2 + a4 dx dy + a5 dy^2
    d, idx = tree.query(pts, k=nq + 1)
    d, idx = d[:, 1:], idx[:, 1:]
    Rq = d[:, -1:] * 1.0001 + 1e-300
    wq = ((Rq - d) / (Rq * np.maximum(d, 1e-300))) ** 2
    du = x[idx] - x[:, None]
    dv = y[idx] - y[:, None]
    s = np.maximum(Rq, 1e-300)
    du, dv = du / s, dv / s
    A = np.stack([du, dv, du ** 2, du * dv, dv ** 2], axis=2) * np.sqrt(wq)[:, :, None]
    b = (z[idx] - z[:, None]) * np.sqrt(wq)
    AtA = np.einsum("nki,nkj->nij", A, A) + 1e-10 * np.eye(5)
    coef = np.linalg.solve(AtA, np.einsum("nki,nk->ni", A, b)[..., None])[..., 0]
    X, Y = np.meshgrid(xn, yn)
    q = np.column_stack([X.ravel(), Y.ravel()])
    dd, ii = tree.query(q, k=nw)
    if nw == 1:
        dd, ii = dd[:, None], ii[:, None]
    Rw = dd[:, -1:] * 1.0001 + 1e-300
    with np.errstate(divide="ignore", invalid="ignore"):
        w = (np.maximum(Rw - dd, 0) / (Rw * dd)) ** 2
    su = (q[:, :1] - x[ii]) / s[ii, 0]
    sv = (q[:, 1:] - y[ii]) / s[ii, 0]
    c = coef[ii]
    Q = z[ii] + c[..., 0] * su + c[..., 1] * sv + c[..., 2] * su ** 2 + c[..., 3] * su * sv + c[..., 4] * sv ** 2
    with np.errstate(invalid="ignore"):
        out = np.sum(w * Q, axis=1) / np.sum(w, axis=1)
    hit = dd[:, 0] <= 1e-12 * max(np.ptp(x), np.ptp(y), 1.0)
    out[hit] = z[ii[hit, 0]]
    return out.reshape(X.shape)


def _second_diff_rows(ny, nx):
    """Sparse 5-point Laplacian (one-directional second differences along the border) and first differences.

    At border nodes only the second difference along the border is used, so
    every node except the four corners carries a curvature condition; without
    it the border values of a pure minimum curvature surface (T = 0) are free
    and the surface swings between the data.
    """
    def d2(n):
        if n < 3:
            return sparse.csr_matrix((n, n))
        m = sparse.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(n, n), format="lil")
        m[0, :] = 0.0
        m[n - 1, :] = 0.0
        return m.tocsr()
    L = (sparse.kron(sparse.identity(ny), d2(nx)) + sparse.kron(d2(ny), sparse.identity(nx))).tocsr()
    keep = np.flatnonzero(np.diff(L.indptr) > 0)
    L = L[keep]
    Dx = sparse.kron(sparse.identity(ny), sparse.diags([-1.0, 1.0], [0, 1], shape=(nx - 1, nx)))
    Dy = sparse.kron(sparse.diags([-1.0, 1.0], [0, 1], shape=(ny - 1, ny)), sparse.identity(nx))
    return L, sparse.vstack([Dx, Dy]).tocsr()


def mincurv_grid(x, y, z, xn, yn, tension: float = 0.25, data_weight: float = 1e4):
    """Minimum curvature surface in tension (Briggs, 1974; Smith and Wessel, 1990).

    Minimises (1 - T) |Laplacian u|^2 + T |grad u|^2 over the grid while the
    bilinear interpolation of u matches the data (weighted least squares with
    a large data weight, so the surface passes through the data within a tiny
    fraction of their range).  T = 0 is Briggs' minimum curvature, T = 1 the
    harmonic surface without overshoot; 0.25 is the usual choice for potential
    field data.
    """
    from scipy.sparse.linalg import spsolve
    T = float(tension)
    if not 0 <= T <= 1:
        raise ValueError("tension must be between 0 and 1")
    nx, ny = len(xn), len(yn)
    dx = (xn[-1] - xn[0]) / (nx - 1)
    dy = (yn[-1] - yn[0]) / (ny - 1)
    inside = (x >= xn[0]) & (x <= xn[-1]) & (y >= yn[0]) & (y <= yn[-1])
    x, y, z = x[inside], y[inside], z[inside]
    if len(z) < 3:
        raise ValueError("fewer than three data points inside the grid")
    fx = np.clip((x - xn[0]) / dx, 0, nx - 1 - 1e-9)
    fy = np.clip((y - yn[0]) / dy, 0, ny - 1 - 1e-9)
    j0, i0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    tx, ty = fx - j0, fy - i0
    n = len(z)
    r = np.repeat(np.arange(n), 4)
    c = np.column_stack([i0 * nx + j0, i0 * nx + j0 + 1, (i0 + 1) * nx + j0, (i0 + 1) * nx + j0 + 1]).ravel()
    w = np.column_stack([(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty]).ravel()
    B = sparse.csr_matrix((w, (r, c)), shape=(n, nx * ny))
    L, D = _second_diff_rows(ny, nx)
    zm = float(np.mean(z))
    zs = max(float(np.std(z)), 1e-300)
    A = (data_weight * (B.T @ B) + (1 - T) * (L.T @ L) + T * (D.T @ D) + 1e-10 * sparse.identity(nx * ny)).tocsc()
    rhs = data_weight * (B.T @ ((z - zm) / zs))
    u = spsolve(A, rhs)
    return (u.reshape(ny, nx) * zs + zm)


def _variogram_model(model):
    def sph(h, n, s, a):
        h = np.asarray(h, float)
        r = np.where(h < a, 1.5 * h / a - 0.5 * (h / a) ** 3, 1.0)
        return n + (s - n) * r
    def exp_(h, n, s, a):
        return n + (s - n) * (1 - np.exp(-3 * np.asarray(h, float) / a))
    def gau(h, n, s, a):
        return n + (s - n) * (1 - np.exp(-3 * (np.asarray(h, float) / a) ** 2))
    def lin(h, n, s, a):
        return n + (s - n) * np.minimum(np.asarray(h, float) / a, 1.0)
    return {"spherical": sph, "exponential": exp_, "gaussian": gau, "linear": lin}[model]


def fit_variogram(x, y, z, model: str = "spherical", nlags: int = 15, max_points: int = 3000, seed: int = 0):
    """Experimental semivariogram and a weighted least squares model fit.

    Returns (nugget, sill, range, lags, gamma) with range the practical range.
    """
    from scipy.optimize import curve_fit
    rng = np.random.default_rng(seed)
    n = len(z)
    sel = rng.choice(n, max_points, replace=False) if n > max_points else np.arange(n)
    xs, ys, zs = x[sel], y[sel], z[sel]
    iu = np.triu_indices(len(zs), 1)
    h = np.hypot(xs[iu[0]] - xs[iu[1]], ys[iu[0]] - ys[iu[1]])
    g = 0.5 * (zs[iu[0]] - zs[iu[1]]) ** 2
    hmax = 0.5 * h.max()
    edges = np.linspace(0, hmax, nlags + 1)
    k = np.digitize(h, edges) - 1
    ok = (k >= 0) & (k < nlags)
    cnt = np.bincount(k[ok], minlength=nlags)
    gs = np.bincount(k[ok], weights=g[ok], minlength=nlags)
    hs = np.bincount(k[ok], weights=h[ok], minlength=nlags)
    keep = cnt > 0
    lags, gam, w = hs[keep] / cnt[keep], gs[keep] / cnt[keep], cnt[keep]
    var = float(np.var(z))
    f = _variogram_model(model)
    p0 = [0.05 * var, var, hmax / 2]
    try:
        p, _ = curve_fit(f, lags, gam, p0=p0, sigma=1 / np.sqrt(w), bounds=([0, 1e-12, 1e-12 * hmax],
                                                                            [var * 10, var * 10, hmax * 10]),
                         maxfev=20000)
    except Exception:
        p = p0
    nug, sill, rng_ = (float(v) for v in p)
    if nug > sill:
        nug, sill = sill, nug
    return nug, sill, rng_, lags, gam


def kriging_grid(x, y, z, xn, yn, model: str = "spherical", neighbors: int = 16, nugget=None, range=None,
                 sill=None, return_std: bool = False):
    """Ordinary kriging with a local neighbourhood (Matheron, 1963).

    The variogram is fitted to the data unless nugget, sill and range are
    given.  Duplicate points are averaged.  With ``return_std`` the kriging
    standard deviation is returned too.
    """
    from scipy.spatial import cKDTree
    if model not in VARIOGRAM_MODELS:
        raise ValueError(f"unknown variogram model {model!r}")
    # average duplicates
    key = np.round(np.column_stack([x, y]), 9)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    if len(uniq) < len(x):
        cnt = np.bincount(inv)
        z = np.bincount(inv, weights=z) / cnt
        x, y = uniq[:, 0], uniq[:, 1]
    n = len(z)
    if n < 3:
        raise ValueError("kriging needs at least three points")
    nug_f, sill_f, rng_f, _, _ = fit_variogram(x, y, z, model)
    nug = nug_f if nugget is None else float(nugget)
    sil = sill_f if sill is None else float(sill)
    rg = rng_f if range is None else float(range)
    if rg <= 0:
        raise ValueError("the range must be > 0")
    f = _variogram_model(model)
    k = min(int(neighbors), n)
    X, Y = np.meshgrid(xn, yn)
    q = np.column_stack([X.ravel(), Y.ravel()])
    d, idx = cKDTree(np.column_stack([x, y])).query(q, k=k)
    if k == 1:
        d, idx = d[:, None], idx[:, None]
    out = np.empty(len(q))
    sd = np.empty(len(q))
    eps = 1e-10 * max(sil, 1e-300)
    for i0 in np.arange(0, len(q), 5000):
        sl = slice(i0, i0 + 5000)
        ii = idx[sl]
        px, py = x[ii], y[ii]
        hh = np.hypot(px[:, :, None] - px[:, None, :], py[:, :, None] - py[:, None, :])
        G = f(hh, nug, sil, rg)
        G[:, np.arange(k), np.arange(k)] = 0.0          # gamma(0) = 0 (the nugget is a jump at h > 0)
        m = G.shape[0]
        A = np.zeros((m, k + 1, k + 1))
        A[:, :k, :k] = G - eps * np.eye(k)
        A[:, :k, k] = 1.0
        A[:, k, :k] = 1.0
        b = np.ones((m, k + 1))
        b[:, :k] = f(d[sl], nug, sil, rg)
        b[:, :k][d[sl] <= 1e-12 * max(np.ptp(x), np.ptp(y), 1.0)] = 0.0
        lam = np.linalg.solve(A, b[..., None])[..., 0]
        out[sl] = np.sum(lam[:, :k] * z[ii], axis=1)
        sd[sl] = np.sqrt(np.maximum(np.sum(lam * b, axis=1), 0.0))
    if return_std:
        return out.reshape(X.shape), sd.reshape(X.shape)
    return out.reshape(X.shape)


_EXTRA = {
    "idw": idw_grid,
    "mincurv": mincurv_grid,
    "kriging": kriging_grid,
    "shepard": shepard_grid,
    "moving_average": moving_average_grid,
    "local_poly": local_poly_grid,
    "polynomial": polynomial_grid,
}
