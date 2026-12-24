"""Smooth filling of blank nodes before FFT processing.

Why this matters
----------------
Every FFT operation needs a value at every node.  Potensoft 1.0 did not
recognise blank nodes at all (bug 22 in docs/BUG_REPORT.md); filling
them with the nearest valid value is the simplest remedy.  That surface is
continuous but its slope jumps at the data boundary and between neighbouring
fill cells, and derivative operators amplify exactly those jumps: in the
benchmark of docs/EDGE_EFFECTS.md the vertical derivative error next to
irregular survey boundaries was up to 1.5 times the RMS of the signal itself.

Method
------
Blank nodes are replaced by the polyharmonic interpolant of order ``order``:
the surface that minimises the discrete energy ``sum |grad^(order) u|^2`` while
honouring every valid node.  Order 2 is the minimum curvature surface (Briggs,
1974); order 3 additionally keeps the curvature continuous across the data
boundary, which is what a first vertical derivative is most sensitive to.  The
problem is solved on the grid enlarged by a frame of ``frame`` free nodes with
periodic boundaries, so the fill near the grid border is not forced towards the
opposite border.  Nodes farther than ``near`` cells from any valid node are pre
filled with a smoothed nearest value and held fixed, which bounds the size of
the sparse system for grids with large empty areas.  Results are cached, so
live previews only pay for the solve once per grid.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy import ndimage

FILL_METHODS = ("polyharmonic", "nearest")
FILL_LABELS = {
    "polyharmonic": "Smooth polyharmonic surface, continuous curvature (recommended)",
    "nearest": "Nearest valid value",
}

_CACHE: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
_CACHE_SIZE = 6
_ORDERING = "MMD_ATA"


def _lap1(n: int) -> sp.csr_matrix:
    """Periodic 1D second difference."""
    if n == 1:
        return sp.csr_matrix((1, 1))
    e = np.ones(n)
    m = sp.diags([e[:-1], -2.0 * e, e[:-1]], [-1, 0, 1], format="lil")
    m[0, n - 1] += 1.0
    m[n - 1, 0] += 1.0
    return m.tocsr()


def _operator(H: int, W: int, order: int) -> sp.csr_matrix:
    """(-L)^order for the periodic five point Laplacian L on an H x W grid."""
    neg_l = -(sp.kron(sp.identity(H, format="csr"), _lap1(W)) + sp.kron(_lap1(H), sp.identity(W, format="csr")))
    neg_l = neg_l.tocsr()
    a = neg_l
    for _ in range(order - 1):
        a = (a @ neg_l).tocsr()
    return a


def _key(z: np.ndarray, *params) -> tuple:
    h = hashlib.blake2b(np.ascontiguousarray(z).tobytes(), digest_size=16).hexdigest()
    return (z.shape, h) + params


def polyharmonic_fill(z: np.ndarray, order: int = 3, frame: int = 24, near: int = 48):
    """Fill NaN nodes of ``z`` with the polyharmonic interpolant of ``order`` (2 or 3).

    Returns (filled, mask) like :func:`potensoft.core.fft.fill_blanks`; valid
    nodes are returned unchanged.
    """
    if order not in (1, 2, 3):
        raise ValueError("order must be 1, 2 or 3")
    z = np.asarray(z, dtype=float)
    mask = ~np.isfinite(z)
    if not mask.any():
        return z.copy(), mask
    if mask.all():
        raise ValueError("Grid contains no valid data")
    key = _key(np.where(mask, np.inf, z), order, frame, near)
    hit = _CACHE.get(key)
    if hit is not None:
        _CACHE.move_to_end(key)
        return hit.copy(), mask

    ny, nx = z.shape
    F = int(frame)
    H, W = ny + 2 * F, nx + 2 * F
    mean = float(z[~mask].mean())
    vals = np.zeros((H, W))
    known = np.zeros((H, W), bool)
    vals[F:F + ny, F:F + nx] = np.where(mask, 0.0, z - mean)
    known[F:F + ny, F:F + nx] = ~mask

    # nodes far from every datum: smoothed nearest value, held fixed
    dist, (iy, ix) = ndimage.distance_transform_edt(~known, return_indices=True)
    far = (~known) & (dist > near)
    fixed = known.copy()
    if far.any():
        nearest = vals[iy, ix]
        smooth = ndimage.gaussian_filter(nearest, max(near / 2.0, 1.0), mode="wrap")
        vals[far] = smooth[far]
        fixed |= far
    unknown = ~fixed

    A = _operator(H, W, order)
    u = unknown.ravel()
    f = fixed.ravel()
    Au = A[u]
    Auu = Au[:, u].tocsc()
    rhs = -(Au[:, f] @ vals.ravel()[f])
    d = Auu.diagonal()
    eps = 1e-10 * float(d.mean())       # removes the null space of isolated corner nodes, if any
    Auu = Auu + eps * sp.identity(Auu.shape[0], format="csc")
    sol = spla.splu(Auu, permc_spec=_ORDERING).solve(rhs)
    out = vals.ravel().copy()
    out[u] = sol
    filled = out.reshape(H, W)[F:F + ny, F:F + nx] + mean
    filled[~mask] = z[~mask]

    _CACHE[key] = filled.copy()
    while len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last=False)
    return filled, mask


def fill(z: np.ndarray, method: str = "polyharmonic"):
    """Dispatch: 'polyharmonic' (order 3) or 'nearest' (Potensoft behaviour)."""
    if method == "nearest":
        from .fft import fill_blanks
        return fill_blanks(z)
    if method == "polyharmonic":
        return polyharmonic_fill(z, 3)
    raise ValueError(f"Unknown blank fill method {method!r}; use one of {FILL_METHODS}")


def clear_cache():
    _CACHE.clear()
