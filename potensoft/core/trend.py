"""Polynomial trend surfaces (remove_trend.m, trendrem.m).

Basis order (as in Potensoft): 1, x, y, xy, x^2, y^2, x^2 y, x y^2, x^3, y^3,
then for orders 4 to 6 the terms of each
total degree d, x^d, x^(d-1) y, ..., y^d.
The fit uses least squares on centred and scaled coordinates (numerically
stable).  Up to order 3 the coefficients are reported in real map
coordinates; above that the expansion into map coordinates loses all
precision, so the equation is given in the scaled coordinates
u = (x - xc) / sx and v = (y - yc) / sy.

The MATLAB version built the normal equations by hand; for order 3 one entry
of the matrix was wrong (sx2y instead of sx2y2 at row 4, column 4), so cubic
trends were not least-squares fits.  See docs/BUG_REPORT.md.
"""
from __future__ import annotations

import numpy as np

from .grid import Grid

MAX_ORDER = 6
_POWERS = [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (2, 1), (1, 2), (3, 0), (0, 3)]
for _d in range(4, MAX_ORDER + 1):
    _POWERS += [(_d - _b, _b) for _b in range(_d + 1)]
N_TERMS = {n: (n + 1) * (n + 2) // 2 for n in range(MAX_ORDER + 1)}


def _term_name(a, b, xs="x", ys="y"):
    parts = []
    if a:
        parts.append(xs if a == 1 else f"{xs}^{a}")
    if b:
        parts.append(ys if b == 1 else f"{ys}^{b}")
    return "".join(parts) or "1"


TERMS = [_term_name(a, b) for a, b in _POWERS]


def _basis(x, y, order):
    return np.column_stack([x ** a * y ** b for a, b in _POWERS[:N_TERMS[order]]])


def fit_trend(grid: Grid, order: int = 1, return_scaled: bool = False):
    """Fit a polynomial trend surface. Returns (trend_array, coefficients_in_map_units).

    For orders above 3 the coefficients are those of the scaled coordinates;
    ``return_scaled`` also returns (xc, yc, sx, sy) and the scaled coefficients.
    """
    if order not in N_TERMS:
        raise ValueError(f"trend order must be 0 to {MAX_ORDER}")
    X, Y = grid.meshgrid()
    ok = np.isfinite(grid.z)
    if ok.sum() < N_TERMS[order]:
        raise ValueError("not enough valid nodes for this trend order")
    xc, yc = X[ok].mean(), Y[ok].mean()
    sx = max(np.ptp(X[ok]), 1e-12) / 2
    sy = max(np.ptp(Y[ok]), 1e-12) / 2
    u, v = (X - xc) / sx, (Y - yc) / sy
    A = _basis(u[ok], v[ok], order)
    coef, *_ = np.linalg.lstsq(A, grid.z[ok], rcond=None)
    trend = (_basis(u.ravel(), v.ravel(), order) @ coef).reshape(grid.shape)
    mapped = _to_map_coefficients(coef, order, xc, yc, sx, sy) if order <= 3 else coef
    if return_scaled:
        return trend, mapped, (xc, yc, sx, sy), coef
    return trend, mapped


def _to_map_coefficients(coef, order, xc, yc, sx, sy):
    """Expand sum c_ab ((x-xc)/sx)^a ((y-yc)/sy)^b into monomials of x and y (exact)."""
    from math import comb
    n = N_TERMS[order]
    out = {pq: 0.0 for pq in _POWERS[:n]}
    for c, (a, b) in zip(coef, _POWERS[:n]):
        for i in range(a + 1):
            for j in range(b + 1):
                term = c * comb(a, i) * comb(b, j) * (-xc) ** (a - i) * (-yc) ** (b - j) / (sx ** a * sy ** b)
                out[(i, j)] += term
    return np.array([out[pq] for pq in _POWERS[:n]])


def remove_trend(grid: Grid, order: int = 1):
    """Return (residual Grid, trend Grid, coefficients)."""
    trend, coef = fit_trend(grid, order)
    resid = grid.z - trend
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    return (grid.copy(z=resid, name=f"{base}_detrend{order}"),
            grid.copy(z=trend, name=f"{base}_trend{order}"),
            coef)


def trend_equation(coef, order: int, scaling=None) -> str:
    """Human readable trend equation, like the one Potensoft printed on the map.

    Orders above 3 are written in the scaled coordinates u, v; give
    ``scaling`` = (xc, yc, sx, sy) to state them.
    """
    scaled = order > 3
    parts = []
    for c, (a, b) in zip(coef, _POWERS[:N_TERMS[order]]):
        t = _term_name(a, b, "u", "v") if scaled else _term_name(a, b)
        parts.append(f"{c:+.6g}" if t == "1" else f"{c:+.6g}{t}")
    if not scaled:
        return "f(x,y) = " + " ".join(parts)
    eq = "f(u,v) = " + " ".join(parts)
    if scaling is not None:
        xc, yc, sx, sy = scaling
        eq += f"   with u = (x - {xc:.6g}) / {sx:.6g}, v = (y - {yc:.6g}) / {sy:.6g}"
    return eq
