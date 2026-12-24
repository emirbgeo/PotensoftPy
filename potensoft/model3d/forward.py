"""3-D forward modelling of gravity and magnetic fields of right rectangular prisms.

Frame: x and y horizontal (the mesh's local axes), z positive DOWN, metres.
A prism is bounded by x1..x2, y1..y2, z1..z2.

With F(P) = integral over the prism of 1/|P - Q| dV, the vertical gravity is
gz = G rho dF/dz and the field of a uniform magnetisation M is
B = (mu0 / 4 pi) (grad grad F) M.  F's first and second derivatives have
closed forms as sums over the eight corners (Nagy et al., 2000; Plouff, 1976):

    dF/dz  = - sum s [ x ln(y + r) + y ln(x + r) - z atan(x y / (z r)) ]
    F_xx   = - sum s atan(y z / (x r))     F_xy = sum s ln(z + r)
    F_yy   = - sum s atan(x z / (y r))     F_xz = sum s ln(y + r)
    F_zz   = - sum s atan(x y / (z r))     F_yz = sum s ln(x + r)

with x, y, z the corner minus the station and s = +-1 the corner sign; the
overall signs are fixed by tests against the point mass and dipole limits
and against the independent prism code of :mod:`potensoft.core.prism`.

Units: density contrast g/cm3, gravity mGal, susceptibility SI, field nT.

References
Nagy, D., Papp, G., Benedek, J. (2000). The gravitational potential and its
  derivatives for the prism. Journal of Geodesy 74(7-8), 552-560.
  https://doi.org/10.1007/s001900000116
Plouff, D. (1976). Gravity and magnetic fields of polygonal prisms and
  application to magnetic terrain corrections. Geophysics 41(4), 727-741.
  https://doi.org/10.1190/1.1440645
"""
from __future__ import annotations

import numpy as np

G_SI = 6.674e-11
GRAV_FACTOR = G_SI * 1000.0 * 1e5            # G * (g/cm3 -> kg/m3) * (m/s2 -> mGal)
DEG = np.pi / 180.0
_TINY = 1e-12


def field_direction_3d(inclination, declination, y_azimuth=0.0):
    """Unit vector of a field in the mesh frame (x local, y local, z down); ``y_azimuth`` is the
    azimuth of the mesh y axis, clockwise from north."""
    i, d = inclination * DEG, (declination - y_azimuth) * DEG
    return np.cos(i) * np.sin(d), np.cos(i) * np.cos(d), np.sin(i)


def _atan_term(a, b, c, r):
    """atan(a b / (c r)) with the limits for c r = 0 (station in the plane of a face)."""
    num = a * b
    den = c * r
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.arctan(num / den)
    zero = np.abs(den) <= _TINY
    out = np.where(zero, np.where(np.abs(num) <= _TINY, 0.0, np.sign(num) * np.pi / 2), out)
    return out


def _log_term(a, r):
    """ln(a + r), with ln(r - |a|) replaced by its limit where a + r vanishes (a < 0 on an edge line)."""
    s = a + r
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(np.where(s > _TINY, s, 1.0))
    # where a + r ~ 0 (a negative, other coordinates ~ 0) use -ln(r - a), the symmetric form
    bad = s <= _TINY
    if np.any(bad):
        with np.errstate(divide="ignore", invalid="ignore"):
            alt = -np.log(np.where(r - a > _TINY, r - a, 1.0))
        out = np.where(bad, alt, out)
    return out


def corner_terms(x, y, z, want):
    """Values of the corner functions at relative coordinates (arrays of one shape)."""
    r = np.sqrt(x * x + y * y + z * z)
    out = {}
    if "gz" in want:
        out["gz"] = -(x * _log_term(y, r) + y * _log_term(x, r) - z * _atan_term(x, y, z, r))
    if "xx" in want:
        out["xx"] = -_atan_term(y, z, x, r)
    if "yy" in want:
        out["yy"] = -_atan_term(x, z, y, r)
    if "zz" in want:
        out["zz"] = -_atan_term(x, y, z, r)
    if "xy" in want:
        out["xy"] = _log_term(z, r)
    if "xz" in want:
        out["xz"] = _log_term(y, r)
    if "yz" in want:
        out["yz"] = _log_term(x, r)
    return out


def prism_terms(xs, ys, zs, x1, x2, y1, y2, z1, z2, want=("gz",)):
    """Sum over the 8 corners for every station (rows) and prism (columns)."""
    xs, ys, zs = (np.asarray(a, float)[:, None] for a in (xs, ys, zs))
    acc = {w: 0.0 for w in want}
    for i, xa in enumerate((x1, x2)):
        for j, ya in enumerate((y1, y2)):
            for k, za in enumerate((z1, z2)):
                sgn = (-1) ** (i + j + k + 1)
                t = corner_terms(np.asarray(xa, float)[None, :] - xs, np.asarray(ya, float)[None, :] - ys,
                                 np.asarray(za, float)[None, :] - zs, want)
                for w in want:
                    acc[w] = acc[w] + sgn * t[w]
    return acc


def prism_gz(xs, ys, zs, x1, x2, y1, y2, z1, z2, density=1.0):
    """Vertical gravity (mGal, down positive) of prisms, stations (x, y, z down)."""
    return GRAV_FACTOR * np.asarray(density) * prism_terms(xs, ys, zs, x1, x2, y1, y2, z1, z2, ("gz",))["gz"]


def magnetic_from_tensor(T, f, m, component="T"):
    """Field of a magnetisation direction ``m`` (unit, nT per unit chi F) from the tensor terms.
    component: 'T' total field anomaly along ``f``, 'Bx', 'By', 'Bz' along the frame axes, or a unit
    vector (the component along it)."""
    mx, my, mz = m
    bx = T["xx"] * mx + T["xy"] * my + T["xz"] * mz
    by = T["xy"] * mx + T["yy"] * my + T["yz"] * mz
    bz = T["xz"] * mx + T["yz"] * my + T["zz"] * mz
    if isinstance(component, str) and component == "T":
        component = f
    if not isinstance(component, str):
        cx, cy, cz = component
        return (bx * cx + by * cy + bz * cz) / (4 * np.pi)
    return {"Bx": bx, "By": by, "Bz": bz}[component] / (4 * np.pi)


def prism_mag(xs, ys, zs, x1, x2, y1, y2, z1, z2, susceptibility=0.01, field_nT=50000.0, inclination=60.0,
              declination=0.0, y_azimuth=0.0, component="T", remanent_Am=0.0, rem_inclination=None,
              rem_declination=None):
    """Magnetic field (nT) of prisms with induced (and optional remanent) magnetisation."""
    T = prism_terms(xs, ys, zs, x1, x2, y1, y2, z1, z2, ("xx", "yy", "zz", "xy", "xz", "yz"))
    f = field_direction_3d(inclination, declination, y_azimuth)
    chi = np.asarray(susceptibility, float)
    out = magnetic_from_tensor(T, f, f, component) * chi * field_nT
    if remanent_Am:
        mr = field_direction_3d(rem_inclination if rem_inclination is not None else inclination,
                                rem_declination if rem_declination is not None else declination, y_azimuth)
        out = out + magnetic_from_tensor(T, f, mr, component) * remanent_Am * 4e-7 * np.pi * 1e9
    return out


def _chunks(n, size):
    for i in range(0, n, size):
        yield slice(i, min(i + size, n))


def column_kernel(xs, ys, zs, xnode, ynode, znode, kind="gz", f=(0, 0, 1), field_nT=50000.0, component="T",
                  max_bytes=2e8):
    """Sensitivity matrix of a mesh of prism columns.

    ``xnode`` (nx+1,), ``ynode`` (ny+1,), ``znode`` (nl+1, ny, nx) boundary depths of each column
    (z down).  Cells are ordered layer by layer, then row (y), then column (x).  Corner terms are
    evaluated once per column corner and boundary and differenced, which is exact and about
    twice as fast as summing eight corners per prism.
    """
    xs, ys, zs = (np.asarray(a, float) for a in (xs, ys, zs))
    nl, ny, nx = znode.shape[0] - 1, znode.shape[1], znode.shape[2]
    m = xs.size
    n = nl * ny * nx
    K = np.zeros((m, n))
    want = ("gz",) if kind == "gz" else ("xx", "yy", "zz", "xy", "xz", "yz")
    cols = [(iy, ix) for iy in range(ny) for ix in range(nx)]
    per_col = m * 4 * (nl + 1) * 8 * (len(want) + 4)
    step = max(1, int(max_bytes // max(per_col, 1)))
    for sl in _chunks(len(cols), step):
        cc = cols[sl]
        iy = np.array([c[0] for c in cc])
        ix = np.array([c[1] for c in cc])
        nc = len(cc)
        acc = {w: np.zeros((m, nc, nl + 1)) for w in want}
        for i, xa in enumerate((xnode[ix], xnode[ix + 1])):
            for j, ya in enumerate((ynode[iy], ynode[iy + 1])):
                sgn = (-1) ** (i + j)
                X = (xa[None, :, None] - xs[:, None, None])
                Y = (ya[None, :, None] - ys[:, None, None])
                Z = znode[:, iy, ix].T[None, :, :] - zs[:, None, None]
                X, Y = np.broadcast_to(X, Z.shape), np.broadcast_to(Y, Z.shape)
                t = corner_terms(X, Y, Z, want)
                for w in want:
                    acc[w] += sgn * t[w]
        # prism between boundary k and k+1: corner sign (-1)^(i+j+k+1) -> value(k+1) - value(k)
        diff = {w: acc[w][:, :, 1:] - acc[w][:, :, :-1] for w in want}
        if kind == "gz":
            vals = GRAV_FACTOR * diff["gz"]
        else:
            vals = magnetic_from_tensor(diff, f, f, component) * field_nT
        # place: cell index = (k * ny + iy) * nx + ix
        for k in range(nl):
            K[:, (k * ny + iy) * nx + ix] = vals[:, :, k]
    return K
