"""2-D forward modelling of gravity and magnetic anomalies of polygonal bodies.

Bodies are infinitely long perpendicular to the profile (strike axis y).
Profile frame: x along the profile (m), z positive DOWN (m).  A station at
elevation h above sea level has z = -h.

Both kernels are line integrals over the polygon edges, derived from the 2-D
Newtonian potential  Phi(P) = integral over the body of 2 ln(1/|P - Q|) dA.

* Gravity (Talwani et al., 1959):  gz = G rho dPhi/dz.  Along a straight edge
  the integral of z dtheta has the closed form used in :func:`_edge_gz`.
* Magnetics: B = (mu0 / 4 pi) (grad grad Phi) M  for a uniform magnetisation
  M.  The Hessian of Phi is a sum over edges of  -2 n_i [ D_j ln(r2/r1) / L
  + n_j dtheta ]  (n outward unit normal, D edge vector, L its length), see
  :func:`_edge_hessian`, written with no division by the station to edge
  distance.  Both kernels are checked against the 3-D prism code of
  :mod:`potensoft.core.prism` for long bodies (tests/test_model2d.py).

Every edge term changes sign with the edge direction, so a mesh of
quadrilateral cells is assembled from its unique edges with a sparse +-1
incidence matrix (each interior edge is computed once for two cells).

Units: lengths m, density contrast g/cm3, gravity mGal, susceptibility SI,
field and anomalies nT.

References
Talwani, M., Worzel, J. L., Landisman, M. (1959). Rapid gravity computations
  for two-dimensional bodies with application to the Mendocino submarine
  fracture zone. J. Geophys. Res. 64(1), 49-59.
  https://doi.org/10.1029/JZ064i001p00049
Won, I. J., Bevis, M. (1987). Computing the gravitational and magnetic
  anomalies due to a polygon; algorithms and Fortran subroutines. Geophysics
  52(2), 232-238. https://doi.org/10.1190/1.1442298
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

G_SI = 6.674e-11
GRAV_FACTOR = 2.0 * G_SI * 1000.0 * 1e5     # 2 G * (g/cm3 -> kg/m3) * (m/s2 -> mGal)
DEG = np.pi / 180.0


# ============================================================================ edge kernels
def _edge_geometry(xs, zs, x1, z1, x2, z2):
    """Relative coordinates for every station (rows) and edge (columns)."""
    X1 = x1[None, :] - xs[:, None]
    Z1 = z1[None, :] - zs[:, None]
    X2 = x2[None, :] - xs[:, None]
    Z2 = z2[None, :] - zs[:, None]
    return X1, Z1, X2, Z2


def _log_ratio_and_angle(X1, Z1, X2, Z2):
    r1 = X1 * X1 + Z1 * Z1
    r2 = X2 * X2 + Z2 * Z2
    cross = X1 * Z2 - Z1 * X2
    dot = X1 * X2 + Z1 * Z2
    dtheta = np.arctan2(cross, dot)
    # station on the edge line between its end points: the edge is seen edge-on;
    # the angle jumps by 2 pi across it and the mean of both sides is 0
    on_edge = (np.abs(cross) <= 1e-12 * (r1 + r2 + 1e-300)) & (dot < 0)
    dtheta = np.where(on_edge, 0.0, dtheta)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log(r2 / r1)
    return lr, dtheta, cross


def _edge_gz(xs, zs, x1, z1, x2, z2):
    """Integral of z dtheta along each edge (dimension: length), stations x edges."""
    X1, Z1, X2, Z2 = _edge_geometry(xs, zs, x1, z1, x2, z2)
    dx = (x2 - x1)[None, :]
    dz = (z2 - z1)[None, :]
    L2 = dx * dx + dz * dz
    lr, dth, c = _log_ratio_and_angle(X1, Z1, X2, Z2)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = c / L2 * (0.5 * dz * lr - dx * dth)
    val[~np.isfinite(val)] = 0.0       # station at a vertex or on the edge line: c = 0
    return val


def _edge_hessian(xs, zs, x1, z1, x2, z2):
    """Edge terms of the Hessian of Phi (xx and xz components; zz = -xx outside the body).

    The outward normal of an edge is taken as (dz, -dx)/L, which is outward for
    a counter-clockwise polygon in the (x, z) plane.  Reversing the edge flips
    the sign of the whole term, which the incidence matrix accounts for.
    """
    X1, Z1, X2, Z2 = _edge_geometry(xs, zs, x1, z1, x2, z2)
    dx = (x2 - x1)
    dz = (z2 - z1)
    L = np.hypot(dx, dz)
    nx = (dz / L)[None, :]
    nz = (-dx / L)[None, :]
    tx = (dx / L)[None, :]
    tz = (dz / L)[None, :]
    lr, dth, _ = _log_ratio_and_angle(X1, Z1, X2, Z2)
    lr = np.where(np.isfinite(lr), lr, 0.0)
    hxx = -2.0 * nx * (0.5 * tx * lr + nx * dth)
    hxz = -2.0 * nx * (0.5 * tz * lr + nz * dth)
    hzz = -2.0 * nz * (0.5 * tz * lr + nz * dth)
    return hxx, hxz, hzz


# ============================================================================ polygons
def signed_area(px, pz):
    px = np.asarray(px, float)
    pz = np.asarray(pz, float)
    return 0.5 * float(np.sum(px * np.roll(pz, -1) - np.roll(px, -1) * pz))


def _ccw(px, pz):
    """Vertices in counter-clockwise order in the (x, z) plane, as float arrays."""
    px = np.asarray(px, float)
    pz = np.asarray(pz, float)
    if signed_area(px, pz) < 0:
        return px[::-1].copy(), pz[::-1].copy()
    return px, pz


def field_direction(inclination, declination, azimuth):
    """Unit vector of a field (inclination down, declination clockwise from north) in the profile
    frame: component along the profile (azimuth clockwise from north) and down."""
    i = inclination * DEG
    return np.cos(i) * np.cos((declination - azimuth) * DEG), np.sin(i)


def polygon_gz(xs, zs, px, pz, density=1.0):
    """Vertical gravity (mGal, positive down) of a 2-D polygon of density contrast ``density`` g/cm3."""
    xs = np.atleast_1d(np.asarray(xs, float))
    zs = np.broadcast_to(np.asarray(zs, float), xs.shape)
    px, pz = _ccw(px, pz)
    x1, z1 = px, pz
    x2, z2 = np.roll(px, -1), np.roll(pz, -1)
    return GRAV_FACTOR * density * _edge_gz(xs, zs, x1, z1, x2, z2).sum(axis=1)


def polygon_mag(xs, zs, px, pz, susceptibility=0.01, field_nT=50000.0, inclination=60.0, declination=0.0,
                azimuth=0.0, mag_inclination=None, mag_declination=None, remanent_Am=0.0):
    """Total-field anomaly (nT) of a 2-D polygon with induced (and optional remanent) magnetisation.

    Induced magnetisation is chi F / mu0 along the field.  A remanent part of
    ``remanent_Am`` A/m along (mag_inclination, mag_declination) may be added.
    Demagnetisation is neglected (chi << 1).
    """
    xs = np.atleast_1d(np.asarray(xs, float))
    zs = np.broadcast_to(np.asarray(zs, float), xs.shape)
    px, pz = _ccw(px, pz)
    hxx, hxz, hzz = _edge_hessian(xs, zs, px, pz, np.roll(px, -1), np.roll(pz, -1))
    Hxx, Hxz, Hzz = hxx.sum(1), hxz.sum(1), hzz.sum(1)
    fx, fz = field_direction(inclination, declination, azimuth)
    # magnetisation in nT-equivalent (mu0 M), profile frame
    mx = susceptibility * field_nT * fx
    mz = susceptibility * field_nT * fz
    if remanent_Am:
        rx, rz = field_direction(mag_inclination if mag_inclination is not None else inclination,
                                 mag_declination if mag_declination is not None else declination, azimuth)
        mx += remanent_Am * 4e-7 * np.pi * 1e9 * rx
        mz += remanent_Am * 4e-7 * np.pi * 1e9 * rz
    bx = (Hxx * mx + Hxz * mz) / (4.0 * np.pi)
    bz = (Hxz * mx + Hzz * mz) / (4.0 * np.pi)
    return bx * fx + bz * fz


# ============================================================================ meshes of cells
def cell_edges(xnode, znode):
    """Unique edges and the signed incidence matrix of a structured quadrilateral mesh.

    ``xnode`` (nc + 1,) horizontal node coordinates; ``znode`` (nl + 1, nc + 1)
    node depths (z down) for each layer boundary at each x node.  Cells are
    ordered layer by layer (index = layer * nc + column).
    Returns x1, z1, x2, z2 (edge end points) and a sparse matrix S
    (n_edges x n_cells) with S[e, c] = +1 when edge e runs counter-clockwise
    around cell c and -1 when it runs the other way.
    """
    xnode = np.asarray(xnode, float)
    znode = np.asarray(znode, float)
    nl, nc = znode.shape[0] - 1, xnode.size - 1
    X = np.broadcast_to(xnode, znode.shape)
    # horizontal-ish edges: layer boundary k, between columns j and j+1, directed +x
    k, j = np.meshgrid(np.arange(nl + 1), np.arange(nc), indexing="ij")
    hx1, hz1 = X[k, j].ravel(), znode[k, j].ravel()
    hx2, hz2 = X[k, j + 1].ravel(), znode[k, j + 1].ravel()
    nh = hx1.size
    # vertical edges: x node j, between boundaries k and k+1, directed +z (down)
    k2, j2 = np.meshgrid(np.arange(nl), np.arange(nc + 1), indexing="ij")
    vx1, vz1 = X[k2, j2].ravel(), znode[k2, j2].ravel()
    vx2, vz2 = X[k2 + 1, j2].ravel(), znode[k2 + 1, j2].ravel()
    x1 = np.concatenate([hx1, vx1]); z1 = np.concatenate([hz1, vz1])
    x2 = np.concatenate([hx2, vx2]); z2 = np.concatenate([hz2, vz2])

    def hid(kk, jj):
        return kk * nc + jj

    def vid(kk, jj):
        return nh + kk * (nc + 1) + jj
    # Counter-clockwise in the (x, z) plane (x right, z down drawn upward in math sense):
    # the cell's top edge (smaller z) runs +x... orientation is fixed by the signed area test below.
    cl, cc = np.meshgrid(np.arange(nl), np.arange(nc), indexing="ij")
    cl = cl.ravel(); cc = cc.ravel()
    cells = cl * nc + cc
    # traverse: top edge (+x), right edge (+z), bottom edge (-x), left edge (-z).
    # In (x, z) maths orientation this loop has signed area sum((x_i z_i+1 - x_i+1 z_i))/2 = +w*h > 0,
    # i.e. it is counter-clockwise, which is what the kernels expect.
    rows = np.concatenate([hid(cl, cc), vid(cl, cc + 1), hid(cl + 1, cc), vid(cl, cc)])
    cols = np.concatenate([cells, cells, cells, cells])
    vals = np.concatenate([np.ones(cells.size), np.ones(cells.size), -np.ones(cells.size), -np.ones(cells.size)])
    S = sp.csr_matrix((vals, (rows, cols)), shape=(x1.size, nl * nc))
    return x1, z1, x2, z2, S


def _chunks(n, size):
    for i in range(0, n, size):
        yield slice(i, min(i + size, n))


def mesh_kernels(xs, zs, xnode, znode, kinds=("gz",), inclination=60.0, declination=0.0, azimuth=0.0,
                 field_nT=50000.0, chunk=20000):
    """Sensitivity matrices of a cell mesh.

    Returns a dict with any of
    * ``"gz"``: mGal per (g/cm3), shape (stations, cells)
    * ``"T"``: total-field anomaly in nT per unit SI susceptibility (induced)
    """
    xs = np.asarray(xs, float)
    zs = np.asarray(zs, float)
    x1, z1, x2, z2, S = cell_edges(xnode, znode)
    out = {}
    ne = x1.size
    if "gz" in kinds:
        E = np.empty((xs.size, ne))
        for s in _chunks(ne, max(1, chunk // max(1, xs.size) * 50)):
            E[:, s] = _edge_gz(xs, zs, x1[s], z1[s], x2[s], z2[s])
        out["gz"] = np.asarray((S.T @ E.T).T) * GRAV_FACTOR
    if "T" in kinds:
        fx, fz = field_direction(inclination, declination, azimuth)
        E = np.empty((xs.size, ne))
        for s in _chunks(ne, max(1, chunk // max(1, xs.size) * 50)):
            hxx, hxz, hzz = _edge_hessian(xs, zs, x1[s], z1[s], x2[s], z2[s])
            bx = hxx * fx + hxz * fz
            bz = hxz * fx + hzz * fz
            E[:, s] = (bx * fx + bz * fz) * field_nT / (4.0 * np.pi)
        out["T"] = np.asarray((S.T @ E.T).T)
    return out


def rectangle_gz(xs, zs, x1, x2, z1, z2, density=1.0):
    """Closed form of a 2-D rectangle (independent check of the polygon kernel)."""
    def F(x, z):
        r2 = x * x + z * z
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(r2 > 0, 0.5 * x * np.log(np.where(r2 > 0, r2, 1.0)), 0.0)
            a = np.where(r2 > 0, z * np.arctan2(x, z), 0.0)
        return t + a
    xs = np.asarray(xs, float)
    zs = np.asarray(zs, float)
    a1, a2 = x1 - xs, x2 - xs
    b1, b2 = z1 - zs, z2 - zs
    g = F(a2, b2) - F(a1, b2) - F(a2, b1) + F(a1, b1)
    return GRAV_FACTOR * density * g
