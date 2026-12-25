"""3-D prism mesh under an areal survey.

The mesh is a set of vertical columns on a regular plan grid whose axes may be
rotated: ``angle`` is the azimuth of the mesh y axis, degrees clockwise from
north, and the mesh x axis points 90 degrees clockwise from it.  Each column
is cut into layers whose thicknesses grow geometrically (first layer
``start_h``, each next one ``factor`` times thicker), hung from the relief
with the same topography coefficient as the 2-D mesh: the relief of boundary
k is scaled by (1 - d_k / d_base) ** c, so c = 0 keeps every boundary parallel
to the surface and c = 1 flattens it linearly to a flat base below the lowest
surface point.

Cells are numbered layer by layer, then row by row (y), then column (x):
index = (k * ny + iy) * nx + ix.  z is positive down and equals minus the
elevation.  Padding columns, growing by ``pad_factor``, surround the survey,
and with ``infinite_borders`` the outermost ones are lengthened so that the
model has no edges inside the survey.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
import scipy.sparse as sp

from ..model2d.mesh import factor_for_base, layer_depths

DEG = np.pi / 180.0


@dataclass
class MeshSettings3D:
    angle: Optional[float] = None       # azimuth of the mesh y axis (deg); None = automatic
    cell_x: Optional[float] = None      # core cell size along x (m); None = from the station density
    cell_y: Optional[float] = None
    max_columns: int = 1600             # core columns allowed before the automatic cell size grows
    pad_cells: int = 4
    pad_factor: float = 1.5
    margin: float = 0.0                 # extra core area beyond the stations (m)
    start_h: Optional[float] = None     # first layer thickness; None = half the cell size
    factor: Optional[float] = None      # layer growth ('Increment'); None = from base_depth
    n_layers: int = 12                  # number of layers
    base_depth: Optional[float] = None  # None = a quarter of the larger survey dimension
    use_topography: bool = True
    tops_below_stations: bool = True    # lower a column's top to the lowest station standing on it, so that every
                                        # sensor keeps its surveyed height instead of being lifted to the column top
    topo_coefficient: float = 1.0
    infinite_borders: bool = False
    edge_extension: float = 100e3

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})


def auto_angle(x, y, step: float = 1.0, tolerance: float = 0.03) -> float:
    """Azimuth of the mesh y axis that gives the smallest bounding box around the stations;
    0 (north) is kept when it is within ``tolerance`` of the best area."""
    x = np.asarray(x, float) - np.mean(x)
    y = np.asarray(y, float) - np.mean(y)
    best = None
    area0 = None
    for a in np.arange(0.0, 90.0, step):
        t = a * DEG
        xl = x * np.cos(t) - y * np.sin(t)
        yl = x * np.sin(t) + y * np.cos(t)
        area = max(np.ptp(xl), 1e-9) * max(np.ptp(yl), 1e-9)
        if a == 0:
            area0 = area
        if best is None or area < best[1]:
            best = (a, area)
    if area0 <= best[1] * (1 + tolerance):
        return 0.0
    return float(best[0])


class Mesh3D:
    """Columns of prisms on a rotated plan grid."""

    def __init__(self, xnode, ynode, znode, depths, surface, angle=0.0, cx=0.0, cy=0.0,
                 settings: Optional[MeshSettings3D] = None):
        self.xnode = np.asarray(xnode, float)            # (nx + 1,) local
        self.ynode = np.asarray(ynode, float)            # (ny + 1,)
        self.znode = np.asarray(znode, float)            # (nl + 1, ny, nx) z down, absolute
        self.depths = np.asarray(depths, float)          # nominal boundary depths below the surface
        self.surface = np.asarray(surface, float)        # (ny, nx) surface elevation of each column
        self.angle = float(angle)
        self.cx, self.cy = float(cx), float(cy)
        self.settings = settings or MeshSettings3D()

    # ------------------------------------------------------------------ shape
    @property
    def nx(self):
        return self.xnode.size - 1

    @property
    def ny(self):
        return self.ynode.size - 1

    @property
    def nl(self):
        return self.znode.shape[0] - 1

    @property
    def ncol(self):
        return self.nx * self.ny

    @property
    def n(self):
        return self.nl * self.ny * self.nx

    def index(self, k, iy, ix):
        return (np.asarray(k) * self.ny + np.asarray(iy)) * self.nx + np.asarray(ix)

    def kji(self, idx):
        idx = np.asarray(idx)
        k, r = np.divmod(idx, self.ny * self.nx)
        iy, ix = np.divmod(r, self.nx)
        return k, iy, ix

    # ------------------------------------------------------------------ frames
    def to_local(self, e, n):
        t = self.angle * DEG
        de, dn = np.asarray(e, float) - self.cx, np.asarray(n, float) - self.cy
        return de * np.cos(t) - dn * np.sin(t), de * np.sin(t) + dn * np.cos(t)

    def to_map(self, xl, yl):
        t = self.angle * DEG
        xl, yl = np.asarray(xl, float), np.asarray(yl, float)
        return self.cx + xl * np.cos(t) + yl * np.sin(t), self.cy - xl * np.sin(t) + yl * np.cos(t)

    # ------------------------------------------------------------------ geometry
    @property
    def xc(self):
        return 0.5 * (self.xnode[:-1] + self.xnode[1:])

    @property
    def yc(self):
        return 0.5 * (self.ynode[:-1] + self.ynode[1:])

    @property
    def centers(self):
        """Local x, y and z (down) of every cell centre."""
        X = np.broadcast_to(self.xc[None, None, :], (self.nl, self.ny, self.nx))
        Y = np.broadcast_to(self.yc[None, :, None], (self.nl, self.ny, self.nx))
        Z = 0.5 * (self.znode[:-1] + self.znode[1:])
        return X.ravel(), Y.ravel(), Z.ravel()

    @property
    def plan_centers(self):
        """Map easting and northing of every column centre (ny, nx)."""
        X, Y = np.meshgrid(self.xc, self.yc)
        return self.to_map(X, Y)

    @property
    def thickness(self):
        return np.diff(self.znode, axis=0).ravel()

    @property
    def volumes(self):
        a = np.outer(np.diff(self.ynode), np.diff(self.xnode))
        return (np.diff(self.znode, axis=0) * a[None]).ravel()

    def depth_below_surface(self):
        Z = 0.5 * (self.znode[:-1] + self.znode[1:])
        return (Z - self.znode[0][None]).ravel()

    def column_of(self, e, n):
        """(iy, ix) of the columns holding map points; -1 outside the mesh."""
        xl, yl = self.to_local(e, n)
        ix = np.searchsorted(self.xnode, xl) - 1
        iy = np.searchsorted(self.ynode, yl) - 1
        out = (ix < 0) | (ix >= self.nx) | (iy < 0) | (iy >= self.ny)
        return np.where(out, -1, iy), np.where(out, -1, ix)

    def top_at(self, e, n):
        """z (down) of the mesh top at map points (the top of the column holding each point)."""
        iy, ix = self.column_of(e, n)
        top = self.znode[0]
        out = np.full(np.shape(iy), np.nan)
        ok = (iy >= 0)
        out[ok] = top[iy[ok], ix[ok]]
        return out

    def extended_nodes(self):
        xn, yn = self.xnode.copy(), self.ynode.copy()
        if self.settings.infinite_borders and self.settings.edge_extension > 0:
            e = self.settings.edge_extension
            xn[0] -= e
            xn[-1] += e
            yn[0] -= e
            yn[-1] += e
        return xn, yn

    def core_mask(self, survey=None):
        """Columns inside the padding (ny, nx)."""
        p = int(self.settings.pad_cells)
        m = np.zeros((self.ny, self.nx), bool)
        m[p:self.ny - p if p else None, p:self.nx - p if p else None] = True
        return m

    def memory_mb(self, n_data: int) -> float:
        return n_data * self.n * 8 / 1e6

    # ------------------------------------------------------------------ operators
    def difference_rows(self, wx=1.0, wz=1.0, wy=None, boundaries=(), boundary_weight=0.01):
        """First differences between neighbouring cells along x, y and z: sparse matrix, the cell pair of
        every row and sqrt(weight) per row.  ``wy`` defaults to ``wx`` (one horizontal weight)."""
        wy = wx if wy is None else wy
        nx, ny, nl = self.nx, self.ny, self.nl
        idx = np.arange(self.n).reshape(nl, ny, nx)
        pa, pb, w = [], [], []
        for a, b, ww in ((idx[:, :, :-1], idx[:, :, 1:], wx), (idx[:, :-1, :], idx[:, 1:, :], wy),
                         (idx[:-1], idx[1:], wz)):
            pa.append(a.ravel()); pb.append(b.ravel()); w.append(np.full(a.size, float(ww)))
        pa, pb, w = np.concatenate(pa), np.concatenate(pb), np.concatenate(w)
        r = pa.size
        rows = np.repeat(np.arange(r), 2)
        cols = np.column_stack([pa, pb]).ravel()
        vals = np.tile([-1.0, 1.0], r)
        D = sp.csr_matrix((vals, (rows, cols)), shape=(r, self.n))
        return D, np.column_stack([pa, pb]), np.sqrt(w)

    def layered_rows(self, window: int):
        """Rows m_i minus the mean of the same layer within +-window columns and rows."""
        w = max(int(window), 1)
        rows, cols, vals = [], [], []
        r = 0
        for k in range(self.nl):
            for iy in range(self.ny):
                y0, y1 = max(0, iy - w), min(self.ny, iy + w + 1)
                for ix in range(self.nx):
                    x0, x1 = max(0, ix - w), min(self.nx, ix + w + 1)
                    nb = [(k * self.ny + j) * self.nx + i for j in range(y0, y1) for i in range(x0, x1)]
                    me = (k * self.ny + iy) * self.nx + ix
                    c = 1.0 / len(nb)
                    for q in nb:
                        rows.append(r); cols.append(q); vals.append(-c + (1.0 if q == me else 0.0))
                    r += 1
        return sp.csr_matrix((vals, (rows, cols)), shape=(r, self.n))

    def group_labels(self, gx=1, gy=1, gz=1, table=None):
        """One label per cell; cells sharing a label share one value.  ``table``: per layer (gx, gy, gz)
        merging factors (overrides gx, gy, gz layer by layer)."""
        k, iy, ix = self.kji(np.arange(self.n))
        if table:
            lab = np.empty(self.n, np.int64)
            base = 0
            # layers are grouped in runs: a layer with gz > 1 starts a run of gz layers
            k_run = np.zeros(self.nl, int)
            run = 0
            kk = 0
            while kk < self.nl:
                g = table[min(kk, len(table) - 1)]
                gzk = max(int(g[2]), 1)
                for q in range(kk, min(self.nl, kk + gzk)):
                    k_run[q] = run
                run += 1
                kk += gzk
            for r in range(run):
                ks = np.flatnonzero(k_run == r)
                g = table[min(int(ks[0]), len(table) - 1)]
                gxk, gyk = max(int(g[0]), 1), max(int(g[1]), 1)
                sel = np.isin(k, ks)
                ncx = (self.nx + gxk - 1) // gxk
                lab[sel] = base + (iy[sel] // gyk) * ncx + ix[sel] // gxk
                base = lab[sel].max() + 1
            return lab
        gx, gy, gz = max(int(gx), 1), max(int(gy), 1), max(int(gz), 1)
        ncx = (self.nx + gx - 1) // gx
        ncy = (self.ny + gy - 1) // gy
        return ((k // gz) * ncy + iy // gy) * ncx + ix // gx

    def neighbours(self):
        """Pairs of face-sharing cells (for cell summarisation)."""
        _, pairs, _ = self.difference_rows()
        return pairs

    # ------------------------------------------------------------------ sections
    def layer_grid(self, values, k):
        return np.asarray(values).reshape(self.nl, self.ny, self.nx)[k]

    def level_slice(self, values, elevation):
        """Plan slice (ny, nx) at an elevation (m); NaN above the surface or below the base."""
        V = np.asarray(values, float).reshape(self.nl, self.ny, self.nx)
        z = -float(elevation)
        out = np.full((self.ny, self.nx), np.nan)
        for k in range(self.nl):
            inside = (self.znode[k] <= z) & (z < self.znode[k + 1])
            out[inside] = V[k][inside]
        return out

    def depth_slice(self, values, depth):
        """Plan slice at a depth below the local surface (m)."""
        V = np.asarray(values, float).reshape(self.nl, self.ny, self.nx)
        z = self.znode[0] + float(depth)
        out = np.full((self.ny, self.nx), np.nan)
        for k in range(self.nl):
            inside = (self.znode[k] <= z) & (z < self.znode[k + 1])
            out[inside] = V[k][inside]
        return out

    def section(self, values, axis: str, index: int):
        """Vertical section along a row ('x', fixed iy) or a column ('y', fixed ix): values (nl, n) and
        node coordinates (horizontal nodes, znode (nl+1, n))."""
        V = np.asarray(values, float).reshape(self.nl, self.ny, self.nx)
        if axis == "x":
            return V[:, index, :], self.xnode, self.znode[:, index, :]
        return V[:, :, index], self.ynode, self.znode[:, :, index]

    def describe(self) -> str:
        s = self.settings
        d = self.depths
        th = np.diff(d)
        dx, dy = np.diff(self.xnode), np.diff(self.ynode)
        p = int(s.pad_cells)
        core_dx = dx[p:len(dx) - p] if len(dx) > 2 * p else dx
        core_dy = dy[p:len(dy) - p] if len(dy) > 2 * p else dy
        txt = (f"{self.nx} x {self.ny} columns x {self.nl} layers = {self.n} cells; axes rotated "
               f"{self.angle:g} deg; core cells {core_dx.min():.0f} x {core_dy.min():.0f} m; base {d[-1]:.0f} m "
               f"below the surface (layers {th[0]:.0f} to {th[-1]:.0f} m)")
        if np.ptp(self.surface) > 0:
            txt += (f"; relief {np.nanmin(self.surface):.0f} to {np.nanmax(self.surface):.0f} m, "
                    f"topography coefficient {s.topo_coefficient:g}")
        if s.infinite_borders:
            txt += f"; outer cells lengthened by {s.edge_extension / 1000:g} km"
        return txt

    def to_dict(self):
        return dict(xnode=self.xnode.tolist(), ynode=self.ynode.tolist(), znode=self.znode.tolist(),
                    depths=self.depths.tolist(), surface=self.surface.tolist(), angle=self.angle, cx=self.cx,
                    cy=self.cy, settings=self.settings.to_dict())

    @classmethod
    def from_dict(cls, d):
        return cls(d["xnode"], d["ynode"], d["znode"], d["depths"], d["surface"], d.get("angle", 0.0),
                   d.get("cx", 0.0), d.get("cy", 0.0), MeshSettings3D.from_dict(d.get("settings")))

    def resample_model(self, values, other: "Mesh3D"):
        """Values on ``other`` from the nearest cell centre of this mesh (map coordinates, z)."""
        from scipy.spatial import cKDTree
        x, y, z = self.centers
        e, n = self.to_map(x, y)
        xo, yo, zo = other.centers
        eo, no = other.to_map(xo, yo)
        s = max(np.ptp(self.xnode), np.ptp(self.ynode), 1.0)
        sz = max(np.ptp(self.znode), 1.0)
        _, i = cKDTree(np.c_[e / s, n / s, z / sz]).query(np.c_[eo / s, no / s, zo / sz])
        return np.asarray(values)[i]


def _axis_nodes(lo, hi, cell, pad_cells, pad_factor):
    n = max(int(math.ceil((hi - lo) / cell - 1e-9)), 1)
    mid = 0.5 * (lo + hi)
    core = mid + (np.arange(n + 1) - n / 2.0) * cell
    left, right = [], []
    a, b = core[0], core[-1]
    for i in range(int(pad_cells)):
        w = cell * pad_factor ** (i + 1)
        a -= w
        b += w
        left.append(a)
        right.append(b)
    return np.concatenate([left[::-1], core, right])


def surface_at(survey, e, n):
    """Station elevations interpolated linearly to map points, nearest station outside the hull."""
    from scipy.interpolate import griddata
    pts = np.column_stack([survey.x, survey.y])
    z = np.asarray(survey.z, float)
    q = np.column_stack([np.ravel(e), np.ravel(n)])
    if np.ptp(z) == 0 or len(z) < 4:
        return np.full(np.shape(e), float(np.nanmean(z)) if z.size else 0.0)
    try:
        lin = griddata(pts, z, q, method="linear")
    except Exception:
        lin = np.full(q.shape[0], np.nan)
    near = griddata(pts, z, q, method="nearest")
    return np.where(np.isfinite(lin), lin, near).reshape(np.shape(e))


def default_settings(survey) -> MeshSettings3D:
    return MeshSettings3D()


def build_mesh3d(survey, settings: Optional[MeshSettings3D] = None) -> Mesh3D:
    """Mesh under a :class:`~potensoft.model3d.data.Survey3D`."""
    s = settings or MeshSettings3D()
    x, y = np.asarray(survey.x, float), np.asarray(survey.y, float)
    angle = auto_angle(x, y) if s.angle is None else float(s.angle)
    cx, cy = float(np.mean(x)), float(np.mean(y))
    t = angle * DEG
    xl = (x - cx) * np.cos(t) - (y - cy) * np.sin(t)
    yl = (x - cx) * np.sin(t) + (y - cy) * np.cos(t)
    lx, ly = max(np.ptp(xl), 1.0), max(np.ptp(yl), 1.0)
    m = float(s.margin)
    if s.cell_x is None or s.cell_y is None:
        d = math.sqrt((lx + 2 * m) * (ly + 2 * m) / max(len(x), 1))
        d = max(d, 0.5 * survey.spacing)
        ncol = ((lx + 2 * m) / d + 1) * ((ly + 2 * m) / d + 1)
        if ncol > s.max_columns:
            d *= math.sqrt(ncol / s.max_columns)
        d = float(_nice(d))
        cxs = s.cell_x if s.cell_x is not None else d
        cys = s.cell_y if s.cell_y is not None else d
    else:
        cxs, cys = float(s.cell_x), float(s.cell_y)
    s.cell_x, s.cell_y = cxs, cys
    xnode = _axis_nodes(xl.min() - m, xl.max() + m, cxs, s.pad_cells, s.pad_factor)
    ynode = _axis_nodes(yl.min() - m, yl.max() + m, cys, s.pad_cells, s.pad_factor)
    if s.start_h is None:
        s.start_h = float(_nice(0.5 * min(cxs, cys)))
    base = s.base_depth if s.base_depth is not None else max(0.25 * max(lx, ly), 4 * s.start_h)
    if s.factor is None:
        s.factor = round(factor_for_base(s.start_h, s.n_layers, base), 4)
    depths = layer_depths(s.start_h, s.factor, s.n_layers)
    mesh = Mesh3D(xnode, ynode, np.zeros((depths.size, ynode.size - 1, xnode.size - 1)), depths,
                  np.zeros((ynode.size - 1, xnode.size - 1)), angle, cx, cy, s)
    E, N = mesh.plan_centers
    surf = surface_at(survey, E, N)
    if s.use_topography and s.tops_below_stations:
        surf = lower_to_stations(mesh, surf, survey)
    return hang_layers(mesh, surf)


def lower_to_stations(mesh: Mesh3D, surface, survey):
    """``surface`` (ny, nx) with each column no higher than the lowest station standing on it.

    The surface under a column is interpolated at its centre, so on a slope the stations downhill of the
    centre lie below the column top.  A sensor inside a cell would feel the mass above it with the wrong
    sign, and the forward model lifts it to the top (:func:`potensoft.model3d.model.station_coords`);
    lowering the top keeps the sensor where it was surveyed."""
    surf = np.array(surface, float)
    iy, ix = mesh.column_of(survey.x, survey.y)
    z = np.asarray(survey.z, float)
    ok = (iy >= 0) & np.isfinite(z)
    np.minimum.at(surf, (iy[ok], ix[ok]), z[ok])
    return surf


def hang_layers(mesh: Mesh3D, surface) -> Mesh3D:
    """Layer boundaries under a surface (ny, nx), with the topography coefficient."""
    s = mesh.settings
    surface = np.asarray(surface, float)
    if not s.use_topography:
        surface = np.full_like(surface, float(np.nanmedian(surface)))
    ref = float(np.nanmin(surface))
    base = mesh.depths[-1]
    c = max(float(s.topo_coefficient), 0.0)
    relief = surface - ref
    zn = []
    for d in mesh.depths:
        w = (1.0 - d / base) ** c if base > 0 and c > 0 else 1.0
        zn.append(-(ref + relief * w - d))
    zn = np.array(zn)
    t0 = 1e-3 * max(mesh.depths[1] - mesh.depths[0], 1.0)
    for k in range(1, zn.shape[0]):
        zn[k] = np.maximum(zn[k], zn[k - 1] + t0)
    mesh.znode = zn
    mesh.surface = surface
    return mesh


def _nice(v: float) -> float:
    """Round a length to the nearest (in ratio) of 1, 2, 2.5 or 5 times a power of ten."""
    if v <= 0:
        return v
    e = 10 ** math.floor(math.log10(v))
    cands = [f * e for f in (1, 2, 2.5, 5, 10)]
    return min(cands, key=lambda c: abs(math.log(c / v)))
