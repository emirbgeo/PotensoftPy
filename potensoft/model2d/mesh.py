"""2-D cell mesh under a profile.

Horizontal nodes are either placed at the stations ("in points", optionally
with extra nodes between stations) or spread uniformly; padding columns
extend the mesh beyond the profile ends.  Vertical nodes grow geometrically:
layer k (k from 0) is ``start_h * factor**k`` thick, so N layers
reach a base at start_h (factor**N - 1) / (factor - 1) below the surface.

With topography the layer boundaries hang from the relief.  The topography
coefficient c controls how quickly the relief fades with depth: the relief
of boundary k is scaled by (1 - d_k / d_base) ** c, so c = 0 keeps every
boundary parallel to the relief and c = 1 flattens it linearly to a flat
base.  The flat reference is the lowest surface point, so the mesh reaches
at least the nominal base depth under every station.

Coordinates: x is the distance along the line (m), z is positive down and
equals minus the elevation (z = -h), so the model is in absolute elevations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np


@dataclass
class MeshSettings:
    x_mode: str = "in_points"        # "in_points" or "uniform"
    subdivisions: int = 1            # cells between neighbouring stations ("Regular mesh" when > 1)
    n_x_nodes: int = 101             # for "uniform"
    x_min: Optional[float] = None    # None: first station minus nothing (padding added separately)
    x_max: Optional[float] = None
    pad_cells: int = 10              # padding columns beyond each end
    pad_factor: float = 1.0          # growth of padding column widths (1 = equal to the edge cell)
    start_h: Optional[float] = None  # first layer thickness; None = half the station spacing
    factor: float = 1.1
    n_layers: int = 13
    topo_coefficient: float = 1.0
    use_topography: bool = True
    infinite_borders: bool = True
    edge_extension: float = 300e3    # metres the outermost columns are lengthened when infinite_borders

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def layer_depths(start_h: float, factor: float, n_layers: int) -> np.ndarray:
    k = np.arange(int(n_layers))
    return np.concatenate([[0.0], np.cumsum(float(start_h) * float(factor) ** k)])


def factor_for_base(start_h: float, n_layers: int, base: float) -> float:
    """Growth factor that puts the base of ``n_layers`` layers at ``base``."""
    if base <= start_h * n_layers:
        return 1.0
    lo, hi = 1.0, 3.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if layer_depths(start_h, mid, n_layers)[-1] < base:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def default_settings(line, base_fraction: float = 0.25) -> MeshSettings:
    """A starting mesh: nodes at the stations, first layer half the spacing, 13 layers with a
    base at about a quarter of the line length, 10 padding columns on each side.  A borehole line
    gets uniform columns around the hole, as wide as the hole is deep, and layers down past its
    deepest reading."""
    if getattr(line, "borehole", False):
        step = line.spacing
        e = np.concatenate([line.sensor_elevation(k) for k in ("grav", "mag") if line.values(k) is not None])
        depth = float(np.max(line.z) - np.min(e))
        half = max(depth, 20 * step)
        s0 = float(np.mean(line.s))
        n = 20
        start_h = max(step, depth / 40)
        return MeshSettings(x_mode="uniform", n_x_nodes=41, x_min=s0 - half, x_max=s0 + half, start_h=start_h,
                            n_layers=n, factor=round(factor_for_base(start_h, n, depth + half), 3), pad_cells=6,
                            pad_factor=1.5)
    dx = line.spacing
    length = float(np.ptp(line.s))
    start_h = 0.5 * dx
    n = 13
    base = max(base_fraction * length, 4 * start_h)
    return MeshSettings(start_h=start_h, n_layers=n, factor=round(factor_for_base(start_h, n, base), 3),
                        pad_cells=10, pad_factor=1.0)


class Mesh2D:
    """Structured mesh of quadrilateral cells (layer by layer, column by column)."""

    def __init__(self, xnode, znode, depths, surface, settings: Optional[MeshSettings] = None):
        self.xnode = np.asarray(xnode, float)          # (nc + 1,)
        self.znode = np.asarray(znode, float)          # (nl + 1, nc + 1), z down, absolute
        self.depths = np.asarray(depths, float)        # nominal depths of the boundaries below the surface
        self.surface = np.asarray(surface, float)      # elevation of the top at each x node
        self.settings = settings or MeshSettings()

    # ------------------------------------------------------------------ shape
    @property
    def nc(self):
        return self.xnode.size - 1

    @property
    def nl(self):
        return self.znode.shape[0] - 1

    @property
    def n(self):
        return self.nc * self.nl

    def index(self, layer, col):
        return np.asarray(layer) * self.nc + np.asarray(col)

    def layer_col(self, idx):
        return np.divmod(np.asarray(idx), self.nc)

    @property
    def centers(self):
        xc = 0.5 * (self.xnode[:-1] + self.xnode[1:])
        zc = 0.25 * (self.znode[:-1, :-1] + self.znode[:-1, 1:] + self.znode[1:, :-1] + self.znode[1:, 1:])
        return np.broadcast_to(xc, zc.shape).ravel(), zc.ravel()

    @property
    def widths(self):
        return np.diff(self.xnode)

    @property
    def thickness(self):
        """Thickness of each cell (mean of its two sides), layer by layer."""
        t = np.diff(self.znode, axis=0)
        return (0.5 * (t[:, :-1] + t[:, 1:])).ravel()

    @property
    def areas(self):
        return np.broadcast_to(self.widths, (self.nl, self.nc)).ravel() * self.thickness

    def cell_polygon(self, idx):
        l, c = divmod(int(idx), self.nc)
        xs = [self.xnode[c], self.xnode[c + 1], self.xnode[c + 1], self.xnode[c]]
        zs = [self.znode[l, c], self.znode[l, c + 1], self.znode[l + 1, c + 1], self.znode[l + 1, c]]
        return np.array(xs), np.array(zs)

    def depth_below_surface(self):
        """Depth of each cell centre below the local surface (m)."""
        _, zc = self.centers
        top = 0.5 * (self.znode[0, :-1] + self.znode[0, 1:])
        return zc - np.broadcast_to(top, (self.nl, self.nc)).ravel()

    def top_at(self, x):
        """z of the mesh top (minus elevation) at distances x."""
        return np.interp(x, self.xnode, self.znode[0])

    def core_columns(self, s_min, s_max):
        xc = 0.5 * (self.xnode[:-1] + self.xnode[1:])
        return (xc >= s_min - 1e-6) & (xc <= s_max + 1e-6)

    def extended_xnode(self):
        x = self.xnode.copy()
        if self.settings.infinite_borders and self.settings.edge_extension > 0:
            x[0] -= self.settings.edge_extension
            x[-1] += self.settings.edge_extension
        return x

    def describe(self) -> str:
        d = self.depths
        th = np.diff(d)
        w = self.widths
        s = self.settings
        txt = (f"{self.nc} columns x {self.nl} layers = {self.n} cells; base {d[-1]:.0f} m below the surface "
               f"(layer thickness {th[0]:.0f} to {th[-1]:.0f} m, factor {s.factor:g}); "
               f"cell width {w.min():.0f} to {w.max():.0f} m; mesh from {self.xnode[0]:.0f} to {self.xnode[-1]:.0f} m")
        if s.infinite_borders and s.edge_extension > 0:
            txt += f"; outer columns lengthened by {s.edge_extension / 1000:g} km (infinite borders)"
        if np.ptp(self.surface) > 0:
            txt += (f"; relief {self.surface.min():.0f} to {self.surface.max():.0f} m, "
                    f"topography coefficient {s.topo_coefficient:g}")
        return txt

    def to_dict(self):
        return dict(xnode=self.xnode.tolist(), znode=self.znode.tolist(), depths=self.depths.tolist(),
                    surface=self.surface.tolist(), settings=self.settings.to_dict())

    @classmethod
    def from_dict(cls, d):
        return cls(d["xnode"], d["znode"], d["depths"], d["surface"], MeshSettings.from_dict(d.get("settings", {})))

    # ------------------------------------------------------------------ edits
    def with_x_nodes(self, xnode):
        surf = np.interp(xnode, self.xnode, self.surface)
        return build_mesh_nodes(np.asarray(xnode, float), surf, self.depths, self.settings)

    def with_depths(self, depths):
        return build_mesh_nodes(self.xnode, self.surface, np.asarray(depths, float), self.settings)

    def thin_x(self):
        mid = 0.5 * (self.xnode[:-1] + self.xnode[1:])
        return self.with_x_nodes(np.sort(np.concatenate([self.xnode, mid])))

    def thick_x(self, keep=None):
        """Remove every second x node (nodes listed in ``keep``, e.g. stations, stay)."""
        x = self.xnode
        mask = np.zeros(x.size, bool)
        mask[::2] = True
        mask[-1] = True
        if keep is not None:
            for k in np.asarray(keep, float):
                mask[np.argmin(np.abs(x - k))] = True
        return self.with_x_nodes(x[mask])

    def thin_z(self):
        d = self.depths
        mid = 0.5 * (d[:-1] + d[1:])
        return self.with_depths(np.sort(np.concatenate([d, mid])))

    def thick_z(self):
        d = self.depths
        keep = np.zeros(d.size, bool)
        keep[::2] = True
        keep[-1] = True
        return self.with_depths(d[keep])

    def redivide_z(self):
        """Equal thickness for all layers (same base)."""
        return self.with_depths(np.linspace(0, self.depths[-1], self.depths.size))

    def resample_model(self, model, other: "Mesh2D"):
        """Values of ``model`` on ``other`` (nearest cell centre)."""
        from scipy.spatial import cKDTree
        xc, zc = self.centers
        xo, zo = other.centers
        sx = max(np.ptp(self.xnode), 1.0)
        sz = max(np.ptp(self.znode), 1.0)
        tree = cKDTree(np.c_[xc / sx, zc / sz])
        _, i = tree.query(np.c_[xo / sx, zo / sz])
        return np.asarray(model)[i]


def _x_nodes(s, settings: MeshSettings, spacing):
    s = np.unique(np.asarray(s, float))
    lo = settings.x_min if settings.x_min is not None else s.min()
    hi = settings.x_max if settings.x_max is not None else s.max()
    if settings.x_mode == "uniform":
        core = np.linspace(lo, hi, max(int(settings.n_x_nodes), 2))
    else:
        pts = s[(s >= lo - 1e-9) & (s <= hi + 1e-9)]
        if pts.size < 2:
            pts = np.array([lo, hi])
        if pts[0] > lo + 1e-9:
            pts = np.concatenate([[lo], pts])
        if pts[-1] < hi - 1e-9:
            pts = np.concatenate([pts, [hi]])
        k = max(int(settings.subdivisions), 1)
        if k > 1:
            frac = np.arange(k) / k
            core = np.concatenate([a + (b - a) * frac for a, b in zip(pts[:-1], pts[1:])] + [[pts[-1]]])
        else:
            core = pts
    w0 = core[1] - core[0]
    w1 = core[-1] - core[-2]
    left, right = [], []
    xl, xr = core[0], core[-1]
    for i in range(int(settings.pad_cells)):
        w = w0 * settings.pad_factor ** (i + 1) if settings.pad_factor != 1 else w0
        xl -= w
        left.append(xl)
        w = w1 * settings.pad_factor ** (i + 1) if settings.pad_factor != 1 else w1
        xr += w
        right.append(xr)
    return np.concatenate([left[::-1], core, right])


def build_mesh_nodes(xnode, surface, depths, settings: MeshSettings) -> Mesh2D:
    surface = np.asarray(surface, float)
    depths = np.asarray(depths, float)
    if not settings.use_topography:
        surface = np.full_like(surface, float(np.median(surface)) if surface.size else 0.0)
    ref = surface.min()
    base = depths[-1]
    c = max(float(settings.topo_coefficient), 0.0)
    relief = surface - ref
    rows = []
    for d in depths:
        w = (1.0 - d / base) ** c if base > 0 and c > 0 else 1.0
        rows.append(-(ref + relief * w - d))
    znode = np.array(rows)
    # keep every cell at least a little thick (steep relief with c > 0)
    for k in range(1, znode.shape[0]):
        znode[k] = np.maximum(znode[k], znode[k - 1] + 1e-3 * max(depths[1] - depths[0], 1.0))
    return Mesh2D(xnode, znode, depths, surface, settings)


def build_mesh(line, settings: Optional[MeshSettings] = None) -> Mesh2D:
    """Mesh under a :class:`~potensoft.model2d.data.SurveyLine`."""
    settings = settings or default_settings(line)
    spacing = line.spacing
    if settings.start_h is None:
        settings.start_h = 0.5 * spacing
    xnode = _x_nodes(line.s, settings, spacing)
    # relief at the nodes: station elevations, flat beyond the ends
    order = np.argsort(line.s)
    surf = np.interp(xnode, line.s[order], np.asarray(line.z, float)[order])
    depths = layer_depths(settings.start_h, settings.factor, settings.n_layers)
    return build_mesh_nodes(xnode, surf, depths, settings)
