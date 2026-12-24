"""Cell models and the forward calculation of a survey line.

A :class:`LineModel` belongs to one survey line: its mesh, a density
contrast model (g/cm3) and a susceptibility model (SI), per-cell limits,
fixed cells, block labels for the 'Blocks' inversion, polygons, and up to
five buffered models for comparison.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .forward import mesh_kernels
from .mesh import Mesh2D

KINDS = ("grav", "mag")
PROPERTY = {"grav": ("density contrast", "g/cm³"), "mag": ("susceptibility", "SI")}
DATA_UNIT = {"grav": "mGal", "mag": "nT"}


@dataclass
class PropertyModel:
    values: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    fixed: np.ndarray                 # bool per cell

    @classmethod
    def uniform(cls, n, value=0.0, lower=-1.0, upper=1.0):
        return cls(np.full(n, float(value)), np.full(n, float(lower)), np.full(n, float(upper)), np.zeros(n, bool))

    def copy(self):
        return PropertyModel(self.values.copy(), self.lower.copy(), self.upper.copy(), self.fixed.copy())

    def to_dict(self):
        return dict(values=self.values.tolist(), lower=self.lower.tolist(), upper=self.upper.tolist(),
                    fixed=self.fixed.astype(int).tolist())

    @classmethod
    def from_dict(cls, d):
        return cls(np.asarray(d["values"], float), np.asarray(d["lower"], float), np.asarray(d["upper"], float),
                   np.asarray(d["fixed"], bool))


DEFAULT_LIMITS = {"grav": (-0.5, 0.5), "mag": (-0.05, 0.5)}


@dataclass
class LineModel:
    mesh: Mesh2D
    props: Dict[str, PropertyModel] = field(default_factory=dict)
    labels: Optional[np.ndarray] = None          # block labels per cell (Blocks inversion), -1 = own block
    buffer: List[dict] = field(default_factory=list)
    results: Dict[str, dict] = field(default_factory=dict)   # last inversion summary per kind
    polygons: Optional[object] = None             # PolygonModel
    mode: str = "cells"                           # "cells" or "polygons"

    @classmethod
    def new(cls, mesh: Mesh2D, limits=None):
        limits = limits or DEFAULT_LIMITS
        props = {k: PropertyModel.uniform(mesh.n, 0.0, *limits[k]) for k in KINDS}
        return cls(mesh=mesh, props=props)

    def prop(self, kind) -> PropertyModel:
        return self.props[kind]

    def set_limits(self, kind, lower, upper, only_free=False):
        p = self.props[kind]
        sel = ~p.fixed if only_free else np.ones(p.values.size, bool)
        p.lower[sel] = lower
        p.upper[sel] = upper
        p.values = np.clip(p.values, p.lower, p.upper)

    def remesh(self, mesh: Mesh2D):
        """Move every property to a new mesh (nearest cell)."""
        for k, p in self.props.items():
            self.props[k] = PropertyModel(self.mesh.resample_model(p.values, mesh),
                                          self.mesh.resample_model(p.lower, mesh),
                                          self.mesh.resample_model(p.upper, mesh),
                                          self.mesh.resample_model(p.fixed.astype(float), mesh) > 0.5)
        self.labels = None
        self.mesh = mesh

    def push_buffer(self, name, kind):
        self.buffer.append(dict(name=name, kind=kind, values=self.props[kind].values.copy(),
                                mesh=self.mesh.to_dict()))
        while len(self.buffer) > 5:
            self.buffer.pop(0)

    def to_dict(self):
        d = dict(mesh=self.mesh.to_dict(), props={k: p.to_dict() for k, p in self.props.items()},
                 labels=None if self.labels is None else np.asarray(self.labels).tolist(),
                 buffer=[dict(b, values=np.asarray(b["values"]).tolist()) for b in self.buffer],
                 results=self.results, mode=self.mode)
        if self.polygons is not None:
            d["polygons"] = self.polygons.to_dict()
        return d

    @classmethod
    def from_dict(cls, d):
        lm = cls(mesh=Mesh2D.from_dict(d["mesh"]),
                 props={k: PropertyModel.from_dict(v) for k, v in d.get("props", {}).items()})
        if d.get("labels") is not None:
            lm.labels = np.asarray(d["labels"], int)
        lm.buffer = [dict(b, values=np.asarray(b["values"], float)) for b in d.get("buffer", [])]
        lm.results = d.get("results", {})
        lm.mode = d.get("mode", "cells")
        if d.get("polygons"):
            from .polygons import PolygonModel
            lm.polygons = PolygonModel.from_dict(d["polygons"])
        return lm


# ============================================================================ stations and kernels
def station_coords(line, kind, mesh: Optional[Mesh2D] = None, extra_height: float = 0.0):
    """Station x and z (down) for a data kind: elevation plus sensor height, kept just above the mesh top."""
    obs = line.obs
    if kind in getattr(line, "obs_elev", {}):
        z = -(np.asarray(line.obs_elev[kind], float) + extra_height)
    else:
        h = obs.grav_sensor_height if kind == "grav" else obs.mag_sensor_height
        z = -(np.asarray(line.z, float) + h + extra_height)
    if mesh is not None and not getattr(mesh.settings, "use_topography", True) and kind not in obs_elev_of(line):
        # flat mesh: the sensors keep their height above the ground over the flat top
        h = obs.grav_sensor_height if kind == "grav" else obs.mag_sensor_height
        z = np.full(np.shape(z), -(float(-mesh.znode[0, 0]) + h + extra_height))
    if mesh is not None and not getattr(line, "borehole", False):
        top = mesh.top_at(line.s)
        z = np.minimum(z, top - 1e-3)
    return np.asarray(line.s, float), z


def obs_elev_of(line):
    return getattr(line, "obs_elev", {}) or {}


def inside_cells(mesh: Mesh2D, xs, zs):
    """Index of the cell holding each station (-1 outside the mesh)."""
    out = np.full(np.size(xs), -1, int)
    c = np.searchsorted(mesh.xnode, xs) - 1
    for i, (x, z, ci) in enumerate(zip(np.atleast_1d(xs), np.atleast_1d(zs), np.atleast_1d(c))):
        if ci < 0 or ci >= mesh.nc:
            continue
        t = (x - mesh.xnode[ci]) / max(mesh.xnode[ci + 1] - mesh.xnode[ci], 1e-300)
        zb = mesh.znode[:, ci] * (1 - t) + mesh.znode[:, ci + 1] * t
        k = np.searchsorted(zb, z) - 1
        if 0 <= k < mesh.nl and zb[0] < z:
            out[i] = k * mesh.nc + ci
    return out


_KCACHE: Dict[str, np.ndarray] = {}


def _key(*arrays, **kw) -> str:
    h = hashlib.sha1()
    for a in arrays:
        h.update(np.ascontiguousarray(np.asarray(a, float)).tobytes())
    h.update(repr(sorted(kw.items())).encode())
    return h.hexdigest()


def kernel(line, mesh: Mesh2D, kind: str) -> np.ndarray:
    """Sensitivity matrix (stations x cells) of the line's data of ``kind`` on ``mesh``.

    Gravity: mGal per g/cm3; magnetics: nT per SI unit of susceptibility.  For
    the vertical gradient data types the difference of the field at the two
    sensors divided by the base (per metre, z down) is used.
    """
    obs = line.obs
    xs, zs = station_coords(line, kind, mesh)
    xe = mesh.extended_xnode()
    if kind == "grav":
        params = dict(kind="gz")
        dtype, base = obs.grav_type, obs.grav_gradient_base
    else:
        params = dict(kind="T", inc=obs.inclination, dec=obs.declination, az=line.azimuth, F=obs.field_nT)
        dtype, base = obs.mag_type, obs.mag_gradient_base
    key = _key(xs, zs, xe, mesh.znode, dtype=dtype, base=base, **params)
    K = _KCACHE.get(key)
    if K is not None:
        return K

    def calc(z):
        if kind == "grav":
            return mesh_kernels(xs, z, xe, mesh.znode, ("gz",))["gz"]
        K = mesh_kernels(xs, z, xe, mesh.znode, ("T",), obs.inclination, obs.declination, line.azimuth,
                         obs.field_nT)["T"]
        if getattr(line, "borehole", False):
            # a sensor inside a magnetised cell measures B = mu0 (H + M): add mu0 M = chi F along the field
            for i, c in enumerate(inside_cells(mesh, xs, z)):
                if c >= 0:
                    K[i, c] += obs.field_nT
        return K
    K = calc(zs)
    if dtype == "dz":
        K = (K - calc(zs - base)) / base
    if len(_KCACHE) > 40:
        _KCACHE.pop(next(iter(_KCACHE)))
    _KCACHE[key] = K
    return K


def clear_kernel_cache():
    _KCACHE.clear()


def forward(line, lm: LineModel, kind: str) -> np.ndarray:
    """Calculated anomaly of the line's model (cells or polygons), DC shift included."""
    dc = line.obs.dc_grav if kind == "grav" else line.obs.dc_mag
    if lm.mode == "polygons" and lm.polygons is not None:
        return lm.polygons.forward(line, kind) + dc
    return kernel(line, lm.mesh, kind) @ lm.props[kind].values + dc


def auto_dc(line, lm: LineModel, kind: str, background: Optional[float] = None) -> float:
    """Automatic DC shift: median of observed minus calculated, with the cells set to the
    mean of the limits (or ``background``) where the model is still empty."""
    d = line.values(kind)
    if d is None:
        return 0.0
    p = lm.props[kind]
    vals = p.values
    if not np.any(vals != 0):
        b = 0.5 * (p.lower + p.upper) if background is None else np.full(vals.size, background)
        vals = b
    calc = kernel(line, lm.mesh, kind) @ vals
    ok = np.isfinite(d)
    return float(np.median(d[ok] - calc[ok]))
