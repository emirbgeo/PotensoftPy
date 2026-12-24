"""3-D cell models and the forward calculation of an areal survey.

A :class:`Model3D` holds the mesh, a density contrast model (g/cm3) and a
susceptibility model (SI) with per-cell limits and fixed cells, block labels
for the 'Blocks' inversion, up to four buffered models
and the summary of the last inversion of each data kind.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ..model2d.model import DEFAULT_LIMITS, KINDS, PropertyModel
from .forward import column_kernel, field_direction_3d
from .mesh import Mesh3D

BUFFER_SIZE = 4


@dataclass
class Model3D:
    mesh: Mesh3D
    props: Dict[str, PropertyModel] = field(default_factory=dict)
    labels: Optional[np.ndarray] = None
    buffer: List[dict] = field(default_factory=list)
    results: Dict[str, dict] = field(default_factory=dict)

    @classmethod
    def new(cls, mesh: Mesh3D, limits=None):
        limits = limits or DEFAULT_LIMITS
        return cls(mesh=mesh, props={k: PropertyModel.uniform(mesh.n, 0.0, *limits[k]) for k in KINDS})

    def set_limits(self, kind, lower, upper, only_free=False):
        p = self.props[kind]
        sel = ~p.fixed if only_free else np.ones(p.values.size, bool)
        p.lower[sel] = lower
        p.upper[sel] = upper
        p.values = np.clip(p.values, p.lower, p.upper)

    def kernel(self, survey, kind):
        return kernel(survey, self.mesh, kind)

    def remesh(self, mesh: Mesh3D):
        for k, p in self.props.items():
            self.props[k] = PropertyModel(self.mesh.resample_model(p.values, mesh),
                                          self.mesh.resample_model(p.lower, mesh),
                                          self.mesh.resample_model(p.upper, mesh),
                                          self.mesh.resample_model(p.fixed.astype(float), mesh) > 0.5)
        self.labels = None
        self.buffer = []
        self.mesh = mesh

    def push_buffer(self, name, kind):
        self.buffer.append(dict(name=name, kind=kind, values=self.props[kind].values.copy()))
        while len(self.buffer) > BUFFER_SIZE:
            self.buffer.pop(0)

    def to_dict(self):
        return dict(mesh=self.mesh.to_dict(), props={k: p.to_dict() for k, p in self.props.items()},
                    labels=None if self.labels is None else np.asarray(self.labels).tolist(),
                    buffer=[dict(b, values=np.asarray(b["values"]).tolist()) for b in self.buffer],
                    results=self.results)

    @classmethod
    def from_dict(cls, d):
        m = cls(mesh=Mesh3D.from_dict(d["mesh"]),
                props={k: PropertyModel.from_dict(v) for k, v in d.get("props", {}).items()})
        if d.get("labels") is not None:
            m.labels = np.asarray(d["labels"], int)
        m.buffer = [dict(b, values=np.asarray(b["values"], float)) for b in d.get("buffer", [])]
        m.results = d.get("results", {})
        return m


# ============================================================================ stations and kernels
def station_coords(survey, kind, mesh: Mesh3D, extra_height: float = 0.0):
    """Local x, y and z (down) of the sensors; kept just above the mesh top.  Without topography the
    sensors sit at their height above the flat mesh top."""
    xl, yl = mesh.to_local(survey.x, survey.y)
    if mesh.settings.use_topography or survey.obs.height_mode == "absolute":
        elev = survey.sensor_elevation(kind)
    else:
        h = survey.sensor_elevation(kind) - np.asarray(survey.z, float)
        elev = float(np.nanmedian(mesh.surface)) + h
    z = -(elev + extra_height)
    top = mesh.top_at(survey.x, survey.y)
    top = np.where(np.isfinite(top), top, np.nanmin(mesh.znode[0]))
    return xl, yl, np.minimum(z, top - 1e-3)


_KCACHE: Dict[str, np.ndarray] = {}


def _key(*arrays, **kw) -> str:
    h = hashlib.sha1()
    for a in arrays:
        h.update(np.ascontiguousarray(np.asarray(a, float)).tobytes())
    h.update(repr(sorted(kw.items())).encode())
    return h.hexdigest()


def kernel(survey, mesh: Mesh3D, kind: str, progress=None) -> np.ndarray:
    """Sensitivity matrix (stations x cells): mGal per g/cm3 or nT per SI.

    Magnetic data types: 'T' total field anomaly, 'Bx'/'By' the east and north
    components, 'Bz' vertical (down), 'dz' vertical gradient of T.  The
    gradient types use the difference of the field at the sensor and at a
    sensor ``base`` metres higher, divided by the base (per metre, z down).
    """
    o = survey.obs
    xs, ys, zs = station_coords(survey, kind, mesh)
    xn, yn = mesh.extended_nodes()
    if kind == "grav":
        dtype, base, comp = o.grav_type, o.grav_base, "gz"
        f = (0.0, 0.0, 1.0)
    else:
        dtype, base = o.mag_type, o.mag_base
        f = field_direction_3d(o.inclination, o.declination, mesh.angle)
        t = np.radians(mesh.angle)
        comp = {"Bx": (np.cos(t), np.sin(t), 0.0), "By": (-np.sin(t), np.cos(t), 0.0),
                "Bz": (0.0, 0.0, 1.0)}.get(dtype, "T")      # map east, north and down components
    key = _key(xs, ys, zs, xn, yn, mesh.znode, kind=kind, dtype=dtype, base=base, f=tuple(np.round(f, 12)),
               F=o.field_nT, comp=str(comp))
    K = _KCACHE.get(key)
    if K is not None:
        return K

    def calc(z):
        return column_kernel(xs, ys, z, xn, yn, mesh.znode, "gz" if kind == "grav" else "mag", f=f,
                             field_nT=o.field_nT, component=comp)
    K = calc(zs)
    if dtype == "dz":
        K = (K - calc(zs - base)) / base
    while len(_KCACHE) >= 2:
        _KCACHE.pop(next(iter(_KCACHE)))
    _KCACHE[key] = K
    return K


def clear_kernel_cache():
    _KCACHE.clear()


def forward(survey, model: Model3D, kind: str) -> np.ndarray:
    dc = survey.obs.dc_grav if kind == "grav" else survey.obs.dc_mag
    return kernel(survey, model.mesh, kind) @ model.props[kind].values + dc


def auto_dc(survey, model: Model3D, kind: str, background: Optional[float] = None) -> float:
    d = survey.values(kind)
    if d is None:
        return 0.0
    p = model.props[kind]
    vals = p.values
    if not np.any(vals != 0):
        vals = 0.5 * (p.lower + p.upper) if background is None else np.full(vals.size, background)
    calc = kernel(survey, model.mesh, kind) @ vals
    ok = np.isfinite(d)
    return float(np.median(d[ok] - calc[ok]))


def add_body(model: Model3D, kind: str, value: float, e0, e1, n0, n1, top, bottom, elevation=False):
    """Set the cells whose centres fall inside a map box and a depth range (below the surface, or
    elevations when ``elevation``) to ``value``."""
    m = model.mesh
    x, y, z = m.centers
    e, n = m.to_map(x, y)
    zz = -z if elevation else m.depth_below_surface()
    lo, hi = (min(top, bottom), max(top, bottom))
    sel = (e >= min(e0, e1)) & (e <= max(e0, e1)) & (n >= min(n0, n1)) & (n <= max(n0, n1)) & (zz >= lo) & (zz <= hi)
    p = model.props[kind]
    p.values[sel & ~p.fixed] = value
    return int(sel.sum())
