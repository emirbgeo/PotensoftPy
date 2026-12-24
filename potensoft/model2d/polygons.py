"""Polygon and layered models.

Vertices are shared: a polygon is a list of indices into one vertex array,
so neighbouring polygons that share a node move together and the model has
no gaps or overlaps.  Vertices lying on the left, right or bottom border of
the model are pushed out by ``extension`` metres when the anomaly is
computed, so bodies joined to those borders behave as infinitely long.

Inversion modes: 'P' properties only, 'Z' vertex depths,
'X' vertex positions along the line, 'ZX' both coordinates, 'PZ' and 'PZX'
properties with coordinates.  The problem is non-linear in the vertex
coordinates and is solved by damped Gauss-Newton (Levenberg-Marquardt)
steps; a step that would make a polygon cross itself or another is halved.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .forward import polygon_gz, polygon_mag
from .model import DATA_UNIT, station_coords


@dataclass
class Polygon:
    vertices: List[int]
    density: float = 0.0
    susceptibility: float = 0.0
    name: str = ""
    color: str = ""
    fixed: bool = False            # properties not changed by the inversion
    density_limits: tuple = (-1.0, 1.0)
    susceptibility_limits: tuple = (-0.1, 1.0)
    remanent_Am: float = 0.0       # remanent magnetisation (A/m), kept fixed by the inversion
    rem_inclination: float = 0.0
    rem_declination: float = 0.0

    def to_dict(self):
        return dict(vertices=list(map(int, self.vertices)), density=self.density, susceptibility=self.susceptibility,
                    name=self.name, color=self.color, fixed=self.fixed, density_limits=list(self.density_limits),
                    susceptibility_limits=list(self.susceptibility_limits), remanent_Am=self.remanent_Am,
                    rem_inclination=self.rem_inclination, rem_declination=self.rem_declination)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["density_limits"] = tuple(d.get("density_limits", (-1, 1)))
        d["susceptibility_limits"] = tuple(d.get("susceptibility_limits", (-0.1, 1)))
        return cls(**d)


@dataclass
class PolygonModel:
    V: np.ndarray                              # (k, 2) vertices (s, z down)
    polygons: List[Polygon] = field(default_factory=list)
    fixed_vertex: Optional[np.ndarray] = None  # bool (k,)
    border: tuple = (None, None, None)         # x_left, x_right, z_bottom; None = not a border
    extension: float = 300e3

    def __post_init__(self):
        self.V = np.asarray(self.V, float).reshape(-1, 2)
        if self.fixed_vertex is None:
            self.fixed_vertex = np.zeros(len(self.V), bool)

    # ------------------------------------------------------------------ editing
    def add_vertex(self, s, z, snap: float = 0.0) -> int:
        if snap > 0 and len(self.V):
            d = np.hypot(self.V[:, 0] - s, self.V[:, 1] - z)
            k = int(np.argmin(d))
            if d[k] <= snap:
                return k
        self.V = np.vstack([self.V, [s, z]])
        self.fixed_vertex = np.append(self.fixed_vertex, False)
        return len(self.V) - 1

    def add_polygon(self, points, density=0.0, susceptibility=0.0, snap=0.0, name=""):
        idx = []
        for s, z in points:
            k = self.add_vertex(s, z, snap)
            if not idx or idx[-1] != k:
                idx.append(k)
        if len(idx) >= 2 and idx[0] == idx[-1]:
            idx.pop()
        if len(set(idx)) < 3:
            raise ValueError("a polygon needs at least three distinct points")
        poly = Polygon(idx, density, susceptibility, name=name or f"P{len(self.polygons) + 1}")
        if not self._valid_polygon(self.V[idx]):
            raise ValueError("the polygon crosses itself")
        self.polygons.append(poly)
        return poly

    def remove_polygon(self, i):
        self.polygons.pop(i)
        self.purge()

    def purge(self):
        """Drop vertices no polygon uses."""
        used = sorted({k for p in self.polygons for k in p.vertices})
        remap = {k: i for i, k in enumerate(used)}
        self.V = self.V[used] if used else np.zeros((0, 2))
        self.fixed_vertex = self.fixed_vertex[used] if used else np.zeros(0, bool)
        for p in self.polygons:
            p.vertices = [remap[k] for k in p.vertices]

    def insert_vertex_on_edge(self, poly_index, edge_index, s, z):
        """Add a node on edge (edge_index, edge_index + 1) of a polygon, and on the same edge of any
        polygon sharing it."""
        p = self.polygons[poly_index]
        a, b = p.vertices[edge_index], p.vertices[(edge_index + 1) % len(p.vertices)]
        k = self.add_vertex(s, z)
        for q in self.polygons:
            n = len(q.vertices)
            for i in range(n):
                u, v = q.vertices[i], q.vertices[(i + 1) % n]
                if {u, v} == {a, b}:
                    q.vertices.insert(i + 1, k)
                    break
        return k

    def remove_vertex(self, k):
        for p in self.polygons:
            if k in p.vertices and len(p.vertices) <= 3:
                raise ValueError("a polygon would keep fewer than three points")
        for p in self.polygons:
            p.vertices = [v for v in p.vertices if v != k]
        self.purge()

    def nearest_vertex(self, s, z):
        if not len(self.V):
            return None, np.inf
        d = np.hypot(self.V[:, 0] - s, self.V[:, 1] - z)
        k = int(np.argmin(d))
        return k, float(d[k])

    def polygon_at(self, s, z) -> Optional[int]:
        from matplotlib.path import Path
        for i in range(len(self.polygons) - 1, -1, -1):
            if Path(self.V[self.polygons[i].vertices]).contains_point((s, z)):
                return i
        return None

    # ------------------------------------------------------------------ geometry checks
    @staticmethod
    def _valid_polygon(P) -> bool:
        n = len(P)
        if n < 3:
            return False
        for i in range(n):
            a, b = P[i], P[(i + 1) % n]
            for j in range(i + 1, n):
                if j == i or (j + 1) % n == i or j == (i + 1) % n:
                    continue
                c, d = P[j], P[(j + 1) % n]
                if _cross(a, b, c, d):
                    return False
        return True

    def valid(self) -> bool:
        return all(self._valid_polygon(self.V[p.vertices]) for p in self.polygons)

    # ------------------------------------------------------------------ forward
    def _extended(self, V=None):
        V = (self.V if V is None else V).copy()
        xl, xr, zb = self.border
        tol = 1e-6
        if xl is not None:
            V[V[:, 0] <= xl + tol, 0] -= self.extension
        if xr is not None:
            V[V[:, 0] >= xr - tol, 0] += self.extension
        if zb is not None:
            V[V[:, 1] >= zb - tol, 1] += self.extension
        return V

    def polygon_fields(self, line, kind, V=None, unit=True):
        """Anomaly of each polygon at the line's stations, per unit property (unit=True) or with its value."""
        xs, zs = station_coords(line, kind)
        Ve = self._extended(V)
        out = np.zeros((len(self.polygons), xs.size))
        obs = line.obs
        for i, p in enumerate(self.polygons):
            P = Ve[p.vertices]
            if kind == "grav":
                val = 1.0 if unit else p.density
                g = polygon_gz(xs, zs, P[:, 0], P[:, 1], val)
                if obs.grav_type == "dz":
                    g = (g - polygon_gz(xs, zs - obs.grav_gradient_base, P[:, 0], P[:, 1], val)) / obs.grav_gradient_base
            else:
                val = 1.0 if unit else p.susceptibility
                args = (obs.field_nT, obs.inclination, obs.declination, line.azimuth)
                g = polygon_mag(xs, zs, P[:, 0], P[:, 1], val, *args)
                if obs.mag_type == "dz":
                    g = (g - polygon_mag(xs, zs - obs.mag_gradient_base, P[:, 0], P[:, 1], val, *args)) / obs.mag_gradient_base
            out[i] = g
        return out

    def remanent_field(self, line, V=None) -> np.ndarray:
        """Total-field anomaly of the remanent magnetisation of every polygon (fixed during inversion)."""
        xs, zs = station_coords(line, "mag")
        out = np.zeros(xs.size)
        if not any(p.remanent_Am for p in self.polygons):
            return out
        Ve = self._extended(V)
        obs = line.obs
        for p in self.polygons:
            if not p.remanent_Am:
                continue
            P = Ve[p.vertices]
            args = dict(field_nT=obs.field_nT, inclination=obs.inclination, declination=obs.declination,
                        azimuth=line.azimuth, mag_inclination=p.rem_inclination, mag_declination=p.rem_declination,
                        remanent_Am=p.remanent_Am)
            g = polygon_mag(xs, zs, P[:, 0], P[:, 1], 0.0, **args)
            if obs.mag_type == "dz":
                g = (g - polygon_mag(xs, zs - obs.mag_gradient_base, P[:, 0], P[:, 1], 0.0, **args)) / \
                    obs.mag_gradient_base
            out += g
        return out

    def forward(self, line, kind, V=None) -> np.ndarray:
        if not self.polygons:
            return np.zeros(len(line))
        props = np.array([p.density if kind == "grav" else p.susceptibility for p in self.polygons])
        out = props @ self.polygon_fields(line, kind, V)
        if kind == "mag":
            out = out + self.remanent_field(line, V)
        return out

    # ------------------------------------------------------------------ io
    def to_dict(self):
        return dict(V=self.V.tolist(), polygons=[p.to_dict() for p in self.polygons],
                    fixed_vertex=self.fixed_vertex.astype(int).tolist(), border=list(self.border),
                    extension=self.extension)

    @classmethod
    def from_dict(cls, d):
        return cls(np.asarray(d["V"], float), [Polygon.from_dict(p) for p in d.get("polygons", [])],
                   np.asarray(d.get("fixed_vertex", []), bool) if d.get("fixed_vertex") else None,
                   tuple(d.get("border", (None, None, None))), d.get("extension", 300e3))


def _cross(a, b, c, d) -> bool:
    def o(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    d1, d2, d3, d4 = o(a, b, c), o(a, b, d), o(c, d, a), o(c, d, b)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


# ============================================================================ layered media
def layered_model(line, thicknesses, densities, susceptibilities=None, subnodes: int = 10,
                  x_range=None, follow_topography: bool = True, extension: float = 300e3) -> PolygonModel:
    """Layered media: layers of given thickness (the last one down to the bottom border),
    each a polygon whose boundaries have ``subnodes`` nodes shared with the layer below."""
    n = len(densities)
    if len(thicknesses) < n - 1:
        raise ValueError("give a thickness for every layer but the last")
    sus = list(susceptibilities) if susceptibilities is not None else [0.0] * n
    s = np.asarray(line.s, float)
    lo, hi = (s.min(), s.max()) if x_range is None else x_range
    xs = np.linspace(lo, hi, max(int(subnodes), 2))
    order = np.argsort(s)
    top = -np.interp(xs, s[order], np.asarray(line.z, float)[order]) if follow_topography else np.zeros(xs.size)
    depth = np.concatenate([[0.0], np.cumsum(thicknesses[:n - 1])])
    bottom = top.max() + depth[-1] + max(depth[-1], 1.0) * 2.0
    pm = PolygonModel(np.zeros((0, 2)), border=(lo, hi, bottom), extension=extension)
    rows = []
    for k in range(n):
        rows.append([pm.add_vertex(x, t + depth[k]) for x, t in zip(xs, top)])
    rows.append([pm.add_vertex(x, bottom) for x in xs])
    for k in range(n):
        idx = rows[k] + rows[k + 1][::-1]
        pm.polygons.append(Polygon(idx, densities[k], sus[k], name=f"Layer {k + 1}"))
    # the surface nodes and the bottom border stay where they are
    pm.fixed_vertex[rows[0]] = True
    pm.fixed_vertex[rows[-1]] = True
    return pm


def cells_to_polygons(lm, kind, levels) -> PolygonModel:
    """Rough polygon model from a cell model: one polygon per connected group of cells between
    consecutive ``levels`` (the outline follows cell edges)."""
    from .cellsum import _neighbours
    mesh = lm.mesh
    v = lm.props[kind].values
    cls = np.digitize(v, levels)
    nc, nl = mesh.nc, mesh.nl
    seen = np.zeros(mesh.n, bool)
    pm = PolygonModel(np.zeros((0, 2)), extension=mesh.settings.edge_extension)
    for i in range(mesh.n):
        if seen[i]:
            continue
        group = [i]
        seen[i] = True
        q = [i]
        while q:
            k = q.pop()
            for j in _neighbours(nc, nl, k):
                if not seen[j] and cls[j] == cls[i]:
                    seen[j] = True
                    group.append(j)
                    q.append(j)
        if len(group) < 2:
            continue
        val = float(np.mean(v[group]))
        if abs(val) < 1e-12:
            continue
        # bounding outline: convex hull of the cell corners (keeps the model simple and valid)
        from scipy.spatial import ConvexHull
        pts = np.vstack([np.c_[mesh.cell_polygon(g)] for g in group])
        try:
            hull = ConvexHull(pts)
        except Exception:
            continue
        P = pts[hull.vertices]
        if kind == "grav":
            pm.add_polygon(P, density=val)
        else:
            pm.add_polygon(P, susceptibility=val)
    return pm


# ============================================================================ inversion
def _params(pm: PolygonModel, kind, mode):
    mode = mode.upper()
    prop_idx = [i for i, p in enumerate(pm.polygons) if not p.fixed] if "P" in mode else []
    free_v = np.flatnonzero(~pm.fixed_vertex)
    used = sorted({k for p in pm.polygons for k in p.vertices})
    free_v = [k for k in free_v if k in used]
    coords = []
    if "X" in mode:
        coords += [(k, 0) for k in free_v]
    if "Z" in mode:
        coords += [(k, 1) for k in free_v]
    return prop_idx, coords


def invert_polygons(line, pm: PolygonModel, kind: str, mode: str = "P", iterations: int = 10,
                    uncertainty=None, fit_dc: bool = True, damping: float = 1e-2,
                    max_step: float = None, progress=None):
    """Damped Gauss-Newton fit of polygon properties and/or vertex coordinates; changes ``pm`` in place.

    ``kind`` 'grav', 'mag' or 'joint' (gravity and magnetic data together: the
    densities and susceptibilities are fitted to their own data and every
    vertex move to both, each data set weighted by its uncertainty).  ``uncertainty``
    is a number (one kind) or a dict per kind.  Returns a dict with the
    history and final statistics (per kind for 'joint')."""
    kinds = ["grav", "mag"] if kind == "joint" else [kind]
    if kind == "joint":
        missing = [k for k in kinds if line.values(k) is None or not np.isfinite(line.values(k)).any()]
        if missing:
            raise ValueError("joint fitting needs gravity and magnetic data on the line")
    sig = {}
    for k in kinds:
        u = uncertainty.get(k) if isinstance(uncertainty, dict) else uncertainty
        sig[k] = u if u is not None else (0.5 if k == "grav" else 5.0)
    data = {k: np.asarray(line.values(k), float) for k in kinds}
    oks = {k: np.isfinite(data[k]) for k in kinds}
    mode_u = mode.upper()
    prop = []                       # (kind, polygon index)
    if "P" in mode_u:
        for k in kinds:
            prop += [(k, i) for i, p in enumerate(pm.polygons) if not p.fixed]
    _, coords = _params(pm, kinds[0], mode)
    if not prop and not coords:
        raise ValueError("nothing to invert: every polygon property and vertex is fixed")
    spacing = line.spacing
    h = 1e-3 * spacing
    if max_step is None:
        max_step = 0.5 * spacing
    keyname = {"grav": "density", "mag": "susceptibility"}
    limname = {"grav": "density_limits", "mag": "susceptibility_limits"}
    dc = {k: (line.obs.dc_grav if k == "grav" else line.obs.dc_mag) for k in kinds}
    lam = damping
    history = []

    def predict(V=None, dcs=None):
        dcs = dc if dcs is None else dcs
        return {k: pm.forward(line, k, V) + dcs[k] for k in kinds}

    def misfit(c):
        return float(sum(np.sum(((data[k] - c[k])[oks[k]] / sig[k]) ** 2) for k in kinds))

    def stack(cols_by_kind):
        return np.concatenate([cols_by_kind[k][oks[k]] / sig[k] for k in kinds])
    calc = predict()
    phi = misfit(calc)
    ntot = sum(int(oks[k].sum()) for k in kinds)
    for it in range(1, iterations + 1):
        cols = []
        if prop:
            F = {k: pm.polygon_fields(line, k) for k in kinds}
            for (k, i) in prop:
                cols.append(stack({q: (F[k][i] if q == k else np.zeros(len(line))) for q in kinds}))
        for (kv, ax) in coords:
            Vp = pm.V.copy(); Vp[kv, ax] += h
            Vm = pm.V.copy(); Vm[kv, ax] -= h
            cols.append(stack({q: (pm.forward(line, q, Vp) - pm.forward(line, q, Vm)) / (2 * h) for q in kinds}))
        if fit_dc:
            for k in kinds:
                cols.append(stack({q: (np.ones(len(line)) if q == k else np.zeros(len(line))) for q in kinds}))
        J = np.array(cols).T
        r = stack({k: data[k] - calc[k] for k in kinds})
        sc = np.sqrt(np.sum(J * J, axis=0)) + 1e-300
        Js = J / sc
        improved = False
        for _ in range(12):
            A = Js.T @ Js + lam * np.eye(Js.shape[1])
            step = np.linalg.solve(A, Js.T @ r) / sc
            new_props = {}
            ii = 0
            for (k, i) in prop:
                lo, hi = getattr(pm.polygons[i], limname[k])
                new_props[(k, i)] = float(np.clip(getattr(pm.polygons[i], keyname[k]) + step[ii], lo, hi))
                ii += 1
            dmax = max([abs(step[ii + j]) for j in range(len(coords))], default=0.0)
            shrink = min(1.0, max_step / dmax) if dmax > 0 else 1.0
            V_new = pm.V.copy()
            for j, (kv, ax) in enumerate(coords):
                V_new[kv, ax] += shrink * step[ii + j]
            ii += len(coords)
            dc_new = dict(dc)
            if fit_dc:
                for j, k in enumerate(kinds):
                    dc_new[k] = dc[k] + step[ii + j]
            old_V = pm.V
            old_props = {(k, i): getattr(pm.polygons[i], keyname[k]) for (k, i) in prop}
            pm.V = V_new
            for (k, i), v in new_props.items():
                setattr(pm.polygons[i], keyname[k], v)
            valid = pm.valid()
            calc_new = predict(dcs=dc_new) if valid else None
            phi_new = misfit(calc_new) if valid else np.inf
            if valid and phi_new < phi:
                calc, phi, dc = calc_new, phi_new, dc_new
                lam = max(lam / 3, 1e-8)
                improved = True
                break
            pm.V = old_V
            for (k, i), v in old_props.items():
                setattr(pm.polygons[i], keyname[k], v)
            lam *= 4
        rms = {k: float(np.sqrt(np.mean((data[k] - calc[k])[oks[k]] ** 2))) for k in kinds}
        h_ = dict(iteration=it, chi=float(np.sqrt(phi / max(ntot, 1))), damping=lam)
        if kind == "joint":
            h_.update(rms=float(np.sqrt(phi / max(ntot, 1))), rms_grav=rms["grav"], rms_mag=rms["mag"])
        else:
            h_["rms"] = rms[kind]
        history.append(h_)
        if progress:
            progress(it, iterations, history[-1])
        if not improved:
            break
    for k in kinds:
        if k == "grav":
            line.obs.dc_grav = float(dc[k])
        else:
            line.obs.dc_mag = float(dc[k])
    if kind == "joint":
        rms = {k: float(np.sqrt(np.mean((data[k] - calc[k])[oks[k]] ** 2))) for k in kinds}
        return dict(history=history, rms=rms, dc={k: float(v) for k, v in dc.items()}, unit=dict(DATA_UNIT),
                    calc=calc, joint=True)
    return dict(history=history, rms=history[-1]["rms"] if history else float("nan"), dc=float(dc[kind]),
                unit=DATA_UNIT[kind], calc=calc[kind])
