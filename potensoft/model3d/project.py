"""3-D modelling projects: save and load, tables, exports and the methods text.

A project (``.pspy3d``, JSON; older ``.p3d`` files open too) keeps the survey with its original data and
observation settings, the mesh, the density and susceptibility models with
their limits and fixed cells, the buffer, the last inversion settings and
results, and the Euler solutions.

Exports: cell tables (CSV/XLSX: easting, northing, elevation, value), the
legacy VTK unstructured grid of hexahedra (ParaView), plan slices as
PotensoftPy grids (open them in the main window or save them as Surfer
grids), and PotensoftPy data files (``.pspyd``) with observed and calculated data.
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ..core.grid import Grid
from ..model2d.inversion import InversionSettings, METHODS
from ..model2d.model import DATA_UNIT, PROPERTY
from .data import Survey3D
from .mesh import Mesh3D, MeshSettings3D, build_mesh3d
from .model import Model3D, forward

FORMAT = "potensoft-model3d"
VERSION = 1


@dataclass
class Project3D:
    survey: Survey3D
    model: Optional[Model3D] = None
    settings: Dict[str, InversionSettings] = field(default_factory=dict)
    euler: List[dict] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    path: str = ""

    @classmethod
    def new(cls, survey: Survey3D, mesh_settings: Optional[MeshSettings3D] = None):
        mesh = build_mesh3d(survey, mesh_settings or MeshSettings3D())
        return cls(survey=survey, model=Model3D.new(mesh))

    def to_dict(self):
        return dict(format=FORMAT, version=VERSION, survey=self.survey.to_dict(),
                    model=None if self.model is None else self.model.to_dict(),
                    settings={k: v.to_dict() for k, v in self.settings.items()}, euler=self.euler,
                    notes=self.notes)

    @classmethod
    def from_dict(cls, d):
        if d.get("format") != FORMAT:
            raise ValueError("not a PotensoftPy 3-D modelling project")
        p = cls(survey=Survey3D.from_dict(d["survey"]),
                model=None if d.get("model") is None else Model3D.from_dict(d["model"]),
                settings={k: InversionSettings.from_dict(v) for k, v in d.get("settings", {}).items()},
                euler=d.get("euler", []), notes=d.get("notes", []))
        return p

    def save(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, allow_nan=True)
        self.path = path

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as fh:
            p = cls.from_dict(json.load(fh))
        p.path = path
        return p


# ============================================================================ tables
def cell_table(model: Model3D, kind: str, core_only: bool = False):
    m = model.mesh
    x, y, z = m.centers
    e, n = m.to_map(x, y)
    p = model.props[kind]
    k, iy, ix = m.kji(np.arange(m.n))
    sel = np.ones(m.n, bool)
    if core_only:
        sel = m.core_mask()[iy, ix]
    rows = []
    for i in np.flatnonzero(sel):
        rows.append([int(i), int(k[i]) + 1, float(e[i]), float(n[i]), float(-z[i]), float(m.depth_below_surface()[i]),
                     float(p.values[i]), float(p.lower[i]), float(p.upper[i]), int(p.fixed[i])])
    header = ["cell", "layer", "easting", "northing", "elevation", "depth_below_surface",
              f"{PROPERTY[kind][0]} ({PROPERTY[kind][1]})", "lower", "upper", "fixed"]
    return header, rows


def write_xyzv(path, model: Model3D, kind: str, core_only: bool = True):
    """Cell centres and values, one row per cell."""
    header, rows = cell_table(model, kind, core_only)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def data_table(survey: Survey3D, model: Optional[Model3D] = None):
    header = ["line", "station", "easting", "northing", "elevation"]
    cols = [list(survey.line), survey.station or [str(i + 1) for i in range(len(survey))], survey.x, survey.y, survey.z]
    for k in survey.kinds:
        header += [f"{k} observed ({DATA_UNIT[k]})"]
        cols.append(survey.values(k))
        if model is not None:
            calc = forward(survey, model, k)
            header += [f"{k} calculated", f"{k} residual"]
            cols += [calc, survey.values(k) - calc]
    rows = [[c[i] for c in cols] for i in range(len(survey))]
    return header, rows


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow(["" if isinstance(v, float) and not np.isfinite(v) else v for v in r])


def write_xlsx(path, sheets: Dict[str, tuple]):
    from openpyxl import Workbook
    wb = Workbook()
    wb.remove(wb.active)
    for name, (header, rows) in sheets.items():
        ws = wb.create_sheet(name[:31])
        ws.append(header)
        for r in rows:
            ws.append([None if isinstance(v, float) and not np.isfinite(v) else
                       (float(v) if isinstance(v, (np.floating, np.integer)) else v) for v in r])
    wb.save(path)


# ============================================================================ VTK
def write_vtk(path, model: Model3D, kinds=("grav", "mag"), core_only: bool = False):
    """Legacy ASCII VTK unstructured grid of hexahedra in map coordinates (x easting, y northing, z elevation)."""
    m = model.mesh
    k, iy, ix = m.kji(np.arange(m.n))
    sel = np.ones(m.n, bool) if not core_only else m.core_mask()[iy, ix]
    idx = np.flatnonzero(sel)
    pts = []
    for i in idx:
        kk, jy, jx = k[i], iy[i], ix[i]
        x0, x1 = m.xnode[jx], m.xnode[jx + 1]
        y0, y1 = m.ynode[jy], m.ynode[jy + 1]
        zt, zb = -m.znode[kk, jy, jx], -m.znode[kk + 1, jy, jx]
        for zz in (zb, zt):
            for xx, yy in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
                e, n = m.to_map(xx, yy)
                pts.append((float(e), float(n), float(zz)))
    nc = idx.size
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# vtk DataFile Version 3.0\nPotensoftPy 3-D model\nASCII\nDATASET UNSTRUCTURED_GRID\n")
        fh.write(f"POINTS {len(pts)} double\n")
        for p in pts:
            fh.write(f"{p[0]:.3f} {p[1]:.3f} {p[2]:.3f}\n")
        fh.write(f"CELLS {nc} {nc * 9}\n")
        for c in range(nc):
            b = 8 * c
            fh.write("8 " + " ".join(str(b + q) for q in range(8)) + "\n")
        fh.write(f"CELL_TYPES {nc}\n" + "12\n" * nc)
        fh.write(f"CELL_DATA {nc}\n")
        for kind in kinds:
            if kind not in model.props:
                continue
            name = "density_contrast" if kind == "grav" else "susceptibility"
            fh.write(f"SCALARS {name} double 1\nLOOKUP_TABLE default\n")
            for v in model.props[kind].values[idx]:
                fh.write(f"{v:.6g}\n")


# ============================================================================ slices as grids
def plan_grid(mesh: Mesh3D, plan_values, name="slice", units="", spacing: Optional[float] = None,
              core_only: bool = True) -> Grid:
    """A plan array (ny, nx) of the mesh on a regular map grid (nearest column; blank outside the core)."""
    s = mesh.settings
    sp_ = spacing or float(min(s.cell_x or np.diff(mesh.xnode).min(), s.cell_y or np.diff(mesh.ynode).min()))
    mask = mesh.core_mask() if core_only else np.ones((mesh.ny, mesh.nx), bool)
    jy, jx = np.nonzero(mask)
    xs = np.concatenate([mesh.xnode[jx], mesh.xnode[jx + 1]])
    ys = np.concatenate([mesh.ynode[jy], mesh.ynode[jy + 1]])
    corners = [mesh.to_map(a, b) for a in (xs.min(), xs.max()) for b in (ys.min(), ys.max())]
    E = np.array([c[0] for c in corners]); N = np.array([c[1] for c in corners])
    gx = np.arange(E.min(), E.max() + sp_ / 2, sp_)
    gy = np.arange(N.min(), N.max() + sp_ / 2, sp_)
    GX, GY = np.meshgrid(gx, gy)
    iy, ix = mesh.column_of(GX, GY)
    Z = np.full(GX.shape, np.nan)
    ok = iy >= 0
    vals = np.asarray(plan_values, float)
    good = ok.copy()
    good[ok] = mask[iy[ok], ix[ok]]
    Z[good] = vals[iy[good], ix[good]]
    return Grid(Z, gx[0], gx[-1], gy[0], gy[-1], name=name, units=units)


def depth_slices(model: Model3D, kind: str, levels, mode: str = "elevation", spacing=None) -> List[Grid]:
    m = model.mesh
    out = []
    for lv in levels:
        plan = m.level_slice(model.props[kind].values, lv) if mode == "elevation" else \
            m.depth_slice(model.props[kind].values, lv)
        g = plan_grid(m, plan, name=f"{kind}_3d_{lv:g}m{'' if mode == 'elevation' else '_depth'}",
                      units="g/cm3" if kind == "grav" else "SI", spacing=spacing)
        g.meta.update(level=float(lv), mode=mode,
                      label=f"{lv:g} m {'a.s.l.' if mode == 'elevation' else 'below surface'}",
                      note="3-D inversion model; depth comes from the regularisation, depth weighting and limits")
        out.append(g)
    return out


def write_surfer_slices(folder, model: Model3D, kind: str, levels, mode="elevation"):
    from ..io.grids import write_grid
    paths = []
    for g in depth_slices(model, kind, levels, mode):
        p = os.path.join(folder, g.name + ".grd")
        write_grid(p, g)
        paths.append(p)
    return paths


def export_data(path, survey: Survey3D, model: Optional[Model3D] = None):
    """PotensoftPy data file of the survey, with the calculated field of the model when given."""
    from ..io.datafile import write_areal
    calc = {k: forward(survey, model, k) for k in survey.kinds} if model is not None else None
    write_areal(path, survey, calc)


# ============================================================================ 2-D models as a start model
def from_line_models(model: Model3D, survey2d, models2d: Dict[str, object], kind: str,
                     max_distance: Optional[float] = None) -> int:
    """Fill the 3-D model from line-by-line 2-D models.

    Each layer is sampled from every section at the layer's median depth below the surface and
    interpolated linearly between lines (nearest sample within ``max_distance`` outside their
    hull); cells further than ``max_distance`` from every sample keep their value.  Returns the
    number of cells set."""
    from scipy.interpolate import griddata
    from scipy.spatial import cKDTree
    from ..model2d.volume import sample_level
    m = model.mesh
    E, N = m.plan_centers
    depth = m.depth_below_surface().reshape(m.nl, m.ny, m.nx)
    vals = model.props[kind].values.reshape(m.nl, m.ny, m.nx).copy()
    fixed = model.props[kind].fixed.reshape(m.nl, m.ny, m.nx)
    lines = [ln for ln in survey2d.lines if ln.name in models2d and kind in models2d[ln.name].props]
    if not lines:
        raise ValueError("no 2-D line model of this kind")
    if max_distance is None:
        cen = np.array([[np.mean(ln.x), np.mean(ln.y)] for ln in lines])
        if len(cen) > 1:
            dd, _ = cKDTree(cen).query(cen, k=2)
            max_distance = float(np.median(dd[:, 1]))
        else:
            max_distance = 2 * float(np.median([ln.spacing for ln in lines]))
    count = 0
    for k in range(m.nl):
        lv = float(np.median(depth[k]))
        xs, ys, vs = [], [], []
        for ln in lines:
            x, y, v = sample_level(ln, models2d[ln.name], kind, lv, mode="depth")
            ok = np.isfinite(v)
            xs.append(x[ok]); ys.append(y[ok]); vs.append(v[ok])
        x = np.concatenate(xs); y = np.concatenate(ys); v = np.concatenate(vs)
        if x.size < 1:
            continue
        lin = griddata((x, y), v, (E, N), method="linear") if len(lines) > 1 and x.size >= 3 else np.full(E.shape, np.nan)
        d, i = cKDTree(np.c_[x, y]).query(np.c_[E.ravel(), N.ravel()])
        d = d.reshape(E.shape)
        near = v[i].reshape(E.shape)
        new = np.where(np.isfinite(lin), lin, near)
        sel = (d <= max_distance) & ~fixed[k]
        vals[k][sel] = new[sel]
        count += int(sel.sum())
    p = model.props[kind]
    p.values = np.clip(vals.ravel(), p.lower, p.upper)
    return count


# ============================================================================ methods text
def methods_paragraph(survey: Survey3D, model: Model3D, res) -> str:
    st = InversionSettings.from_dict(res.settings)
    m = model.mesh
    prop, punit = PROPERTY[res.kind]
    unit = DATA_UNIT[res.kind]
    s = res.stats
    txt = (f"{len(survey)} stations were inverted for a 3-D {prop} model on {m.n} prism cells ({m.nx} x {m.ny} "
           f"columns, {m.nl} layers, base {m.depths[-1]:.0f} m below the surface, axes at {m.angle:g} degrees). "
           "The field of every cell was computed with the closed form expressions for a right rectangular prism "
           "(Nagy et al., 2000). ")
    txt += (f"Algorithm: {METHODS.get(st.method, st.method)}, stabiliser {st.norm}, horizontal and vertical "
            f"smoothing weights {st.horizontal_weight:g} and {st.vertical_weight:g}, "
            + (f"minimum support weight {st.support_weight:g}, threshold {st.threshold:g}" if st.norm == "L0"
               else f"smallness {st.smallness:g}"))
    if res.stats.get("edge_threshold") is not None:
        txt += (f", edge threshold {res.stats['edge_threshold']:.2g} "
                f"({'automatic' if not st.edge_threshold else 'set by the user'})")
    if st.depth_beta:
        txt += f", depth weighting exponent {st.depth_beta:g} (Li and Oldenburg, 1996, 1998)"
    txt += f"; limits {st.lower:g} to {st.upper:g} {punit}. "
    if st.tradeoff == "target":
        txt += (f"The trade-off was chosen so that the misfit normalised by the data uncertainty ({st.sigma0():g} {unit}) "
                f"reaches {st.target_chi:g} (Constable et al., 1987). ")
    elif st.tradeoff == "lcurve":
        txt += "The trade-off was taken at the corner of the L-curve (Hansen and O'Leary, 1993). "
    else:
        txt += f"The trade-off was fixed (smoothing factor {st.smoothing:g}). "
    if st.dc == "invert":
        txt += (f"A constant shift was fitted with the model ({res.dc:.3g} {unit}); it trades off against a uniform "
                f"{prop}, so only differences of {prop} within the model are determined. ")
    if "rms" in s:
        txt += f"The final misfit is {s['rms']:.3g} {unit} RMS (largest {s['max_abs']:.3g} {unit})"
        sat = s.get("saturation", {})
        if sat.get("n_at_limit"):
            txt += f"; {sat['n_at_limit']} cells ({sat['share_percent']:.1f} %) reached a limit"
        txt += ". "
    txt += ("Potential field data alone do not fix the depth of a source: the depth distribution of this model "
            "comes from the depth weighting, the regularisation and the limits.")
    return txt
