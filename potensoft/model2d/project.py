"""2-D modelling project: survey, line models and settings in one file, and every export.

Project files (``.pspy2d``; older ``.p2d`` files open too) are JSON.  Exports are written at full precision with
real map coordinates; cells are written with their corners (never nodes),
and data files hold observed, calculated and difference side by side.  The
settings of the last inversion of each line are stored with its result.
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from .. import __version__
from .data import Survey
from .inversion import InversionSettings, methods_paragraph
from .mesh import MeshSettings, build_mesh, default_settings
from .model import DATA_UNIT, PROPERTY, LineModel, forward

FORMAT = "potensoftpy-2d"


@dataclass
class Project2D:
    survey: Survey = field(default_factory=Survey)
    models: Dict[str, LineModel] = field(default_factory=dict)
    inversion: Dict[str, InversionSettings] = field(default_factory=lambda: {
        "grav": InversionSettings(kind="grav", lower=-0.5, upper=0.5),
        "mag": InversionSettings(kind="mag", lower=-0.01, upper=0.2, threshold=0.005, uncertainty=5.0)})
    mesh_settings: Dict[str, MeshSettings] = field(default_factory=dict)
    path: str = ""

    # ------------------------------------------------------------------ models
    def model(self, name: str, create: bool = True) -> Optional[LineModel]:
        lm = self.models.get(name)
        if lm is None and create:
            ln = self.survey.line(name)
            ms = self.mesh_settings.get(name) or default_settings(ln)
            self.mesh_settings[name] = ms
            lm = LineModel.new(build_mesh(ln, ms))
            for k in ("grav", "mag"):
                st = self.inversion[k]
                lm.set_limits(k, st.lower, st.upper)
            self.models[name] = lm
        return lm

    def rebuild_mesh(self, name: str, settings: MeshSettings, keep_model: bool = True):
        ln = self.survey.line(name)
        mesh = build_mesh(ln, settings)
        self.mesh_settings[name] = settings
        lm = self.models.get(name)
        if lm is None or not keep_model:
            lm = LineModel.new(mesh)
            for k in ("grav", "mag"):
                st = self.inversion[k]
                lm.set_limits(k, st.lower, st.upper)
            self.models[name] = lm
        else:
            lm.remesh(mesh)
        return lm

    # ------------------------------------------------------------------ io
    def to_dict(self):
        return dict(format=FORMAT, version=__version__, survey=self.survey.to_dict(),
                    models={k: v.to_dict() for k, v in self.models.items()},
                    inversion={k: v.to_dict() for k, v in self.inversion.items()},
                    mesh_settings={k: v.to_dict() for k, v in self.mesh_settings.items()})

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, allow_nan=True)
        self.path = path

    @classmethod
    def load(cls, path: str) -> "Project2D":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        if d.get("format") != FORMAT:
            raise ValueError("not a PotensoftPy 2-D project file")
        p = cls(survey=Survey.from_dict(d["survey"]),
                models={k: LineModel.from_dict(v) for k, v in d.get("models", {}).items()},
                inversion={k: InversionSettings.from_dict(v) for k, v in d.get("inversion", {}).items()},
                mesh_settings={k: MeshSettings.from_dict(v) for k, v in d.get("mesh_settings", {}).items()})
        for k in ("grav", "mag"):
            p.inversion.setdefault(k, InversionSettings(kind=k))
        p.path = path
        return p


# ============================================================================ exports
def cell_table(line, lm: LineModel, kinds=("grav", "mag")):
    """Rows describing every cell: corners, centre in map coordinates, elevation, depth, values."""
    mesh = lm.mesh
    xc, zc = mesh.centers
    X, Y = line.map_xy(xc)
    depth = mesh.depth_below_surface()
    header = ["line", "cell", "layer", "column", "s_left_m", "s_right_m", "elev_top_left_m", "elev_top_right_m",
              "elev_bottom_left_m", "elev_bottom_right_m", "s_centre_m", "x_centre", "y_centre", "elev_centre_m",
              "depth_below_surface_m"]
    for k in kinds:
        name, unit = PROPERTY[k]
        unit = unit.replace("³", "3")
        header += [f"{name} ({unit})", f"{k}_lower", f"{k}_upper", f"{k}_fixed"]
    rows = []
    for i in range(mesh.n):
        l, c = divmod(i, mesh.nc)
        r = [line.name, i, l, c, mesh.xnode[c], mesh.xnode[c + 1], -mesh.znode[l, c], -mesh.znode[l, c + 1],
             -mesh.znode[l + 1, c], -mesh.znode[l + 1, c + 1], xc[i], X[i], Y[i], -zc[i], depth[i]]
        for k in kinds:
            p = lm.props[k]
            r += [p.values[i], p.lower[i], p.upper[i], int(p.fixed[i])]
        rows.append(r)
    return header, rows


def data_table(line, lm: LineModel, kinds=("grav", "mag")):
    header = ["line", "station", "s_m", "x", "y", "elevation_m", "offset_from_line_m"]
    cols = []
    for k in kinds:
        v = line.values(k)
        if v is None:
            continue
        u = DATA_UNIT[k]
        calc = forward(line, lm, k)
        header += [f"{k}_observed_{u}", f"{k}_calculated_{u}", f"{k}_difference_{u}", f"{k}_uncertainty_{u}"]
        cols.append((v, calc, v - calc, line.sd(k) if (line.grav_sd if k == "grav" else line.mag_sd) is not None
                     else np.full(len(line), np.nan)))
    rows = []
    for i in range(len(line)):
        r = [line.name, line.station[i] if line.station else i, line.s[i], line.x[i], line.y[i], line.z[i],
             line.offset[i] if line.offset is not None else 0.0]
        for c in cols:
            r += [float(a[i]) for a in c]
        rows.append(r)
    return header, rows


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([f"{v:.10g}" if isinstance(v, (float, np.floating)) else v for v in r])


def write_xlsx(path, sheets: Dict[str, tuple]):
    import openpyxl
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, (header, rows) in sheets.items():
        ws = wb.create_sheet(name[:31])
        ws.append(header)
        for r in rows:
            ws.append([float(v) if isinstance(v, np.floating) else (int(v) if isinstance(v, np.integer) else v)
                       for v in r])
    wb.save(path)


def export_line(project: Project2D, name: str, folder: str, kinds=("grav", "mag")) -> list:
    """Cells CSV, data CSV, settings JSON and a methods text for one line; returns the paths."""
    ln = project.survey.line(name)
    lm = project.model(name, create=False)
    if lm is None:
        raise ValueError(f"line {name} has no model")
    kinds = [k for k in kinds if ln.values(k) is not None]
    os.makedirs(folder, exist_ok=True)
    out = []
    p = os.path.join(folder, f"line_{name}_cells.csv")
    write_csv(p, *cell_table(ln, lm, kinds)); out.append(p)
    p = os.path.join(folder, f"line_{name}_data.csv")
    write_csv(p, *data_table(ln, lm, kinds)); out.append(p)
    meta = dict(line=name, mesh=lm.mesh.settings.to_dict(), mesh_description=lm.mesh.describe(),
                results=lm.results, observation=ln.obs.to_dict(), history=ln.history, program=f"PotensoftPy {__version__}")
    p = os.path.join(folder, f"line_{name}_settings.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, default=float)
    out.append(p)
    return out


def section_grid(line, lm: LineModel, kind: str, dx: Optional[float] = None, dz: Optional[float] = None):
    """The section resampled on a regular (distance, elevation) grid (nearest cell), for Surfer and maps."""
    from ..core.grid import Grid
    from matplotlib.path import Path
    mesh = lm.mesh
    keep = mesh.core_columns(line.s.min(), line.s.max())
    cols = np.flatnonzero(keep)
    x0, x1 = mesh.xnode[cols.min()], mesh.xnode[cols.max() + 1]
    dx = dx or min(np.diff(mesh.xnode).min(), line.spacing) / 2
    dz = dz or (mesh.depths[1] - mesh.depths[0]) / 2
    e_top = float(np.max(-mesh.znode[0])); e_bot = float(np.min(-mesh.znode[-1]))
    gx = np.arange(x0, x1 + dx / 2, dx)
    ge = np.arange(e_bot, e_top + dz / 2, dz)
    S, E = np.meshgrid(gx, ge)
    Z = np.full(S.shape, np.nan)
    vals = lm.props[kind].values
    col = np.clip(np.searchsorted(mesh.xnode, S.ravel()) - 1, 0, mesh.nc - 1)
    zt = np.array([np.interp(S.ravel(), mesh.xnode, mesh.znode[k]) for k in range(mesh.nl + 1)])
    zq = -E.ravel()
    lay = np.sum(zt <= zq[None, :], axis=0) - 1
    ok = (lay >= 0) & (lay < mesh.nl)
    Z.ravel()[ok] = vals[lay[ok] * mesh.nc + col[ok]]
    return Grid(Z, gx[0], gx[-1], ge[0], ge[-1], name=f"line_{line.name}_{kind}_section",
                units="g/cm3" if kind == "grav" else "SI")


def write_dxf(path, line, lm: LineModel, kind="grav"):
    """Cell outlines (or polygons) as closed polylines in an AutoCAD R12 DXF, coordinates (s, elevation)."""
    lines = ["0", "SECTION", "2", "ENTITIES"]

    def poly(xs, ys, layer):
        lines.extend(["0", "POLYLINE", "8", layer, "66", "1", "70", "1"])
        for x, y in zip(xs, ys):
            lines.extend(["0", "VERTEX", "8", layer, "10", f"{x:.3f}", "20", f"{y:.3f}", "30", "0.0"])
        lines.extend(["0", "SEQEND"])
    if lm.mode == "polygons" and lm.polygons is not None:
        for p in lm.polygons.polygons:
            P = lm.polygons.V[p.vertices]
            poly(P[:, 0], -P[:, 1], p.name or "POLYGON")
    else:
        mesh = lm.mesh
        keep = np.flatnonzero(mesh.core_columns(line.s.min(), line.s.max()))
        for i in range(mesh.n):
            l, c = divmod(i, mesh.nc)
            if c not in keep:
                continue
            xs, zs = mesh.cell_polygon(i)
            poly(xs, -zs, f"L{l}")
    lines.extend(["0", "ENDSEC", "0", "EOF"])
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def methods_text(project: Project2D, name: str, kind: str) -> str:
    ln = project.survey.line(name)
    lm = project.model(name, create=False)
    res = lm.results.get(kind) if lm else None
    if not res:
        return "No inversion of this line yet."
    from .inversion import InversionResult
    r = InversionResult(kind=kind, model=lm.props[kind].values, calc=forward(ln, lm, kind), dc=res["dc"],
                        lam=res["lam"], mu=res["mu"], history=[], stats=res["stats"], messages=res["messages"],
                        settings=res["settings"])
    return methods_paragraph(ln, lm, r)
