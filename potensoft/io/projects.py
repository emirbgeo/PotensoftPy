"""Project, model and profile files.

* Potensoft project (.prj), legacy text format      read/write (write_header.m, save_project.m,
                                                   list_*_files.m)
* PotensoftPy project (.pspy, JSON)                read/write (stores display settings too)
* Potensoft model (.mod), legacy text format        read/write (write_mod.m, plan.m, voxel_view.m)
* PotensoftPy model (.pmod, JSON)                   read/write (keeps densities and magnetisation)
* Potensoft profile (.xy)                           read/write (grid_profile.m, open_profile.m)
"""
from __future__ import annotations

import datetime as _dt
import json
import os
from dataclasses import asdict, dataclass, field
from typing import List

import numpy as np

from ..core.prism import Prism, PrismModel
from ..core.profiles import Profile


# ============================================================================ projects
@dataclass
class Project:
    name: str = "untitled"
    path: str = ""                 # folder of the project file
    grids: List[str] = field(default_factory=list)
    models: List[str] = field(default_factory=list)
    profiles: List[str] = field(default_factory=list)
    created: str = ""
    settings: dict = field(default_factory=dict)

    def abspath(self, rel: str) -> str:
        return rel if os.path.isabs(rel) else os.path.join(self.path, rel)

    def relpath(self, p: str) -> str:
        try:
            r = os.path.relpath(p, self.path)
            return p if r.startswith("..") else r
        except ValueError:
            return p

    def add(self, kind: str, filename: str):
        lst = {"grid": self.grids, "model": self.models, "profile": self.profiles}[kind]
        rel = self.relpath(filename)
        if rel not in lst:
            lst.append(rel)
        return rel


def write_legacy_project(path: str, project: Project) -> None:
    """Write a Potensoft 1.0 compatible .prj file."""
    now = _dt.datetime.now()
    folder = project.path or os.path.dirname(os.path.abspath(path))
    with open(path, "w", encoding="latin-1", newline="\n") as f:
        f.write("Potensoft Project\n")
        f.write(f"Project Name : {os.path.basename(path)}\n")
        f.write(f"Project Path : {folder}{os.sep}\n")
        f.write(f"Date : {now.strftime('%d-%b-%Y')}\n")
        f.write(f"Time : {now.strftime('%I:%M:%S %p')}\n")
        f.write("Project Files\n")
        f.write("---------------------------\n")
        f.write(f"{len(project.grids)} {len(project.models)} {len(project.profiles)} \n")
        for n in project.grids + project.models + project.profiles:
            f.write(f"{n}\n")


def read_legacy_project(path: str) -> Project:
    with open(path, "r", encoding="latin-1") as f:
        lines = [l.rstrip("\r\n") for l in f]
    if not lines or not lines[0].startswith("Potensoft Project"):
        raise ValueError("not a Potensoft project file")
    folder = os.path.dirname(os.path.abspath(path))
    proj = Project(name=os.path.splitext(os.path.basename(path))[0], path=folder)
    for l in lines[1:7]:
        if l.startswith("Date :"):
            proj.created = l.split(":", 1)[1].strip()
    if len(lines) > 7 and lines[7].strip():
        counts = [int(float(v)) for v in lines[7].split()[:3]]
        counts += [0] * (3 - len(counts))
        names = [l.strip() for l in lines[8:] if l.strip()]
        ng, nm, npf = counts
        proj.grids = names[:ng]
        proj.models = names[ng:ng + nm]
        proj.profiles = names[ng + nm:ng + nm + npf]
    return proj


def write_project(path: str, project: Project) -> None:
    """Write a PotensoftPy JSON project (.pspy)."""
    project.path = os.path.dirname(os.path.abspath(path))
    d = asdict(project)
    d["format"] = "PotensoftPy project"
    d["version"] = 1
    d.pop("path", None)
    if not d.get("created"):
        d["created"] = _dt.datetime.now().isoformat(timespec="seconds")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)


def read_project(path: str) -> Project:
    """Read a .pspy (JSON) or legacy .prj project."""
    with open(path, "r", encoding="latin-1") as f:
        first = f.read(64)
    if first.lstrip().startswith("{"):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        d.pop("format", None)
        d.pop("version", None)
        proj = Project(**{k: v for k, v in d.items() if k in Project.__dataclass_fields__})
        proj.path = os.path.dirname(os.path.abspath(path))
        if not proj.name:
            proj.name = os.path.splitext(os.path.basename(path))[0]
        return proj
    return read_legacy_project(path)


# ============================================================================ models
def write_legacy_model(path: str, model: PrismModel) -> None:
    """Write a Potensoft .mod file (geometry only, as the original format).

    Potensoft's x axis points north; X locations are northing ranges and Y
    locations easting ranges.  Values are written with %g (the MATLAB code used
    %i, which broke any non-integer coordinate or depth).
    """
    P = model.prisms
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write(f"Number of Prisms: {len(P)}\n")
        f.write(f"Number of Field Points in X Direction: {model.ny}\n")
        f.write(f"Number of Field Points in Y Direction: {model.nx}\n")
        f.write(f"Initial and Final Coordinates along X-axis: {model.ymin:g} {model.ymax:g}\n")
        f.write(f"Initial and Final Coordinates along Y-axis: {model.xmin:g} {model.xmax:g}\n")
        tops = [p.top for p in P] + [p.bottom for p in P]
        f.write("Prisms Depths:" + "".join(f" {v:g}" for v in tops) + "\n")
        xs = [p.north - p.size_north / 2 for p in P] + [p.north + p.size_north / 2 for p in P]
        f.write("Prisms X Locations:" + "".join(f" {v:g}" for v in xs) + "\n")
        ys = [p.east - p.size_east / 2 for p in P] + [p.east + p.size_east / 2 for p in P]
        f.write("Prisms Y Locations:" + "".join(f" {v:g}" for v in ys))


def read_legacy_model(path: str) -> PrismModel:
    """Read a Potensoft .mod file (geometry; physical properties default to 0)."""
    with open(path, "r", encoding="latin-1") as f:
        text = f.read()

    def numbers_after(label):
        i = text.find(label)
        if i < 0:
            raise ValueError(f"model file lacks '{label}'")
        rest = text[i + len(label):]
        line = rest.split("\n", 1)[0]
        return [float(v) for v in line.replace(":", " ").split()]

    n = int(numbers_after("Number of Prisms:")[0])
    nxp = int(numbers_after("Number of Field Points in X Direction:")[0])
    nyp = int(numbers_after("Number of Field Points in Y Direction:")[0])
    xr = numbers_after("Initial and Final Coordinates along X-axis:")
    yr = numbers_after("Initial and Final Coordinates along Y-axis:")
    H = numbers_after("Prisms Depths:")
    X = numbers_after("Prisms X Locations:")
    Y = numbers_after("Prisms Y Locations:")
    prisms = []
    for i in range(n):
        n1, n2 = X[i], X[i + n]
        e1, e2 = Y[i], Y[i + n]
        prisms.append(Prism(east=0.5 * (e1 + e2), north=0.5 * (n1 + n2), size_east=abs(e2 - e1),
                            size_north=abs(n2 - n1), top=H[i], bottom=H[i + n], name=f"P{i + 1}"))
    return PrismModel(prisms=prisms, xmin=yr[0], xmax=yr[1], ymin=xr[0], ymax=xr[1], nx=nyp, ny=nxp,
                      name=os.path.splitext(os.path.basename(path))[0])


def write_model(path: str, model: PrismModel) -> None:
    d = model.to_dict()
    d["format"] = "PotensoftPy prism model"
    d["version"] = 1
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)


def read_model(path: str) -> PrismModel:
    with open(path, "r", encoding="latin-1") as f:
        head = f.read(64)
    if head.lstrip().startswith("{"):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        d.pop("format", None)
        d.pop("version", None)
        return PrismModel.from_dict(d)
    return read_legacy_model(path)


# ============================================================================ profiles
def write_profiles(path: str, profiles: List[Profile]) -> None:
    """Write profiles in the Potensoft .xy layout: three rows (x, y, value) per profile.

    Profiles of different length are padded with NaN (MATLAB padded with zeros,
    which plotted as false data points).  Multi-grid profiles write one block
    per value series.
    """
    blocks = []
    for p in profiles:
        for name, v in p.values.items():
            blocks.append((p.x, p.y, v))
    n = max(len(b[0]) for b in blocks)
    rows = []
    for x, y, v in blocks:
        for r in (x, y, v):
            row = np.full(n, np.nan)
            row[:len(r)] = r
            rows.append(row)
    np.savetxt(path, np.array(rows), fmt="%.10g")


def read_profiles(path: str) -> List[Profile]:
    data = np.loadtxt(path, ndmin=2)
    if data.shape[0] % 3:
        raise ValueError("profile file must contain 3 rows (x, y, value) per profile")
    out = []
    for k in range(data.shape[0] // 3):
        x, y, v = data[3 * k], data[3 * k + 1], data[3 * k + 2]
        ok = np.isfinite(x) & np.isfinite(y)
        # legacy files were padded with zeros: drop trailing (0, 0, 0) samples
        if ok.sum() > 2:
            tail = (x == 0) & (y == 0) & (v == 0)
            last = len(x)
            while last > 2 and tail[last - 1]:
                last -= 1
            ok[last:] = False
        out.append(Profile(x[ok], y[ok], {f"profile {k + 1}": v[ok]}, name=f"profile {k + 1}"))
    return out


def write_profiles_csv(path: str, profile: Profile) -> None:
    names = list(profile.values)
    arr = np.column_stack([profile.distance, profile.x, profile.y] + [profile.values[n] for n in names])
    header = ",".join(["distance", "x", "y"] + [n.replace(",", "_") for n in names])
    np.savetxt(path, arr, delimiter=",", header=header, comments="", fmt="%.10g")
