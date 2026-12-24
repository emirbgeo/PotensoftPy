"""Application state shared by all windows: the open project and loaded files."""
from __future__ import annotations

import os
from typing import Dict, List, Optional

from PySide6.QtCore import QObject, QSettings, Signal

from ..core.grid import Grid
from ..core.prism import PrismModel
from ..core.profiles import Profile
from ..io import grids as GI
from ..io import projects as PJ

OUTPUT_FORMATS = [
    ("surfer_ascii", "Surfer ASCII (.grd)", ".grd"),
    ("surfer6", "Surfer 6 binary (.grd)", ".grd"),
    ("geosoft4", "Geosoft float (.grd)", ".grd"),
    ("geosoft2", "Geosoft 2-byte (.grd)", ".grd"),
    ("npz", "NumPy archive (.npz)", ".npz"),
    ("xyz", "XYZ ASCII (.dat)", ".dat"),
]


class AppState(QObject):
    projectChanged = Signal()
    itemsChanged = Signal()
    message = Signal(str)

    def __init__(self):
        super().__init__()
        self.project: Optional[PJ.Project] = None
        self.project_file: Optional[str] = None
        self.dirty = False
        self.grids: Dict[str, Grid] = {}          # absolute path -> Grid
        self.models: Dict[str, PrismModel] = {}
        self.profiles: Dict[str, List[Profile]] = {}
        ini = os.environ.get("POTENSOFTPY_SETTINGS")
        self.settings = QSettings(ini, QSettings.IniFormat) if ini else QSettings("PotensoftPy", "PotensoftPy")

    # ------------------------------------------------------------------ project
    @property
    def folder(self) -> str:
        if self.project and self.project.path:
            return self.project.path
        return os.path.expanduser("~")

    def ensure_project(self, folder: Optional[str] = None):
        if self.project is None:
            self.project = PJ.Project(name="Untitled", path=folder or os.getcwd())
            self.project_file = None
            self.projectChanged.emit()

    def new_project(self, path: str):
        folder = os.path.dirname(os.path.abspath(path))
        self.project = PJ.Project(name=os.path.splitext(os.path.basename(path))[0], path=folder)
        self.project_file = path
        self.grids.clear(); self.models.clear(); self.profiles.clear()
        self.save_project()
        self.remember_recent(path)
        self.projectChanged.emit()
        self.itemsChanged.emit()

    def open_project(self, path: str):
        proj = PJ.read_project(path)
        self.project = proj
        self.project_file = path
        self.grids.clear(); self.models.clear(); self.profiles.clear()
        missing = []
        for rel in list(proj.grids):
            p = proj.abspath(rel)
            if not os.path.exists(p):
                missing.append(rel)
        self.dirty = False
        self.remember_recent(path)
        self.projectChanged.emit()
        self.itemsChanged.emit()
        if missing:
            self.message.emit(f"{len(missing)} grid file(s) listed in the project were not found: " + ", ".join(missing[:5]))

    def save_project(self, path: Optional[str] = None):
        if self.project is None:
            return
        path = path or self.project_file
        if path is None:
            raise ValueError("choose a project file name first")
        self.project_file = path
        self.project.path = os.path.dirname(os.path.abspath(path))
        if path.lower().endswith(".prj"):
            PJ.write_legacy_project(path, self.project)
        else:
            PJ.write_project(path, self.project)
        self.dirty = False
        self.remember_recent(path)
        self.projectChanged.emit()

    # ------------------------------------------------------------------ recent
    def recent(self) -> List[str]:
        v = self.settings.value("recent", [])
        if isinstance(v, str):
            v = [v]
        return [p for p in (v or []) if os.path.exists(p)]

    def remember_recent(self, path: str):
        r = [p for p in self.recent() if os.path.abspath(p) != os.path.abspath(path)]
        self.settings.setValue("recent", [os.path.abspath(path)] + r[:9])

    # ------------------------------------------------------------------ grids
    def grid_paths(self) -> List[str]:
        if not self.project:
            return []
        return [self.project.abspath(r) for r in self.project.grids]

    def grid(self, path: str) -> Grid:
        path = os.path.abspath(path)
        if path not in self.grids:
            g = GI.read_grid(path)
            self.grids[path] = g
        return self.grids[path]

    def add_grid_file(self, path: str) -> Grid:
        path = os.path.abspath(path)
        self.ensure_project(os.path.dirname(path))
        g = self.grid(path)
        self.project.add("grid", path)
        self.dirty = True
        self.itemsChanged.emit()
        return g

    def unique_path(self, folder: str, name: str, ext: str) -> str:
        base = os.path.splitext(os.path.basename(name))[0] or "grid"
        cand = os.path.join(folder, base + ext)
        i = 2
        while os.path.exists(cand):
            cand = os.path.join(folder, f"{base}_{i}{ext}")
            i += 1
        return cand

    def save_result(self, grid: Grid, path: str, fmt: str = "surfer_ascii", add: bool = True) -> str:
        GI.write_grid(path, grid, fmt)
        path = os.path.abspath(path)
        g = GI.read_grid(path) if fmt in ("geosoft2",) else grid.copy(name=os.path.basename(path))
        g.name = os.path.basename(path)
        g.meta["path"] = path
        self.grids[path] = g
        if add:
            self.ensure_project(os.path.dirname(path))
            self.project.add("grid", path)
            self.dirty = True
            self.itemsChanged.emit()
        return path

    def remove(self, kind: str, path: str):
        if not self.project:
            return
        rel = self.project.relpath(os.path.abspath(path))
        lst = {"grid": self.project.grids, "model": self.project.models, "profile": self.project.profiles}[kind]
        for cand in (rel, path, os.path.abspath(path)):
            if cand in lst:
                lst.remove(cand)
        self.grids.pop(os.path.abspath(path), None)
        self.dirty = True
        self.itemsChanged.emit()

    # ------------------------------------------------------------------ models & profiles
    def model_paths(self) -> List[str]:
        return [self.project.abspath(r) for r in self.project.models] if self.project else []

    def profile_paths(self) -> List[str]:
        return [self.project.abspath(r) for r in self.project.profiles] if self.project else []

    def model(self, path: str) -> PrismModel:
        path = os.path.abspath(path)
        if path not in self.models:
            self.models[path] = PJ.read_model(path)
        return self.models[path]

    def add_model(self, path: str, model: Optional[PrismModel] = None):
        path = os.path.abspath(path)
        if model is not None:
            if path.lower().endswith(".mod"):
                PJ.write_legacy_model(path, model)
            else:
                PJ.write_model(path, model)
            self.models[path] = model
        self.ensure_project(os.path.dirname(path))
        self.project.add("model", path)
        self.dirty = True
        self.itemsChanged.emit()

    def profile_set(self, path: str) -> List[Profile]:
        path = os.path.abspath(path)
        if path not in self.profiles:
            if path.lower().endswith(".csv"):
                import numpy as np
                arr = np.genfromtxt(path, delimiter=",", names=True)
                names = arr.dtype.names
                vals = {n: arr[n] for n in names[3:]}
                self.profiles[path] = [Profile(arr[names[1]], arr[names[2]], vals, os.path.basename(path))]
            else:
                self.profiles[path] = PJ.read_profiles(path)
        return self.profiles[path]

    def add_profile(self, path: str, profiles: Optional[List[Profile]] = None):
        path = os.path.abspath(path)
        if profiles is not None:
            if path.lower().endswith(".csv"):
                PJ.write_profiles_csv(path, profiles[0])
            else:
                PJ.write_profiles(path, profiles)
            self.profiles[path] = profiles
        self.ensure_project(os.path.dirname(path))
        self.project.add("profile", path)
        self.dirty = True
        self.itemsChanged.emit()
