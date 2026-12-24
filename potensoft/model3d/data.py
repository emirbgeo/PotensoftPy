"""Areal data for 3-D modelling: stations, observation settings, import and export.

A :class:`Survey3D` holds scattered stations (x easting, y northing, metres;
ground elevation in metres above sea level), the gravity and magnetic values
at them, their uncertainties and relative weights, optional line numbers and
per-station sensor heights, and the observation settings (normal field,
inclination, declination, data types, sensor heights, DC shifts).  Line
numbers are kept for display and profile plots; the 3-D model uses every
station.

Data come from any text or Excel table with named columns, from a PotensoftPy
data file (``.pspyd``, see :mod:`potensoft.io.datafile`) or from a 2-D
:class:`~potensoft.model2d.data.Survey`.
"""
from __future__ import annotations

import copy
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..model2d.data import (ROLE_LABELS as _ROLE_LABELS_2D, SYNONYMS as _SYN_2D, _num, read_table_rows)
from ..gravred.fielddata import header_key

KINDS = ("grav", "mag")
DATA_UNIT = {"grav": "mGal", "mag": "nT"}
MAG_TYPES = {"T": "Total field anomaly (T)", "Bx": "East component (Tx)",
             "By": "North component (Ty)", "Bz": "Vertical component, down (Tz)",
             "dz": "Vertical gradient of T (GrZ)"}
GRAV_TYPES = {"gz": "Vertical gravity (Gz)", "dz": "Vertical gradient of gravity (GrZ)"}

ROLES = ("line", "station", "x", "y", "z", "grav", "mag", "grav_sd", "mag_sd", "gheight", "mheight")
ROLE_LABELS = dict(_ROLE_LABELS_2D)
ROLE_LABELS.update({"gheight": "Gravity sensor height above ground (m)",
                    "mheight": "Magnetic sensor height above ground (m)"})
SYNONYMS = {k: v for k, v in _SYN_2D.items() if k in ROLES}
SYNONYMS["gheight"] = ("gheight", "gravheight", "gh", "gsensor", "gravityheight")
SYNONYMS["mheight"] = ("mheight", "meight", "magheight", "mh", "msensor", "magneticheight")


ARRAYS = ("x", "y", "z", "grav", "mag", "grav_sd", "mag_sd", "gheight", "mheight", "grav_weight", "mag_weight")


@dataclass
class ObservationSettings3D:
    """Observation settings.  Heights: sensor above the ground ('relative') or sensor
    elevation above sea level ('absolute')."""
    field_nT: float = 50000.0
    inclination: float = 60.0
    declination: float = 0.0
    mag_type: str = "T"
    grav_type: str = "gz"
    height_mode: str = "relative"
    grav_height: float = 0.0
    mag_height: float = 0.0
    grav_base: float = 1.0          # gradiometer base (m) for the vertical gradient
    mag_base: float = 1.0
    dc_grav: float = 0.0
    dc_mag: float = 0.0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})


@dataclass
class Survey3D:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray                       # ground elevation, m above sea level
    grav: Optional[np.ndarray] = None
    mag: Optional[np.ndarray] = None
    grav_sd: Optional[np.ndarray] = None
    mag_sd: Optional[np.ndarray] = None
    line: Optional[np.ndarray] = None    # line number of each station (display only)
    station: Optional[List[str]] = None
    gheight: Optional[np.ndarray] = None  # per-station sensor heights above ground
    mheight: Optional[np.ndarray] = None
    grav_weight: Optional[np.ndarray] = None   # relative weights: sigma = sigma0 / weight
    mag_weight: Optional[np.ndarray] = None
    obs: ObservationSettings3D = field(default_factory=ObservationSettings3D)
    name: str = "survey"
    source: str = ""
    crs: Optional[dict] = None
    notes: List[str] = field(default_factory=list)
    original: Dict[str, np.ndarray] = field(default_factory=dict)
    history: List[str] = field(default_factory=list)

    def __post_init__(self):
        self.x = np.asarray(self.x, float)
        self.y = np.asarray(self.y, float)
        self.z = np.asarray(self.z, float) if self.z is not None else np.zeros(self.x.size)
        for k in ARRAYS[3:]:
            v = getattr(self, k)
            if v is not None:
                setattr(self, k, np.asarray(v, float))
        if self.line is None:
            self.line = np.zeros(self.x.size, int)
        self.line = np.asarray(self.line)
        for k in KINDS:
            v = getattr(self, k)
            if v is not None and k not in self.original:
                self.original[k] = v.copy()

    # ------------------------------------------------------------------ access
    def __len__(self):
        return int(self.x.size)

    @property
    def kinds(self):
        return [k for k in KINDS if getattr(self, k) is not None and np.isfinite(getattr(self, k)).any()]

    def values(self, kind):
        return getattr(self, kind)

    def set_values(self, kind, v, note: str = ""):
        setattr(self, kind, np.asarray(v, float))
        if note:
            self.history.append(note)

    def sd(self, kind):
        return getattr(self, f"{kind}_sd")

    def weight(self, kind):
        return getattr(self, f"{kind}_weight")

    def lines(self):
        out = []
        for v in self.line:
            if v not in out:
                out.append(v)
        return out

    def line_index(self, lid):
        return np.flatnonzero(self.line == lid)

    @property
    def spacing(self) -> float:
        """Median distance from each station to its nearest neighbour (m)."""
        from scipy.spatial import cKDTree
        p = np.column_stack([self.x, self.y])
        if p.shape[0] < 2:
            return 1.0
        d, _ = cKDTree(p).query(p, k=2)
        v = d[:, 1]
        v = v[v > 0]
        return float(np.median(v)) if v.size else 1.0

    def sensor_elevation(self, kind) -> np.ndarray:
        """Elevation (m above sea level, up positive) of the sensor at every station."""
        o = self.obs
        per = self.gheight if kind == "grav" else self.mheight
        h = o.grav_height if kind == "grav" else o.mag_height
        if o.height_mode == "absolute":
            return np.full(self.x.size, float(h)) if per is None else np.where(np.isfinite(per), per, h)
        hh = np.full(self.x.size, float(h)) if per is None else np.where(np.isfinite(per), per, h)
        return self.z + hh

    def where(self, i: int) -> dict:
        d = dict(max_at_x=float(self.x[i]), max_at_y=float(self.y[i]),
                 max_at_station=self.station[i] if self.station else str(i))
        d["max_at_line"] = str(self.line[i])
        return d

    def restore(self, kind):
        if kind in self.original:
            setattr(self, kind, self.original[kind].copy())
            self.history.append(f"{kind}: returned to the original data")

    def subset(self, mask) -> "Survey3D":
        mask = np.asarray(mask, bool)
        s = copy.deepcopy(self)
        for k in ARRAYS + ("line",):
            v = getattr(s, k)
            if v is not None:
                setattr(s, k, v[mask])
        if s.station:
            s.station = [st for st, m in zip(s.station, mask) if m]
        s.original = {k: v[mask] for k, v in s.original.items()}
        return s

    # ------------------------------------------------------------------ persistence
    def to_dict(self):
        d = dict(name=self.name, source=self.source, crs=self.crs, notes=list(self.notes),
                 history=list(self.history), obs=self.obs.to_dict(), station=self.station,
                 line=[str(v) for v in self.line])
        for k in ARRAYS:
            v = getattr(self, k)
            d[k] = None if v is None else _nan_list(v)
        d["original"] = {k: _nan_list(v) for k, v in self.original.items()}
        return d

    @classmethod
    def from_dict(cls, d):
        arr = {k: (None if d.get(k) is None else _from_list(d[k])) for k in ARRAYS}
        line = np.array([_line_value(v) for v in d.get("line", [])]) if d.get("line") else None
        s = cls(line=line, station=d.get("station"), obs=ObservationSettings3D.from_dict(d.get("obs")),
                name=d.get("name", "survey"), source=d.get("source", ""), crs=d.get("crs"),
                notes=d.get("notes", []), history=d.get("history", []),
                original={k: _from_list(v) for k, v in (d.get("original") or {}).items()}, **arr)
        return s


def _nan_list(v):
    return [None if not np.isfinite(a) else float(a) for a in np.asarray(v, float)]


def _from_list(v):
    return np.array([np.nan if a is None else a for a in v], float)


def _line_value(v):
    try:
        f = float(v)
        return int(f) if f == int(f) else f
    except (TypeError, ValueError):
        return v


# ============================================================================ tables
def guess_roles(header: Sequence) -> Dict[str, int]:
    keys = [header_key(h) for h in header]
    roles: Dict[str, int] = {}
    used = set()
    for role in ROLES:
        for syn in SYNONYMS[role]:
            hit = [i for i, k in enumerate(keys) if i not in used and k == syn]
            if hit:
                roles[role] = hit[0]
                used.add(hit[0])
                break
    for role in ("grav", "mag", "z"):
        if role in roles:
            continue
        for i, k in enumerate(keys):
            if i not in used and any(k.startswith(s) and len(s) > 2 for s in SYNONYMS[role]):
                roles[role] = i
                used.add(i)
                break
    return roles


def survey3d_from_rows(header, rows, roles: Dict[str, int], crs=None, source: str = "") -> Survey3D:
    """Build a 3-D survey from table rows and a column role map (x, y and gravity or magnetic needed)."""
    if "x" not in roles or "y" not in roles:
        raise ValueError("give X and Y columns (easting and northing, or longitude and latitude)")
    if "grav" not in roles and "mag" not in roles:
        raise ValueError("give a gravity or a magnetic column")

    def col(role, numeric=True):
        i = roles.get(role)
        if i is None:
            return None
        vals = [r[i] if i < len(r) else None for r in rows]
        return np.array([_num(v) for v in vals]) if numeric else ["" if v is None else str(v).strip() for v in vals]
    x, y, z = col("x"), col("y"), col("z")
    grav, mag = col("grav"), col("mag")
    ok = np.isfinite(x) & np.isfinite(y)
    have = np.zeros(x.size, bool)
    for v in (grav, mag):
        if v is not None:
            have |= np.isfinite(v)
    ok &= have
    if ok.sum() < 4:
        raise ValueError("fewer than 4 stations with coordinates and a value")
    notes = []
    geo = np.nanmax(np.abs(x[ok])) <= 180 and np.nanmax(np.abs(y[ok])) <= 90
    if geo:
        from ..gravred.geodesy import CRS
        from ..core.reproject import utm_zone_for
        if crs is None or getattr(crs, "kind", "") == "geographic":
            zone, north = utm_zone_for(float(np.nanmean(x[ok])), float(np.nanmean(y[ok])))
            crs = CRS.utm(zone, north)
        x, y = crs.from_geographic(x, y)
        notes.append(f"longitude and latitude converted to {crs.describe()}")
    idx = np.flatnonzero(ok)
    zz = z[idx] if z is not None else np.zeros(idx.size)
    if not np.isfinite(zz).all():
        fill = np.nanmedian(zz) if np.isfinite(zz).any() else 0.0
        notes.append(f"{int((~np.isfinite(zz)).sum())} stations without elevation set to {fill:.1f} m")
        zz = np.where(np.isfinite(zz), zz, fill)
    station = col("station", numeric=False)
    lraw = col("line", numeric=False)
    line = np.array([_line_value(re.sub(r"\.0$", "", lraw[i])) for i in idx]) if lraw is not None else None
    pick = lambda v: None if v is None else v[idx]
    sv = Survey3D(x=x[idx], y=y[idx], z=zz, grav=pick(grav), mag=pick(mag), grav_sd=pick(col("grav_sd")),
                  mag_sd=pick(col("mag_sd")), line=line, station=None if station is None else [station[i] for i in idx],
                  gheight=pick(col("gheight")), mheight=pick(col("mheight")), source=source,
                  name=os.path.splitext(source)[0] or "survey",
                  crs=crs.to_dict() if crs is not None and hasattr(crs, "to_dict") else None, notes=notes)
    dropped = int((~ok).sum())
    if dropped:
        sv.notes.append(f"{dropped} rows without coordinates or values skipped")
    return sv


def read_survey3d_table(path: str, roles: Optional[Dict[str, int]] = None, sheet: Optional[str] = None,
                        header_row: Optional[int] = None, **kw) -> Survey3D:
    header, rows = read_table_rows(path, sheet, header_row)
    if roles is None:
        roles = guess_roles(header)
    return survey3d_from_rows(header, rows, roles, source=os.path.basename(path), **kw)


def read_any(path: str) -> Survey3D:
    """A PotensoftPy data file (``.pspyd``, either layout) or a text or Excel table."""
    if os.path.splitext(path)[1].lower() == ".pspyd":
        from ..io.datafile import load_survey3d
        return load_survey3d(path)
    return read_survey3d_table(path)


def from_survey2d(sv2, source: str = "") -> Survey3D:
    """All stations of a 2-D survey as one areal survey; the line names become line numbers."""
    parts = {k: [] for k in ("x", "y", "z", "grav", "mag", "grav_sd", "mag_sd", "line")}
    station = []
    for ln in sv2.lines:
        n = len(ln.x)
        parts["x"].append(ln.x); parts["y"].append(ln.y); parts["z"].append(ln.z)
        for k in ("grav", "mag", "grav_sd", "mag_sd"):
            v = getattr(ln, k)
            parts[k].append(np.full(n, np.nan) if v is None else np.asarray(v, float))
        parts["line"].append(np.array([_line_value(ln.name)] * n, dtype=object))
        station += list(ln.station) if ln.station else [f"{ln.name}-{i + 1}" for i in range(n)]
    cat = {k: np.concatenate(v) for k, v in parts.items()}
    for k in ("grav", "mag", "grav_sd", "mag_sd"):
        if not np.isfinite(cat[k]).any() and not np.isinf(cat[k]).any():
            cat[k] = None
    sv = Survey3D(station=station, source=source or sv2.source, name=os.path.splitext(source or sv2.source)[0] or "survey",
                  crs=sv2.crs, notes=list(sv2.notes), **cat)
    o = sv2.lines[0].obs if sv2.lines else None
    if o is not None:
        sv.obs.field_nT, sv.obs.inclination, sv.obs.declination = o.field_nT, o.inclination, o.declination
    return sv


def synthetic_survey(xmin, xmax, ymin, ymax, nx, ny, elevation=0.0, line_axis="y") -> Survey3D:
    """Regular synthetic stations ('Create synthetic survey'); lines run along ``line_axis``."""
    xs = np.linspace(xmin, xmax, int(nx))
    ys = np.linspace(ymin, ymax, int(ny))
    X, Y = np.meshgrid(xs, ys)
    line = (np.arange(Y.size) // int(nx) + 1) if line_axis == "x" else (np.arange(X.size) % int(nx) + 1)
    if line_axis != "x":
        order = np.lexsort((Y.ravel(), X.ravel()))
        X, Y, line = X.ravel()[order], Y.ravel()[order], line[order]
    return Survey3D(x=X.ravel(), y=Y.ravel(), z=np.full(X.size, float(elevation)), line=np.asarray(line).ravel(),
                    grav=np.zeros(X.size), mag=np.zeros(X.size), name="synthetic")
