"""Profile data for 2-D modelling: survey lines, observation settings, import and export.

A :class:`Survey` holds any number of :class:`SurveyLine` objects.  Each line
keeps the map coordinates of its stations (x easting, y northing, metres),
the station elevations (z, metres above sea level), the distance along the
line (``s``, metres) used as the 2-D coordinate, the observed gravity and
magnetic values, their uncertainties and the observation settings (normal
field, inclination, declination, azimuth, sensor heights, data types, DC shifts).

Lines come from a table with a line number column (any order of columns,
text or Excel), from a PotensoftPy data file (``.pspyd``), or are drawn on the map of
all stations (:func:`select_along_path`, the "Set survey lines" tool).
Stations are projected onto the line path; the perpendicular distance of each
station from the path is kept and reported, so a crooked line is visible.
"""
from __future__ import annotations

import copy
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..gravred.fielddata import detect_header_row, header_key, read_raw_rows, sheet_names

ROLES = ("line", "station", "prpos", "x", "y", "z", "grav", "mag", "grav_sd", "mag_sd", "gheight", "mheight")
ROLE_LABELS = {
    "line": "Line number", "station": "Station name", "prpos": "Distance along line (ProfPos)",
    "x": "X / easting (or longitude)", "y": "Y / northing (or latitude)", "z": "Z / elevation (m)",
    "grav": "Gravity (mGal)", "mag": "Magnetic (nT)", "grav_sd": "Gravity uncertainty (mGal)",
    "mag_sd": "Magnetic uncertainty (nT)", "gheight": "Gravity sensor height above ground (m; negative in a borehole)",
    "mheight": "Magnetic sensor height above ground (m; negative in a borehole)",
}
SYNONYMS = {
    "line": ("line", "lineno", "linenumber", "profile", "prof", "hat", "hatno", "profil", "lineid", "l"),
    "station": ("station", "name", "stn", "point", "nokta", "istasyon", "id", "stationid"),
    "prpos": ("prpos", "profpos", "distance", "dist", "offset", "mesafe", "s", "position"),
    "x": ("x", "xpos", "easting", "east", "e", "utme", "lon", "long", "longitude", "boylam"),
    "y": ("y", "ypos", "northing", "north", "n", "utmn", "lat", "latitude", "enlem"),
    "z": ("z", "elevation", "elev", "height", "h", "alt", "altitude", "kot", "rakim", "yukseklik", "topo"),
    "grav": ("grav", "gravity", "bouguer", "cba", "completebouguer", "completebougueranomaly", "bougueranomaly",
             "anomaly", "gz", "g", "fa", "freeair", "residual", "mgal", "gravite"),
    "mag": ("mag", "magnetic", "tmi", "t", "total", "totalfield", "nt", "rtp", "manyetik"),
    "grav_sd": ("gravsd", "sdgrav", "gsd", "gravsigma", "graverr", "gerr", "sigmag"),
    "mag_sd": ("magsd", "sdmag", "msd", "magsigma", "magerr", "merr", "sigmam"),
    "gheight": ("gheight", "gravheight", "gh", "gsensor", "gravityheight"),
    "mheight": ("mheight", "magheight", "mh", "msensor", "magneticheight"),
}


@dataclass
class ObservationSettings:
    """Observation settings of one line."""
    field_nT: float = 48000.0         # normal field T0
    inclination: float = 55.0         # degrees, down positive
    declination: float = 5.0          # degrees, clockwise from north
    azimuth: Optional[float] = None   # profile azimuth; None = from the line geometry
    mag_sensor_height: float = 0.0    # m above the relief
    mag_type: str = "T"               # "T" total field anomaly, "dz" vertical gradient (nT/m)
    mag_gradient_base: float = 1.0    # m between the gradiometer sensors
    grav_sensor_height: float = 0.0   # m above the relief
    grav_type: str = "gz"             # "gz" or "dz" vertical gradient (mGal/m)
    grav_gradient_base: float = 1.0
    dc_grav: float = 0.0              # constant added to the calculated gravity (DC shift)
    dc_mag: float = 0.0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class SurveyLine:
    name: str
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray                      # station elevation (m)
    s: np.ndarray                      # distance along the line path (m)
    grav: Optional[np.ndarray] = None
    mag: Optional[np.ndarray] = None
    grav_sd: Optional[np.ndarray] = None   # uncertainty; inf or nan = not used
    mag_sd: Optional[np.ndarray] = None
    station: Optional[List[str]] = None
    path: Optional[np.ndarray] = None  # (k, 2) map vertices of the line path
    offset: Optional[np.ndarray] = None    # signed distance of each station from the path (m)
    obs: ObservationSettings = field(default_factory=ObservationSettings)
    obs_elev: dict = field(default_factory=dict)   # kind -> observation elevation of each station (overrides
                                                   # elevation + sensor height, e.g. after reduction to a level)
    original: dict = field(default_factory=dict)
    history: List[str] = field(default_factory=list)
    borehole: bool = False             # readings down a hole: one position, sensors below the ground

    # ------------------------------------------------------------------ basics
    def __len__(self):
        return int(self.s.size)

    def keep_original(self):
        if not self.original:
            self.original = {k: (None if getattr(self, k) is None else np.array(getattr(self, k), float))
                             for k in ("grav", "mag", "z")}

    def return_to_original(self):
        for k, v in self.original.items():
            if v is not None:
                setattr(self, k, v.copy())
        self.obs_elev = {}
        self.history.append("returned to the original data")

    def values(self, kind: str) -> Optional[np.ndarray]:
        return self.grav if kind == "grav" else self.mag

    def sd(self, kind: str) -> np.ndarray:
        v = self.grav_sd if kind == "grav" else self.mag_sd
        n = len(self)
        if v is None:
            return np.ones(n)
        return np.asarray(v, float)

    def set_values(self, kind: str, values):
        if kind == "grav":
            self.grav = np.asarray(values, float)
        else:
            self.mag = np.asarray(values, float)

    @property
    def spacing(self) -> float:
        """Median station spacing along the line (for a borehole line: along the hole)."""
        v = self.s
        if self.borehole:
            v = max((self.sensor_elevation(k) for k in ("grav", "mag") if self.values(k) is not None),
                    key=lambda e: np.ptp(e))
        d = np.diff(np.sort(v))
        d = d[d > 0]
        return float(np.median(d)) if d.size else 1.0

    def sensor_elevation(self, kind: str) -> np.ndarray:
        """Elevation of the sensor at each station (m a.s.l.)."""
        if kind in self.obs_elev:
            return np.asarray(self.obs_elev[kind], float)
        h = self.obs.grav_sensor_height if kind == "grav" else self.obs.mag_sensor_height
        return np.asarray(self.z, float) + h

    @property
    def azimuth(self) -> float:
        """Azimuth (degrees clockwise from north) of the direction of increasing s."""
        if self.obs.azimuth is not None:
            return float(self.obs.azimuth)
        p = self.path
        if p is None or len(p) < 2:
            return 90.0
        d = p[-1] - p[0]
        return float(np.degrees(np.arctan2(d[0], d[1])) % 360.0)

    def map_xy(self, s) -> tuple:
        """Map coordinates of distances along the line (extrapolated straight beyond the path ends)."""
        s = np.asarray(s, float)
        p = self.path
        if p is None or len(p) < 2:
            return np.interp(s, self.s, self.x), np.interp(s, self.s, self.y)
        seg = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        x = np.interp(s, cum, p[:, 0])
        y = np.interp(s, cum, p[:, 1])
        u0 = (p[1] - p[0]) / seg[0]
        u1 = (p[-1] - p[-2]) / seg[-1]
        lo = s < 0
        hi = s > cum[-1]
        x = np.where(lo, p[0, 0] + s * u0[0], x)
        y = np.where(lo, p[0, 1] + s * u0[1], y)
        x = np.where(hi, p[-1, 0] + (s - cum[-1]) * u1[0], x)
        y = np.where(hi, p[-1, 1] + (s - cum[-1]) * u1[1], y)
        return x, y

    def describe(self) -> str:
        if self.borehole:
            e = max((self.sensor_elevation(k) for k in ("grav", "mag") if self.values(k) is not None),
                    key=lambda v: np.ptp(v))
            return (f"borehole line {self.name}: {len(self)} readings at {self.s.min():.1f} m along the line, sensor "
                    f"elevations {e.min():.1f} to {e.max():.1f} m (ground {np.max(self.z):.1f} m), step "
                    f"{self.spacing:.2f} m")
        parts = [f"line {self.name}: {len(self)} stations, {self.s.max() - self.s.min():.0f} m long, "
                 f"median spacing {self.spacing:.1f} m, azimuth {self.azimuth:.1f} deg"]
        if self.offset is not None and len(self.offset):
            parts.append(f"largest distance of a station from the line {np.max(np.abs(self.offset)):.0f} m")
        if self.z is not None and np.ptp(self.z) > 0:
            parts.append(f"elevation {np.min(self.z):.1f} to {np.max(self.z):.1f} m")
        return "; ".join(parts)

    def subset(self, keep: np.ndarray) -> "SurveyLine":
        out = copy.deepcopy(self)
        for k in ("x", "y", "z", "s", "grav", "mag", "grav_sd", "mag_sd", "offset"):
            v = getattr(out, k)
            if v is not None:
                setattr(out, k, np.asarray(v)[keep])
        if out.station is not None:
            out.station = [out.station[i] for i in np.flatnonzero(keep)] if keep.dtype == bool else \
                [out.station[i] for i in keep]
        out.obs_elev = {k: np.asarray(v)[keep] for k, v in out.obs_elev.items()}
        return out

    def to_dict(self):
        d = {}
        for k in ("name",):
            d[k] = getattr(self, k)
        for k in ("x", "y", "z", "s", "grav", "mag", "grav_sd", "mag_sd", "offset"):
            v = getattr(self, k)
            d[k] = None if v is None else np.asarray(v, float).tolist()
        d["path"] = None if self.path is None else np.asarray(self.path, float).tolist()
        d["station"] = self.station
        d["obs"] = self.obs.to_dict()
        d["original"] = {k: (None if v is None else np.asarray(v).tolist()) for k, v in self.original.items()}
        d["history"] = list(self.history)
        d["obs_elev"] = {k: np.asarray(v, float).tolist() for k, v in self.obs_elev.items()}
        d["borehole"] = bool(self.borehole)
        return d

    @classmethod
    def from_dict(cls, d):
        arr = {k: (None if d.get(k) is None else np.asarray(d[k], float))
               for k in ("x", "y", "z", "s", "grav", "mag", "grav_sd", "mag_sd", "offset")}
        ln = cls(name=str(d["name"]), path=None if d.get("path") is None else np.asarray(d["path"], float),
                 station=d.get("station"), obs=ObservationSettings.from_dict(d.get("obs", {})), **arr)
        ln.original = {k: (None if v is None else np.asarray(v, float)) for k, v in d.get("original", {}).items()}
        ln.history = list(d.get("history", []))
        ln.obs_elev = {k: np.asarray(v, float) for k, v in d.get("obs_elev", {}).items()}
        ln.borehole = bool(d.get("borehole", False))
        return ln


@dataclass
class Survey:
    lines: List[SurveyLine] = field(default_factory=list)
    crs: Optional[dict] = None
    source: str = ""
    notes: List[str] = field(default_factory=list)

    def names(self):
        return [ln.name for ln in self.lines]

    def line(self, name) -> SurveyLine:
        for ln in self.lines:
            if ln.name == str(name):
                return ln
        raise KeyError(f"no line {name}")

    def all_points(self):
        if not self.lines:
            return np.zeros(0), np.zeros(0)
        return (np.concatenate([ln.x for ln in self.lines]), np.concatenate([ln.y for ln in self.lines]))

    def has(self, kind: str) -> bool:
        return any(ln.values(kind) is not None and np.isfinite(ln.values(kind)).any() for ln in self.lines)

    def to_dict(self):
        return dict(lines=[ln.to_dict() for ln in self.lines], crs=self.crs, source=self.source, notes=self.notes)

    @classmethod
    def from_dict(cls, d):
        return cls(lines=[SurveyLine.from_dict(x) for x in d.get("lines", [])], crs=d.get("crs"),
                   source=d.get("source", ""), notes=list(d.get("notes", [])))


# ============================================================================ geometry
def fit_line_path(x, y) -> np.ndarray:
    """Straight path through points by principal axis; the path starts at the end with the
    smaller easting (or the smaller northing for a north-south line)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    c = np.array([x.mean(), y.mean()])
    if x.size < 2:
        return np.array([c, c + [1.0, 0.0]])
    P = np.c_[x - c[0], y - c[1]]
    _, _, vt = np.linalg.svd(P, full_matrices=False)
    u = vt[0]
    if u[0] < -1e-9 or (abs(u[0]) <= 1e-9 and u[1] < 0):
        u = -u
    t = P @ u
    return np.array([c + t.min() * u, c + t.max() * u])


def project_to_path(x, y, path) -> tuple:
    """Distance along a polyline and signed perpendicular offset (positive to the right) of points."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    p = np.asarray(path, float)
    seg = p[1:] - p[:-1]
    L = np.hypot(seg[:, 0], seg[:, 1])
    if np.any(L <= 0):
        keep = np.concatenate([[True], L > 0])
        p = p[keep]
        seg = p[1:] - p[:-1]
        L = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(L)])
    best_d = np.full(x.shape, np.inf)
    s = np.zeros(x.shape)
    off = np.zeros(x.shape)
    nseg = len(L)
    for i in range(nseg):
        u = seg[i] / L[i]
        rx, ry = x - p[i, 0], y - p[i, 1]
        t = rx * u[0] + ry * u[1]
        lo = -np.inf if i == 0 else 0.0
        hi = np.inf if i == nseg - 1 else L[i]
        tc = np.clip(t, lo, hi)
        px, py = p[i, 0] + tc * u[0], p[i, 1] + tc * u[1]
        d = np.hypot(x - px, y - py)
        better = d < best_d
        best_d = np.where(better, d, best_d)
        s = np.where(better, cum[i] + tc, s)
        off = np.where(better, rx * u[1] - ry * u[0], off)   # right of the direction of travel positive
    return s, off


def _merge_duplicates(ln: SurveyLine, tol: float) -> int:
    """Average stations closer than ``tol`` along the line; returns how many were merged."""
    key = ln.s if not ln.borehole else -max((ln.sensor_elevation(k) for k in ("grav", "mag")
                                             if ln.values(k) is not None), key=lambda e: np.ptp(e))
    order = np.argsort(key, kind="stable")
    ln_sorted = ln.subset(order)
    for k in ("x", "y", "z", "s", "grav", "mag", "grav_sd", "mag_sd", "offset"):
        setattr(ln, k, getattr(ln_sorted, k))
    ln.station = ln_sorted.station
    ln.obs_elev = ln_sorted.obs_elev
    if len(ln) < 2 or ln.borehole:
        return 0
    groups = np.concatenate([[0], np.cumsum(np.diff(ln.s) > tol)])
    ng = groups[-1] + 1
    if ng == len(ln):
        return 0

    def avg(v):
        if v is None:
            return None
        v = np.asarray(v, float)
        out = np.full(ng, np.nan)
        for g in range(ng):
            vv = v[groups == g]
            vv = vv[np.isfinite(vv)]
            out[g] = vv.mean() if vv.size else np.nan
        return out
    merged = len(ln) - ng
    for k in ("x", "y", "z", "s", "grav", "mag", "offset"):
        setattr(ln, k, avg(getattr(ln, k)))
    ln.obs_elev = {k: avg(v) for k, v in ln.obs_elev.items()}
    for k in ("grav_sd", "mag_sd"):
        v = getattr(ln, k)
        if v is not None:
            v = np.asarray(v, float)
            setattr(ln, k, np.array([np.nanmin(v[groups == g]) if np.isfinite(v[groups == g]).any() else np.nan
                                     for g in range(ng)]))
    if ln.station is not None:
        names = []
        for g in range(ng):
            idx = np.flatnonzero(groups == g)
            names.append("+".join(ln.station[i] for i in idx))
        ln.station = names
    return merged


def finish_line(ln: SurveyLine, path=None, merge_tol: Optional[float] = None) -> SurveyLine:
    """Compute ``s`` and offsets from the path (fitted when not given), sort and merge repeats."""
    if path is None:
        path = fit_line_path(ln.x, ln.y)
    ln.path = np.asarray(path, float)
    if ln.s is None or not np.isfinite(ln.s).all():
        ln.s, ln.offset = project_to_path(ln.x, ln.y, ln.path)
    else:
        _, ln.offset = project_to_path(ln.x, ln.y, ln.path)
    if merge_tol is None:
        d = np.diff(np.sort(ln.s))
        d = d[d > 0]
        merge_tol = 0.01 * (np.median(d) if d.size else 1.0)
    n = _merge_duplicates(ln, merge_tol)
    if n:
        ln.history.append(f"{n} repeated stations (closer than {merge_tol:.2f} m along the line) averaged")
    ln.keep_original()
    return ln


# ============================================================================ import
def guess_roles(header: Sequence) -> Dict[str, int]:
    keys = [header_key(h) for h in header]
    roles: Dict[str, int] = {}
    used = set()
    for role in ROLES:
        for syn in SYNONYMS[role]:
            for i, k in enumerate(keys):
                if i in used:
                    continue
                if k == syn:
                    roles[role] = i
                    used.add(i)
                    break
            if role in roles:
                break
    # looser: header starting with a synonym (e.g. 'complete bouguer anomaly mgal')
    for role in ("grav", "mag", "z"):
        if role in roles:
            continue
        for i, k in enumerate(keys):
            if i not in used and any(k.startswith(s) and len(s) > 2 for s in SYNONYMS[role]):
                roles[role] = i
                used.add(i)
                break
    return roles


def read_table_rows(path: str, sheet: Optional[str] = None, header_row: Optional[int] = None):
    """Header and data rows of a text table or Excel sheet."""
    if sheet is None and os.path.splitext(path)[1].lower() in (".xlsx", ".xlsm"):
        names = sheet_names(path)
        sheet = names[0] if names else None
    rows = read_raw_rows(path, sheet)
    h = detect_header_row(rows) if header_row is None else int(header_row)
    header = [str(c) if c is not None else "" for c in rows[h]]
    return header, rows[h + 1:]


def _num(v) -> float:
    if v is None or v == "" or v == "*":
        return np.nan
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    try:
        return float(str(v).strip().replace(",", "."))
    except ValueError:
        return np.nan


def survey_from_rows(header, rows, roles: Dict[str, int], crs=None, line_from_station: bool = False,
                     source: str = "") -> Survey:
    """Build a survey from table rows and a column role map.

    Without a line column, ``line_from_station`` takes the line name from the
    start of the station name ('L3-P12' -> 'L3'); otherwise all rows are one line.
    ``crs``: a :class:`potensoft.gravred.geodesy.CRS`; geographic coordinates
    are converted to it (UTM zone guessed when ``crs`` is None).
    """
    if "x" not in roles or "y" not in roles:
        if "prpos" not in roles:
            raise ValueError("give X and Y columns, or a distance along the line (ProfPos) column")
    if "grav" not in roles and "mag" not in roles:
        raise ValueError("give a gravity or a magnetic column")

    def col(role, numeric=True):
        i = roles.get(role)
        if i is None:
            return None
        vals = [r[i] if i < len(r) else None for r in rows]
        return np.array([_num(v) for v in vals]) if numeric else ["" if v is None else str(v).strip() for v in vals]
    station = col("station", numeric=False)
    if "line" in roles:
        raw = col("line", numeric=False)
        line_ids = [re.sub(r"\.0$", "", v) for v in raw]
    elif line_from_station and station is not None:
        line_ids = [re.split(r"[-_ ./]", st)[0] if st else "1" for st in station]
    else:
        line_ids = ["1"] * len(rows)
    x, y = col("x"), col("y")
    z = col("z")
    pr = col("prpos")
    grav, mag = col("grav"), col("mag")
    gsd, msd = col("grav_sd"), col("mag_sd")
    heights = {"grav": col("gheight"), "mag": col("mheight")}
    notes = []
    if x is not None and y is not None:
        okxy = np.isfinite(x) & np.isfinite(y)
        geo = okxy.any() and np.nanmax(np.abs(x[okxy])) <= 180 and np.nanmax(np.abs(y[okxy])) <= 90
        if geo:
            from ..gravred.geodesy import CRS
            from ..core.reproject import utm_zone_for
            if crs is None or getattr(crs, "kind", "") == "geographic":
                zone, north = utm_zone_for(float(np.nanmean(x[okxy])), float(np.nanmean(y[okxy])))
                crs = CRS.utm(zone, north)
            x, y = crs.from_geographic(x, y)
            notes.append(f"longitude and latitude converted to {crs.describe()}")
    sv = Survey(source=source, crs=crs.to_dict() if crs is not None and hasattr(crs, "to_dict") else None,
                notes=notes)
    order = []
    for lid in line_ids:
        if lid not in order:
            order.append(lid)
    for lid in order:
        idx = np.array([i for i, v in enumerate(line_ids) if v == lid])
        vals_ok = np.zeros(idx.size, bool)
        if grav is not None:
            vals_ok |= np.isfinite(grav[idx])
        if mag is not None:
            vals_ok |= np.isfinite(mag[idx])
        if x is not None:
            vals_ok &= np.isfinite(x[idx]) & np.isfinite(y[idx])
        idx = idx[vals_ok]
        if idx.size < 3:
            sv.notes.append(f"line {lid}: fewer than 3 usable stations, skipped")
            continue
        n = idx.size
        xx = x[idx] if x is not None else pr[idx]
        yy = y[idx] if y is not None else np.zeros(n)
        zz = z[idx] if z is not None else np.zeros(n)
        zz = np.where(np.isfinite(zz), zz, np.nanmedian(zz) if np.isfinite(zz).any() else 0.0)
        ln = SurveyLine(name=str(lid), x=xx, y=yy, z=zz,
                        s=pr[idx] if pr is not None and np.isfinite(pr[idx]).all() else None,
                        grav=None if grav is None else grav[idx], mag=None if mag is None else mag[idx],
                        grav_sd=None if gsd is None else gsd[idx], mag_sd=None if msd is None else msd[idx],
                        station=None if station is None else [station[i] for i in idx])
        for kind, h in heights.items():
            if h is not None and getattr(ln, kind) is not None and np.isfinite(h[idx]).any():
                base = ln.obs.grav_sensor_height if kind == "grav" else ln.obs.mag_sensor_height
                ln.obs_elev[kind] = zz + np.where(np.isfinite(h[idx]), h[idx], base)
        if is_borehole(ln, pr[idx] if pr is not None else None):
            make_borehole(ln, float(np.nanmean(pr[idx])) if pr is not None else 0.0)
        elif x is None:   # only a distance: a straight east-west path
            ln.path = np.array([[np.min(xx), 0.0], [np.max(xx), 0.0]])
            ln.s = xx - np.min(xx)
            finish_line(ln, ln.path)
        else:
            finish_line(ln)
        sv.lines.append(ln)
    if not sv.lines:
        raise ValueError("no line with 3 or more usable stations")
    nb = sum(ln.borehole for ln in sv.lines)
    if nb:
        sv.notes.append(f"{nb} borehole line(s): readings at one position with sensors at different heights")
    return sv


def is_borehole(ln: SurveyLine, positions=None) -> bool:
    """Readings at one position (one x, y, or one distance) whose sensor elevations differ."""
    if np.size(ln.x) < 2 or not ln.obs_elev:
        return False
    if positions is not None and np.isfinite(positions).all():
        same = np.ptp(positions) == 0
    else:
        same = np.ptp(ln.x) == 0 and np.ptp(ln.y) == 0
    return bool(same and max(np.ptp(v) for v in ln.obs_elev.values()) > 0)


def make_borehole(ln: SurveyLine, s0: float = 0.0) -> SurveyLine:
    """Turn a line into a borehole line: one position ``s0`` on a short path along the azimuth."""
    ln.borehole = True
    az = np.radians(ln.obs.azimuth if ln.obs.azimuth is not None else 90.0)
    x0, y0 = float(np.nanmean(ln.x)), float(np.nanmean(ln.y))
    path = np.array([[x0 - s0 * np.sin(az), y0 - s0 * np.cos(az)],
                     [x0 + (1 - s0) * np.sin(az), y0 + (1 - s0) * np.cos(az)]])
    ln.s = np.full(len(ln), s0)
    return finish_line(ln, path)


def read_survey_table(path: str, roles: Optional[Dict[str, int]] = None, sheet: Optional[str] = None,
                      header_row: Optional[int] = None, **kw) -> Survey:
    header, rows = read_table_rows(path, sheet, header_row)
    if roles is None:
        roles = guess_roles(header)
    return survey_from_rows(header, rows, roles, source=os.path.basename(path), **kw)


# ============================================================================ survey lines on a map
def select_along_path(x, y, path, half_width: float):
    """Indices of points within ``half_width`` of a polyline, with their distance along it
    and offset."""
    s, off = project_to_path(x, y, path)
    p = np.asarray(path, float)
    L = float(np.sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))))
    keep = (np.abs(off) <= half_width) & (s >= -half_width) & (s <= L + half_width)
    return np.flatnonzero(keep), s, off


def line_from_points(name: str, survey: Survey, path, half_width: float) -> SurveyLine:
    """A new line made of the stations of every existing line that lie near ``path``."""
    xs, ys, zs, gs, ms, gsd, msd, st = [], [], [], [], [], [], [], []
    for ln in survey.lines:
        idx, _, _ = select_along_path(ln.x, ln.y, path, half_width)
        if idx.size == 0:
            continue
        xs.append(ln.x[idx]); ys.append(ln.y[idx]); zs.append(ln.z[idx])
        n = idx.size
        gs.append(ln.grav[idx] if ln.grav is not None else np.full(n, np.nan))
        ms.append(ln.mag[idx] if ln.mag is not None else np.full(n, np.nan))
        gsd.append(ln.grav_sd[idx] if ln.grav_sd is not None else np.full(n, np.nan))
        msd.append(ln.mag_sd[idx] if ln.mag_sd is not None else np.full(n, np.nan))
        st.extend([(ln.station[i] if ln.station else f"{ln.name}:{i}") for i in idx])
    if not xs:
        raise ValueError("no station lies within the band around the line")
    cat = np.concatenate
    g, m = cat(gs), cat(ms)
    gsd_, msd_ = cat(gsd), cat(msd)
    ln = SurveyLine(name=name, x=cat(xs), y=cat(ys), z=cat(zs), s=None,
                    grav=g if np.isfinite(g).any() else None, mag=m if np.isfinite(m).any() else None,
                    grav_sd=gsd_ if np.isfinite(gsd_).any() else None,
                    mag_sd=msd_ if np.isfinite(msd_).any() else None, station=st)
    finish_line(ln, np.asarray(path, float))
    if len(ln) < 3:
        raise ValueError("fewer than 3 stations near the line")
    return ln
