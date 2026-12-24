"""PotensoftPy data files (``.pspyd``): survey data for 2-D and 3-D modelling.

A data file is a tab separated text table, so it opens in any spreadsheet or
editor, preceded by comment lines.  The second comment line holds a JSON object
with everything the table cannot carry: the layout, the coordinate system and
the observation settings (and, for profile lines, each line's path, settings
and borehole flag)::

    # PotensoftPy data file
    # {"format": "potensoftpy-data", "version": 1, "layout": "lines", ...}
    line  station  x  y  z  distance  grav  mag  grav_sd  mag_sd  grav_elev  mag_elev
    L1    L1-P1    ...

Layouts
* ``lines``: profile lines of the 2-D workbench; ``distance`` is the position
  along the line and ``grav_elev``/``mag_elev`` the sensor elevations.
* ``areal``: scattered stations of the 3-D workbench, with sensor heights
  above the ground (``gheight``, ``mheight``) and relative weights.

Empty cells are missing values; ``inf`` in an uncertainty column marks a
rejected point.  Columns of calculated values (``grav_calc``, ``mag_calc``)
and residuals may follow; they are written for reference and ignored when the
file is read.  Either layout opens in either workbench: lines become an areal
survey, and areal stations become lines by their line column.

Projects keep data, models and settings together: ``.pspy2d`` (2-D) and
``.pspy3d`` (3-D), JSON files; the older ``.p2d`` and ``.p3d`` files open too.
"""
from __future__ import annotations

import csv
import json
import os
from typing import Dict, Optional

import numpy as np

DATA_EXT = ".pspyd"
PROJECT2D_EXT = ".pspy2d"
PROJECT3D_EXT = ".pspy3d"
FORMAT = "potensoftpy-data"
VERSION = 1

LINE_COLUMNS = ["line", "station", "x", "y", "z", "distance", "grav", "mag", "grav_sd", "mag_sd", "grav_elev",
                "mag_elev"]
AREAL_COLUMNS = ["line", "station", "x", "y", "z", "grav", "mag", "grav_sd", "mag_sd", "gheight", "mheight",
                 "grav_weight", "mag_weight"]


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if np.isnan(f):
        return ""
    if np.isinf(f):
        return "inf" if f > 0 else "-inf"
    if f == int(f) and abs(f) < 1e15:
        return str(int(f))
    return repr(f)


def _num(s: str) -> float:
    s = (s or "").strip()
    if not s:
        return np.nan
    try:
        return float(s.replace(",", "."))
    except ValueError:
        return np.nan


def _write(path, meta: dict, columns, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        fh.write("# PotensoftPy data file\n")
        fh.write("# " + json.dumps(meta, ensure_ascii=False, allow_nan=False) + "\n")
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(columns)
        for r in rows:
            w.writerow([_fmt(v) for v in r])


def read_data_file(path: str):
    """Header metadata, column names and rows (lists of strings) of a ``.pspyd`` file."""
    meta = None
    lines = []
    with open(path, "r", encoding="utf-8-sig") as fh:
        for raw in fh:
            if raw.startswith("#"):
                body = raw[1:].strip()
                if body.startswith("{") and meta is None:
                    meta = json.loads(body)
                continue
            if raw.strip():
                lines.append(raw.rstrip("\n").rstrip("\r"))
    if meta is None or meta.get("format") != FORMAT:
        raise ValueError(f"{os.path.basename(path)} is not a PotensoftPy data file")
    reader = csv.reader(lines, delimiter="\t")
    header = next(reader)
    rows = [r + [""] * (len(header) - len(r)) for r in reader]
    return meta, header, rows


def _columns(header, rows):
    idx = {h: i for i, h in enumerate(header)}

    def col(name, numeric=True):
        i = idx.get(name)
        if i is None:
            return None
        if numeric:
            v = np.array([_num(r[i]) for r in rows])
            return v
        return [r[i] for r in rows]
    return col


# ============================================================================ profile lines (2-D)
def write_lines(path: str, survey, calculated: Optional[Dict[str, Dict[str, np.ndarray]]] = None):
    """Write a 2-D :class:`~potensoft.model2d.data.Survey`.  ``calculated``: line name -> kind -> values,
    written as extra columns for reference."""
    lines_meta = {}
    rows = []
    extra = []
    if calculated:
        kinds = sorted({k for v in calculated.values() for k in v})
        extra = [f"{k}_calc" for k in kinds] + [f"{k}_residual" for k in kinds]
    for ln in survey.lines:
        lines_meta[ln.name] = dict(obs=ln.obs.to_dict(), borehole=bool(getattr(ln, "borehole", False)),
                                   path=None if ln.path is None else np.asarray(ln.path, float).tolist())
        n = len(ln)
        ge = ln.obs_elev.get("grav") if ln.obs_elev else None
        me = ln.obs_elev.get("mag") if ln.obs_elev else None
        for i in range(n):
            r = [ln.name, ln.station[i] if ln.station else f"{ln.name}-{i + 1}", ln.x[i], ln.y[i], ln.z[i], ln.s[i]]
            for v in (ln.grav, ln.mag, ln.grav_sd, ln.mag_sd, ge, me):
                r.append(None if v is None else v[i])
            if extra:
                c = calculated.get(ln.name, {})
                kinds = sorted({k for v in calculated.values() for k in v})
                r += [None if c.get(k) is None else c[k][i] for k in kinds]
                r += [None if c.get(k) is None or ln.values(k) is None else ln.values(k)[i] - c[k][i] for k in kinds]
            rows.append(r)
    meta = dict(format=FORMAT, version=VERSION, layout="lines", crs=survey.crs, source=survey.source,
                notes=list(survey.notes), lines=lines_meta)
    _write(path, meta, LINE_COLUMNS + extra, rows)


def load_survey2d(path: str):
    """A 2-D survey from a data file of either layout."""
    from ..model2d.data import ObservationSettings, Survey, SurveyLine, finish_line, survey_from_rows
    meta, header, rows = read_data_file(path)
    if meta.get("layout") == "areal":
        roles = {r: header.index(r) for r in ("line", "station", "x", "y", "z", "grav", "mag", "grav_sd", "mag_sd",
                                               "gheight", "mheight") if r in header}
        sv = survey_from_rows(header, rows, roles, source=os.path.basename(path))
        obs = meta.get("obs") or {}
        for ln in sv.lines:
            for k in ("field_nT", "inclination", "declination", "dc_grav", "dc_mag"):
                if k in obs:
                    setattr(ln.obs, k, obs[k])
        sv.notes.append("areal data split into lines by their line column")
        return sv
    col = _columns(header, rows)
    names = col("line", numeric=False)
    stations = col("station", numeric=False)
    arr = {k: col(k) for k in ("x", "y", "z", "distance", "grav", "mag", "grav_sd", "mag_sd", "grav_elev",
                               "mag_elev")}
    sv = Survey(crs=meta.get("crs"), source=meta.get("source") or os.path.basename(path),
                notes=list(meta.get("notes", [])))
    order = []
    for n in names:
        if n not in order:
            order.append(n)
    lm = meta.get("lines", {})
    for name in order:
        idx = np.array([i for i, n in enumerate(names) if n == name])

        def pick(k):
            v = arr.get(k)
            if v is None:
                return None
            v = v[idx]
            return v if (np.isfinite(v).any() or np.isinf(v).any()) else None
        info = lm.get(name, {})
        ln = SurveyLine(name=name, x=arr["x"][idx], y=arr["y"][idx], z=arr["z"][idx], s=arr["distance"][idx],
                        grav=pick("grav"), mag=pick("mag"), grav_sd=pick("grav_sd"), mag_sd=pick("mag_sd"),
                        station=[stations[i] for i in idx] if stations else None,
                        obs=ObservationSettings.from_dict(info.get("obs", {})))
        for kind, k in (("grav", "grav_elev"), ("mag", "mag_elev")):
            v = pick(k)
            if v is not None:
                ln.obs_elev[kind] = v
        ln.borehole = bool(info.get("borehole", False))
        path_ = info.get("path")
        finish_line(ln, None if path_ is None else np.asarray(path_, float), merge_tol=-1.0)
        sv.lines.append(ln)
    if not sv.lines:
        raise ValueError("the data file holds no line")
    return sv


# ============================================================================ areal stations (3-D)
def write_areal(path: str, survey, calculated: Optional[Dict[str, np.ndarray]] = None):
    """Write a :class:`~potensoft.model3d.data.Survey3D`.  ``calculated``: kind -> values (extra columns)."""
    kinds = sorted(calculated) if calculated else []
    extra = [f"{k}_calc" for k in kinds] + [f"{k}_residual" for k in kinds]
    rows = []
    for i in range(len(survey)):
        r = [survey.line[i], survey.station[i] if survey.station else str(i + 1), survey.x[i], survey.y[i],
             survey.z[i]]
        for k in ("grav", "mag", "grav_sd", "mag_sd", "gheight", "mheight", "grav_weight", "mag_weight"):
            v = getattr(survey, k)
            r.append(None if v is None else v[i])
        r += [calculated[k][i] for k in kinds]
        r += [None if survey.values(k) is None else survey.values(k)[i] - calculated[k][i] for k in kinds]
        rows.append(r)
    meta = dict(format=FORMAT, version=VERSION, layout="areal", crs=survey.crs, source=survey.source,
                name=survey.name, notes=list(survey.notes), obs=survey.obs.to_dict())
    _write(path, meta, AREAL_COLUMNS + extra, rows)


def load_survey3d(path: str):
    """A 3-D survey from a data file of either layout."""
    from ..model3d.data import ObservationSettings3D, Survey3D, from_survey2d
    meta, header, rows = read_data_file(path)
    if meta.get("layout") == "lines":
        return from_survey2d(load_survey2d(path), source=os.path.basename(path))
    col = _columns(header, rows)
    arr = {k: col(k) for k in ("x", "y", "z", "grav", "mag", "grav_sd", "mag_sd", "gheight", "mheight",
                               "grav_weight", "mag_weight")}
    for k, v in list(arr.items()):
        if v is not None and k not in ("x", "y", "z") and not (np.isfinite(v).any() or np.isinf(v).any()):
            arr[k] = None
    lines = col("line", numeric=False)
    line = None
    if lines:
        from ..model3d.data import _line_value
        line = np.array([_line_value(v) for v in lines])
    sv = Survey3D(line=line, station=col("station", numeric=False), obs=ObservationSettings3D.from_dict(meta.get("obs")),
                  name=meta.get("name") or os.path.splitext(os.path.basename(path))[0],
                  source=meta.get("source") or os.path.basename(path), crs=meta.get("crs"),
                  notes=list(meta.get("notes", [])), **arr)
    return sv
