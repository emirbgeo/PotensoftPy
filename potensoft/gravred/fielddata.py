"""Reading relative gravimeter field data and station coordinates.

Supported inputs
* Scintrex CG-5 data dump (text, header lines starting with '/'); several
  surveys may be concatenated in one file.  Columns: LINE STATION ALT GRAV SD
  TILTX TILTY TEMP TIDE DUR REJ TIME DEC.TIME+DATE TERRAIN DATE.
* Any table (comma, semicolon, tab or space separated .csv/.txt/.dat, or an
  Excel .xlsx sheet) with a header row; columns are recognised by name or given
  explicitly (station, reading, date, time or datetime, optional type, x, y, z,
  tide, sd).

Readings must be in chronological order of observation, base occupations
included where they happened (base, stations, ..., base, ...): the drift model
is built from that order.
"""
from __future__ import annotations

import csv
import datetime as _dt
import io
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

COLUMN_SYNONYMS = {      # in order of preference
    "station": ("station", "point", "stn", "sta", "stationid", "station_id", "id", "name", "nokta", "istasyon"),
    "reading": ("grav", "reading", "gravity", "corrgrav", "okuma", "gravite", "g", "value", "obs", "observed",
                "mgal"),
    "date": ("date", "tarih", "day"),
    "time": ("time", "saat", "hour", "clock"),
    "datetime": ("datetime", "timestamp", "date_time", "datetimeutc", "utc"),
    "type": ("type", "kind", "tip", "class", "role"),
    "x": ("x", "easting", "east", "e", "lon", "long", "longitude", "boylam", "dogu", "saga"),
    "y": ("y", "northing", "north", "n", "lat", "latitude", "enlem", "kuzey", "yukari"),
    "z": ("elevation", "elev", "height", "h", "z", "ellipsoidal_height", "yukseklik", "kot", "rakim", "alt",
          "altitude"),
    "tide": ("tide", "tidecorr", "tide_correction", "gelgit"),
    "sd": ("sd", "std", "stdev", "sigma"),
}
NUMERIC_KEYS = ("reading", "x", "y", "z", "tide", "sd")
INSTRUMENT_COLUMNS = ("temp", "tiltx", "tilty", "rej", "dur")


def normalise_id(value) -> str:
    """'1.0000000' -> '1', ' A12 ' -> 'A12'; numeric ids compare by value."""
    s = str(value).strip()
    try:
        f = float(s)
        if np.isfinite(f) and f == int(f):
            return str(int(f))
        return ("%.6f" % f).rstrip("0").rstrip(".")
    except ValueError:
        return s


@dataclass
class FieldData:
    station: np.ndarray                      # str ids, normalised
    time: np.ndarray                         # datetime64[s], instrument clock
    reading: np.ndarray                      # mGal, as dumped (CG-5: already tide corrected if TIDE applied)
    tide: np.ndarray                         # tide correction already in `reading` (mGal), NaN if unknown
    sd: np.ndarray
    kind: np.ndarray                         # 'B', 'S' or '' (decided later from the base list)
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    extra: Dict[str, np.ndarray] = field(default_factory=dict)
    meta: Dict[str, object] = field(default_factory=dict)
    source: str = ""

    def __len__(self):
        return len(self.reading)

    @property
    def has_coordinates(self) -> bool:
        return bool(np.isfinite(self.x).any() and np.isfinite(self.y).any())

    def subset(self, mask) -> "FieldData":
        """Rows where ``mask`` is true (e.g. to drop rejected readings)."""
        m = np.asarray(mask, bool)
        return FieldData(self.station[m], self.time[m], self.reading[m], self.tide[m], self.sd[m], self.kind[m],
                         self.x[m], self.y[m], self.z[m], {k: v[m] for k, v in self.extra.items()},
                         dict(self.meta), self.source)

    def stations(self) -> List[str]:
        seen, out = set(), []
        for s in self.station:
            if s not in seen:
                seen.add(s)
                out.append(s)
        return out


# ----------------------------------------------------------------------------------- CG-5
def _hdr_value(line: str) -> str:
    return line.split(":", 1)[1].strip() if ":" in line else ""


def read_cg5(path: str, id_mode: str = "station") -> FieldData:
    """Read a Scintrex CG-5 dump.  ``id_mode`` 'station' or 'line_station' (line number prefixed)."""
    meta: Dict[str, object] = {"instrument": "Scintrex CG-5", "surveys": []}
    cols = {k: [] for k in ("line", "station", "alt", "grav", "sd", "tiltx", "tilty", "temp", "tide",
                            "dur", "rej", "time", "date", "terrain")}
    tide_applied: Optional[bool] = None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for n, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith("/"):
                body = line[1:].strip()
                key = body.split(":", 1)[0].strip().lower()
                val = _hdr_value(body)
                if key == "survey name":
                    meta["surveys"].append(val)
                elif key.startswith("instrument s/n"):
                    meta["serial"] = val
                elif key == "operator":
                    meta["operator"] = val
                elif key.startswith("gmt diff"):
                    try:
                        meta["gmt_diff"] = float(val.split()[0])
                    except (ValueError, IndexError):
                        pass
                elif key == "lat":
                    parts = val.split()
                    try:
                        v = float(parts[0])
                        meta["lat"] = -v if len(parts) > 1 and parts[1].upper().startswith("S") else v
                    except (ValueError, IndexError):
                        pass
                elif key == "long":
                    parts = val.split()
                    try:
                        v = float(parts[0])
                        meta["lon"] = -v if len(parts) > 1 and parts[1].upper().startswith("W") else v
                    except (ValueError, IndexError):
                        pass
                elif key == "tide correction":
                    tide_applied = val.upper().startswith("Y")
                elif key == "drift":
                    try:
                        meta["drift_constant_mgal_per_day"] = float(val.split()[0])
                    except (ValueError, IndexError):
                        pass
                elif key == "gcal1":
                    meta["gcal1"] = val
                continue
            if line.lower().startswith("line"):
                continue
            tok = line.split()
            if len(tok) < 15:
                raise ValueError(f"{os.path.basename(path)} line {n}: expected 15 columns of a CG-5 dump, "
                                 f"found {len(tok)}")
            try:
                vals = dict(line=float(tok[0]), station=tok[1], alt=float(tok[2]), grav=float(tok[3]),
                            sd=float(tok[4]), tiltx=float(tok[5]), tilty=float(tok[6]), temp=float(tok[7]),
                            tide=float(tok[8]), dur=float(tok[9]), rej=float(tok[10]), time=tok[11],
                            terrain=float(tok[13]), date=tok[14])
            except ValueError as exc:
                raise ValueError(f"{os.path.basename(path)} line {n}: {exc}") from None
            for k, v in vals.items():
                cols[k].append(v)
    if not cols["grav"]:
        raise ValueError(f"{os.path.basename(path)}: no CG-5 readings found")
    meta["tide_applied"] = tide_applied
    times = np.array([_parse_datetime(d, t, day_first=False) for d, t in zip(cols["date"], cols["time"])],
                     dtype="datetime64[s]")
    ids = [normalise_id(s) for s in cols["station"]]
    if id_mode == "line_station":
        ids = [f"{normalise_id(l)}-{s}" for l, s in zip(cols["line"], ids)]
    nan = np.full(len(ids), np.nan)
    tide = np.asarray(cols["tide"], float)
    if tide_applied is False:
        tide = np.zeros_like(tide)
    extra = {k: np.asarray(cols[k], float) for k in ("line", "alt", "tiltx", "tilty", "temp", "dur", "rej", "terrain")}
    return FieldData(np.array(ids, dtype=object), times, np.asarray(cols["grav"], float), tide,
                     np.asarray(cols["sd"], float), np.array([""] * len(ids), dtype=object),
                     nan.copy(), nan.copy(), nan.copy(), extra, meta, path)


def looks_like_cg5(path: str) -> bool:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            head = f.read(4000)
    except OSError:
        return False
    return "CG-5" in head or ("/" in head[:2] and "GRAV." in head)


# --------------------------------------------------------------------------- generic table
def _sniff_rows(text: str) -> List[List[str]]:
    lines = [l for l in text.splitlines() if l.strip() and not l.lstrip().startswith(("#", "/"))]
    sample = "\n".join(lines[:20])
    for delim in ("\t", ";", ","):
        if all(delim in l for l in lines[:5]):
            return [[c.strip() for c in r] for r in csv.reader(io.StringIO("\n".join(lines)), delimiter=delim)]
    return [l.split() for l in lines]


def sheet_names(path: str) -> List[str]:
    """Worksheet names of an Excel workbook (empty for text files)."""
    if os.path.splitext(path)[1].lower() not in (".xlsx", ".xlsm"):
        return []
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True)
    names = list(wb.sheetnames)
    wb.close()
    return names


def read_raw_rows(path: str, sheet: Optional[str] = None) -> List[List[object]]:
    """All non empty rows of a text table or an Excel sheet, title rows included."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xlsm"):
        try:
            import openpyxl
        except ImportError as exc:      # pragma: no cover
            raise ImportError("Reading Excel files needs the openpyxl package") from exc
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb[sheet] if sheet else wb.worksheets[0]
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
        wb.close()
        rows = [r for r in rows if any(c not in (None, "") for c in r)]
        width = max((max(i for i, c in enumerate(r) if c not in (None, "")) + 1 for r in rows), default=0)
        return [r[:width] for r in rows]
    if ext == ".xls":
        raise ValueError("Old .xls workbooks are not supported; save the sheet as .xlsx or as a tab "
                         "separated .txt file")
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        return _sniff_rows(f.read())


def _is_number(v) -> bool:
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float, _dt.datetime, _dt.date, _dt.time)):
        return True
    try:
        float(str(v).strip().replace(",", "."))
        return True
    except ValueError:
        return False


def detect_header_row(rows: List[List[object]], search: int = 30) -> int:
    """Index of the header: the first row of mostly text cells followed by a row with numbers.
    Title rows above the header (e.g. 'Bursa gravity survey 2019') are skipped."""
    for i, r in enumerate(rows[:search]):
        cells = [c for c in r if c not in (None, "")]
        text = [c for c in cells if not _is_number(c)]
        if len(text) < 2 or len(text) < 0.6 * len(cells):
            continue
        nxt = rows[i + 1] if i + 1 < len(rows) else []
        if sum(1 for c in nxt if c not in (None, "") and _is_number(c)) >= 2:
            return i
    return 0


def _looks_like_data(rows) -> bool:
    if len(rows) < 3:
        return False
    h = detect_header_row(rows)
    return h + 1 < len(rows) and sum(1 for c in rows[h + 1] if c not in (None, "") and _is_number(c)) >= 2


def guess_sheet(path: str) -> Optional[str]:
    """First worksheet that holds a table (a header followed by rows with numbers)."""
    names = sheet_names(path)
    for name in names:
        if _looks_like_data(read_raw_rows(path, name)):
            return name
    return names[0] if names else None


def read_rows(path: str, sheet: Optional[str] = None, header_row: Optional[int] = None) -> List[List[object]]:
    """Rows of a text table or an Excel sheet, starting with the header row (found automatically
    unless ``header_row``, an index into the non empty rows, is given)."""
    if sheet is None and os.path.splitext(path)[1].lower() in (".xlsx", ".xlsm"):
        sheet = guess_sheet(path)
    rows = read_raw_rows(path, sheet)
    h = detect_header_row(rows) if header_row is None else int(header_row)
    return rows[h:]


def _numeric_share(rows, i) -> float:
    vals = [r[i] for r in rows[:50] if i < len(r) and r[i] not in (None, "")]
    if not vals:
        return 0.0
    ok = 0
    for v in vals:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            ok += 1
            continue
        try:
            float(str(v).replace(",", "."))
            ok += 1
        except ValueError:
            pass
    return ok / len(vals)


_TR = str.maketrans("ıİşŞğĞüÜöÖçÇ", "iissgguuoocc")


def header_key(h) -> str:
    """Comparable form of a header: lower case, Turkish letters folded, units in brackets and
    punctuation removed ('Gravite (mGal)' -> 'gravite', 'Yükseklik [m]' -> 'yukseklik')."""
    s = str(h if h is not None else "").strip().translate(_TR).lower()
    s = re.sub(r"[\(\[\{].*?[\)\]\}]", "", s)
    return re.sub(r"[^a-z0-9_]", "", s)


def guess_columns(header: List[object], rows: Optional[List[List[object]]] = None) -> Dict[str, int]:
    """Column index per role, by header name in order of preference.  With ``rows``, numeric roles
    skip columns that do not hold numbers (e.g. the CG-5 placeholder '1.0000000N').

    Exact names are matched first for every role; then names that start with a known word of at
    least three letters ('StationNo', 'Gravity_mGal', 'Elevation_m')."""
    names = [header_key(h) for h in header]
    out: Dict[str, int] = {}

    def ok(key, i):
        return i not in out.values() and (rows is None or key not in NUMERIC_KEYS or _numeric_share(rows, i) > 0.9)

    for fuzzy in (False, True):
        for key, syn in COLUMN_SYNONYMS.items():
            if key in out:
                continue
            for cand in syn:
                if fuzzy and len(cand) < 3:
                    continue
                hits = [i for i, n in enumerate(names) if (n.startswith(cand) if fuzzy else n == cand) and ok(key, i)]
                if hits:
                    out[key] = hits[0]
                    break
    if "datetime" in out and "date" in out and "time" in out:
        del out["datetime"]
    return out


def _parse_date(value, day_first=True) -> _dt.date:
    if isinstance(value, _dt.datetime):
        return value.date()
    if isinstance(value, _dt.date):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (_dt.datetime(1899, 12, 30) + _dt.timedelta(days=float(value))).date()   # Excel serial
    s = str(value).strip().replace(" ", "")
    m = re.match(r"^(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})$", s)
    if m:
        return _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = re.match(r"^(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})$", s)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        y = y + 2000 if y < 100 else y
        d, mo = (a, b) if day_first else (b, a)
        return _dt.date(y, mo, d)
    raise ValueError(f"Cannot read the date {value!r}")


def _parse_time(value) -> _dt.timedelta:
    if isinstance(value, _dt.datetime):
        return _dt.timedelta(hours=value.hour, minutes=value.minute, seconds=value.second)
    if isinstance(value, _dt.time):
        return _dt.timedelta(hours=value.hour, minutes=value.minute, seconds=value.second)
    if isinstance(value, _dt.timedelta):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _dt.timedelta(days=float(value) % 1.0)         # Excel time fraction
    s = str(value).strip()
    parts = s.split(":") if ":" in s else (s.split(".") if s.count(".") == 2 else [s])
    try:
        h = int(parts[0])
        mi = int(parts[1]) if len(parts) > 1 else 0
        se = float(parts[2]) if len(parts) > 2 else 0.0
    except ValueError:
        raise ValueError(f"Cannot read the time {value!r}") from None
    return _dt.timedelta(hours=h, minutes=mi, seconds=se)


def _parse_datetime(date_value, time_value=None, day_first=True) -> np.datetime64:
    if time_value is None:
        if isinstance(date_value, _dt.datetime):
            return np.datetime64(date_value.replace(microsecond=0), "s")
        s = str(date_value).strip().replace("T", " ")
        if " " in s:
            d, t = s.split(None, 1)
            return _parse_datetime(d, t, day_first)
        raise ValueError(f"Cannot read the date and time {date_value!r}")
    d = _parse_date(date_value, day_first)
    t = _parse_time(time_value)
    return np.datetime64(_dt.datetime(d.year, d.month, d.day) + t, "s")


def _num(v) -> float:
    if v is None or v == "":
        return np.nan
    try:
        return float(str(v).replace(",", ".")) if not isinstance(v, (int, float)) else float(v)
    except ValueError:
        return np.nan


def read_table(path: str, columns: Optional[Dict[str, int]] = None, sheet: Optional[str] = None,
               day_first: bool = True, header_row: Optional[int] = None) -> FieldData:
    """Read a chronological table of readings (see module docstring).  ``columns`` maps roles
    (station, reading, date, time, datetime, type, x, y, z, tide, sd) to column indices; roles
    left out are found from the header names."""
    rows = read_rows(path, sheet, header_row)
    if len(rows) < 2:
        raise ValueError(f"{os.path.basename(path)}: no data rows")
    header, data = rows[0], rows[1:]
    cols = dict(columns) if columns else guess_columns(header, data)
    cols = {k: v for k, v in cols.items() if v is not None}
    missing = [k for k in ("station", "reading") if k not in cols]
    if "datetime" not in cols and ("date" not in cols or "time" not in cols):
        missing.append("date and time (or datetime)")
    if missing:
        raise ValueError(f"{os.path.basename(path)}: columns not found: {', '.join(missing)}. "
                         f"Header: {', '.join(str(h) for h in header)}")

    def col(key):
        i = cols.get(key)
        return [r[i] if i is not None and i < len(r) else None for r in data]

    st = [normalise_id(v) for v in col("station")]
    if "datetime" in cols:
        times = [_parse_datetime(v, None, day_first) for v in col("datetime")]
    else:
        times = [_parse_datetime(d, t, day_first) for d, t in zip(col("date"), col("time"))]
    kinds = []
    for v in col("type"):
        s = str(v or "").strip().lower()
        kinds.append("B" if s.startswith(("b", "baz")) else ("S" if s else ""))
    n = len(st)
    arr = lambda key: np.array([_num(v) for v in col(key)], float) if key in cols else np.full(n, np.nan)
    extra = {}
    names = [header_key(h) for h in header]
    for key in INSTRUMENT_COLUMNS:          # CG-5 quality columns, when the table keeps them
        if key in names and names.index(key) not in cols.values():
            i = names.index(key)
            extra[key] = np.array([_num(r[i]) if i < len(r) else np.nan for r in data], float)
    fd = FieldData(np.array(st, dtype=object), np.array(times, dtype="datetime64[s]"), arr("reading"),
                   arr("tide"), arr("sd"), np.array(kinds, dtype=object), arr("x"), arr("y"), arr("z"),
                   extra, meta={"instrument": "table", "columns": {k: str(header[i]) for k, i in cols.items()}},
                   source=path)
    if not np.isfinite(fd.reading).all():
        bad = int(np.sum(~np.isfinite(fd.reading)))
        raise ValueError(f"{os.path.basename(path)}: {bad} rows have no numeric reading")
    return fd


def read_field_data(path: str, **kw) -> FieldData:
    """CG-5 dump or table, chosen from the content."""
    if os.path.splitext(path)[1].lower() not in (".xlsx", ".xlsm") and looks_like_cg5(path):
        return read_cg5(path, kw.get("id_mode", "station"))
    return read_table(path, kw.get("columns"), kw.get("sheet"), kw.get("day_first", True))


# --------------------------------------------------------------------------- coordinates
@dataclass
class StationCoordinates:
    station: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    source: str = ""

    def lookup(self) -> Dict[str, int]:
        return {s: i for i, s in enumerate(self.station)}


def read_coordinates(path: str, columns: Optional[Dict[str, int]] = None, sheet: Optional[str] = None,
                     header_row: Optional[int] = None) -> StationCoordinates:
    rows = read_rows(path, sheet, header_row)
    header, data = rows[0], rows[1:]
    cols = dict(columns) if columns else guess_columns(header, data)
    missing = [k for k in ("station", "x", "y", "z") if k not in cols]
    if missing:
        raise ValueError(f"{os.path.basename(path)}: columns not found: {', '.join(missing)}. "
                         f"Header: {', '.join(str(h) for h in header)}")
    st = np.array([normalise_id(r[cols['station']]) for r in data], dtype=object)
    get = lambda k: np.array([_num(r[cols[k]]) if cols[k] < len(r) else np.nan for r in data], float)
    out = StationCoordinates(st, get("x"), get("y"), get("z"), path)
    dup = [s for s in set(st.tolist()) if (st == s).sum() > 1]
    if dup:
        raise ValueError(f"{os.path.basename(path)}: duplicate station ids: {', '.join(sorted(dup)[:10])}")
    return out


def coordinates_from_field(fd: FieldData) -> StationCoordinates:
    """Station coordinates carried in the readings table (mean of repeated entries)."""
    ids = fd.stations()
    x, y, z = [], [], []
    for s in ids:
        m = fd.station == s
        x.append(np.nanmean(fd.x[m]) if np.isfinite(fd.x[m]).any() else np.nan)
        y.append(np.nanmean(fd.y[m]) if np.isfinite(fd.y[m]).any() else np.nan)
        z.append(np.nanmean(fd.z[m]) if np.isfinite(fd.z[m]).any() else np.nan)
    return StationCoordinates(np.array(ids, dtype=object), np.array(x), np.array(y), np.array(z), fd.source)
