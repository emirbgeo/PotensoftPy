"""From chronological relative readings to observed (absolute) gravity.

Steps
1. Sites: every reading is assigned to a site.  Base occupations are found by
   name (``BAZ-1``, ``BAZ-1-7``: a trailing ``-<counter>`` is an occupation
   counter), repeat stations by a ``-<n>`` suffix whose stem is another station
   (``A21-2`` repeats ``A21``) and, when coordinates are given, confirmed by
   position.
2. Occupations: consecutive readings at the same site, less than ``max_gap``
   minutes apart, are averaged (mean, median, or the last N readings).
3. Tide: as applied by the instrument, recomputed (Longman 1959) or removed.
4. Drift and datum, two methods:
   * ``classic``: the reading offset (absolute minus reading) is known at every
     occupation of a base with a known value and interpolated linearly in time
     in between (base to base loops).  A base without a value is first tied: its
     value is the mean over its occupations that fall between two occupations of
     bases with known values on the same day.
   * ``network``: least squares adjustment of all occupations at once with one
     offset and one linear drift rate per day, every base with a known value held
     fixed, every other site (secondary bases, repeated stations) solved once.
     Gives standard errors and residuals for quality control.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .fielddata import FieldData
from .tide import tide_correction

_COUNTER = re.compile(r"^(.*?)[-_ ](\d+)$")


def strip_counter(name: str) -> str:
    m = _COUNTER.match(name)
    return m.group(1) if m else name


def detect_bases(names: Sequence[str], prefixes=("BAZ", "BASE", "BS")) -> List[str]:
    """Base names found in the data (occupation counters stripped)."""
    out = []
    for n in names:
        if str(n).upper().startswith(tuple(p.upper() for p in prefixes)):
            b = strip_counter(str(n))
            # 'BAZ-1-12' -> 'BAZ-1'; 'BAZ-12' alone stays 'BAZ-12' if no other occupation shares 'BAZ'
            if b not in out:
                out.append(b)
    # 'BAZ-1' could itself have been stripped to 'BAZ' when written without counter: keep the longer form
    names_set = set(str(n) for n in names)
    fixed = []
    for b in out:
        if b not in names_set and not any(str(n).startswith(b + "-") or str(n).startswith(b + "_") for n in names):
            continue
        fixed.append(b)
    return fixed


def _distance_to_name(fd: FieldData, i: int, name: str):
    """Horizontal distance between reading i and the first reading named ``name`` (None if unknown)."""
    if not fd.has_coordinates:
        return None
    j = np.where(fd.station == name)[0]
    if not len(j):
        return None
    j = j[0]
    if not (np.isfinite(fd.x[i]) and np.isfinite(fd.y[i]) and np.isfinite(fd.x[j]) and np.isfinite(fd.y[j])):
        return None
    dx, dy = fd.x[i] - fd.x[j], fd.y[i] - fd.y[j]
    if abs(fd.x[i]) <= 360 and abs(fd.y[i]) <= 90:          # geographic: degrees to metres
        dx *= 111320.0 * np.cos(np.radians(fd.y[i]))
        dy *= 110540.0
    return float(np.hypot(dx, dy))


def assign_sites(fd: FieldData, bases: Sequence[str], repeat_suffix: bool = True,
                 coord_tol: float = 5.0):
    """Site id and kind ('B' or 'S') for every reading, plus notes."""
    bases = [str(b) for b in bases]
    names = [str(s) for s in fd.station]
    plain = set(names)
    site, kind, notes = [], [], []
    for i, n in enumerate(names):
        b = None
        for bb in sorted(bases, key=len, reverse=True):
            if n == bb or re.match(re.escape(bb) + r"[-_ ]\d+$", n):
                b = bb
                break
        if b is None and fd.kind[i] == "B":
            b = strip_counter(n)
        if b is not None:
            site.append(b)
            kind.append("B")
            continue
        s = n
        if repeat_suffix:
            stem = strip_counter(n)
            if stem != n and stem in plain:
                s = stem
                d = _distance_to_name(fd, i, stem)
                if d is not None and d > coord_tol:
                    s = n
                    notes.append(f"{n} is {d:.1f} m from {stem}: kept as a separate station, not a repeat.")
        site.append(s)
        kind.append("S")
    site = np.array(site, dtype=object)
    # coordinates must agree within a site
    if fd.has_coordinates:
        for s in sorted(set(site.tolist())):
            m = site == s
            x, y = fd.x[m], fd.y[m]
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() > 1:
                spread = max(np.ptp(x[ok]), np.ptp(y[ok]))
                if spread > coord_tol:
                    notes.append(f"Site {s}: occupations are {spread:.1f} m apart in position (tolerance "
                                 f"{coord_tol:g}); check the names.")
    return site, np.array(kind, dtype=object), notes


@dataclass
class Occupations:
    site: np.ndarray
    kind: np.ndarray
    names: List[str]              # original names of the first reading
    time: np.ndarray              # datetime64[s], mean time (instrument clock)
    reading: np.ndarray           # tide corrected, averaged (mGal)
    spread: np.ndarray            # SD of the readings used (NaN if one reading)
    count: np.ndarray
    tide: np.ndarray              # tide correction applied (mGal)
    day: np.ndarray               # datetime64[D]
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    rows: List[np.ndarray]        # reading indices

    def __len__(self):
        return len(self.reading)


def build_occupations(fd: FieldData, site, kind, tide_mode: str = "instrument",
                      utc_offset_hours: float = 0.0, location=None, max_gap_min: float = 20.0,
                      statistic: str = "mean", last_n: int = 0, max_sd: float = np.inf) -> Occupations:
    """Group readings into occupations and apply the tide choice.

    tide_mode: 'instrument' (readings as dumped), 'longman' (instrument tide removed
    where known, Longman tide added), 'none' (instrument tide removed).
    location: (lon, lat) for the Longman tide when the readings carry no geographic position.
    """
    r = fd.reading.astype(float).copy()
    inst = np.where(np.isfinite(fd.tide), fd.tide, 0.0)
    tide = inst.copy()
    if tide_mode in ("longman", "none"):
        r = r - inst
        tide = np.zeros_like(r)
        if tide_mode == "longman":
            if location is None:
                raise ValueError("The Longman tide needs a survey location (longitude, latitude)")
            utc = fd.time - np.timedelta64(int(round(utc_offset_hours * 3600)), "s")
            tide = tide_correction(utc, location[1], location[0])
            r = r + tide
    elif tide_mode != "instrument":
        raise ValueError(f"Unknown tide mode {tide_mode!r}")
    keep = ~(np.isfinite(fd.sd) & (fd.sd > max_sd))
    order = np.argsort(fd.time, kind="stable")
    groups: List[List[int]] = []
    for i in order:
        if not keep[i]:
            continue
        if groups:
            j = groups[-1][-1]
            gap = (fd.time[i] - fd.time[j]).astype("timedelta64[s]").astype(float) / 60.0
            if site[i] == site[j] and gap <= max_gap_min:
                groups[-1].append(i)
                continue
        groups.append([i])
    out = {k: [] for k in ("site", "kind", "names", "time", "reading", "spread", "count", "tide", "x", "y", "z")}
    rows = []
    for g in groups:
        g = np.array(g)
        use = g[-last_n:] if last_n and last_n < len(g) else g
        vals = r[use]
        out["site"].append(site[g[0]])
        out["kind"].append(kind[g[0]])
        out["names"].append(str(fd.station[g[0]]))
        t = fd.time[use].astype("datetime64[s]").astype(np.int64)
        out["time"].append(np.datetime64(int(round(t.mean())), "s"))
        out["reading"].append(float(np.median(vals) if statistic == "median" else np.mean(vals)))
        out["spread"].append(float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan)
        out["count"].append(len(use))
        out["tide"].append(float(np.mean(tide[use])))
        for c in ("x", "y", "z"):
            v = getattr(fd, c)[use]
            out[c].append(float(np.nanmean(v)) if np.isfinite(v).any() else np.nan)
        rows.append(use)
    t = np.array(out["time"], dtype="datetime64[s]")
    return Occupations(np.array(out["site"], dtype=object), np.array(out["kind"], dtype=object), out["names"], t,
                       np.array(out["reading"]), np.array(out["spread"]), np.array(out["count"]),
                       np.array(out["tide"]), t.astype("datetime64[D]"), np.array(out["x"]),
                       np.array(out["y"]), np.array(out["z"]), rows)


@dataclass
class DriftResult:
    method: str
    occ: Occupations
    g: np.ndarray                      # observed gravity per occupation (mGal)
    offset: np.ndarray                 # absolute minus reading applied at each occupation
    flags: List[str]                   # per occupation, '' if fine
    base_values: Dict[str, float]      # all base values used (given and derived)
    derived_bases: Dict[str, dict]     # how secondary bases were obtained
    loops: List[dict]                  # per loop/day statistics
    sites: List[dict]                  # per site summary
    notes: List[str] = field(default_factory=list)
    sigma: Optional[np.ndarray] = None
    residual: Optional[np.ndarray] = None

    def site_table(self):
        return self.sites


DRIFT_RATE_WARN = 0.03     # mGal/h
DRIFT_TOTAL_WARN = 0.10    # mGal


def _flag_loops(loops, notes):
    for l in loops:
        bad = (np.isfinite(l["rate"]) and abs(l["rate"]) > DRIFT_RATE_WARN) or abs(l["drift_mgal"]) > DRIFT_TOTAL_WARN
        l["warning"] = bool(bad and l["stations"] > 0)
        if l["warning"]:
            notes.append(f"Loop {l['start']} to {l['end']} ({l['day']}): drift {l['drift_mgal']:+.3f} mGal in "
                         f"{l['hours']:.1f} h ({l['rate']:+.3f} mGal/h) with {l['stations']} stations. "
                         f"Look for a tare (sudden jump); linear drift correction may be wrong for these stations.")


def _hours(t) -> np.ndarray:
    return t.astype("datetime64[s]").astype(np.int64) / 3600.0


def _site_summary(occ, g, sigma=None):
    sites = []
    for s in dict.fromkeys(occ.site.tolist()):
        m = np.where(occ.site == s)[0]
        vals = g[m]
        ok = np.isfinite(vals)
        sites.append(dict(site=s, kind=occ.kind[m[0]], n=int(ok.sum()),
                          g=float(np.mean(vals[ok])) if ok.any() else np.nan,
                          spread=float(np.ptp(vals[ok])) if ok.sum() > 1 else np.nan,
                          sigma=float(np.mean(sigma[m][ok])) if sigma is not None and ok.any() else np.nan,
                          x=float(np.nanmean(occ.x[m])) if np.isfinite(occ.x[m]).any() else np.nan,
                          y=float(np.nanmean(occ.y[m])) if np.isfinite(occ.y[m]).any() else np.nan,
                          z=float(np.nanmean(occ.z[m])) if np.isfinite(occ.z[m]).any() else np.nan,
                          names=", ".join(sorted(set(occ.names[i] for i in m)))))
    return sites


def classic_drift(occ: Occupations, base_values: Dict[str, float]) -> DriftResult:
    known = {k: float(v) for k, v in base_values.items() if v is not None and np.isfinite(v)}
    if not known:
        raise ValueError("Give the absolute gravity of at least one base station")
    bases_in_data = [s for s in dict.fromkeys(occ.site[occ.kind == "B"].tolist())]
    missing = [b for b in known if b not in bases_in_data]
    notes = [f"Base {b} has a value but is never occupied." for b in missing]
    t = _hours(occ.time)
    derived: Dict[str, dict] = {}

    def interpolate(values: Dict[str, float]):
        """Offsets at all occupations from the occupations of bases in ``values``."""
        off = np.full(len(occ), np.nan)
        flag = [""] * len(occ)
        for day in np.unique(occ.day):
            idx = np.where(occ.day == day)[0]
            kn = [i for i in idx if occ.kind[i] == "B" and occ.site[i] in values]
            if not kn:
                for i in idx:
                    flag[i] = "no base with a known value on this day"
                continue
            tk = t[kn]
            ok = np.array([values[occ.site[i]] - occ.reading[i] for i in kn])
            for i in idx:
                if t[i] < tk[0] or t[i] > tk[-1]:
                    j = 0 if t[i] < tk[0] else -1
                    off[i] = ok[j]
                    flag[i] = "outside base loop: offset of the nearest base occupation, no drift correction"
                else:
                    off[i] = np.interp(t[i], tk, ok)
        return off, flag

    values = dict(known)
    secondary = [b for b in bases_in_data if b not in values]
    if secondary:
        off, flag = interpolate(values)
        for b in secondary:
            m = np.where(occ.site == b)[0]
            inside = [i for i in m if np.isfinite(off[i]) and not flag[i]]
            outside = [i for i in m if np.isfinite(off[i]) and flag[i]]
            use = inside or outside
            if not use:
                notes.append(f"Base {b} has no value and is never observed together with a known base; "
                             f"its readings cannot be tied.")
                continue
            est = occ.reading[use] + off[use]
            values[b] = float(np.mean(est))
            derived[b] = dict(value=values[b], n=len(use), bracketed=bool(inside),
                              spread=float(np.ptp(est)) if len(est) > 1 else np.nan,
                              occupations=[occ.names[i] for i in use],
                              checks=[(occ.names[i], float(occ.reading[i] + off[i] - values[b]))
                                      for i in outside if inside])
            if not inside:
                notes.append(f"Base {b} was tied only by extrapolation (no occupation between two known base "
                             f"occupations): treat its value with care.")
    off, flag = interpolate(values)
    g = occ.reading + off
    loops = []
    for day in np.unique(occ.day):
        idx = np.where(occ.day == day)[0]
        b = [i for i in idx if occ.kind[i] == "B" and occ.site[i] in values]
        for i0, i1 in zip(b[:-1], b[1:]):
            dt = t[i1] - t[i0]
            o0 = values[occ.site[i0]] - occ.reading[i0]
            o1 = values[occ.site[i1]] - occ.reading[i1]
            n_st = int(np.sum((t[idx] > t[i0]) & (t[idx] < t[i1])))
            loops.append(dict(day=str(day), start=occ.names[i0], end=occ.names[i1],
                              t0=str(occ.time[i0]), t1=str(occ.time[i1]), hours=float(dt),
                              stations=n_st, drift_mgal=float(o0 - o1),
                              rate=float((o0 - o1) / dt) if dt > 0 else np.nan))
    _flag_loops(loops, notes)
    return DriftResult("classic", occ, g, off, flag, values, derived, loops, _site_summary(occ, g), notes)


def network_adjustment(occ: Occupations, base_values: Dict[str, float], drift: str = "linear") -> DriftResult:
    """Least squares: reading = g(site) - offset(day) - rate(day) * (t - t_day).

    A day with fewer than two base occupations gets no drift term (its drift cannot be
    separated from the station values); the report says so.
    """
    known = {k: float(v) for k, v in base_values.items() if v is not None and np.isfinite(v)}
    if not known:
        raise ValueError("Give the absolute gravity of at least one base station")
    t = _hours(occ.time)
    days = np.unique(occ.day)
    sites = [s for s in dict.fromkeys(occ.site.tolist()) if s not in known]
    si = {s: k for k, s in enumerate(sites)}
    order = 2 if drift == "quadratic" else 1
    notes = []
    off_col, rate_cols, t0 = {}, {}, {}
    col = len(sites)
    for k, day in enumerate(days):
        m = occ.day == day
        t0[k] = float(t[m].mean())
        off_col[k] = col
        col += 1
        nb = int(np.sum(m & (occ.kind == "B")))
        n_terms = 0 if nb < 2 else min(order, nb - 1)
        rate_cols[k] = list(range(col, col + n_terms))
        col += n_terms
        if nb < 2:
            notes.append(f"{day}: only {nb} base occupation(s); no drift correction is possible for this day "
                         f"(drift assumed zero).")
        elif n_terms < order:
            notes.append(f"{day}: two base occupations; linear drift used instead of quadratic.")
    ncol = col
    A = np.zeros((len(occ), ncol))
    rhs = occ.reading.astype(float).copy()
    day_index = {d: k for k, d in enumerate(days)}
    for i in range(len(occ)):
        k = day_index[occ.day[i]]
        s = occ.site[i]
        if s in known:
            rhs[i] -= known[s]
        else:
            A[i, si[s]] = 1.0
        A[i, off_col[k]] = -1.0
        dt = t[i] - t0[k]
        for p, c in enumerate(rate_cols[k]):
            A[i, c] = -dt ** (p + 1)
    used = np.abs(A).sum(axis=0) > 0
    sol, res, rank, sv = np.linalg.lstsq(A[:, used], rhs, rcond=None)
    x = np.full(ncol, np.nan)
    x[used] = sol
    if rank < used.sum():
        notes.append("The network is not fully determined: some days are not linked to a base with a known "
                     "value. Their values are not reliable.")
    resid = rhs - A[:, used] @ sol
    dof = max(len(occ) - rank, 1)
    s0 = float(np.sqrt(np.sum(resid ** 2) / dof)) if len(occ) > rank else np.nan
    try:
        cov = s0 ** 2 * np.linalg.pinv(A[:, used].T @ A[:, used])
        sd_all = np.full(ncol, np.nan)
        sd_all[used] = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:          # pragma: no cover
        sd_all = np.full(ncol, np.nan)
    values = dict(known)
    derived = {}
    for s in sites:
        if occ.kind[np.where(occ.site == s)[0][0]] == "B":
            values[s] = float(x[si[s]])
            derived[s] = dict(value=values[s], sigma=float(sd_all[si[s]]),
                              n=int(np.sum(occ.site == s)), bracketed=True)
    g = np.array([known[s] if s in known else x[si[s]] for s in occ.site]) + 0.0
    sigma = np.array([0.0 if s in known else sd_all[si[s]] for s in occ.site])
    offset = g - occ.reading
    flags = [""] * len(occ)
    if np.isfinite(s0) and s0 > 0:
        for i in range(len(occ)):
            if abs(resid[i]) > 3 * s0:
                flags[i] = f"residual {resid[i] * 1000:.0f} uGal exceeds 3 sigma"
    loops = []
    for k, day in enumerate(days):
        m = occ.day == day
        span = float(np.ptp(t[m]))
        if rate_cols[k]:
            ts = t[m] - t0[k]
            poly = lambda tt: sum(x[c] * tt ** (p + 1) for p, c in enumerate(rate_cols[k]))
            drift_total = float(-(poly(ts.max()) - poly(ts.min())))
            rate = float(-x[rate_cols[k][0]])
        else:
            drift_total, rate = 0.0, np.nan
        loops.append(dict(day=str(day), start=occ.names[int(np.where(m)[0][0])],
                          end=occ.names[int(np.where(m)[0][-1])], hours=span,
                          stations=int(np.sum(occ.kind[m] == "S")), drift_mgal=drift_total, rate=rate,
                          rms_uGal=float(np.sqrt(np.mean(resid[m] ** 2)) * 1000), no_drift=not rate_cols[k]))
    _flag_loops(loops, notes)
    notes.append(f"Network adjustment: {len(occ)} occupations, {int(rank)} unknowns, "
                 f"a posteriori sigma {s0 * 1000:.1f} uGal.")
    sites_tab = _site_summary(occ, g, sigma)
    g_each = g + resid                       # what each occupation alone says
    for row in sites_tab:
        m = occ.site == row["site"]
        if m.sum() > 1:
            row["spread"] = float(np.ptp(g_each[m]))
    res = DriftResult("network", occ, g, offset, flags, values, derived, loops, sites_tab,
                      notes, sigma=sigma, residual=resid)
    return res


def quality_flags(fd: FieldData) -> List[tuple]:
    """Readings that look unusual from the instrument's own columns: (row index, message, severity),
    severity 'reject' (the reading is not usable) or 'check'.

    TEMP (CG-5 sensor temperature column) far from its usual value means the sensor was not at
    its operating temperature (e.g. after a power loss): such a reading should be rejected.
    SD far above the usual scatter means a noisy or disturbed reading.
    """
    out = []
    temp = fd.extra.get("temp")
    if temp is not None and np.isfinite(temp).sum() >= 5:
        med = float(np.nanmedian(temp))
        rs = 1.4826 * float(np.nanmedian(np.abs(temp - med)))
        lim = max(0.5, 6.0 * rs)
        for i in np.where(np.abs(temp - med) > lim)[0]:
            strong = abs(temp[i] - med) > 20 * lim
            out.append((int(i), f"{fd.station[i]} ({str(fd.time[i]).replace('T', ' ')}): TEMP {temp[i]:g}, usual "
                                f"{med:.2f} +/- {lim:.2f}" + (": sensor far from its operating temperature, "
                                                             "reject this reading" if strong else ""),
                        "reject" if strong else "check"))
    sd = fd.sd
    if np.isfinite(sd).sum() >= 5:
        med = float(np.nanmedian(sd))
        lim = max(0.05, 5.0 * med)
        for i in np.where(sd > lim)[0]:
            out.append((int(i), f"{fd.station[i]} ({str(fd.time[i]).replace('T', ' ')}): SD {sd[i]:.3f} mGal, "
                                f"usual {med:.3f} (noisy: wind, traffic or ground unrest?)", "check"))
    out.sort()
    return out


def reduce_field_data(fd: FieldData, base_values: Dict[str, float], method: str = "classic",
                      bases: Optional[Sequence[str]] = None, **kw) -> DriftResult:
    """Convenience: sites, occupations and drift in one call."""
    bases = list(bases) if bases is not None else detect_bases(fd.station)
    for b in base_values:
        if b not in bases:
            bases.append(b)
    drift = kw.pop("drift", "linear")
    site, kind, notes = assign_sites(fd, bases, kw.pop("repeat_suffix", True), kw.pop("coord_tol", 5.0))
    occ = build_occupations(fd, site, kind, **kw)
    res = (network_adjustment(occ, base_values, drift) if method == "network"
           else classic_drift(occ, base_values))
    res.notes = notes + res.notes
    return res
