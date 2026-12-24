"""Bouguer plate, spherical cap (Bullard A+B) and terrain correction (Bullard C).

Geometry: spherical earth of radius R_MEAN.  The Bouguer reduction removes a
spherical cap of rock between sea level (the DEM datum) and the station, out to
the Hayford radius S = 166.735 km.  The terrain correction is the attraction of
that cap minus the attraction of the actual topography inside S, so

    complete Bouguer anomaly = free air anomaly - cap + TC.

Without curvature (flat earth), the cap becomes the infinite Bouguer plate and
TC the classical flat earth terrain correction, always positive.

Terrain is integrated cell by cell on a digital elevation model in zones of
growing cell size: right prisms near the station (exact flat earth formula,
cells dropped by s^2 / 2R), vertical line columns further out (exact in the
vertical, spherical geometry).  All attractions are the vertical (radial)
component at the station; positive downward.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np

from .geodesy import G_NEWTON, HAYFORD_RADIUS, MGAL, R_MEAN, radii_of_curvature

TWO_PI_G = 2.0 * np.pi * G_NEWTON


# ------------------------------------------------------------------------ plate and cap
def bouguer_plate(h, density) -> np.ndarray:
    """2 pi G rho h in mGal; h in metres, density in g/cm3."""
    return TWO_PI_G * np.asarray(density, float) * 1000.0 * np.asarray(h, float) * MGAL


def spherical_cap(h, density, radius=HAYFORD_RADIUS, R=R_MEAN, n=48) -> np.ndarray:
    """Attraction (mGal) of a spherical cap of rock between radius R and R + h, out to the surface
    distance ``radius``, at a station on its top surface (Bullard A + B).

    Exact: the angular integral is done in closed form, the radial one by Gauss Legendre quadrature
    (its integrand is smooth because the station is never inside the shell).
    """
    h = np.atleast_1d(np.asarray(h, float))
    rho = np.broadcast_to(np.asarray(density, float) * 1000.0, h.shape)
    psi0 = radius / R
    c0 = np.cos(psi0)
    xg, wg = np.polynomial.legendre.leggauss(n)
    out = np.zeros_like(h)
    for k, (hh, rr) in enumerate(zip(h, rho)):
        if hh == 0:
            continue
        rs = R + hh
        lo, hi = (R, R + hh) if hh > 0 else (R + hh, R)
        r = 0.5 * (hi - lo) * xg + 0.5 * (hi + lo)
        d0 = np.sqrt((rs - r) ** 2 + 4.0 * rs * r * np.sin(0.5 * psi0) ** 2)
        f0 = ((rs * rs - r * r) / d0 - d0) / (2.0 * r * rs * rs)
        # F(u=1) = 1/rs^2 for r < rs; for r > rs (negative h: station below the shell bottom) it is -1/rs^2 * ...
        d1 = np.abs(rs - r)
        with np.errstate(divide="ignore", invalid="ignore"):
            f1 = np.where(d1 > 0, ((rs * rs - r * r) / np.where(d1 > 0, d1, 1.0) - d1) / (2.0 * r * rs * rs), 1.0 / rs ** 2)
        integrand = 2.0 * np.pi * G_NEWTON * rr * r * r * (f1 - f0)
        val = 0.5 * (hi - lo) * np.sum(wg * integrand)
        out[k] = val       # signed like the plate: rock above the station (h < 0) pulls upward
    return out * MGAL


# --------------------------------------------------------------------------- kernels
def _xlog(a, b):
    """a * log(b) with the a == 0 limit; b > 0 wherever a != 0."""
    out = np.zeros(np.broadcast(a, b).shape)
    m = a != 0
    out[m] = (a * np.log(np.where(m, b, 1.0)))[m]
    return out


def prism_gz(x1, x2, y1, y2, z1, z2):
    """Downward attraction / (G rho) of right prisms at the origin; z positive UP, metres.

    Works for prisms above, below or beside the origin (the origin must not lie inside).
    """
    total = 0.0
    for xi, sx in ((x1, -1.0), (x2, 1.0)):
        for yj, sy in ((y1, -1.0), (y2, 1.0)):
            for zk, sz in ((z1, -1.0), (z2, 1.0)):
                r = np.sqrt(xi * xi + yj * yj + zk * zk)
                with np.errstate(divide="ignore", invalid="ignore"):
                    at = np.where(zk != 0, np.arctan(xi * yj / np.where(zk != 0, zk * r, 1.0)), 0.0)
                term = _xlog(xi, yj + r) + _xlog(yj, xi + r) - zk * at
                total = total + sx * sy * sz * term
    # downward attraction of mass below (z < 0) must be positive
    return total


def column_gz_spherical(psi, area, h_station, h_top, h_bottom, R=R_MEAN):
    """Radial (downward) attraction / (G rho) of vertical columns between radii R + h_bottom and
    R + h_top at angular distance psi from a station at R + h_station (line mass in the horizontal)."""
    rs = R + h_station
    sh2 = np.sin(0.5 * psi) ** 2

    def F(h):
        r = R + h
        D = np.sqrt((rs - r) ** 2 + 4.0 * rs * r * sh2)      # stable form of rs^2 + r^2 - 2 rs r cos(psi)
        return r / (rs * D)

    hm = 0.5 * (h_top + h_bottom)
    return area * ((R + hm) / R) ** 2 * (F(h_top) - F(h_bottom))


def column_gz_flat(s, area, dz_top, dz_bottom):
    """Flat earth vertical line columns between dz_bottom and dz_top (relative to the station, z up)."""
    return area * (1.0 / np.sqrt(s * s + dz_top * dz_top) - 1.0 / np.sqrt(s * s + dz_bottom * dz_bottom))


# --------------------------------------------------------------------------- DEM levels
@dataclass
class GeoGrid:
    """Regular geographic grid: lon (nx), lat (ny) cell centres ascending, z[ny, nx] metres (NaN = no data)."""
    lon: np.ndarray
    lat: np.ndarray
    z: np.ndarray
    name: str = ""

    @property
    def dlon(self):
        return float(self.lon[1] - self.lon[0]) if len(self.lon) > 1 else 1.0

    @property
    def dlat(self):
        return float(self.lat[1] - self.lat[0]) if len(self.lat) > 1 else 1.0

    def window(self, lon0, lat0, radius_m):
        dlat = np.degrees(radius_m / R_MEAN) + abs(self.dlat)
        dlon = dlat / max(np.cos(np.radians(lat0)), 0.05) + abs(self.dlon)
        i0, i1 = np.searchsorted(self.lat, [lat0 - dlat, lat0 + dlat])
        j0, j1 = np.searchsorted(self.lon, [lon0 - dlon, lon0 + dlon])
        return slice(max(i0, 0), min(i1, len(self.lat))), slice(max(j0, 0), min(j1, len(self.lon)))

    def sample(self, lon, lat):
        """Bilinear sample (NaN outside or next to no data)."""
        lon = np.asarray(lon, float)
        lat = np.asarray(lat, float)
        fx = (lon - self.lon[0]) / self.dlon
        fy = (lat - self.lat[0]) / self.dlat
        j = np.floor(fx).astype(int)
        i = np.floor(fy).astype(int)
        ok = (j >= 0) & (i >= 0) & (j < len(self.lon) - 1) & (i < len(self.lat) - 1)
        out = np.full(lon.shape, np.nan)
        if ok.any():
            jj, ii = j[ok], i[ok]
            tx, ty = fx[ok] - jj, fy[ok] - ii
            z = self.z
            out[ok] = ((1 - tx) * (1 - ty) * z[ii, jj] + tx * (1 - ty) * z[ii, jj + 1]
                       + (1 - tx) * ty * z[ii + 1, jj] + tx * ty * z[ii + 1, jj + 1])
        return out

    def covers(self, lon0, lat0, radius_m) -> bool:
        dlat = np.degrees(radius_m / R_MEAN)
        dlon = dlat / max(np.cos(np.radians(lat0)), 0.05)
        return (self.lat[0] <= lat0 - dlat and self.lat[-1] >= lat0 + dlat
                and self.lon[0] <= lon0 - dlon and self.lon[-1] >= lon0 + dlon)


@dataclass
class Zone:
    grid: GeoGrid
    r_min: float
    r_max: float
    prisms_within: float = 0.0       # cells closer than this use exact prisms (fine zone only)


@dataclass
class TerrainSettings:
    density: float = 2.67            # g/cm3
    radius: float = HAYFORD_RADIUS   # outer radius (m)
    curvature: bool = True           # spherical geometry (Bullard B and C) or flat earth
    adjust_radius: float = 100.0     # m: DEM forced to the station height at the station, fading out here
    datum_offset: float = 0.0        # m added to DEM heights (e.g. geoid undulation for ellipsoidal stations)
    sea_level_clip: bool = True      # DEM heights below 0 (bathymetry) treated as sea surface for rock
    water_density: float = 1.03      # g/cm3, ocean fill (bathymetry replaced by rock) if sea_level_clip
    fill_ocean: bool = True          # add the effect of replacing sea water by rock below sea level


@dataclass
class TerrainResult:
    tc: np.ndarray                   # mGal, for settings.density
    per_zone: List[np.ndarray]       # rock part per zone, mGal for settings.density
    dem_height: np.ndarray           # DEM at the stations (after datum offset)
    coverage: np.ndarray             # largest radius fully covered by the DEM (m)
    notes: List[str] = field(default_factory=list)
    rock_unit: Optional[np.ndarray] = None   # TC of the rock relief per 1 g/cm3 (mGal)
    fill_unit: Optional[np.ndarray] = None   # effect of filling the sea with 1 g/cm3 (mGal)
    settings: Optional["TerrainSettings"] = None

    def for_density(self, density, water_density=None) -> np.ndarray:
        """TC (mGal) for another reduction density: linear in density."""
        wd = self.settings.water_density if water_density is None else water_density
        fill = self.fill_unit if self.fill_unit is not None else 0.0
        return density * self.rock_unit + (density - wd) * fill


DATUM_OFFSET_MAX = 100.0     # m: geoid undulations in Turkey stay below about 45 m
DATUM_SPREAD_MAX = 30.0      # m: robust spread of station minus DEM heights


def check_heights(offset: float, spread: float) -> Optional[str]:
    """Message when station heights and the DEM cannot belong to the same place, else None.

    A wrong UTM zone moves a survey by about 500 km; its stations then sit hundreds of metres
    above or below the DEM, and shifting the DEM by the median would hide the mistake.
    """
    if not (np.isfinite(offset) and np.isfinite(spread)):
        return "No DEM heights at the stations: they lie outside the elevation data."
    if abs(offset) > DATUM_OFFSET_MAX or spread > DATUM_SPREAD_MAX:
        return (f"Station heights and DEM heights disagree: median station minus DEM {offset:+.0f} m, robust "
                f"spread {spread:.0f} m. A correct survey gives a median within about 45 m (the geoid) and a "
                f"spread of a few metres. The stations are probably in the wrong place: check the UTM zone "
                f"(Bursa 35, Eskişehir 36), the hemisphere, the datum (ED50?) and the coordinate columns.")
    return None


def height_type_hint(offset: float, spread: float, height_type: str) -> Optional[str]:
    """Message when the median of station minus DEM heights contradicts the stated height type.

    DEM heights are above the geoid, so heights above sea level give a median near zero, while
    GNSS ellipsoidal heights give about the geoid height N (some 37 to 39 m around Bursa)."""
    if height_type == "orthometric" and np.isfinite(offset) and abs(offset) >= 10.0 and spread < 10.0:
        return (f"Heights were declared above sea level, but they lie a constant {offset:+.1f} m from the DEM "
                f"(spread {spread:.1f} m). That is what ellipsoidal GNSS heights give (the offset is the geoid "
                f"height), unless the DEM is on another datum. The anomalies are then ellipsoidal anomalies "
                f"(gravity disturbances, Hinze et al. 2005), not classical ones: compare them with ICGEM "
                f"gravity_disturbance, not gravity_anomaly.")
    return None


def height_outliers(diffs, offset: float, spread: float, limit: float = 15.0):
    """Indices of stations whose height departs from the station minus DEM trend by more than
    max(limit, 5 spread) metres: typing errors or bad GNSS fixes (or a poor DEM cell)."""
    d = np.asarray(diffs, float) - offset
    lim = max(limit, 5.0 * spread) if np.isfinite(spread) else limit
    return np.where(np.abs(d) > lim)[0], d


def estimate_datum_offset(grid: GeoGrid, lon, lat, h_station):
    """Median of station height minus DEM height, and its robust spread (m)."""
    d = np.asarray(h_station, float) - grid.sample(lon, lat)
    d = d[np.isfinite(d)]
    if not len(d):
        return np.nan, np.nan, d
    med = float(np.median(d))
    mad = float(1.4826 * np.median(np.abs(d - med)))
    return med, mad, d


def terrain_correction(lon, lat, h_station, zones: Sequence[Zone], settings: TerrainSettings,
                       progress: Optional[Callable[[int, int], None]] = None) -> TerrainResult:
    """Terrain correction (mGal) for stations at lon, lat (deg) and height h_station (m, DEM datum
    after ``settings.datum_offset``)."""
    lon = np.atleast_1d(np.asarray(lon, float))
    lat = np.atleast_1d(np.asarray(lat, float))
    hs = np.atleast_1d(np.asarray(h_station, float))
    rho = 1000.0                                   # per 1 g/cm3; scaled at the end
    n = len(lon)
    per_zone = [np.zeros(n) for _ in zones]
    fill_zone = [np.zeros(n) for _ in zones]
    coverage = np.full(n, np.inf)
    dem_h = np.full(n, np.nan)
    notes: List[str] = []
    R = R_MEAN
    for k in range(n):
        lo0, la0, h0 = lon[k], lat[k], hs[k]
        if not (np.isfinite(lo0) and np.isfinite(la0) and np.isfinite(h0)):
            for p in per_zone:
                p[k] = np.nan
            continue
        Mr, Nr = radii_of_curvature(la0)
        for zi, zone in enumerate(zones):
            g = zone.grid
            if not g.covers(lo0, la0, zone.r_max):
                coverage[k] = min(coverage[k], zone.r_min)
            si, sj = g.window(lo0, la0, zone.r_max)
            Z = g.z[si, sj].astype(float) + settings.datum_offset
            raw = g.z[si, sj].astype(float)
            LA, LO = np.meshgrid(g.lat[si], g.lon[sj], indexing="ij")
            if Z.size == 0:
                continue
            # angular distance (haversine) and cell areas on the sphere
            p1, p2 = np.radians(la0), np.radians(LA)
            a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(LO - lo0) / 2) ** 2
            psi = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
            s = R * psi
            sel = (s >= zone.r_min) & (s < zone.r_max) & np.isfinite(Z)
            if zi == 0:
                dem_h[k] = g.sample(lo0, la0) + settings.datum_offset
                if settings.adjust_radius > 0 and np.isfinite(dem_h[k]):
                    w = np.clip(1.0 - s / settings.adjust_radius, 0.0, 1.0)
                    Z = Z + (h0 - dem_h[k]) * w
            if not sel.any():
                continue
            sea = raw < 0 if settings.sea_level_clip else np.zeros_like(raw, bool)
            Zr = np.where(sea, settings.datum_offset, Z)          # rock surface: sea surface over the sea
            area = (R * R * np.radians(abs(g.dlon)) * np.radians(abs(g.dlat)) * np.cos(np.radians(LA)))
            total = 0.0
            if zone.prisms_within > 0:
                pm = sel & (s < zone.prisms_within)
                cm = sel & ~pm
                if pm.any():
                    x = np.radians(LO[pm] - lo0) * Nr * np.cos(np.radians(la0))
                    y = np.radians(LA[pm] - la0) * Mr
                    hx = 0.5 * np.radians(abs(g.dlon)) * Nr * np.cos(np.radians(la0))
                    hy = 0.5 * np.radians(abs(g.dlat)) * Mr
                    drop = s[pm] ** 2 / (2 * R) if settings.curvature else 0.0
                    dh = Zr[pm] - h0
                    zb = np.minimum(0.0, dh) - drop
                    zt = np.maximum(0.0, dh) - drop
                    sign = np.sign(dh)
                    gzp = prism_gz(x - hx, x + hx, y - hy, y + hy, zb, zt) * sign
                    total += -np.sum(gzp) * G_NEWTON * rho
            else:
                cm = sel
            if cm.any():
                if settings.curvature:
                    gzc = column_gz_spherical(psi[cm], area[cm], h0, Zr[cm], np.full(cm.sum(), h0), R)
                else:
                    gzc = column_gz_flat(s[cm], area[cm], Zr[cm] - h0, np.zeros(cm.sum()))
                total += -np.sum(gzc) * G_NEWTON * rho
            if settings.fill_ocean and sea.any():
                om = sel & sea
                if om.any():
                    top = np.full(om.sum(), settings.datum_offset)
                    bot = Z[om]
                    if settings.curvature:
                        gzo = column_gz_spherical(psi[om], area[om], h0, top, bot, R)
                    else:
                        gzo = column_gz_flat(s[om], area[om], top - h0, bot - h0)
                    fill_zone[zi][k] = np.sum(gzo) * G_NEWTON * rho * MGAL
            per_zone[zi][k] = total * MGAL
        if progress is not None and (k % 5 == 0 or k == n - 1):
            progress(k + 1, n)
    rock_unit = np.sum(per_zone, axis=0)
    fill_unit = np.sum(fill_zone, axis=0)
    tc = settings.density * rock_unit + (settings.density - settings.water_density) * fill_unit
    per_zone = [settings.density * p for p in per_zone]
    if np.any(np.isfinite(coverage)):
        short = np.isfinite(coverage) & (coverage < settings.radius)
        if short.any():
            notes.append(f"{int(short.sum())} stations: the DEM does not reach the full radius "
                         f"({settings.radius / 1000:.1f} km); the smallest covered radius is "
                         f"{np.nanmin(coverage[short]) / 1000:.1f} km. Their terrain corrections are incomplete.")
    coverage[~np.isfinite(coverage)] = settings.radius
    return TerrainResult(tc, per_zone, dem_h, coverage, notes, rock_unit, fill_unit, settings)


def default_zones(fine: GeoGrid, medium: GeoGrid, coarse: Optional[GeoGrid], settings: TerrainSettings,
                  r_fine=2000.0, r_medium=20000.0, prisms_within=None) -> List[Zone]:
    """Zones: fine DEM to r_fine (prisms in the first ~8 cells), medium to r_medium, coarse to radius."""
    cell = abs(fine.dlat) * np.pi / 180 * R_MEAN
    pw = prisms_within if prisms_within is not None else max(8 * cell, 200.0)
    zones = [Zone(fine, 0.0, min(r_fine, settings.radius), pw)]
    if settings.radius > r_fine:
        zones.append(Zone(medium, r_fine, min(r_medium, settings.radius)))
    if settings.radius > r_medium and coarse is not None:
        zones.append(Zone(coarse, r_medium, settings.radius))
    return zones
