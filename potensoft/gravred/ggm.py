"""Terrain correction of a global gravity model grid (ICGEM calculation service output).

ICGEM's ``gravity_anomaly_bg`` is a *simple* Bouguer anomaly: the gravity anomaly
(spherical approximation) minus 2 pi G rho H, with H from ETOPO1 expanded to the
same maximum degree as the gravity model, rho = 2670 kg/m3 on land (Ince et al.,
2019, Earth System Science Data 11, 647 to 674).  It contains no terrain
correction and its H is band limited.

A terrain correction from a 30 m DEM added to it would bring in topographic
detail the gravity model does not contain at all (EIGEN-6C4: degree 2190, about
9 km half wavelength).  This module therefore smooths the DEM to the model's
resolution first (Gaussian, half power at the model's shortest wavelength,
2 pi R / n_max) and computes the terrain correction of that smoothed surface at
the grid nodes, on the smoothed surface itself.  The complete Bouguer anomaly is

    gravity_anomaly_bg + Bullard B (cap minus plate, negative sign) + TC.

Set n_max = 0 to skip the smoothing (not recommended; see docs/GRAVITY_REDUCTION.md).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy import ndimage

from ..core.grid import Grid
from .dem import DEMSource
from .geodesy import R_MEAN
from .terrain import (GeoGrid, TerrainSettings, Zone, bouguer_plate, spherical_cap,
                      terrain_correction)


@dataclass
class GDF:
    lon: np.ndarray               # (nx,)
    lat: np.ndarray               # (ny,) ascending
    value: np.ndarray             # (ny, nx)
    header: Dict[str, str]
    functional: str = ""
    unit: str = ""

    def to_grid(self, z=None, name="") -> Grid:
        return Grid(self.value if z is None else z, float(self.lon[0]), float(self.lon[-1]),
                    float(self.lat[0]), float(self.lat[-1]), name=name or self.functional, units=self.unit)


def read_gdf(path: str) -> GDF:
    """ICGEM grid file (.gdf): header up to 'end_of_head', then columns long lat [h] value."""
    header: Dict[str, str] = {}
    rows = []
    in_head = True
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if in_head:
                if s.lower().startswith("end_of_head"):
                    in_head = False
                    continue
                parts = s.split(None, 1)
                if len(parts) == 2:
                    header[parts[0].lower()] = parts[1].strip()
                continue
            tok = s.split()
            try:
                rows.append([float(t) for t in tok])
            except ValueError:
                continue
    if in_head:
        # no explicit end of header: treat numeric lines as data
        raise ValueError("Not an ICGEM grid: 'end_of_head' not found")
    a = np.array(rows, float)
    if a.ndim != 2 or a.shape[1] < 3:
        raise ValueError("ICGEM grid: expected at least three columns (long, lat, value)")
    lon_u = np.unique(np.round(a[:, 0], 9))
    lat_u = np.unique(np.round(a[:, 1], 9))
    z = np.full((len(lat_u), len(lon_u)), np.nan)
    j = np.searchsorted(lon_u, np.round(a[:, 0], 9))
    i = np.searchsorted(lat_u, np.round(a[:, 1], 9))
    z[i, j] = a[:, -1]
    lon_u = np.where(lon_u > 180, lon_u - 360, lon_u) if lon_u.max() > 180 and lon_u.min() >= 180 else lon_u
    return GDF(lon_u, lat_u, z, header, header.get("functional", "").split()[0] if header.get("functional") else "",
               header.get("unit", ""))


def smoothing_sigma_m(n_max: int) -> float:
    """Gaussian sigma (m) with half power at the shortest wavelength 2 pi R / n_max."""
    if not n_max:
        return 0.0
    lam = 2.0 * math.pi * R_MEAN / n_max
    k = 2.0 * math.pi / lam
    return math.sqrt(2.0 * math.log(2.0)) / k


def smooth_geogrid(g: GeoGrid, sigma_m: float) -> GeoGrid:
    if sigma_m <= 0:
        return g
    z = g.z.astype(float)
    bad = ~np.isfinite(z)
    if bad.any():
        idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
        z = z[tuple(idx)]
    lat_mid = float(np.mean(g.lat))
    sy = sigma_m / (math.radians(abs(g.dlat)) * R_MEAN)
    sx = sigma_m / (math.radians(abs(g.dlon)) * R_MEAN * math.cos(math.radians(lat_mid)))
    zs = ndimage.gaussian_filter(z, (sy, sx), mode="nearest")
    return GeoGrid(g.lon, g.lat, zs.astype(np.float32), name=g.name + " smoothed")


@dataclass
class GGMResult:
    gdf: GDF
    height: np.ndarray            # smoothed DEM height at the nodes (m)
    tc: np.ndarray
    bullard_b: np.ndarray
    complete: np.ndarray
    land: np.ndarray
    sigma_m: float
    notes: List[str] = field(default_factory=list)


def ggm_terrain_correction(gdf: GDF, source: DEMSource, n_max: int = 2190, density: float = 2.67,
                           radius: float = 166735.0, r_medium: float = 20000.0, progress=None) -> GGMResult:
    LO, LA = np.meshgrid(gdf.lon, gdf.lat)
    sigma = smoothing_sigma_m(n_max)
    lo0, lo1, la0, la1 = LO.min(), LO.max(), LA.min(), LA.max()
    cosl = max(math.cos(math.radians(0.5 * (la0 + la1))), 0.05)

    def box(r):
        dlat = math.degrees((r + 4 * sigma) / R_MEAN) + 0.01
        return lo0 - dlat / cosl, lo1 + dlat / cosl, la0 - dlat, la1 + dlat

    if progress:
        progress("Building elevation grids")
    medium = smooth_geogrid(source.grid(*box(r_medium), max(source.native_arcsec, 8.0), progress), sigma)
    coarse = smooth_geogrid(source.grid(*box(radius), max(source.native_arcsec, 30.0), progress), sigma)
    H = medium.sample(LO, LA)
    land = np.isfinite(H) & (H >= 0) & np.isfinite(gdf.value)
    st = TerrainSettings(density=density, radius=radius, curvature=True, adjust_radius=0.0,
                         datum_offset=0.0, sea_level_clip=True, fill_ocean=False)
    cell = abs(medium.dlat) * math.pi / 180 * R_MEAN
    zones = [Zone(medium, 0.0, min(r_medium, radius), max(6 * cell, 1500.0))]
    if radius > r_medium:
        zones.append(Zone(coarse, r_medium, radius))
    tc = np.full(LO.shape, np.nan)
    idx = np.where(land.ravel())[0]
    res = terrain_correction(LO.ravel()[idx], LA.ravel()[idx], H.ravel()[idx], zones, st,
                             (lambda k, n: progress(f"Terrain correction {k}/{n} nodes")) if progress else None)
    tc.ravel()[idx] = res.tc
    hb = np.where(land, H, 0.0)
    bb = -(spherical_cap(hb.ravel(), density).reshape(H.shape) - bouguer_plate(hb, density))
    complete = np.where(land, gdf.value + bb + tc, np.nan)
    notes = list(res.notes)
    if sigma:
        notes.append(f"DEM smoothed with a Gaussian of sigma {sigma / 1000:.2f} km (half power at "
                     f"{2 * math.pi * R_MEAN / n_max / 1000:.1f} km wavelength, degree {n_max}).")
    else:
        notes.append("DEM not smoothed: the terrain correction contains topographic detail the gravity model "
                     "does not resolve.")
    sea = np.isfinite(gdf.value) & ~land
    if sea.any():
        notes.append(f"{int(sea.sum())} sea or no-data nodes left blank in the complete Bouguer anomaly.")
    return GGMResult(gdf, H, tc, bb, complete, land, sigma, notes)
