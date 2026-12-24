"""Global model grids (ICGEM .gdf, WGM2012 or other longitude/latitude grids) to a metric grid.

Global gravity model products come on a regular longitude/latitude grid. The filters,
derivatives, continuation and Euler deconvolution of PotensoftPy assume equal units on
both axes and node spacings in metres, so such a grid is first projected (UTM or another
transverse Mercator system) and resampled onto a regular grid in metres.

Every node of the new grid is projected back to longitude and latitude and its value is
interpolated in the source grid (bilinear, or a cubic spline that keeps derivatives smoother).
The projected footprint of a longitude/latitude rectangle has curved sides, so the new grid is
either the largest rectangle inside the data (no blank nodes, the default for FFT work) or the
rectangle around all data, with blank corners.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import ndimage

from .grid import Grid
from ..gravred.geodesy import CRS


@dataclass
class GeographicGrid:
    lon: np.ndarray            # (nx,) ascending, degrees
    lat: np.ndarray            # (ny,) ascending, degrees
    z: np.ndarray              # (ny, nx), NaN = blank
    name: str = ""
    units: str = ""
    meta: Dict[str, str] = field(default_factory=dict)

    @property
    def dlon(self) -> float:
        return float(self.lon[1] - self.lon[0])

    @property
    def dlat(self) -> float:
        return float(self.lat[1] - self.lat[0])

    def describe(self) -> str:
        km = math.radians(abs(self.dlat)) * 6371.0
        return (f"{self.z.shape[1]} x {self.z.shape[0]} nodes, longitude {self.lon[0]:.4f} to {self.lon[-1]:.4f}, "
                f"latitude {self.lat[0]:.4f} to {self.lat[-1]:.4f}, step {abs(self.dlat) * 60:.3g}' "
                f"(about {km:.2f} km)")


def utm_zone_for(lon: float, lat: float) -> Tuple[int, bool]:
    """UTM zone and hemisphere of a point (standard 6 degree zones)."""
    zone = int(math.floor((float(lon) + 180.0) / 6.0)) % 60 + 1
    return zone, float(lat) >= 0.0


def nice_spacing(metres: float) -> float:
    """The largest of 1, 2, 2.5 or 5 times a power of ten not above ``metres`` (a 0.02 degree step,
    2224 m, gives 2000 m; a 2 minute step, 3706 m, gives 2500 m): never coarser than the source."""
    if not metres > 0:
        raise ValueError("spacing must be positive")
    e = 10 ** math.floor(math.log10(metres))
    best = e
    for m in (1, 2, 2.5, 5):
        if m * e <= metres * (1 + 1e-9):
            best = m * e
    return float(best)


def _regular(lon_col, lat_col, val) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lon_u = np.unique(np.round(lon_col, 7))
    lat_u = np.unique(np.round(lat_col, 7))
    if lon_u.size < 2 or lat_u.size < 2:
        raise ValueError("the points do not form a grid (fewer than two distinct longitudes or latitudes)")
    if lon_u.size * lat_u.size > 4 * len(val):
        raise ValueError("the points are not on a regular longitude/latitude grid; grid them first with "
                         "Grid > Grid Data")
    d_lon, d_lat = np.diff(lon_u), np.diff(lat_u)
    if np.ptp(d_lon) > 1e-6 * max(abs(d_lon.mean()), 1e-12) + 1e-7 or \
            np.ptp(d_lat) > 1e-6 * max(abs(d_lat.mean()), 1e-12) + 1e-7:
        raise ValueError("longitudes or latitudes are not equally spaced")
    z = np.full((lat_u.size, lon_u.size), np.nan)
    j = np.searchsorted(lon_u, np.round(lon_col, 7))
    i = np.searchsorted(lat_u, np.round(lat_col, 7))
    z[i, j] = val
    return lon_u, lat_u, z


def read_geographic(path: str, value_column: int = -1) -> GeographicGrid:
    """Read a longitude/latitude grid: ICGEM .gdf, a text table (longitude, latitude, ..., value)
    or a Surfer / Geosoft grid whose coordinates are degrees."""
    ext = os.path.splitext(path)[1].lower()
    base = os.path.splitext(os.path.basename(path))[0]
    if ext == ".gdf":
        from ..gravred.ggm import read_gdf
        g = read_gdf(path)
        meta = {k: v for k, v in g.header.items()}
        meta["source_format"] = "ICGEM gdf"
        return GeographicGrid(np.asarray(g.lon, float), np.asarray(g.lat, float), np.asarray(g.value, float),
                              base, g.unit, meta)
    from ..io import grids as GI
    try:
        fmt = GI.detect_format(path)
    except Exception:
        fmt = "xyz"
    if fmt not in ("xyz",):
        gr = GI.read_grid(path, fmt)
        if not (-180.0 <= gr.xmin and gr.xmax <= 360.0 and -90.0 <= gr.ymin and gr.ymax <= 90.0):
            raise ValueError(f"{os.path.basename(path)}: the coordinates are not degrees "
                             f"(x {gr.xmin:g} to {gr.xmax:g}, y {gr.ymin:g} to {gr.ymax:g})")
        lon = np.linspace(gr.xmin, gr.xmax, gr.nx)
        lat = np.linspace(gr.ymin, gr.ymax, gr.ny)
        return GeographicGrid(lon, lat, gr.z.astype(float), base, gr.units, {"source_format": fmt})
    t = GI.read_xyz_table(path)
    if t.shape[1] < 3:
        raise ValueError("a text grid needs at least three columns: longitude, latitude, value")
    col = value_column if value_column >= 0 else t.shape[1] + value_column
    if not 2 <= col < t.shape[1]:
        raise ValueError(f"value column {value_column + 1 if value_column >= 0 else value_column} does not exist")
    lon_c, lat_c = t[:, 0].copy(), t[:, 1].copy()
    if np.nanmax(np.abs(lat_c)) > 90 or np.nanmax(lon_c) > 360 or np.nanmin(lon_c) < -180:
        raise ValueError("the first two columns are not longitude and latitude in degrees")
    if lon_c.min() >= 180:
        lon_c -= 360
    lon, lat, z = _regular(lon_c, lat_c, t[:, col])
    return GeographicGrid(lon, lat, z, base, "", {"source_format": "xyz", "columns": str(t.shape[1]),
                                                  "value_column": str(col + 1)})


def footprint(src: GeographicGrid, crs: CRS, n: int = 400):
    """Projected boundary of the source rectangle: (outer box, inner box), each (xmin, xmax, ymin, ymax)."""
    lo0, lo1, la0, la1 = src.lon[0], src.lon[-1], src.lat[0], src.lat[-1]
    t = np.linspace(0.0, 1.0, n)
    edges = {
        "west": (np.full(n, lo0), la0 + t * (la1 - la0)),
        "east": (np.full(n, lo1), la0 + t * (la1 - la0)),
        "south": (lo0 + t * (lo1 - lo0), np.full(n, la0)),
        "north": (lo0 + t * (lo1 - lo0), np.full(n, la1)),
    }
    xy = {k: crs.from_geographic(*v) for k, v in edges.items()}
    allx = np.concatenate([v[0] for v in xy.values()])
    ally = np.concatenate([v[1] for v in xy.values()])
    outer = (float(allx.min()), float(allx.max()), float(ally.min()), float(ally.max()))
    inner = (float(xy["west"][0].max()), float(xy["east"][0].min()),
             float(xy["south"][1].max()), float(xy["north"][1].min()))
    return outer, inner


def default_spacing(src: GeographicGrid) -> float:
    """The source latitude step in metres, rounded to a nice value."""
    return nice_spacing(math.radians(abs(src.dlat)) * 6371000.0)


def project_grid(src: GeographicGrid, crs: CRS, spacing: Optional[float] = None, extent: str = "inside",
                 order: int = 1, name: Optional[str] = None) -> Grid:
    """Resample a longitude/latitude grid onto a regular grid in metres in ``crs``.

    extent: 'inside' (largest rectangle inside the data, no blanks) or 'all' (rectangle around the
    data, nodes outside it blank). order: 1 bilinear, 3 cubic spline.
    """
    if crs.kind == "geographic":
        raise ValueError("choose a projected coordinate system (UTM or transverse Mercator)")
    if order not in (1, 3):
        raise ValueError("order must be 1 (bilinear) or 3 (cubic)")
    h = float(spacing) if spacing else default_spacing(src)
    outer, inner = footprint(src, crs)
    if extent == "inside":
        x0, x1, y0, y1 = (math.ceil(inner[0] / h) * h, math.floor(inner[1] / h) * h,
                          math.ceil(inner[2] / h) * h, math.floor(inner[3] / h) * h)
    elif extent == "all":
        x0, x1, y0, y1 = (math.floor(outer[0] / h) * h, math.ceil(outer[1] / h) * h,
                          math.floor(outer[2] / h) * h, math.ceil(outer[3] / h) * h)
    else:
        raise ValueError("extent must be 'inside' or 'all'")
    nx, ny = int(round((x1 - x0) / h)) + 1, int(round((y1 - y0) / h)) + 1
    if nx < 2 or ny < 2:
        raise ValueError("the spacing is too large for this area")
    if nx * ny > 25_000_000:
        raise ValueError(f"{nx} x {ny} nodes: choose a larger spacing")
    X, Y = np.meshgrid(x0 + h * np.arange(nx), y0 + h * np.arange(ny))
    lon, lat = crs.to_geographic(X, Y)
    fi = (np.asarray(lat) - src.lat[0]) / src.dlat
    fj = (np.asarray(lon) - src.lon[0]) / src.dlon
    tol = 1e-6
    inside = (fi >= -tol) & (fi <= src.z.shape[0] - 1 + tol) & (fj >= -tol) & (fj <= src.z.shape[1] - 1 + tol)
    fi = np.clip(fi, 0, src.z.shape[0] - 1)
    fj = np.clip(fj, 0, src.z.shape[1] - 1)
    z = src.z.astype(float)
    bad = ~np.isfinite(z)
    zf = z.copy()
    if bad.any():
        idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
        zf = z[tuple(idx)]
    pad = 6 if order == 3 else 0          # odd reflection continues the gradient: no spline ringing at edges
    zp = np.pad(zf, pad, mode="reflect", reflect_type="odd") if pad else zf
    out = ndimage.map_coordinates(zp, [fi + pad, fj + pad], order=order, mode="nearest", prefilter=True)
    if bad.any():          # blank where any source node used by bilinear interpolation is blank
        near_blank = ndimage.map_coordinates(bad.astype(float), [fi, fj], order=1, mode="nearest") > 1e-9
        out[near_blank] = np.nan
    out[~inside] = np.nan
    g = Grid(out, x0, x0 + h * (nx - 1), y0, y0 + h * (ny - 1),
             name=name or f"{src.name}_{_crs_tag(crs)}", units=src.units)
    g.meta.update(dict(crs=crs.describe(), crs_params=crs.to_dict(), source=src.name,
                       source_grid=src.describe(), spacing_m=h, interpolation="cubic" if order == 3 else "bilinear",
                       extent=extent))
    return g


def _crs_tag(crs: CRS) -> str:
    if crs.kind == "utm":
        return f"utm{crs.zone}{'N' if crs.north else 'S'}"
    return f"tm{crs.lon0:g}".replace(".", "p")
