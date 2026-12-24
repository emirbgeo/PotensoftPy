"""Digital elevation models for terrain corrections: reading, downloading, multi resolution levels.

Sources
* SRTM 1 arc second tiles (.hgt, .hgt.gz, .zip with a .hgt), from disk or downloaded from the
  public "Terrain Tiles" dataset on AWS (skadi format: SRTMGL1 layout, gzip compressed, heights in
  metres above the EGM96 geoid, voids -32768).  Downloads are cached.
* GeoTIFF (geographic or UTM/TM projected, single band).  Without the optional imagecodecs
  package only uncompressed and Deflate compressed files can be read.
* Any grid PotensoftPy reads (Surfer, Geosoft, XYZ, NPZ) with a coordinate reference.

Terrain correction needs the terrain at three resolutions: native near the stations, about 250 m
to 20 km and about 1 km to 167 km.  :func:`build_levels` assembles those from tiles one at a
time, so memory stays small even for the full Hayford radius.
"""
from __future__ import annotations

import gzip
import io
import math
import os
import re
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .geodesy import CRS, R_MEAN
from .terrain import GeoGrid

SKADI_URL = "https://elevation-tiles-prod.s3.amazonaws.com/skadi/{ns}/{name}.hgt.gz"
TILE_RE = re.compile(r"([NS])(\d{2})([EW])(\d{3})", re.I)


def cache_dir() -> str:
    base = os.environ.get("POTENSOFTPY_DEM_CACHE")
    if not base:
        root = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache")
        base = os.path.join(root, "PotensoftPy", "dem")
    os.makedirs(base, exist_ok=True)
    return base


def tile_name(lat: int, lon: int) -> str:
    return f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}{'E' if lon >= 0 else 'W'}{abs(lon):03d}"


def tiles_for_bbox(lon0, lon1, lat0, lat1) -> List[str]:
    out = []
    for la in range(int(math.floor(lat0)), int(math.floor(lat1)) + 1):
        for lo in range(int(math.floor(lon0)), int(math.floor(lon1)) + 1):
            out.append(tile_name(la, lo))
    return out


def _tile_origin(name: str) -> Tuple[int, int]:
    m = TILE_RE.search(name)
    if not m:
        raise ValueError(f"Not an SRTM tile name: {name}")
    lat = int(m.group(2)) * (1 if m.group(1).upper() == "N" else -1)
    lon = int(m.group(4)) * (1 if m.group(3).upper() == "E" else -1)
    return lat, lon


def read_hgt(path: str) -> GeoGrid:
    """SRTM .hgt tile (plain, .gz or inside a .zip); 1 or 3 arc seconds from the file size."""
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".hgt")]
            if not names:
                raise ValueError(f"{os.path.basename(path)}: no .hgt inside")
            raw = zf.read(names[0])
            name = names[0]
    elif path.lower().endswith(".gz"):
        with gzip.open(path, "rb") as f:
            raw = f.read()
        name = os.path.basename(path)
    else:
        with open(path, "rb") as f:
            raw = f.read()
        name = os.path.basename(path)
    n = int(round(math.sqrt(len(raw) / 2)))
    if n * n * 2 != len(raw):
        raise ValueError(f"{os.path.basename(path)}: size {len(raw)} bytes is not an SRTM tile")
    lat0, lon0 = _tile_origin(name)
    z = np.frombuffer(raw, dtype=">i2").reshape(n, n)[::-1].astype(np.float32)     # south to north
    z[z <= -32768] = np.nan
    ax = np.linspace(0.0, 1.0, n)
    return GeoGrid(lon0 + ax, lat0 + ax, z, name=os.path.splitext(os.path.basename(name))[0])


def download_tiles(names: Sequence[str], progress: Optional[Callable[[str, int, int], None]] = None,
                   timeout: float = 60.0, folder: Optional[str] = None) -> List[str]:
    """Download missing SRTM 1 arc second tiles; returns local paths (tiles that do not exist,
    e.g. open sea, are skipped)."""
    folder = folder or cache_dir()
    out = []
    for k, name in enumerate(names):
        path = os.path.join(folder, name + ".hgt.gz")
        if progress:
            progress(name, k, len(names))
        if not os.path.exists(path):
            url = SKADI_URL.format(ns=name[:3], name=name)
            req = urllib.request.Request(url, headers={"User-Agent": "PotensoftPy"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    data = r.read()
            except urllib.error.HTTPError as exc:
                if exc.code in (403, 404):
                    continue                  # no tile (sea)
                raise
            if data[:2] != b"\x1f\x8b":
                raise IOError(f"{name}: the server did not return a gzip tile")
            tmp = path + ".part"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        out.append(path)
    if progress:
        progress("", len(names), len(names))
    return out


# --------------------------------------------------------------------------------- GeoTIFF
def read_geotiff(path: str, crs: Optional[CRS] = None):
    """(z, x, y, crs) of a single band GeoTIFF; z[ny, nx] south to north, x/y cell centres."""
    try:
        import tifffile
    except ImportError as exc:      # pragma: no cover
        raise ImportError("Reading GeoTIFF needs the tifffile package") from exc
    with tifffile.TiffFile(path) as tf:
        page = tf.pages[0]
        try:
            z = page.asarray().astype(np.float32)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{os.path.basename(path)}: compression not supported without the optional "
                             f"'imagecodecs' package ({exc}). Re-save it uncompressed or Deflate "
                             f"compressed, or use .hgt tiles.") from None
        tags = page.tags
        scale = tags.get("ModelPixelScaleTag")
        tie = tags.get("ModelTiepointTag")
        if scale is None or tie is None:
            raise ValueError(f"{os.path.basename(path)}: no georeferencing (ModelPixelScale/ModelTiepoint)")
        sx, sy = float(scale.value[0]), float(scale.value[1])
        ti, tj, _, tx, ty, _ = [float(v) for v in tie.value[:6]]
        keys = {}
        gk = tags.get("GeoKeyDirectoryTag")
        if gk is not None:
            v = list(gk.value)
            for k in range(4, len(v), 4):
                keys[v[k]] = v[k + 3]
        nodata = tags.get("GDALNoDataTag") or tags.get(42113)
        if nodata is not None:
            try:
                z[z == float(str(nodata.value).strip("\x00 "))] = np.nan
            except ValueError:
                pass
    if z.ndim == 3:
        z = z[..., 0]
    point = keys.get(1025, 1) == 2           # RasterPixelIsPoint
    off = 0.0 if point else 0.5
    ny, nx = z.shape
    x = tx + (np.arange(nx) - ti + off) * sx
    y = ty - (np.arange(ny) - tj + off) * sy
    if crs is None:
        model = keys.get(1024)
        epsg = keys.get(3072) or keys.get(2048)
        if model == 2 or (epsg in (4326, 4258, 4230, 4269) and model != 1):
            crs = CRS("geographic")
        elif epsg and 32601 <= epsg <= 32660:
            crs = CRS.utm(epsg - 32600, True)
        elif epsg and 32701 <= epsg <= 32760:
            crs = CRS.utm(epsg - 32700, False)
        elif epsg and 25828 <= epsg <= 25838:               # ETRS89 UTM
            crs = CRS.utm(epsg - 25800, True)
        else:
            raise ValueError(f"{os.path.basename(path)}: coordinate system EPSG {epsg} is not recognised; "
                             f"choose it explicitly")
    z = z[::-1]
    y = y[::-1]
    return z, x, y, crs


# ----------------------------------------------------------------------------- DEM sources
class DEMSource:
    """Interface: produce a GeoGrid covering a lon/lat box at a given cell size (arc seconds)."""

    native_arcsec = 1.0
    datum = "EGM96 geoid (orthometric)"

    def grid(self, lon0, lon1, lat0, lat1, step_arcsec, progress=None) -> GeoGrid:
        raise NotImplementedError

    def describe(self) -> str:
        return type(self).__name__


def _block_mean(z, f):
    """Mean of f x f blocks ignoring NaN (the trailing partial block is dropped)."""
    if f <= 1:
        return z
    ny, nx = (z.shape[0] // f) * f, (z.shape[1] // f) * f
    b = z[:ny, :nx].reshape(ny // f, f, nx // f, f)
    with np.errstate(invalid="ignore"):
        return np.nanmean(b, axis=(1, 3))


class TileSource(DEMSource):
    """SRTM style 1 x 1 degree tiles from files and/or the download cache."""

    def __init__(self, paths: Iterable[str] = (), download: bool = False, folder: Optional[str] = None):
        self.paths = {}
        for p in paths:
            m = TILE_RE.search(os.path.basename(p))
            if m:
                self.paths[m.group(0).upper()] = p
        self.download = download
        self.folder = folder
        self.native_arcsec = 1.0
        self.missing = set()          # tiles that do not exist (sea) or failed

    def describe(self):
        src = ("1\" tiles downloaded from AWS Terrain Tiles (skadi; SRTM data courtesy of the U.S. Geological "
               "Survey, ETOPO1 courtesy of NOAA)") if self.download else "SRTM format tiles from disk"
        return f"{src}, {len(self.paths)} tiles known"

    def _tile(self, name, progress=None) -> Optional[GeoGrid]:
        p = self.paths.get(name)
        if name in self.missing:
            return None
        if p is None and self.download:
            got = download_tiles([name], (lambda n, k, t: progress(f"Downloading {n}") if progress else None),
                                 folder=self.folder)
            p = got[0] if got else None
            if p:
                self.paths[name] = p
        if p is None:
            cached = os.path.join(self.folder or cache_dir(), name + ".hgt.gz")
            if os.path.exists(cached):
                p = cached
        if p is None:
            self.missing.add(name)
            return None
        return read_hgt(p)

    def grid(self, lon0, lon1, lat0, lat1, step_arcsec, progress=None) -> GeoGrid:
        """Block means of f x f tile nodes (f = step / native); exact placement, no resampling."""
        names = tiles_for_bbox(lon0, lon1, lat0, lat1)
        # one tile in memory at a time: a 166.7 km radius touches some 30 tiles of 50 MB each
        first = None
        for k, name in enumerate(names):
            if progress:
                progress(f"DEM tile {name} ({k + 1}/{len(names)})")
            first = self._tile(name, progress)
            if first is not None:
                break
        if first is None:
            raise ValueError("No elevation tiles available for this area")
        res = 1.0 / (len(first.lon) - 1)
        n_per_deg = int(round(1.0 / res))
        f = max(int(round(step_arcsec / 3600.0 / res)), 1)
        while n_per_deg % f:
            f -= 1                               # blocks must tile a degree exactly
        step = f * res
        off = 0.5 * (f - 1) * res
        k0 = int(math.floor((lon0 - off) / step))
        k1 = int(math.ceil((lon1 - off) / step))
        m0 = int(math.floor((lat0 - off) / step))
        m1 = int(math.ceil((lat1 - off) / step))
        lon = off + np.arange(k0, k1 + 1) * step
        lat = off + np.arange(m0, m1 + 1) * step
        out = np.full((len(lat), len(lon)), np.nan, np.float32)
        start = names.index(name)
        for k in range(start, len(names)):
            name = names[k]
            if k == start:
                t = first
            else:
                if progress:
                    progress(f"DEM tile {name} ({k + 1}/{len(names)})")
                t = self._tile(name, progress)
                if t is None:
                    continue
            if abs(1.0 / (len(t.lon) - 1) - res) > 1e-12:
                raise ValueError(f"{name}: tiles of different resolution (1\" and 3\") cannot be mixed")
            la0, lo0_ = _tile_origin(name)
            z = t.z[:-1, :-1] if f > 1 else t.z
            bz = _block_mean(z, f) if f > 1 else z
            # global indices of this tile's blocks
            gj = int(round((lo0_ + off - lon[0]) / step))
            gi = int(round((la0 + off - lat[0]) / step))
            j0, i0 = max(gj, 0), max(gi, 0)
            j1, i1 = min(gj + bz.shape[1], len(lon)), min(gi + bz.shape[0], len(lat))
            if j1 <= j0 or i1 <= i0:
                continue
            blk = bz[i0 - gi:i1 - gi, j0 - gj:j1 - gj]
            cur = out[i0:i1, j0:j1]
            out[i0:i1, j0:j1] = np.where(np.isfinite(blk), blk, cur)
        return GeoGrid(lon, lat, out, name=f"SRTM {f * res * 3600:g}\"")


class ArraySource(DEMSource):
    """A DEM held in memory: a regular grid in geographic or projected coordinates."""

    def __init__(self, z, x, y, crs: CRS, name="DEM", datum="as given"):
        self.z = np.asarray(z, np.float32)
        self.x = np.asarray(x, float)
        self.y = np.asarray(y, float)
        self.crs = crs
        self.name = name
        self.datum = datum
        if crs.kind == "geographic":
            self.native_arcsec = abs(self.x[1] - self.x[0]) * 3600.0
        else:
            self.native_arcsec = abs(self.x[1] - self.x[0]) / 30.87
        self._geo = GeoGrid(self.x, self.y, self.z) if crs.kind == "geographic" else None

    def describe(self):
        return f"{self.name} ({self.crs.describe()}, {self.z.shape[1]} x {self.z.shape[0]} cells)"

    def bbox_geographic(self):
        if self.crs.kind == "geographic":
            return self.x[0], self.x[-1], self.y[0], self.y[-1]
        X, Y = np.meshgrid(self.x[[0, -1]], self.y[[0, -1]])
        lo, la = self.crs.to_geographic(X.ravel(), Y.ravel())
        return lo.min(), lo.max(), la.min(), la.max()

    def grid(self, lon0, lon1, lat0, lat1, step_arcsec, progress=None) -> GeoGrid:
        step = step_arcsec / 3600.0
        lon = np.arange(math.floor(lon0 / step) * step + step / 2, lon1 + step, step)
        lat = np.arange(math.floor(lat0 / step) * step + step / 2, lat1 + step, step)
        f = max(int(round(step_arcsec / self.native_arcsec)), 1)
        z, x, y = self.z, self.x, self.y
        if f > 1:
            z = _block_mean(z, f)
            x = x[: z.shape[1] * f].reshape(-1, f).mean(axis=1)
            y = y[: z.shape[0] * f].reshape(-1, f).mean(axis=1)
        LO, LA = np.meshgrid(lon, lat)
        if self.crs.kind == "geographic":
            q = GeoGrid(x, y, z).sample(LO, LA)
        else:
            X, Y = self.crs.from_geographic(LO.ravel(), LA.ravel())
            q = GeoGrid(x, y, z).sample(X, Y).reshape(LO.shape)   # GeoGrid.sample is plain bilinear
        return GeoGrid(lon, lat, q.astype(np.float32), name=f"{self.name} {step_arcsec:g}\"")


def open_dem(path: str, crs: Optional[CRS] = None) -> DEMSource:
    """A DEM file: .hgt/.hgt.gz/.zip tile, GeoTIFF, or any grid PotensoftPy reads (needs ``crs``)."""
    low = path.lower()
    if TILE_RE.search(os.path.basename(path)) and (low.endswith((".hgt", ".hgt.gz")) or low.endswith(".zip")):
        return TileSource([path])
    if low.endswith((".tif", ".tiff")):
        z, x, y, c = read_geotiff(path, crs)
        return ArraySource(z, x, y, c, os.path.basename(path))
    from ..io.grids import read_grid
    g = read_grid(path)
    if crs is None:
        raise ValueError("Choose the coordinate system of this grid (geographic, UTM or TM)")
    return ArraySource(g.z, g.x, g.y, crs, os.path.basename(path))


@dataclass
class Levels:
    fine: GeoGrid
    medium: GeoGrid
    coarse: Optional[GeoGrid]
    note: str = ""


def build_levels(source: DEMSource, lon, lat, r_fine=2000.0, r_medium=20000.0, r_out=166735.0,
                 coarse_source: Optional[DEMSource] = None, progress=None) -> Levels:
    """Fine (native), medium (~250 m) and coarse (~1 km) geographic grids around the stations."""
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    ok = np.isfinite(lon) & np.isfinite(lat)
    lo0, lo1, la0, la1 = lon[ok].min(), lon[ok].max(), lat[ok].min(), lat[ok].max()
    cosl = max(math.cos(math.radians(0.5 * (la0 + la1))), 0.05)

    def box(r):
        dlat = math.degrees(r / R_MEAN) * 1.02 + 0.002
        dlon = dlat / cosl
        return lo0 - dlon, lo1 + dlon, la0 - dlat, la1 + dlat

    nat = max(source.native_arcsec, 0.5)
    fine = source.grid(*box(r_fine), nat, progress)
    medium = source.grid(*box(r_medium), max(nat, 8.0), progress)          # about 250 m
    coarse = None
    if r_out > r_medium:
        csrc = coarse_source or source
        coarse = csrc.grid(*box(r_out), max(csrc.native_arcsec, 30.0), progress)   # about 1 km
    return Levels(fine, medium, coarse)
