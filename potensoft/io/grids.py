"""Grid file formats.

* Surfer ASCII grid (DSAA)            read/write   (read_ASCII_grid.m, write_ASCII_grid.m)
* Surfer 6 binary grid (DSBB)         read/write
* Surfer 7 binary grid (DSRB)         read
* Geosoft GRD (1/2/4/8 byte)          read/write   (getgrd2.m, export_geogrd.m)
* XYZ ASCII (x y z per line)          read/write   (grid2dat.m)
* NumPy .npz                          read/write   (lossless, with metadata)

Blank nodes become NaN on reading and are written with each format's own
blanking value.  Fixes against the MATLAB readers/writers are listed in
docs/BUG_REPORT.md (Surfer blanks were read as 1.7e38 numbers, the Geosoft
2-byte writer applied the scale and offset in the wrong order, Surfer headers
were written with %i).
"""
from __future__ import annotations

import os
import struct
from typing import Optional

import numpy as np

from ..core.grid import Grid

SURFER_BLANK = 1.70141e38
GEOSOFT_DUMMY = {1: -127, 2: -32767, 4: -1.0e32, 8: -1.0e32}
FORMATS = {
    "surfer_ascii": "Surfer ASCII grid (*.grd)",
    "surfer6": "Surfer 6 binary grid (*.grd)",
    "geosoft2": "Geosoft 2-byte grid (*.grd)",
    "geosoft4": "Geosoft float grid (*.grd)",
    "xyz": "XYZ ASCII data (*.dat *.xyz *.txt *.csv)",
    "npz": "PotensoftPy NumPy grid (*.npz)",
}


# ============================================================================ detection
def detect_format(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npz":
        return "npz"
    with open(path, "rb") as f:
        head = f.read(4)
    if head == b"DSAA":
        return "surfer_ascii"
    if head == b"DSBB":
        return "surfer6"
    if head == b"DSRB":
        return "surfer7"
    if ext in (".dat", ".xyz", ".txt", ".csv"):
        return "xyz"
    if len(head) == 4:
        es = struct.unpack("<i", head)[0]
        if es in (1, 2, 4, 8) or (es - 256) in (1, 2, 4, 8):
            return "geosoft"
    raise ValueError(f"Unrecognised grid format: {path}")


def read_grid(path: str, fmt: Optional[str] = None) -> Grid:
    """Read any supported grid; the format is detected from the file content."""
    fmt = fmt or detect_format(path)
    reader = {
        "surfer_ascii": read_surfer_ascii,
        "surfer6": read_surfer6,
        "surfer7": read_surfer7,
        "geosoft": read_geosoft,
        "geosoft2": read_geosoft,
        "geosoft4": read_geosoft,
        "xyz": read_xyz_grid,
        "npz": read_npz,
    }.get(fmt)
    if reader is None:
        raise ValueError(f"cannot read format {fmt!r}")
    g = reader(path)
    g.name = os.path.basename(path)
    g.meta["path"] = os.path.abspath(path)
    g.meta["format"] = fmt
    return g


def write_grid(path: str, grid: Grid, fmt: Optional[str] = None) -> None:
    if fmt is None:
        ext = os.path.splitext(path)[1].lower()
        fmt = {".npz": "npz", ".dat": "xyz", ".xyz": "xyz", ".txt": "xyz", ".csv": "xyz"}.get(ext, "surfer_ascii")
    writer = {
        "surfer_ascii": write_surfer_ascii,
        "surfer6": write_surfer6,
        "geosoft2": lambda p, g: write_geosoft(p, g, 2),
        "geosoft4": lambda p, g: write_geosoft(p, g, 4),
        "xyz": write_xyz,
        "npz": write_npz,
    }.get(fmt)
    if writer is None:
        raise ValueError(f"cannot write format {fmt!r}")
    writer(path, grid)


# ============================================================================ Surfer ASCII
def read_surfer_ascii(path: str) -> Grid:
    with open(path, "r", encoding="latin-1") as f:
        tokens = f.read().split()
    if not tokens or tokens[0] != "DSAA":
        raise ValueError("Error: It is not a valid grid file (missing DSAA header)")
    try:
        nx, ny = int(float(tokens[1])), int(float(tokens[2]))
        xmin, xmax, ymin, ymax, zmin, zmax = map(float, tokens[3:9])
        vals = np.array(tokens[9:9 + nx * ny], dtype=float)
    except (ValueError, IndexError) as exc:
        raise ValueError("Error: It is not a valid grid file") from exc
    if vals.size != nx * ny:
        raise ValueError(f"Error: grid file has {vals.size} values, header says {nx}x{ny}")
    z = vals.reshape(ny, nx)
    z[z >= SURFER_BLANK * 0.99] = np.nan
    return Grid(z, xmin, xmax, ymin, ymax)


def _fmt(v: float) -> str:
    return repr(float(v)) if np.isfinite(v) else "0"


def write_surfer_ascii(path: str, grid: Grid, values_per_line: int = 10) -> None:
    z = np.where(np.isfinite(grid.z), grid.z, SURFER_BLANK)
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("DSAA\n")
        f.write(f"{grid.nx} {grid.ny}\n")
        f.write(f"{_fmt(grid.xmin)} {_fmt(grid.xmax)}\n")
        f.write(f"{_fmt(grid.ymin)} {_fmt(grid.ymax)}\n")
        f.write(f"{_fmt(grid.zmin)} {_fmt(grid.zmax)}\n")
        for row in z:
            for i in range(0, row.size, values_per_line):
                f.write(" ".join(f"{v:.10g}" for v in row[i:i + values_per_line]) + "\n")
            f.write("\n")


# ============================================================================ Surfer binary
def read_surfer6(path: str) -> Grid:
    with open(path, "rb") as f:
        if f.read(4) != b"DSBB":
            raise ValueError("not a Surfer 6 binary grid")
        nx, ny = struct.unpack("<hh", f.read(4))
        xmin, xmax, ymin, ymax, zmin, zmax = struct.unpack("<6d", f.read(48))
        z = np.frombuffer(f.read(4 * nx * ny), dtype="<f4").astype(float).reshape(ny, nx).copy()
    z[z >= SURFER_BLANK * 0.99] = np.nan
    return Grid(z, xmin, xmax, ymin, ymax)


def write_surfer6(path: str, grid: Grid) -> None:
    if grid.nx > 32767 or grid.ny > 32767:
        raise ValueError("Surfer 6 grids are limited to 32767 nodes per side")
    z = np.where(np.isfinite(grid.z), grid.z, SURFER_BLANK).astype("<f4")
    with open(path, "wb") as f:
        f.write(b"DSBB")
        f.write(struct.pack("<hh", grid.nx, grid.ny))
        f.write(struct.pack("<6d", grid.xmin, grid.xmax, grid.ymin, grid.ymax,
                            np.nan_to_num(grid.zmin), np.nan_to_num(grid.zmax)))
        f.write(z.tobytes())


def read_surfer7(path: str) -> Grid:
    with open(path, "rb") as f:
        data = f.read()
    pos = 0
    grid_info = None
    z = None
    while pos + 8 <= len(data):
        tag, size = struct.unpack("<ii", data[pos:pos + 8])
        pos += 8
        if tag == 0x42525344:  # 'DSRB' header section
            pass
        elif tag == 0x44495247:  # 'GRID'
            (ny, nx, xll, yll, xsize, ysize, zmin, zmax, rot, blank) = struct.unpack("<ii8d", data[pos:pos + 72])
            grid_info = (nx, ny, xll, yll, xsize, ysize, blank)
        elif tag == 0x41544144:  # 'DATA'
            nx, ny, *_ = grid_info
            z = np.frombuffer(data[pos:pos + size], dtype="<f8").reshape(ny, nx).copy()
        pos += size
    if grid_info is None or z is None:
        raise ValueError("invalid Surfer 7 grid")
    nx, ny, xll, yll, xs, ys, blank = grid_info
    z[z >= blank * 0.99] = np.nan
    return Grid(z, xll, xll + xs * (nx - 1), yll, yll + ys * (ny - 1))


# ============================================================================ Geosoft
_GEO_HEAD = struct.Struct("<5i7d")   # es sf ne nv kx de dv x0 y0 rot zbase zmult


def read_geosoft(path: str) -> Grid:
    """Read a Geosoft GRD (uncompressed) with 1, 2, 4 or 8 byte elements."""
    with open(path, "rb") as f:
        head = f.read(512)
        es, sf, ne, nv, kx, de, dv, x0, y0, rot, zbase, zmult = _GEO_HEAD.unpack(head[:_GEO_HEAD.size])
        unsigned = es > 256
        size = es - 256 if unsigned else es
        if sf != 1 and sf not in (0,):
            raise ValueError("compressed Geosoft grids are not supported")
        dtype = {1: "u1" if unsigned else "i1", 2: "<u2" if unsigned else "<i2", 4: "<f4", 8: "<f8"}.get(size)
        if dtype is None:
            raise ValueError(f"unsupported Geosoft element size {es}")
        raw = np.frombuffer(f.read(size * ne * nv), dtype=dtype)
    if raw.size != ne * nv:
        raise ValueError("Geosoft grid file is truncated")
    dummy = GEOSOFT_DUMMY[size]
    vals = raw.astype(float)
    blank = vals == dummy if size in (1, 2) else vals <= dummy * 0.9999
    if zmult == 0:
        zmult = 1.0
    vals = vals / zmult + zbase
    vals[blank] = np.nan
    if kx == 1:       # vectors are rows (along x), stacked northwards
        z = vals.reshape(nv, ne)
        dx, dy = de, dv
    elif kx == -1:    # vectors are columns (along y), stacked eastwards
        z = vals.reshape(nv, ne).T
        dx, dy = dv, de
    else:
        raise ValueError("kx not valid")
    ny, nx = z.shape
    g = Grid(z, x0, x0 + dx * (nx - 1), y0, y0 + dy * (ny - 1))
    if rot:
        g.meta["rotation"] = rot
    return g


def write_geosoft(path: str, grid: Grid, element_size: int = 4) -> None:
    """Write a Geosoft GRD.  ``element_size`` 2 (short, as Potensoft) or 4 (float, lossless to 7 digits)."""
    z = grid.z
    finite = np.isfinite(z)
    if element_size == 2:
        dmin, dmax = (np.nanmin(z), np.nanmax(z)) if finite.any() else (0.0, 1.0)
        zbase = 0.5 * (dmin + dmax)
        half = 0.5 * (dmax - dmin)
        zmult = 29490.0 / half if half > 0 else 1.0
        stored = np.round((z - zbase) * zmult)      # MATLAB did z*zmult + zbase
        stored = np.where(finite, stored, GEOSOFT_DUMMY[2]).astype("<i2")
    elif element_size == 4:
        zbase, zmult = 0.0, 1.0
        stored = np.where(finite, z, GEOSOFT_DUMMY[4]).astype("<f4")
    elif element_size == 8:
        zbase, zmult = 0.0, 1.0
        stored = np.where(finite, z, GEOSOFT_DUMMY[8]).astype("<f8")
    else:
        raise ValueError("element_size must be 2, 4 or 8")
    header = bytearray(512)
    _GEO_HEAD.pack_into(header, 0, element_size, 1, grid.nx, grid.ny, 1, grid.dx, grid.dy,
                        grid.xmin, grid.ymin, 0.0, zbase, zmult)
    struct.pack_into("<i", header, 156, grid.nx * grid.ny)   # nvpts
    with open(path, "wb") as f:
        f.write(bytes(header))
        f.write(stored.tobytes(order="C"))   # kx = 1: rows (vectors along x) from south to north


# ============================================================================ XYZ
def read_xyz_table(path: str):
    """Read a whitespace/comma/semicolon separated numeric table, skipping header lines."""
    rows = []
    with open(path, "r", encoding="latin-1") as f:
        for line in f:
            s = line.strip().replace(",", " ").replace(";", " ").replace("\t", " ")
            if not s or s.startswith(("#", "%", "/")):
                continue
            parts = s.split()
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                continue
    if not rows:
        raise ValueError("no numeric data found")
    n = min(len(r) for r in rows)
    return np.array([r[:n] for r in rows], dtype=float)


def read_xyz_grid(path: str) -> Grid:
    """Read x y z columns that lie on a regular grid (as written by grid2dat)."""
    t = read_xyz_table(path)
    if t.shape[1] < 3:
        raise ValueError("XYZ file needs at least 3 columns")
    x, y, z = t[:, 0], t[:, 1], t[:, 2]
    xu = np.unique(np.round(x, 9))
    yu = np.unique(np.round(y, 9))
    if xu.size * yu.size != len(z):
        raise ValueError("XYZ points are not on a complete regular grid; use Grid > Grid Data")
    ix = np.searchsorted(xu, np.round(x, 9))
    iy = np.searchsorted(yu, np.round(y, 9))
    zz = np.full((yu.size, xu.size), np.nan)
    zz[iy, ix] = z
    return Grid(zz, xu[0], xu[-1], yu[0], yu[-1])


def write_xyz(path: str, grid: Grid, delimiter: str = " ", skip_blanks: bool = False) -> None:
    """Write x y z columns (grid2dat.m used dlmwrite with commas; any delimiter works here)."""
    X, Y = grid.meshgrid()
    arr = np.column_stack([X.ravel(), Y.ravel(), grid.z.ravel()])
    if skip_blanks:
        arr = arr[np.isfinite(arr[:, 2])]
    np.savetxt(path, arr, delimiter=delimiter, fmt="%.10g")


# ============================================================================ NPZ
def write_npz(path: str, grid: Grid) -> None:
    np.savez_compressed(path, z=grid.z, extent=np.array(grid.extent), name=np.array(grid.name),
                        units=np.array(grid.units))


def read_npz(path: str) -> Grid:
    with np.load(path, allow_pickle=False) as d:
        ext = d["extent"]
        g = Grid(d["z"], *ext)
        g.units = str(d["units"]) if "units" in d else ""
    return g


def convert_grid(src: str, dst: str, fmt: str) -> Grid:
    """Convert a grid file to another format (convert_grid.m)."""
    g = read_grid(src)
    write_grid(dst, g, fmt)
    return g


# ============================================================================ bare matrix text
def read_matrix_text(path: str, xmin: float, ymin: float, dx: float, dy: float,
                     first_row: str = "south", blank: Optional[float] = None) -> Grid:
    """Read a text file holding only the grid values, one grid row per line.

    The coordinates are not in the file, so the lower left node (xmin, ymin)
    and the spacings must be given.  ``first_row`` 'south' when the first line
    is the southern row (MATLAB's y-ascending matrices), 'north' when it is the
    northern row (an image).  Values above 1e20 in magnitude, and ``blank``,
    become blank nodes.
    """
    rows = []
    with open(path, "r", encoding="latin-1") as f:
        for line in f:
            s = line.strip().replace(",", " ").replace(";", " ").replace("\t", " ")
            if not s or s.startswith(("#", "%", "/")):
                continue
            try:
                rows.append([float(p) for p in s.split()])
            except ValueError:
                continue
    if len(rows) < 2:
        raise ValueError("the matrix needs at least two rows")
    n = len(rows[0])
    if any(len(r) != n for r in rows):
        raise ValueError("every row of the matrix must have the same number of values")
    z = np.array(rows, dtype=float)
    if first_row == "north":
        z = z[::-1]
    elif first_row != "south":
        raise ValueError("first_row must be 'south' or 'north'")
    z[np.abs(z) > 1e20] = np.nan
    if blank is not None:
        z[z == blank] = np.nan
    if dx <= 0 or dy <= 0:
        raise ValueError("spacing must be > 0")
    ny, nx = z.shape
    return Grid(z, xmin, xmin + (nx - 1) * dx, ymin, ymin + (ny - 1) * dy,
                name=os.path.splitext(os.path.basename(path))[0])


def write_matrix_text(path: str, grid: Grid, first_row: str = "south", blank: str = "NaN") -> None:
    """Write only the node values, one grid row per line (no coordinates)."""
    z = grid.z if first_row == "south" else grid.z[::-1]
    with open(path, "w", encoding="utf-8") as f:
        for row in z:
            f.write(" ".join(("%.10g" % v) if np.isfinite(v) else blank for v in row) + "\n")
