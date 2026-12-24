"""Readers for text files of forward models: 2dMan, g3dfor and m3dfor.

* 2-D mesh (2dMan.txt): first line ``nx nz dx dz``; second line ``1`` when the
  cells hold indices into a property list (0 when they hold the values);
  then nz rows of nx cell entries (top row first); with indices, a last line
  with the property list.  Lengths in km, density in kg/m3, stations at the
  cell centres on the surface.
* 3-D gravity prisms (g3dfor.txt): first line ``X Y dx dy nprism`` (km), then
  one line per prism ``x1 x2 y1 y2 z1 z2 rho`` (km, kg/m3); stations every dx,
  dy from (0, 0) to (X, Y).
* 3-D magnetic prisms (m3dfor.txt): first line ``X Y dx dy nprism I D CR``,
  then ``x1 x2 y1 y2 h1 h2 Io Do EI`` per prism (x east, y north, h depth,
  magnetisation direction Io, Do and intensity EI).  EI already holds the factor
  mu0 / 4 pi * 1e9 = 100 nT per A/m, so it is the magnetisation in A/m times
  100 and the import divides it by 100.  CR, a constant added to the map, is
  returned separately.
"""
from __future__ import annotations

import os
from typing import Tuple

import numpy as np

from ..core.grid import Grid
from ..core.prism import Prism, PrismModel


def _numbers(line: str):
    return [float(t) for t in line.replace(",", " ").split()]


def _is_numeric(line: str) -> bool:
    try:
        _numbers(line)
        return True
    except ValueError:
        return False


def _lines(path: str):
    """Non-empty lines that hold only numbers (comment lines such as '[x(km) y(km) ...]' are skipped)."""
    with open(path, "r", encoding="latin-1") as f:
        return [ln for ln in (l.strip() for l in f) if ln and _is_numeric(ln)]


def detect(path: str) -> str:
    """'2dman', 'g3dfor' or 'm3dfor' from the length of the first line."""
    ls = _lines(path)
    if not ls:
        raise ValueError("empty file")
    n = len(_numbers(ls[0]))
    if n == 4:
        return "2dman"
    if n == 5:
        return "g3dfor"
    if n == 8:
        return "m3dfor"
    raise ValueError("not a forward model file of this kind: the first line must hold 4 (2-D mesh), 5 (3-D gravity) or "
                     "8 (3-D magnetic) numbers")


# ============================================================================ 2-D mesh
def read_2dman(path: str) -> dict:
    ls = _lines(path)
    nx, nz, dx, dz = _numbers(ls[0])
    nx, nz = int(nx), int(nz)
    flag = int(_numbers(ls[1])[0])
    vals = []
    for ln in ls[2:]:
        vals += _numbers(ln)
    if len(vals) < nx * nz:
        raise ValueError(f"the mesh needs {nx} x {nz} cell entries")
    cells = np.array(vals[:nx * nz], dtype=float).reshape(nz, nx)
    if flag == 1:
        table = np.array(vals[nx * nz:], dtype=float)
        idx = cells.astype(int)
        if idx.min() < 1 or idx.max() > table.size:
            raise ValueError("cell indices refer to a property that the list does not hold")
        prop = table[idx - 1]
    else:
        prop = cells
    return {"xnode": np.arange(nx + 1) * dx, "znode": np.arange(nz + 1) * dz, "values": prop,
            "name": os.path.splitext(os.path.basename(path))[0]}


def forward_2dman(mesh: dict, length_unit: str = "km", density_unit: str = "kg/m3") -> Tuple[np.ndarray, np.ndarray]:
    """Gravity (mGal) at the cell centres on the surface."""
    from ..model2d.forward import rectangle_gz
    to_m = {"km": 1000.0, "m": 1.0}[length_unit]
    to_gcc = {"kg/m3": 1e-3, "g/cm3": 1.0}[density_unit]
    xn, zn, v = mesh["xnode"] * to_m, mesh["znode"] * to_m, mesh["values"]
    xs = 0.5 * (xn[:-1] + xn[1:])
    g = np.zeros_like(xs)
    for i in range(len(zn) - 1):
        for j in range(len(xn) - 1):
            if v[i, j] != 0:
                g += rectangle_gz(xs, np.zeros_like(xs), xn[j], xn[j + 1], zn[i], zn[i + 1], v[i, j] * to_gcc)
    return xs / to_m, g


def section_grid_2dman(mesh: dict) -> Grid:
    """The property section as a grid: x = cell centre, y = minus the depth of the cell centre."""
    xn, zn, v = mesh["xnode"], mesh["znode"], mesh["values"]
    xc = 0.5 * (xn[:-1] + xn[1:])
    zc = 0.5 * (zn[:-1] + zn[1:])
    z = v[::-1]                              # rows from the deepest (south) to the top (north)
    return Grid(z, xc[0], xc[-1], -zc[-1], -zc[0], name=mesh.get("name", "mesh") + "_section")


# ============================================================================ 3-D prisms
def read_g3dfor(path: str) -> PrismModel:
    ls = _lines(path)
    X, Y, dx, dy, n = _numbers(ls[0])
    rows = [_numbers(l) for l in ls[1:]]
    rows = [r for r in rows if len(r) >= 7][:int(n)]
    prisms = []
    for k, (x1, x2, y1, y2, z1, z2, rho) in enumerate(r[:7] for r in rows):
        prisms.append(Prism(0.5 * (x1 + x2), 0.5 * (y1 + y2), abs(x2 - x1), abs(y2 - y1), min(z1, z2), max(z1, z2),
                            density=rho / 1000.0, name=f"prism {k + 1}"))
    nx = int(round(X / dx)) + 1
    ny = int(round(Y / dy)) + 1
    return PrismModel(prisms=prisms, length_unit="km", name=os.path.splitext(os.path.basename(path))[0],
                      xmin=0.0, xmax=X, ymin=0.0, ymax=Y, nx=nx, ny=ny)


def read_m3dfor(path: str):
    """Return (PrismModel, CR)."""
    ls = _lines(path)
    X, Y, dx, dy, n, inc, dec, cr = _numbers(ls[0])
    rows = [_numbers(l) for l in ls[1:]]
    rows = [r for r in rows if len(r) >= 9][:int(n)]
    prisms = []
    for k, r in enumerate(rows):
        x1, x2, y1, y2, h1, h2, io, do, ei = r[:9]
        prisms.append(Prism(0.5 * (x1 + x2), 0.5 * (y1 + y2), abs(x2 - x1), abs(y2 - y1), min(h1, h2), max(h1, h2),
                            magnetization=ei / 100.0, mag_inc=io, mag_dec=do, name=f"prism {k + 1}"))
    nx = int(round(X / dx)) + 1
    ny = int(round(Y / dy)) + 1
    model = PrismModel(prisms=prisms, field_inc=inc, field_dec=dec, length_unit="m",
                       name=os.path.splitext(os.path.basename(path))[0], xmin=0.0, xmax=X, ymin=0.0, ymax=Y,
                       nx=nx, ny=ny)
    return model, cr
