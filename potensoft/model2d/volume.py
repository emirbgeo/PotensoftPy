"""Pseudo-3-D views of line-by-line 2-D models: fence diagram and horizontal slices.

Each line's 2-D section is placed along its path in map coordinates.  A
horizontal slice samples every section at one elevation (or one depth below
the surface) and grids the samples between the lines.

Two limits must travel with every picture made here:
* the sections are independent 2-D models; between lines the slice is an
  interpolation, and bodies of limited strike get less contrast in 2-D than
  they need in 3-D;
* potential field data do not resolve depth, so slices at different depths
  of the same model are strongly alike.  :func:`slice_correlation` measures
  that so it can be printed beside the slices.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from ..core.grid import Grid


def section_geometry(line, lm, kind, core_only: bool = True) -> dict:
    """Map coordinates and elevations of the cell nodes of one section, with the cell values."""
    mesh = lm.mesh
    vals = lm.props[kind].values.reshape(mesh.nl, mesh.nc)
    cols = np.arange(mesh.nc)
    if core_only:
        keep = mesh.core_columns(line.s.min(), line.s.max())
        cols = cols[keep]
    if cols.size == 0:
        cols = np.arange(mesh.nc)
    c0, c1 = cols.min(), cols.max() + 1
    xn = mesh.xnode[c0:c1 + 1]
    X, Y = line.map_xy(xn)
    elev = -mesh.znode[:, c0:c1 + 1]
    return dict(name=line.name, x=np.broadcast_to(X, elev.shape), y=np.broadcast_to(Y, elev.shape), elev=elev,
                values=vals[:, c0:c1], s=xn)


def sample_level(line, lm, kind, level: float, mode: str = "elevation", core_only=True):
    """Values of a section along its core columns at one elevation (m a.s.l.) or depth below the surface."""
    mesh = lm.mesh
    vals = lm.props[kind].values.reshape(mesh.nl, mesh.nc)
    xc = 0.5 * (mesh.xnode[:-1] + mesh.xnode[1:])
    zt = 0.5 * (mesh.znode[:, :-1] + mesh.znode[:, 1:])      # boundary z at column centres (nl+1, nc)
    if mode == "depth":
        ztarget = zt[0] + level
    else:
        ztarget = np.full(mesh.nc, -level)
    out = np.full(mesh.nc, np.nan)
    for c in range(mesh.nc):
        k = np.searchsorted(zt[:, c], ztarget[c]) - 1
        if 0 <= k < mesh.nl:
            out[c] = vals[k, c]
    keep = mesh.core_columns(line.s.min(), line.s.max()) if core_only else np.ones(mesh.nc, bool)
    X, Y = line.map_xy(xc[keep])
    return X, Y, out[keep]


def horizontal_slice(survey, models: Dict[str, object], kind: str, level: float, mode: str = "elevation",
                     spacing: Optional[float] = None, max_distance: Optional[float] = None,
                     method: str = "linear") -> Grid:
    """Grid of the line models at one elevation or depth.

    Nodes further than ``max_distance`` from every sample are blank (default:
    0.6 times the median distance between neighbouring lines).
    """
    from scipy.interpolate import griddata
    from scipy.spatial import cKDTree
    xs, ys, vs, spac = [], [], [], []
    for ln in survey.lines:
        lm = models.get(ln.name)
        if lm is None or kind not in lm.props:
            continue
        x, y, v = sample_level(ln, lm, kind, level, mode)
        ok = np.isfinite(v)
        xs.append(x[ok]); ys.append(y[ok]); vs.append(v[ok]); spac.append(ln.spacing)
    if not xs or sum(a.size for a in xs) < 3:
        raise ValueError("fewer than three sampled points at this level: invert more lines first")
    x = np.concatenate(xs); y = np.concatenate(ys); v = np.concatenate(vs)
    if spacing is None:
        spacing = float(np.median(spac))
    if max_distance is None:
        centres = np.array([[np.mean(a), np.mean(b)] for a, b in zip(xs, ys)])
        if len(centres) > 1:
            dd, _ = cKDTree(centres).query(centres, k=2)
            max_distance = 0.6 * float(np.median(dd[:, 1]))
            max_distance = max(max_distance, 2 * spacing)
        else:
            max_distance = 3 * spacing
    pad = spacing
    gx = np.arange(x.min() - pad, x.max() + pad + spacing / 2, spacing)
    gy = np.arange(y.min() - pad, y.max() + pad + spacing / 2, spacing)
    if gx.size < 2:
        gx = np.array([x.min() - spacing, x.max() + spacing])
    if gy.size < 2:
        gy = np.array([y.min() - spacing, y.max() + spacing])
    GX, GY = np.meshgrid(gx, gy)
    if len(xs) == 1:
        Z = np.full(GX.shape, np.nan)
    else:
        Z = griddata((x, y), v, (GX, GY), method=method)
    d, i = cKDTree(np.c_[x, y]).query(np.c_[GX.ravel(), GY.ravel()])
    near = (d <= max_distance).reshape(GX.shape)
    nearest = v[i].reshape(GX.shape)
    Z = np.where(np.isnan(Z) & (d.reshape(GX.shape) <= spacing * 1.5), nearest, Z)
    Z = np.where(near, Z, np.nan)
    label = f"{level:g} m {'a.s.l.' if mode == 'elevation' else 'below surface'}"
    g = Grid(Z, gx[0], gx[-1], gy[0], gy[-1], name=f"{kind}_slice_{level:g}{'m' if mode == 'elevation' else 'm_depth'}",
             units="g/cm3" if kind == "grav" else "SI")
    g.meta.update(level=level, mode=mode, label=label, max_distance=max_distance, n_lines=len(xs),
                  note="pseudo-3-D: independent 2-D line models gridded between lines; depth is not resolved")
    return g


def slice_correlation(survey, models, kind, levels, mode="elevation") -> np.ndarray:
    """Correlation coefficients between slices at ``levels`` (sampled at the same points)."""
    cols = []
    for lev in levels:
        vals = []
        for ln in survey.lines:
            lm = models.get(ln.name)
            if lm is None:
                continue
            _, _, v = sample_level(ln, lm, kind, lev, mode)
            vals.append(v)
        cols.append(np.concatenate(vals) if vals else np.zeros(0))
    C = np.full((len(levels), len(levels)), np.nan)
    for i in range(len(levels)):
        for j in range(len(levels)):
            a, b = cols[i], cols[j]
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() > 3 and np.std(a[ok]) > 0 and np.std(b[ok]) > 0:
                C[i, j] = np.corrcoef(a[ok], b[ok])[0, 1]
    return C


def symmetric_limits(models, kind, percentile=99.0):
    """Colour limits centred on zero shared by every section and slice."""
    vals = np.concatenate([m.props[kind].values for m in models.values() if kind in m.props]) if models else np.zeros(1)
    a = float(np.percentile(np.abs(vals), percentile)) if vals.size else 1.0
    return (-a, a) if a > 0 else (-1.0, 1.0)


def level_range(survey, models, mode="elevation"):
    """Shallowest and deepest level shared by the sections."""
    tops, bots = [], []
    for ln in survey.lines:
        lm = models.get(ln.name)
        if lm is None:
            continue
        if mode == "elevation":
            tops.append(float(np.max(-lm.mesh.znode[0])))
            bots.append(float(np.min(-lm.mesh.znode[-1])))
        else:
            tops.append(0.0)
            bots.append(float(lm.mesh.depths[-1]))
    if not tops:
        return 0.0, -1000.0
    if mode == "elevation":
        return max(tops), min(bots)
    return 0.0, max(bots)
