"""Profiles (cross-sections) through grids: grid_profile.m, multi_grid_profile.m,
open_profile.m, plot_xy.m, and the distance/azimuth tool gdist.m.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from .grid import Grid


@dataclass
class Profile:
    """Samples along a polyline: map coordinates, distance and one or more value series."""

    x: np.ndarray
    y: np.ndarray
    values: dict = field(default_factory=dict)   # name -> array
    name: str = "profile"

    @property
    def distance(self) -> np.ndarray:
        d = np.hypot(np.diff(self.x), np.diff(self.y))
        return np.concatenate([[0.0], np.cumsum(d)])

    def __len__(self):
        return len(self.x)


def polyline_points(vertices: Sequence, spacing: Optional[float] = None, npoints: Optional[int] = None):
    """Densify a polyline given as [(x0, y0), (x1, y1), ...]."""
    v = np.asarray(vertices, dtype=float)
    if v.ndim != 2 or v.shape[0] < 2 or v.shape[1] != 2:
        raise ValueError("a profile needs at least two (x, y) vertices")
    seg = np.hypot(np.diff(v[:, 0]), np.diff(v[:, 1]))
    total = seg.sum()
    if total <= 0:
        raise ValueError("profile has zero length")
    if npoints is None:
        if spacing is None or spacing <= 0:
            raise ValueError("give spacing or npoints")
        npoints = max(int(np.floor(total / spacing)) + 1, 2)
    s = np.linspace(0, total, int(npoints))
    cum = np.concatenate([[0], np.cumsum(seg)])
    x = np.interp(s, cum, v[:, 0])
    y = np.interp(s, cum, v[:, 1])
    return x, y


def sample_profile(grids: Sequence[Grid], vertices, spacing: Optional[float] = None,
                   npoints: Optional[int] = None, name: str = "profile") -> Profile:
    """Sample one or several grids (up to any number; Potensoft allowed six) along a polyline.

    The default spacing is the smallest grid spacing, like MATLAB ``improfile``.
    """
    if not grids:
        raise ValueError("no grids given")
    if spacing is None and npoints is None:
        spacing = min(min(g.dx, g.dy) for g in grids)
    x, y = polyline_points(vertices, spacing, npoints)
    vals = {}
    for i, g in enumerate(grids):
        key = g.name or f"grid{i + 1}"
        while key in vals:
            key += "_"
        vals[key] = g.value_at(x, y)
    return Profile(x, y, vals, name)


def distance_azimuth(p1, p2):
    """Distance and azimuth (degrees clockwise from north, 0..360) from p1 to p2 (gdist.m)."""
    dxe = p2[0] - p1[0]
    dyn = p2[1] - p1[1]
    dist = float(np.hypot(dxe, dyn))
    az = float(np.degrees(np.arctan2(dxe, dyn)) % 360.0)
    return dist, az
