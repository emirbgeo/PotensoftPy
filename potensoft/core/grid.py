"""Regular 2D grid container used throughout PotensoftPy.

Convention (same as Surfer grids, which Potensoft used):

* ``z`` has shape ``(ny, nx)``.
* Row index increases with **y (northing)**, from ``ymin`` (row 0) to ``ymax``.
* Column index increases with **x (easting)**, from ``xmin`` (column 0) to ``xmax``.
* Blanked / dummy nodes are stored as ``NaN``.

Magnetic direction cosines in this package always use
north = +y (axis 0), east = +x (axis 1), down = +z.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np


@dataclass
class Grid:
    """A regularly spaced 2D grid of values."""

    z: np.ndarray
    xmin: float = 0.0
    xmax: float = 1.0
    ymin: float = 0.0
    ymax: float = 1.0
    name: str = ""
    units: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.z = np.asarray(self.z, dtype=float)
        if self.z.ndim != 2:
            raise ValueError("Grid data must be a 2D array")
        if self.z.shape[0] < 2 or self.z.shape[1] < 2:
            raise ValueError("Grid must have at least 2 rows and 2 columns")
        self.xmin, self.xmax = float(self.xmin), float(self.xmax)
        self.ymin, self.ymax = float(self.ymin), float(self.ymax)
        if not (self.xmax > self.xmin and self.ymax > self.ymin):
            raise ValueError("Grid limits must satisfy xmax > xmin and ymax > ymin")

    # ------------------------------------------------------------------ geometry
    @property
    def ny(self) -> int:
        return self.z.shape[0]

    @property
    def nx(self) -> int:
        return self.z.shape[1]

    @property
    def shape(self):
        return self.z.shape

    @property
    def dx(self) -> float:
        return (self.xmax - self.xmin) / (self.nx - 1)

    @property
    def dy(self) -> float:
        return (self.ymax - self.ymin) / (self.ny - 1)

    @property
    def x(self) -> np.ndarray:
        return self.xmin + self.dx * np.arange(self.nx)

    @property
    def y(self) -> np.ndarray:
        return self.ymin + self.dy * np.arange(self.ny)

    def meshgrid(self):
        """Return (X, Y) coordinate arrays of shape (ny, nx)."""
        return np.meshgrid(self.x, self.y)

    @property
    def extent(self):
        """(xmin, xmax, ymin, ymax) for matplotlib ``imshow``."""
        return (self.xmin, self.xmax, self.ymin, self.ymax)

    # ------------------------------------------------------------------ data
    @property
    def has_blanks(self) -> bool:
        return bool(np.isnan(self.z).any())

    @property
    def zmin(self) -> float:
        return float(np.nanmin(self.z)) if np.isfinite(self.z).any() else float("nan")

    @property
    def zmax(self) -> float:
        return float(np.nanmax(self.z)) if np.isfinite(self.z).any() else float("nan")

    def stats(self) -> dict:
        """Summary statistics (the information shown by Potensoft's Grid Info)."""
        v = self.z[np.isfinite(self.z)]
        return {
            "name": self.name,
            "nx": self.nx,
            "ny": self.ny,
            "xmin": self.xmin,
            "xmax": self.xmax,
            "ymin": self.ymin,
            "ymax": self.ymax,
            "dx": self.dx,
            "dy": self.dy,
            "zmin": float(v.min()) if v.size else float("nan"),
            "zmax": float(v.max()) if v.size else float("nan"),
            "mean": float(v.mean()) if v.size else float("nan"),
            "std": float(v.std(ddof=1)) if v.size > 1 else float("nan"),
            "median": float(np.median(v)) if v.size else float("nan"),
            "blanked": int(np.isnan(self.z).sum()),
        }

    def copy(self, z: Optional[np.ndarray] = None, name: Optional[str] = None, **changes) -> "Grid":
        """Copy the grid, optionally replacing its data and/or other fields."""
        newz = np.array(self.z if z is None else z, dtype=float, copy=True)
        kw = dict(z=newz, meta=dict(self.meta))
        if name is not None:
            kw["name"] = name
        kw.update(changes)
        return replace(self, **kw)

    def same_geometry(self, other: "Grid", rtol: float = 1e-9) -> bool:
        if self.shape != other.shape:
            return False
        a = np.array([self.xmin, self.xmax, self.ymin, self.ymax])
        b = np.array([other.xmin, other.xmax, other.ymin, other.ymax])
        scale = max(np.abs(a).max(), np.abs(b).max(), 1.0)
        return bool(np.all(np.abs(a - b) <= rtol * scale))

    def value_at(self, x, y):
        """Bilinear interpolation of the grid at points (x, y). NaN outside."""
        from scipy.interpolate import RegularGridInterpolator

        f = RegularGridInterpolator((self.y, self.x), self.z, method="linear",
                                    bounds_error=False, fill_value=np.nan)
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        pts = np.column_stack([y.ravel(), x.ravel()])
        return f(pts).reshape(x.shape)

    @classmethod
    def from_function(cls, func, xmin, xmax, ymin, ymax, nx, ny, **kw) -> "Grid":
        """Build a grid by evaluating ``func(X, Y)`` on the nodes."""
        x = np.linspace(xmin, xmax, nx)
        y = np.linspace(ymin, ymax, ny)
        X, Y = np.meshgrid(x, y)
        return cls(func(X, Y), xmin, xmax, ymin, ymax, **kw)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (f"Grid(name={self.name!r}, shape={self.shape}, x=[{self.xmin:g}, {self.xmax:g}], "
                f"y=[{self.ymin:g}, {self.ymax:g}], z=[{self.zmin:g}, {self.zmax:g}])")
