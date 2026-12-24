"""Digitising points from a map image (Grid > Digitize Map Image).

The edges of a scanned map are rarely its limits: the frame sits inside a white
margin and the scan may be slightly rotated.  The image is tied to map
coordinates either by its corner limits or by three or more control points
clicked on the image (an affine fit, which absorbs margins, rotation and
different x and y scales), and the fit residual is reported.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


class AffineCalibration:
    """Map (X, Y) = A [col, row, 1] from pixel coordinates."""

    def __init__(self, matrix: np.ndarray, rms: float = 0.0):
        self.matrix = np.asarray(matrix, dtype=float)      # 2 x 3
        self.rms = float(rms)

    @classmethod
    def from_extent(cls, width: int, height: int, xmin: float, xmax: float, ymin: float, ymax: float):
        """Image edges = map limits.

        Pixel coordinates as matplotlib shows an image: pixel centres at
        integers, so the outer edges are at -0.5 and width - 0.5; row 0 is the top.
        """
        if width < 1 or height < 1 or xmax <= xmin or ymax <= ymin:
            raise ValueError("invalid image size or map limits")
        sx = (xmax - xmin) / width
        sy = (ymax - ymin) / height
        m = np.array([[sx, 0.0, xmin + 0.5 * sx], [0.0, -sy, ymax - 0.5 * sy]])
        return cls(m, 0.0)

    @classmethod
    def from_points(cls, pixels: Sequence, coords: Sequence):
        """Least squares affine fit through three or more control points."""
        p = np.asarray(pixels, dtype=float)
        c = np.asarray(coords, dtype=float)
        if p.shape != c.shape or p.ndim != 2 or p.shape[1] != 2:
            raise ValueError("give the same number of pixel and map points, as (x, y) pairs")
        if len(p) < 3:
            raise ValueError("at least three control points are needed")
        A = np.column_stack([p, np.ones(len(p))])
        if np.linalg.matrix_rank(A) < 3:
            raise ValueError("the control points lie on a line: choose points that span the map")
        m, *_ = np.linalg.lstsq(A, c, rcond=None)
        resid = A @ m - c
        rms = float(np.sqrt(np.mean(np.sum(resid ** 2, axis=1)))) if len(p) > 3 else 0.0
        return cls(m.T, rms)

    def to_map(self, col, row):
        col = np.asarray(col, dtype=float)
        row = np.asarray(row, dtype=float)
        x = self.matrix[0, 0] * col + self.matrix[0, 1] * row + self.matrix[0, 2]
        y = self.matrix[1, 0] * col + self.matrix[1, 1] * row + self.matrix[1, 2]
        return x, y

    def to_pixel(self, x, y):
        M = np.vstack([self.matrix, [0, 0, 1]])
        inv = np.linalg.inv(M)
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        return inv[0, 0] * x + inv[0, 1] * y + inv[0, 2], inv[1, 0] * x + inv[1, 1] * y + inv[1, 2]


def write_points(path: str, x, y, value) -> None:
    """Write digitised points as CSV with a header x,y,value."""
    arr = np.column_stack([np.asarray(x, float), np.asarray(y, float), np.asarray(value, float)])
    np.savetxt(path, arr, delimiter=",", header="x,y,value", comments="", fmt="%.10g")
