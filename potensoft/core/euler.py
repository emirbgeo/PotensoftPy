"""3D Euler deconvolution (euler_decon.m).

Solves Reid et al. (1990) in moving windows:

    (x - x0) dT/dx + (y - y0) dT/dy + (z - z0) dT/dz = N (B - T)

for the source position (x0, y0, z0) and background B, by least squares in
each ``window`` x ``window`` block.  Derivatives: central differences for
x and y, FFT for z (positive down) on the correct wavenumber grid.

Changes against the MATLAB routine (docs/BUG_REPORT.md):
* the background term B is estimated (it was omitted);
* dy used the x spacing (dy = xin(2) - xin(1));
* the "Mode 0|1" popup was off by one, so choosing 0 switched on the
  vertical-derivative mode; ``use_vertical_derivative`` is explicit here;
* solutions are kept only within the window footprint (plus a margin) and
  can be filtered by their depth uncertainty.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fft import DEFAULT_PADDING, Padding
from .grid import Grid
from .transforms import derivative_x, derivative_y, derivative_z


@dataclass
class EulerSolutions:
    x: np.ndarray
    y: np.ndarray
    depth: np.ndarray
    background: np.ndarray
    depth_std: np.ndarray
    window_x: np.ndarray
    window_y: np.ndarray
    structural_index: float

    def __len__(self):
        return len(self.x)

    def as_array(self):
        return np.column_stack([self.x, self.y, self.depth, self.background, self.depth_std,
                                self.window_x, self.window_y])


def euler_deconvolution(grid: Grid, structural_index: float = 1.0, window: int = 10,
                        max_depth: float = np.inf, use_vertical_derivative: bool = False,
                        step: int = 1, max_depth_uncertainty: float = 15.0,
                        margin: float = 0.5, observation_height: float = 0.0,
                        padding: Padding = DEFAULT_PADDING) -> EulerSolutions:
    """Run windowed 3D Euler deconvolution.

    ``max_depth_uncertainty`` is in percent of the depth (solutions with a
    larger standard error are rejected; use ``np.inf`` to keep all).
    ``margin`` keeps solutions whose horizontal position lies within the
    window extended by this fraction of its size.
    """
    if window < 3:
        raise ValueError("window must be at least 3 nodes")
    data = grid
    N = float(structural_index)
    if use_vertical_derivative:
        data = derivative_z(grid, 1, False, padding)
        N += 1.0
    T = data.z
    gx = derivative_x(data, 1, "fd").z
    gy = derivative_y(data, 1, "fd").z
    gz = derivative_z(data, 1, False, padding).z
    X, Y = grid.meshgrid()
    Z = np.full_like(X, -observation_height)
    ny, nx = T.shape
    w = int(window)
    xs, ys, zs, bs, ss, wx, wy = [], [], [], [], [], [], []
    for i0 in range(0, ny - w + 1, max(1, int(step))):
        for j0 in range(0, nx - w + 1, max(1, int(step))):
            sl = (slice(i0, i0 + w), slice(j0, j0 + w))
            t, dxw, dyw, dzw = T[sl].ravel(), gx[sl].ravel(), gy[sl].ravel(), gz[sl].ravel()
            ok = np.isfinite(t) & np.isfinite(dxw) & np.isfinite(dyw) & np.isfinite(dzw)
            if ok.sum() < 5:
                continue
            xw, yw, zw = X[sl].ravel()[ok], Y[sl].ravel()[ok], Z[sl].ravel()[ok]
            A = np.column_stack([dxw[ok], dyw[ok], dzw[ok], np.full(ok.sum(), N)])
            b = xw * dxw[ok] + yw * dyw[ok] + zw * dzw[ok] + N * t[ok]
            sol, res, rank, sv = np.linalg.lstsq(A, b, rcond=None)
            if rank < 4:
                continue
            x0, y0, z0, B = sol
            dof = max(len(b) - 4, 1)
            r = b - A @ sol
            s2 = (r @ r) / dof
            try:
                cov = s2 * np.linalg.inv(A.T @ A)
                zstd = float(np.sqrt(max(cov[2, 2], 0.0)))
            except np.linalg.LinAlgError:
                continue
            depth = z0
            if not (0 < depth <= max_depth):
                continue
            if np.isfinite(max_depth_uncertainty) and depth > 0:
                if 100.0 * zstd / depth > max_depth_uncertainty:
                    continue
            cx, cy = xw.mean(), yw.mean()
            half_x = (w - 1) * grid.dx * (0.5 + margin)
            half_y = (w - 1) * grid.dy * (0.5 + margin)
            if abs(x0 - cx) > half_x or abs(y0 - cy) > half_y:
                continue
            if not (grid.xmin <= x0 <= grid.xmax and grid.ymin <= y0 <= grid.ymax):
                continue
            xs.append(x0); ys.append(y0); zs.append(depth); bs.append(B); ss.append(zstd)
            wx.append(cx); wy.append(cy)
    arr = lambda v: np.asarray(v, dtype=float)
    return EulerSolutions(arr(xs), arr(ys), arr(zs), arr(bs), arr(ss), arr(wx), arr(wy), N)


def save_solutions(path: str, sol: EulerSolutions):
    header = "x y depth background depth_std window_x window_y"
    np.savetxt(path, sol.as_array(), header=header, comments="# ", fmt="%.6f")
