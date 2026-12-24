"""Edge detection tools (Potensoft menu "Edge Detection Tools").

MATLAB counterparts: hor_grad.m, as.m, tilt.m, tilt_der.m, theta.m, hta.m.

All tools optionally remove a first-order trend first (the MATLAB "Remove
Trend" checkbox) and use central differences for the horizontal derivatives
(as Potensoft) and the FFT for the vertical derivative (now on a correct
wavenumber grid).  Each function returns a dict with the result and the
derivative grids that Potensoft could save ("Save dx dy dz Grids").
"""
from __future__ import annotations

import numpy as np

from .fft import DEFAULT_PADDING, Padding
from .grid import Grid
from .transforms import derivative_x, derivative_y, derivative_z
from .trend import remove_trend


def _prepare(grid: Grid, detrend: bool) -> Grid:
    return remove_trend(grid, 1)[0] if detrend else grid


def _derivs(grid: Grid, detrend: bool, padding: Padding, need_z: bool = True, hmethod: str = "fd"):
    g = _prepare(grid, detrend)
    gx = derivative_x(g, 1, hmethod, False, padding)
    gy = derivative_y(g, 1, hmethod, False, padding)
    gz = derivative_z(g, 1, False, padding) if need_z else None
    return g, gx, gy, gz


def _named(grid: Grid, z, suffix):
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    return grid.copy(z=z, name=f"{base}_{suffix}")


def horizontal_gradient_magnitude(grid: Grid, detrend: bool = False, padding: Padding = DEFAULT_PADDING,
                                  hmethod: str = "fd") -> dict:
    """Total horizontal gradient sqrt(dx^2 + dy^2)."""
    g, gx, gy, _ = _derivs(grid, detrend, padding, need_z=False, hmethod=hmethod)
    out = np.hypot(gx.z, gy.z)
    return {"result": _named(grid, out, "hgm"), "dx": gx, "dy": gy}


def analytic_signal(grid: Grid, detrend: bool = False, padding: Padding = DEFAULT_PADDING,
                    hmethod: str = "fd") -> dict:
    """3D analytic signal amplitude sqrt(dx^2 + dy^2 + dz^2) (Roest et al., 1992)."""
    g, gx, gy, gz = _derivs(grid, detrend, padding, hmethod=hmethod)
    out = np.sqrt(gx.z ** 2 + gy.z ** 2 + gz.z ** 2)
    return {"result": _named(grid, out, "as"), "dx": gx, "dy": gy, "dz": gz}


def tilt_angle(grid: Grid, detrend: bool = False, degrees: bool = False,
               padding: Padding = DEFAULT_PADDING, hmethod: str = "fd") -> dict:
    """Tilt angle atan(dz / |grad_h|) (Miller and Singh, 1994). Radians unless ``degrees``."""
    g, gx, gy, gz = _derivs(grid, detrend, padding, hmethod=hmethod)
    out = np.arctan2(gz.z, np.hypot(gx.z, gy.z))   # same as atan(dz/h) since h >= 0, but safe at h = 0
    if degrees:
        out = np.degrees(out)
    return {"result": _named(grid, out, "tilt"), "dx": gx, "dy": gy, "dz": gz}


def tilt_derivative(grid: Grid, detrend: bool = False, padding: Padding = DEFAULT_PADDING,
                    hmethod: str = "fd") -> dict:
    """Total horizontal gradient of the tilt angle (Verduzco et al., 2004)."""
    t = tilt_angle(grid, detrend, False, padding, hmethod)
    tz = t["result"]
    tx = np.gradient(tz.z, grid.dx, axis=1)
    ty = np.gradient(tz.z, grid.dy, axis=0)
    out = np.hypot(tx, ty)
    return {"result": _named(grid, out, "tilt_thdr"), "dx": t["dx"], "dy": t["dy"], "dz": t["dz"],
            "tilt": tz}


def theta_map(grid: Grid, detrend: bool = False, padding: Padding = DEFAULT_PADDING,
              hmethod: str = "fd") -> dict:
    """Theta map cos(theta) = |grad_h| / AS (Wijns et al., 2005)."""
    g, gx, gy, gz = _derivs(grid, detrend, padding, hmethod=hmethod)
    h = np.hypot(gx.z, gy.z)
    a = np.sqrt(h ** 2 + gz.z ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(a > 0, h / a, 0.0)
    return {"result": _named(grid, out, "theta"), "dx": gx, "dy": gy, "dz": gz}


def hyperbolic_tilt_angle(grid: Grid, detrend: bool = False, padding: Padding = DEFAULT_PADDING,
                          hmethod: str = "fd") -> dict:
    """Hyperbolic tilt angle real(atanh(dz / |grad_h|)) (Cooper, 2009)."""
    g, gx, gy, gz = _derivs(grid, detrend, padding, hmethod=hmethod)
    h = np.hypot(gx.z, gy.z)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(h > 0, gz.z / h, np.sign(gz.z) * np.inf)
        out = np.real(np.arctanh(ratio.astype(complex)))
    out = np.where(np.isfinite(out), out, 0.0)
    return {"result": _named(grid, out, "hta"), "dx": gx, "dy": gy, "dz": gz}


EDGE_TOOLS = {
    "hgm": ("Horizontal Gradient Magnitude", horizontal_gradient_magnitude),
    "as": ("Analytic Signal", analytic_signal),
    "tilt": ("Tilt Angle", tilt_angle),
    "tilt_der": ("Tilt Derivative", tilt_derivative),
    "theta": ("Theta Map", theta_map),
    "hta": ("Hyperbolic Tangent", hyperbolic_tilt_angle),
}
