"""Grid utilities (Potensoft menu "Grid").

MATLAB counterparts: math_grid.m (Math Expression), smooth_grid.m (Smooth),
transform_grid.m (Transform), extract_grid.m (Extract Grid), Grid_info.m.
"""
from __future__ import annotations

import ast
import operator
from typing import Dict, Optional

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .grid import Grid

# ============================================================================ math expression
_FUNCS = {
    "sqrt": np.sqrt, "abs": np.abs, "exp": np.exp, "log": np.log, "log10": np.log10,
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "arcsin": np.arcsin, "arccos": np.arccos,
    "arctan": np.arctan, "atan": np.arctan, "asin": np.arcsin, "acos": np.arccos,
    "arctan2": np.arctan2, "atan2": np.arctan2, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "hypot": np.hypot, "minimum": np.minimum, "maximum": np.maximum, "where": np.where,
    "floor": np.floor, "ceil": np.ceil, "round": np.round, "sign": np.sign, "isnan": np.isnan,
    "nan_to_num": np.nan_to_num, "deg2rad": np.deg2rad, "rad2deg": np.rad2deg,
    "mean": np.nanmean, "std": np.nanstd, "min": np.nanmin, "max": np.nanmax, "median": np.nanmedian,
}
_CONSTS = {"pi": np.pi, "e": np.e, "nan": np.nan}
_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}
_UNOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_CMPOPS = {ast.Gt: operator.gt, ast.Lt: operator.lt, ast.GtE: operator.ge, ast.LtE: operator.le,
           ast.Eq: operator.eq, ast.NotEq: operator.ne}


def _normalise_expression(expr: str) -> str:
    """Accept MATLAB style input such as 'C = A .* B;'."""
    s = expr.strip().rstrip(";").strip()
    if "=" in s and not any(op in s for op in ("==", ">=", "<=", "!=")):
        s = s.split("=", 1)[1].strip()
    return s.replace(".*", "*").replace("./", "/").replace(".^", "**").replace("^", "**")


def evaluate_expression(expr: str, variables: Dict[str, np.ndarray]) -> np.ndarray:
    """Safely evaluate an arithmetic expression on grid arrays (no Python eval).

    Variables are the grid letters (A, B, ...), plus X and Y if provided.
    Supported: + - * / ** % //, comparisons, unary minus, numbers, pi, e and the
    functions listed in ``_FUNCS``.
    """
    tree = ast.parse(_normalise_expression(expr), mode="eval")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in variables:
                return variables[node.id]
            if node.id in _CONSTS:
                return _CONSTS[node.id]
            raise NameError(f"unknown name {node.id!r}")
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNOPS:
            return _UNOPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMPOPS:
            return _CMPOPS[type(node.ops[0])](ev(node.left), ev(node.comparators[0])).astype(float)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            if node.keywords:
                raise ValueError("keyword arguments are not allowed")
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError(f"unsupported expression element: {ast.dump(node)[:60]}")

    with np.errstate(all="ignore"):
        return np.asarray(ev(tree), dtype=float)


def grid_math(expr: str, grids: Dict[str, Grid], name: str = "C") -> Grid:
    """Create a new grid from an expression of one or more same-size grids."""
    if not grids:
        raise ValueError("at least one grid is required")
    first = next(iter(grids.values()))
    for k, g in grids.items():
        if g.shape != first.shape:
            raise ValueError("Error: All grids must be same size !!!")
    variables = {k: g.z for k, g in grids.items()}
    X, Y = first.meshgrid()
    variables.setdefault("X", X)
    variables.setdefault("Y", Y)
    out = evaluate_expression(expr, variables)
    out = np.broadcast_to(out, first.shape).astype(float)
    return first.copy(z=out, name=name)


# ============================================================================ resample / smooth
INTERP_METHODS = ("nearest", "linear", "cubic", "quintic")


def refine_grid(grid: Grid, levels: int = 1, method: str = "linear") -> Grid:
    """Insert 2^levels - 1 nodes between existing nodes (MATLAB interp2(Z, k, method))."""
    if levels < 0:
        raise ValueError("levels must be >= 0")
    if levels == 0:
        return grid.copy()
    nx = (grid.nx - 1) * 2 ** levels + 1
    ny = (grid.ny - 1) * 2 ** levels + 1
    return resample_grid(grid, nx, ny, method)


def resample_grid(grid: Grid, nx: int, ny: int, method: str = "linear",
                  xmin: Optional[float] = None, xmax: Optional[float] = None,
                  ymin: Optional[float] = None, ymax: Optional[float] = None) -> Grid:
    """Interpolate the grid to a new node count and/or extent."""
    m = {"spline": "cubic"}.get(method, method)
    if m not in INTERP_METHODS:
        raise ValueError(f"method must be one of {INTERP_METHODS}")
    x0 = grid.xmin if xmin is None else xmin
    x1 = grid.xmax if xmax is None else xmax
    y0 = grid.ymin if ymin is None else ymin
    y1 = grid.ymax if ymax is None else ymax
    xi = np.linspace(x0, x1, int(nx))
    yi = np.linspace(y0, y1, int(ny))
    z = grid.z
    need = {"cubic": 4, "quintic": 6}.get(m, 2)
    if m in ("cubic", "quintic") and (np.isnan(z).any() or min(grid.shape) < need):
        m = "linear"
    f = RegularGridInterpolator((grid.y, grid.x), z, method=m, bounds_error=False, fill_value=np.nan)
    Yi, Xi = np.meshgrid(yi, xi, indexing="ij")
    out = f(np.column_stack([Yi.ravel(), Xi.ravel()])).reshape(len(yi), len(xi))
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    return Grid(out, x0, x1, y0, y1, name=f"{base}_resampled", units=grid.units)


def smooth_grid(grid: Grid, size: int = 3, method: str = "gaussian") -> Grid:
    """Simple smoothing ('gaussian' sigma = size/3, or 'mean'/'median' window of ``size``)."""
    from scipy import ndimage
    from .fft import fill_blanks

    z, mask = fill_blanks(grid.z)
    if method == "gaussian":
        out = ndimage.gaussian_filter(z, sigma=max(size / 3.0, 0.3), mode="nearest")
    elif method == "mean":
        out = ndimage.uniform_filter(z, size=size, mode="nearest")
    elif method == "median":
        out = ndimage.median_filter(z, size=size, mode="nearest")
    else:
        raise ValueError("method must be gaussian, mean or median")
    if mask.any():
        out[mask] = np.nan
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    return grid.copy(z=out, name=f"{base}_smooth")


# ============================================================================ transform
def transform_grid(grid: Grid, operation: str = "rotate", angle: int = 90) -> Grid:
    """Rotate by 90/180/270 degrees (counter-clockwise, as MATLAB rot90) or flip X / Y.

    The MATLAB version flipped/rotated the values but kept the original x/y
    vectors swapped incorrectly for 180 degree rotations; here the extent is
    rotated with the data about the grid centre.
    """
    z = grid.z
    xc = 0.5 * (grid.xmin + grid.xmax)
    yc = 0.5 * (grid.ymin + grid.ymax)
    w, h = grid.xmax - grid.xmin, grid.ymax - grid.ymin
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    if operation == "rotate":
        k = {90: 1, 180: 2, 270: 3}.get(int(angle))
        if k is None:
            raise ValueError("angle must be 90, 180 or 270")
        # rows are stored south to north, so a map-view CCW rotation is rot90 with k negated on flipped rows
        zz = np.flipud(np.rot90(np.flipud(z), k))
        if k % 2:
            ext = (xc - h / 2, xc + h / 2, yc - w / 2, yc + w / 2)
        else:
            ext = grid.extent
        return Grid(zz, *ext, name=f"{base}_rot{angle}", units=grid.units)
    if operation == "flipx":
        return grid.copy(z=np.fliplr(z), name=f"{base}_flipx")
    if operation == "flipy":
        return grid.copy(z=np.flipud(z), name=f"{base}_flipy")
    raise ValueError("operation must be rotate, flipx or flipy")


def extract_grid(grid: Grid, xmin: float, xmax: float, ymin: float, ymax: float) -> Grid:
    """Subset of the nodes inside the rectangle (extract_grid.m).

    Coordinates are snapped to existing nodes and written exactly (MATLAB wrote
    the header with %i, which rounded non-integer coordinates).
    """
    x, y = grid.x, grid.y
    ix = np.where((x >= min(xmin, xmax) - 1e-9 * abs(grid.dx)) & (x <= max(xmin, xmax) + 1e-9 * abs(grid.dx)))[0]
    iy = np.where((y >= min(ymin, ymax) - 1e-9 * abs(grid.dy)) & (y <= max(ymin, ymax) + 1e-9 * abs(grid.dy)))[0]
    if ix.size < 2 or iy.size < 2:
        raise ValueError("the selection must contain at least 2 x 2 nodes")
    z = grid.z[iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1]
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    return Grid(z, x[ix[0]], x[ix[-1]], y[iy[0]], y[iy[-1]], name=f"{base}_extract", units=grid.units)


def set_extent(grid: Grid, xmin: float, xmax: float, ymin: float, ymax: float) -> Grid:
    """Change the coordinates of a grid without touching its values."""
    return Grid(grid.z.copy(), xmin, xmax, ymin, ymax, name=grid.name, units=grid.units, meta=dict(grid.meta))


def grid_info(grid: Grid) -> dict:
    return grid.stats()


# ============================================================================ edge band
def data_boundary_distance(valid: np.ndarray, include_border: bool = True,
                           include_blanks: bool = True) -> np.ndarray:
    """Chessboard distance (in cells) of every valid node to the data boundary.

    The boundary is the grid border (``include_border``) and/or the blank
    nodes (``include_blanks``).  The outermost valid nodes get 0.
    """
    from scipy import ndimage
    valid = np.asarray(valid, bool)
    obstacle = np.zeros(valid.shape, bool)
    if include_blanks:
        obstacle |= ~valid
    if include_border:
        obstacle = np.pad(obstacle, 1, constant_values=True)
    else:
        obstacle = np.pad(obstacle, 1, mode="edge")
    if not obstacle.any():
        return np.full(valid.shape, np.inf)
    d = ndimage.distance_transform_cdt(~obstacle, metric="chessboard").astype(float)[1:-1, 1:-1] - 1.0
    d[~valid] = -1.0
    return d


def blank_edge_band(grid: Grid, cells: int = 2, include_border: bool = True,
                    include_blanks: bool = True) -> Grid:
    """Blank every node within ``cells`` nodes of the data boundary.

    Derivatives and other FFT products are least reliable there, because the
    field just outside the data is unknown and has to be extrapolated; see
    docs/EDGE_EFFECTS.md for measured error levels.  ``cells`` = 0 returns a copy.
    """
    cells = int(cells)
    z = grid.z.copy()
    if cells > 0:
        valid = np.isfinite(z)
        d = data_boundary_distance(valid, include_border, include_blanks)
        z[valid & (d < cells)] = np.nan
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    return grid.copy(z=z, name=f"{base}_trim{cells}")


def resample_to_spacing(grid: Grid, dx: float, dy: Optional[float] = None, method: str = "linear") -> Grid:
    """Interpolate to a new node spacing over the same origin.

    The new nodes start at (xmin, ymin) and stop at the last node that does not
    pass xmax, ymax.
    """
    dy = dx if dy is None else dy
    if dx <= 0 or dy <= 0:
        raise ValueError("spacing must be > 0")
    nx = int(np.floor((grid.xmax - grid.xmin) / dx + 1e-9)) + 1
    ny = int(np.floor((grid.ymax - grid.ymin) / dy + 1e-9)) + 1
    if nx < 2 or ny < 2:
        raise ValueError("the spacing is larger than the grid")
    out = resample_grid(grid, nx, ny, method, grid.xmin, grid.xmin + (nx - 1) * dx,
                        grid.ymin, grid.ymin + (ny - 1) * dy)
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    out.name = f"{base}_dx{dx:g}"
    return out


def extend_grid(grid: Grid, padding=None) -> Grid:
    """Write the grid as the FFT tools see it after padding.

    Blanks are filled first; the data mean is added back to the padding, and the
    coordinates are extended with the same spacing.
    """
    from .fft import DEFAULT_PADDING, pad_array
    from .inpaint import fill as _fill
    padding = padding or DEFAULT_PADDING
    filled, _ = _fill(grid.z, padding.blank_fill)
    mean = float(filled.mean())
    padded, (r0, c0) = pad_array(filled - mean, padding)
    ny, nx = padded.shape
    x0 = grid.xmin - c0 * grid.dx
    y0 = grid.ymin - r0 * grid.dy
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    return Grid(padded + mean, x0, x0 + (nx - 1) * grid.dx, y0, y0 + (ny - 1) * grid.dy,
                name=f"{base}_extended", units=grid.units)
