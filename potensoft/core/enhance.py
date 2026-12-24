"""Edge enhancement, depth-related attributes and image edge detectors.

Each tool follows the published definition named in its docstring:

* derivatives use PotensoftPy's wavenumber grid and padding, with the zero
  wavenumber of every derivative set to 0;
* the balanced horizontal derivative is atan(THDR / |dz|) (Cooper and Cowan,
  2006), the normalised standard deviation as in Cooper and Cowan (2008);
* the profile curvature uses p = dx^2 + dy^2 (Roberts, 2001);
* Maxspot positions (Blakely and Simpson, 1986) use the real grid spacing in
  every direction;
* the 2-D Hilbert (Riesz) transforms (Nabighian, 1984) use the full wavenumber
  grid.

docs/ADDED_TOOLS.md has the equations, the tests and the references.

Conventions as everywhere in PotensoftPy: x east, y north, z positive down.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import ndimage

from .fft import DEFAULT_PADDING, Padding, apply_filter
from .grid import Grid
from .trend import remove_trend


def _named(grid: Grid, z, suffix):
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    return grid.copy(z=z, name=f"{base}_{suffix}")


def _prepare(grid: Grid, detrend: bool) -> Grid:
    return remove_trend(grid, 1)[0] if detrend else grid


def _fft(grid: Grid, H, padding: Padding):
    return apply_filter(grid.z, grid.dx, grid.dy, H, padding, keep_mean=False)


def _gradients(grid: Grid, padding: Padding, hmethod: str = "fd"):
    """(fx, fy, fz) with fz by FFT; fx, fy by central differences or FFT."""
    if hmethod == "fft":
        fx = _fft(grid, lambda KX, KY, K: 1j * KX, padding)
        fy = _fft(grid, lambda KX, KY, K: 1j * KY, padding)
    else:
        fx = np.gradient(grid.z, grid.dx, axis=1)
        fy = np.gradient(grid.z, grid.dy, axis=0)
    fz = _fft(grid, lambda KX, KY, K: K, padding)
    return fx, fy, fz


# ============================================================================ Riesz (2-D Hilbert) transforms
def hilbert_transforms(grid: Grid, padding: Padding = DEFAULT_PADDING, detrend: bool = False):
    """Generalised Hilbert transforms (Nabighian, 1984) Hx, Hy of a grid.

    Multipliers -i kx / |k| and -i ky / |k| (the sign of MATLAB's ``hilbert``
    along each axis).  With this sign the vertical derivative is
    Hx(d/dx) + Hy(d/dy).
    """
    g = _prepare(grid, detrend)
    with np.errstate(divide="ignore", invalid="ignore"):
        hx = _fft(g, lambda KX, KY, K: np.where(K > 0, -1j * KX / K, 0.0), padding)
        hy = _fft(g, lambda KX, KY, K: np.where(K > 0, -1j * KY / K, 0.0), padding)
    return _named(grid, hx, "hilbert_x"), _named(grid, hy, "hilbert_y")


def hilbert_profile(values: np.ndarray) -> np.ndarray:
    """1-D Hilbert transform (imaginary part of MATLAB's ``hilbert``)."""
    from scipy.signal import hilbert
    return np.imag(hilbert(np.asarray(values, dtype=float)))


def _balanced(z: np.ndarray, dx: float, dy: float, padding: Padding) -> np.ndarray:
    """z / sqrt(z^2 + Hx(z)^2 + Hy(z)^2): normalisation by the local (monogenic) amplitude."""
    with np.errstate(divide="ignore", invalid="ignore"):
        hx = apply_filter(z, dx, dy, lambda KX, KY, K: np.where(K > 0, -1j * KX / K, 0.0), padding, keep_mean=False)
        hy = apply_filter(z, dx, dy, lambda KX, KY, K: np.where(K > 0, -1j * KY / K, 0.0), padding, keep_mean=False)
        a = np.sqrt(z ** 2 + hx ** 2 + hy ** 2)
        return np.where(a > 0, z / a, 0.0)


# ============================================================================ depth-related attributes
def local_wavenumber(grid: Grid, padding: Padding = DEFAULT_PADDING, detrend: bool = False,
                     hmethod: str = "fd") -> dict:
    """Generalised local wavenumber (Smith et al., 1998):

    k = (f_xz f_x + f_yz f_y + f_zz f_z) / (f_x^2 + f_y^2 + f_z^2), in radians per length unit.
    Its maxima lie over contacts, with depth about 1 / k_max for a contact.
    """
    g = _prepare(grid, detrend)
    fx, fy, fz = _gradients(g, padding, hmethod)
    fzz = _fft(g, lambda KX, KY, K: K ** 2, padding)
    if hmethod == "fft":
        fxz = _fft(g, lambda KX, KY, K: 1j * KX * K, padding)
        fyz = _fft(g, lambda KX, KY, K: 1j * KY * K, padding)
    else:
        fxz = np.gradient(fz, grid.dx, axis=1)
        fyz = np.gradient(fz, grid.dy, axis=0)
    a2 = fx ** 2 + fy ** 2 + fz ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(a2 > 0, (fxz * fx + fyz * fy + fzz * fz) / a2, 0.0)
    out = {"result": _named(grid, k, "localwn")}
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = np.where(k > 0, 1.0 / k, np.nan)
    out["depth"] = _named(grid, depth, "localwn_depth")
    return out


def normalized_standard_deviation(grid: Grid, window: int = 3, padding: Padding = DEFAULT_PADDING,
                                  detrend: bool = False, hmethod: str = "fd") -> Grid:
    """NSTD = s(f_z) / (s(f_x) + s(f_y) + s(f_z)) in a moving window (Cooper and Cowan, 2008).

    The window is ``window`` x ``window`` nodes (odd); the band of half a window
    along the border, and windows with blank nodes, are blank.
    """
    window = int(window)
    if window < 3:
        raise ValueError("the window must be at least 3 nodes")
    if window % 2 == 0:
        window += 1
    g = _prepare(grid, detrend)
    fx, fy, fz = _gradients(g, padding, hmethod)

    def local_std(a):
        valid = np.isfinite(a)
        a0 = np.where(valid, a, 0.0)
        m = ndimage.uniform_filter(a0, window, mode="constant")
        m2 = ndimage.uniform_filter(a0 ** 2, window, mode="constant")
        return np.sqrt(np.maximum(m2 - m ** 2, 0.0))
    sx, sy, sz = local_std(fx), local_std(fy), local_std(fz)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(sx + sy + sz > 0, sz / (sx + sy + sz), np.nan)
    h = window // 2
    out[:h, :] = np.nan
    out[-h:, :] = np.nan
    out[:, :h] = np.nan
    out[:, -h:] = np.nan
    if not np.isfinite(grid.z).all():
        bad = ndimage.maximum_filter((~np.isfinite(grid.z)).astype(np.uint8), window, mode="constant") > 0
        out[bad] = np.nan
    return _named(grid, out, "nstd")


def balanced_horizontal_derivative(grid: Grid, padding: Padding = DEFAULT_PADDING, detrend: bool = False,
                                   hmethod: str = "fd") -> Grid:
    """TDX = atan(THDR / |f_z|) (Cooper and Cowan, 2006), 0 to pi/2 radians, highest over edges."""
    g = _prepare(grid, detrend)
    fx, fy, fz = _gradients(g, padding, hmethod)
    out = np.arctan2(np.hypot(fx, fy), np.abs(fz))
    return _named(grid, out, "tdx")


def profile_curvature(grid: Grid, padding: Padding = DEFAULT_PADDING, detrend: bool = False,
                      hmethod: str = "fd") -> dict:
    """Profile curvature of the field surface and its balanced versions.

    PRC = (f_xx f_x^2 + 2 f_xy f_x f_y + f_yy f_y^2) / (p (1 + p)^1.5), p = f_x^2 + f_y^2
    (the curvature of the surface along the gradient direction, e.g. Roberts, 2001).
    The term 1 + p adds data units to length units, so PRC depends on the
    units of the grid: read its sign and pattern rather than its values.

    Also returned: the analytic signal AS and the 'balanced' attributes, AS and
    PRC divided by their local amplitude sqrt(f^2 + Hx(f)^2 + Hy(f)^2) (Hx, Hy:
    2-D Hilbert transforms; Cooper, 2009), which
    equalise strong and weak anomalies (AS: 0 to 1, PRC: -1 to 1).
    """
    g = _prepare(grid, detrend)
    fx, fy, fz = _gradients(g, padding, hmethod)
    fxx = np.gradient(fx, grid.dx, axis=1)
    fxy = np.gradient(fx, grid.dy, axis=0)
    fyy = np.gradient(fy, grid.dy, axis=0)
    p = fx ** 2 + fy ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        prc = np.where(p > 0, (fxx * fx ** 2 + 2 * fxy * fx * fy + fyy * fy ** 2) / (p * (1 + p) ** 1.5), 0.0)
    asig = np.sqrt(p + fz ** 2)
    bas = _balanced(np.where(np.isfinite(asig), asig, np.nan), grid.dx, grid.dy, padding)
    bprc = _balanced(np.where(np.isfinite(prc), prc, np.nan), grid.dx, grid.dy, padding)
    return {"result": _named(grid, prc, "profcurv"), "balanced": _named(grid, bprc, "balprofcurv"),
            "as": _named(grid, asig, "as"), "balanced_as": _named(grid, bas, "balas")}


def normalized_full_gradient(grid: Grid, depth: float = 0.0, regularization: float = 0.0,
                             padding: Padding = DEFAULT_PADDING, detrend: bool = False) -> Grid:
    """Normalised full gradient map at one depth: AS(z) / mean(AS(z)).

    The field is continued to ``depth`` (>= 0, same units as x), with the
    optional stabiliser
    alpha of the downward continuation (H = e^{kh} / (1 + alpha k^2 e^{kh})).
    Values much above 1 point to source concentrations at that depth
    (Berezkin's NFG idea applied to a map).
    """
    if depth < 0:
        raise ValueError("depth must be >= 0")
    g = _prepare(grid, detrend)
    alpha = float(regularization)

    def cont(K):
        e = np.exp(K * depth)
        return e / (1.0 + alpha * K ** 2 * e) if alpha > 0 else e
    fx = _fft(g, lambda KX, KY, K: 1j * KX * cont(K), padding)
    fy = _fft(g, lambda KX, KY, K: 1j * KY * cont(K), padding)
    fz = _fft(g, lambda KX, KY, K: K * cont(K), padding)
    a = np.sqrt(fx ** 2 + fy ** 2 + fz ** 2)
    m = np.nanmean(a)
    out = a / m if m > 0 else a
    return _named(grid, out, f"nfg{depth:g}")


# ============================================================================ gravity gradient tensor
TENSOR_COMPONENTS = ("xx", "xy", "xz", "yy", "yz", "zz")


def gradient_tensor(grid: Grid, length_unit: str = "m", padding: Padding = DEFAULT_PADDING,
                    detrend: bool = False) -> dict:
    """Gravity gradient tensor from a vertical gravity anomaly g_z (mGal), by FFT.

    With U the potential (g_z = dU/dz, z down): T_xx = -kx^2/|k| G, T_yy = -ky^2/|k| G,
    T_xy = -kx ky/|k| G, T_xz = i kx G, T_yz = i ky G, T_zz = |k| G, so that
    T_xx + T_yy + T_zz = 0.  Output in Eotvos for length units of m or km
    (1 mGal/m = 10^4 E, 1 mGal/km = 10 E); otherwise in mGal per length unit.
    """
    factor = {"m": 1e4, "km": 10.0}.get(length_unit, 1.0)
    g = _prepare(grid, detrend)
    resp = {
        "xx": lambda KX, KY, K: np.where(K > 0, -KX ** 2 / K, 0.0),
        "yy": lambda KX, KY, K: np.where(K > 0, -KY ** 2 / K, 0.0),
        "xy": lambda KX, KY, K: np.where(K > 0, -KX * KY / K, 0.0),
        "xz": lambda KX, KY, K: 1j * KX,
        "yz": lambda KX, KY, K: 1j * KY,
        "zz": lambda KX, KY, K: K,
    }
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for c in TENSOR_COMPONENTS:
            out[c] = _named(grid, _fft(g, resp[c], padding) * factor, f"T{c}")
    return out


# ============================================================================ classical second vertical derivative operators
SVD_OPERATORS = {
    "laplace": ("5-point Laplace operator", (4.0, 1.0, (-1.0, 0.0, 0.0)), 1),
    "haalck": ("Haalck", (1.0 / 4.0, 12.0, (-8.0, -4.0, 0.0)), 1),
    "baranov": ("Baranov", (1.0 / 25.0, 144.0, (-185.0, 40.0, 1.0)), 2),
    "elkins": ("Elkins", (1.0 / 62.0, 44.0, (16.0, -12.0, -48.0)), 2),
}


def ring_means(z: np.ndarray):
    """Means of the values at distance s, s sqrt(2) and s sqrt(5) around each node (NaN near the border)."""
    ny, nx = z.shape
    c1 = np.full(z.shape, np.nan)
    c2 = np.full(z.shape, np.nan)
    c5 = np.full(z.shape, np.nan)
    if ny >= 3 and nx >= 3:
        s = (slice(1, -1), slice(1, -1))
        c1[s] = (z[:-2, 1:-1] + z[2:, 1:-1] + z[1:-1, :-2] + z[1:-1, 2:]) / 4
        c2[s] = (z[:-2, :-2] + z[:-2, 2:] + z[2:, :-2] + z[2:, 2:]) / 4
    if ny >= 5 and nx >= 5:
        s = (slice(2, -2), slice(2, -2))
        acc = np.zeros((ny - 4, nx - 4))
        for di, dj in ((1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)):
            acc += z[2 + di:ny - 2 + di, 2 + dj:nx - 2 + dj]
        c5[s] = acc / 8
    return c1, c2, c5


def second_vertical_operator(grid: Grid, operator: str = "elkins", detrend: bool = False) -> Grid:
    """Classical grid operators for the second vertical derivative.

    d2g/dz2 = (A / s^2) (a0 g0 + a1 c(s) + a2 c(s sqrt 2) + a3 c(s sqrt 5)), c(r) the
    mean of the nodes at distance r.  Coefficients (A; a0; a1, a2, a3):
    5-point Laplace (4; 1; -1, 0, 0), Haalck (1/4; 12; -8, -4, 0),
    Baranov (1/25; 144; -185, 40, 1), Elkins (1/62; 44; 16, -12, -48).
    All four return exactly -(g_xx + g_yy) for a quadratic surface.  They need
    square cells; the border band (1 or 2 cells) is blank.
    """
    if operator not in SVD_OPERATORS:
        raise ValueError(f"unknown operator {operator!r}; use one of {list(SVD_OPERATORS)}")
    if abs(grid.dx - grid.dy) > 1e-6 * max(grid.dx, grid.dy):
        raise ValueError(f"these operators need square cells (dx = {grid.dx:.6g}, dy = {grid.dy:.6g}): "
                         "resample the grid first (Grid > Smooth > Resample to spacing)")
    g = _prepare(grid, detrend)
    _, (A, a0, (a1, a2, a3)), _band = SVD_OPERATORS[operator]
    c1, c2, c5 = ring_means(g.z)
    s2 = grid.dx * grid.dy
    terms = a0 * g.z + a1 * c1 + a2 * c2
    if a3 != 0:
        terms = terms + a3 * c5
    out = A * terms / s2
    return _named(grid, out, f"svd_{operator}")


def second_vertical_laplace_fd(grid: Grid, detrend: bool = False) -> Grid:
    """-(g_xx + g_yy) by central differences of central differences (Laplace's equation)."""
    g = _prepare(grid, detrend)
    gxx = np.gradient(np.gradient(g.z, grid.dx, axis=1), grid.dx, axis=1)
    gyy = np.gradient(np.gradient(g.z, grid.dy, axis=0), grid.dy, axis=0)
    return _named(grid, -(gxx + gyy), "svd_laplace_fd")


# ============================================================================ image edge detectors
def sobel_magnitude(grid: Grid) -> Grid:
    """Sobel gradient magnitude in data units per length unit; the outer ring of nodes is blank."""
    z = grid.z
    gx = ndimage.correlate(z, np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float), mode="nearest") / (8 * grid.dx)
    gy = ndimage.correlate(z, np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], float), mode="nearest") / (8 * grid.dy)
    out = np.hypot(gx, gy)
    out[0, :] = out[-1, :] = np.nan
    out[:, 0] = out[:, -1] = np.nan
    return _named(grid, out, "sobel")


def multi_edge(grid: Grid, levels: int = 3) -> Grid:
    """Multi level Sobel edges: the gradient that survives every level of smoothing.

    Level 0 is the Sobel response along x and along y.  Each further level smooths the
    response of the level before with the binomial filter (1 2 1) in both directions,
    scaled so that the combined derivative filter keeps its peak value, and each node
    keeps the weaker of the two responses.  Noise weakens with every level (white noise to
    about half after four), while edges that exist at all scales remain.  The result is
    the length of the (x, y) pair, in the units of the Sobel sums (8 times the slope per node).
    """
    from .fft import fill_blanks
    z, mask = fill_blanks(grid.z)
    binomial = np.array([1.0, 2.0, 1.0])
    # The Sobel filter is a product: (1 2 1) across the derivative, (1 0 -1) along it.  Its peak
    # after any number of smoothings therefore follows from two short one dimensional filters.
    across, along = binomial, np.array([1.0, 0.0, -1.0])
    scales = []
    for _ in range(int(levels)):
        peak = across.max() * along.max()
        across, along = np.convolve(across, binomial), np.convolve(along, binomial)
        scales.append(peak / (across.max() * along.max()))
    power = np.zeros_like(z)
    for axis in (1, 0):
        kept = ndimage.sobel(z, axis=axis, mode="nearest")
        for scale in scales:
            smooth = kept
            for ax in (0, 1):
                smooth = ndimage.correlate1d(smooth, binomial, axis=ax, mode="nearest")
            smooth = scale * smooth
            kept = np.where(np.abs(smooth) < np.abs(kept), smooth, kept)
        power += kept ** 2
    out = np.sqrt(power)
    out[mask] = np.nan
    return _named(grid, out, "multiedge")


def _normalise01(z):
    v = z[np.isfinite(z)]
    lo, hi = (v.min(), v.max()) if v.size else (0.0, 1.0)
    return np.clip((np.nan_to_num(z, nan=lo) - lo) / (hi - lo if hi > lo else 1.0), 0, 1)


def log_edges(grid: Grid, sigma: float = 2.0, threshold: Optional[float] = None) -> Grid:
    """Zero crossings of the Laplacian of Gaussian (as MATLAB edge(I, 'log')): 1 on edges, 0 elsewhere.

    ``sigma`` in cells.  Default threshold 0.75 mean(|LoG|), MATLAB's default.
    """
    img = _normalise01(grid.z)
    L = ndimage.gaussian_laplace(img, float(sigma), mode="nearest")
    thr = 0.75 * np.mean(np.abs(L)) if threshold is None else float(threshold)
    e = np.zeros(L.shape, dtype=bool)
    # sign change with a strong enough jump, marked on the side closer to zero
    for a, b in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),     # along x
                 ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):    # along y
        A, B = L[a], L[b]
        cross = (np.sign(A) * np.sign(B) < 0) & (np.abs(A - B) > thr)
        mark_a = cross & (np.abs(A) <= np.abs(B))
        mark_b = cross & (np.abs(B) < np.abs(A))
        e[a] |= mark_a
        e[b] |= mark_b
    out = e.astype(float)
    out[~np.isfinite(grid.z)] = np.nan
    return _named(grid, out, "log_edges")


def canny_edges(grid: Grid, sigma: float = np.sqrt(2.0), low: Optional[float] = None,
                high: Optional[float] = None) -> Grid:
    """Canny edge detector with MATLAB's defaults: Gaussian sigma sqrt(2) cells,
    high threshold leaving 70 % of the nodes as non-edges, low = 0.4 high.

    Returns 1 on edges, 0 elsewhere (blank where the input is blank).
    """
    img = _normalise01(grid.z)
    gx = ndimage.gaussian_filter(img, sigma, order=(0, 1), mode="nearest")
    gy = ndimage.gaussian_filter(img, sigma, order=(1, 0), mode="nearest")
    mag = np.hypot(gx, gy)
    if mag.max() > 0:
        mag = mag / mag.max()
    if high is None:
        hist, edges = np.histogram(mag, bins=64, range=(0, 1))
        c = np.cumsum(hist)
        idx = int(np.searchsorted(c, 0.7 * mag.size))
        high = edges[min(idx + 1, 64)]
    if low is None:
        low = 0.4 * high
    # non-maximum suppression along the gradient direction (4 sectors)
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    nms = np.zeros_like(mag)
    pad = np.pad(mag, 1, mode="constant")
    ny, nx = mag.shape
    c = pad[1:-1, 1:-1]
    sectors = [((ang < 22.5) | (ang >= 157.5), (0, 1)), ((ang >= 22.5) & (ang < 67.5), (1, 1)),
               ((ang >= 67.5) & (ang < 112.5), (1, 0)), ((ang >= 112.5) & (ang < 157.5), (1, -1))]
    for sel, (di, dj) in sectors:
        n1 = pad[1 + di:1 + di + ny, 1 + dj:1 + dj + nx]
        n2 = pad[1 - di:1 - di + ny, 1 - dj:1 - dj + nx]
        keep = sel & (c >= n1) & (c >= n2)
        nms[keep] = c[keep]
    strong = nms >= high
    weak = nms >= low
    lab, n = ndimage.label(weak, structure=np.ones((3, 3)))
    keep = np.zeros(n + 1, dtype=bool)
    keep[np.unique(lab[strong])] = True
    keep[0] = False
    out = keep[lab].astype(float)
    out[~np.isfinite(grid.z)] = np.nan
    return _named(grid, out, "canny")


# ============================================================================ Maxspot (Blakely and Simpson, 1986)
def _parabola(y1, y2, y3, d):
    a = 0.5 * (y1 - 2 * y2 + y3)
    b = 0.5 * (y3 - y1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(a != 0, -0.5 * b / a, 0.0)
        zmax = a * t ** 2 + b * t + y2
    return t * d, np.where(a != 0, zmax, y2)


def maxspot(grid: Grid, min_level: int = 1, exact: bool = False, max_points: Optional[int] = None,
            min_fraction: float = 0.0):
    """Locate maxima of a grid, typically the horizontal gradient magnitude (Blakely and Simpson, 1986).

    Each interior node is compared with its neighbours along the row, the
    column and both diagonals; the number of directions in which it is higher
    than both neighbours is its significance (1 to 4).  Along each such
    direction a parabola through the three values gives the position and
    height of the maximum; the highest one is kept.  Returns an array with
    columns x, y, value, significance, sorted by decreasing value.

    ``min_level``: smallest significance kept; ``exact``: keep only that level;
    ``min_fraction``: drop maxima lower than this fraction of the highest one
    (ripples of a smooth background otherwise give many weak maxima).
    """
    z = grid.z
    ny, nx = z.shape
    if ny < 3 or nx < 3:
        return np.empty((0, 4))
    dx, dy = grid.dx, grid.dy
    dd = np.hypot(dx, dy)
    ct, st = dx / dd, dy / dd
    X, Y = grid.meshgrid()
    b2 = z[1:-1, 1:-1]
    xc, yc = X[1:-1, 1:-1], Y[1:-1, 1:-1]
    # neighbours: (minus, plus) pairs and the unit offsets of the plus side
    pairs = [
        (z[1:-1, :-2], z[1:-1, 2:], dx, (1.0, 0.0)),            # along x
        (z[:-2, 1:-1], z[2:, 1:-1], dy, (0.0, 1.0)),            # along y
        (z[:-2, :-2], z[2:, 2:], dd, (ct, st)),                 # south west to north east
        (z[:-2, 2:], z[2:, :-2], dd, (-ct, st)),                # south east to north west
    ]
    count = np.zeros(b2.shape, dtype=int)
    best = np.full(b2.shape, -np.inf)
    bx = xc.copy()
    by = yc.copy()
    with np.errstate(invalid="ignore"):
        for lo, hi, d, (ux, uy) in pairs:
            m = (b2 > lo) & (b2 > hi)
            count += m
            off, zm = _parabola(lo, b2, hi, d)
            better = m & (zm > best)
            best = np.where(better, zm, best)
            bx = np.where(better, xc + off * ux, bx)
            by = np.where(better, yc + off * uy, by)
    lvl = int(min_level)
    sel = (count == lvl) if exact else (count >= lvl)
    sel &= np.isfinite(best)
    out = np.column_stack([bx[sel], by[sel], best[sel], count[sel].astype(float)])
    out = out[np.argsort(-out[:, 2], kind="stable")]
    if min_fraction and len(out):
        top = out[0, 2]
        out = out[out[:, 2] >= float(min_fraction) * top] if top > 0 else out
    if max_points:
        out = out[:int(max_points)]
    return out


def maxspot_grid(grid: Grid, points: np.ndarray) -> Grid:
    """Grid of the significance at the node nearest to each maximum (blank elsewhere), for display."""
    out = np.full(grid.shape, np.nan)
    if len(points):
        j = np.clip(np.round((points[:, 0] - grid.xmin) / grid.dx).astype(int), 0, grid.nx - 1)
        i = np.clip(np.round((points[:, 1] - grid.ymin) / grid.dy).astype(int), 0, grid.ny - 1)
        out[i, j] = points[:, 3]
    return _named(grid, out, "maxspot")
