"""Local stress sources in the lithosphere from the second derivatives of geoid heights.

Method of Camelbeeck et al. (2013), as used by Oruç and Balkan (2021):

* The horizontal force per unit length between two lithospheric columns of an
  isostatically compensated lithosphere is F = -g^2 / (2 pi G) * dN
  (Turcotte and Schubert 2002, quoted as Eq. 8 of Camelbeeck et al. 2013),
  with g^2 / (2 pi G) = 2.3e11 N/m^2.  The body force density is therefore
  F = -K grad N.
* The variation of that force inside one column is given by the second
  derivatives of the geoid, A_ij = -K d2N / dx_i dx_j (their Eq. 12).  The
  depth integrated stress generated in a column of size dx by dy is
  S_xx = A_xx dx^2, S_yy = A_yy dy^2, S_xy = A_xy dx dy, in N/m.
* Positive values are extension: a geoid high (negative curvature) is a
  column of high gravitational potential energy that spreads (their Fig. 2).
  The horizontal principal stresses are the eigenvalues of S, their axes the
  eigenvectors; the vertical deviatoric stress follows from the zero trace
  of the deviatoric tensor, S_zz = -(S_1 + S_2) (their Eq. 3), which orders
  the three principal stresses and gives the tectonic style (Anderson) and
  the maximum shear stress (S_max - S_min) / 2.

Oruç and Balkan (2021) print Eqs. 2 to 4 without the minus sign, so their
positive values (labelled extension) are those of a positive curvature; the
``convention="oruc_balkan"`` option reproduces that for comparison only.

The relation assumes local isostatic compensation, which holds only at
wavelengths longer than the flexural wavelength.  ``cutoff_km`` removes the
shorter wavelengths with a Gaussian low pass before the derivatives, and the
summary reports how much of the input curvature lies below that wavelength
(or below 100 km when no cutoff is set).  Map arrows are made from the tensor
averaged over each arrow cell by default; a single node per cell samples a
field that changes faster than the arrow spacing and gives aliased arrows.

Units: coordinates in metres (or km with ``length_unit="km"``), geoid heights
in metres.  Curvatures are reported in m/km^2 as in both papers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

from .grid import Grid

G_NEWTON = 6.6743e-11      # m^3 kg^-1 s^-2 (CODATA 2018)
G_SURFACE = 9.81           # m/s^2, as in both papers

CONVENTIONS = {
    "camelbeeck": "Camelbeeck et al. (2013): S = -K d2N, extension positive (geoid high = extension)",
    "oruc_balkan": "As printed in Oruç and Balkan (2021), Eqs. 3-4: S = +K d2N (opposite sign; for comparison)",
}
DERIVATIVES = {
    "fd": "Finite differences on the 3 x 3 neighbourhood (Camelbeeck et al. 2013)",
    "fft": "Fourier domain (Oruç and Balkan 2021), quadratic trend removed first",
}
REGIMES = {0: "undefined", 1: "normal faulting", 2: "strike-slip", 3: "thrust faulting"}
REFERENCE_WAVELENGTH_KM = 100.0     # reported when no cutoff is set: the short end of the flexural wavelengths
EDGE_SIGMAS = 2.0                   # width of the blanked edge band after the low pass, in Gaussian sigmas


def k_factor(g: float = G_SURFACE, G: float = G_NEWTON) -> float:
    """g^2 / (2 pi G) in N/m^2 (2.295e11 for the defaults; both papers round it to 2.3e11)."""
    return g * g / (2.0 * np.pi * G)


# ============================================================================ derivatives
def gaussian_smooth(z: np.ndarray, sigma: float, window: int = 0) -> np.ndarray:
    """Gaussian smoothing with ``sigma`` in nodes; ``window`` (odd, nodes) limits the kernel
    (e.g. 11 with sigma 1.6).  Blank nodes are filled for the filter and blanked again."""
    if sigma <= 0:
        return np.asarray(z, float).copy()
    from scipy.ndimage import gaussian_filter
    from .inpaint import fill as _fill
    filled, mask = _fill(np.asarray(z, float), "polyharmonic")
    truncate = 4.0
    if window and window >= 3:
        truncate = max((int(window) // 2) / float(sigma), 0.5)
    out = gaussian_filter(filled, sigma=float(sigma), mode="nearest", truncate=truncate)
    if mask.any():
        out[mask] = np.nan
    return out


def _d2_axis(z: np.ndarray, h: float, axis: int) -> np.ndarray:
    """Second derivative along ``axis``: central 3 point inside, second order one sided at the edges."""
    z = np.moveaxis(np.asarray(z, float), axis, 0)
    n = z.shape[0]
    out = np.empty_like(z)
    if n < 4:
        raise ValueError("At least 4 nodes per direction are needed for second derivatives.")
    out[1:-1] = (z[2:] - 2.0 * z[1:-1] + z[:-2]) / (h * h)
    out[0] = (2.0 * z[0] - 5.0 * z[1] + 4.0 * z[2] - z[3]) / (h * h)
    out[-1] = (2.0 * z[-1] - 5.0 * z[-2] + 4.0 * z[-3] - z[-4]) / (h * h)
    return np.moveaxis(out, 0, axis)


def second_derivatives_fd(z: np.ndarray, dx: float, dy: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(N_xx, N_yy, N_xy) from the 3 x 3 neighbourhood of every node.

    Rows of ``z`` run south to north (axis 0 = y), columns west to east (axis 1 = x).
    Inside, N_xy is the four corner stencil (z[i+1,j+1] - z[i+1,j-1] - z[i-1,j+1] + z[i-1,j-1]) / (4 dx dy).
    """
    z = np.asarray(z, float)
    nxx = _d2_axis(z, dx, 1)
    nyy = _d2_axis(z, dy, 0)
    gx = np.gradient(z, dx, axis=1, edge_order=2)
    nxy = np.gradient(gx, dy, axis=0, edge_order=2)
    return nxx, nyy, nxy


def _quadratic_trend(z: np.ndarray, dx: float, dy: float):
    ny, nx = z.shape
    X, Y = np.meshgrid((np.arange(nx) - (nx - 1) / 2.0) * dx, (np.arange(ny) - (ny - 1) / 2.0) * dy)
    ok = np.isfinite(z)
    A = np.column_stack([np.ones(ok.sum()), X[ok], Y[ok], X[ok] ** 2, X[ok] * Y[ok], Y[ok] ** 2])
    c, *_ = np.linalg.lstsq(A, z[ok], rcond=None)
    trend = c[0] + c[1] * X + c[2] * Y + c[3] * X ** 2 + c[4] * X * Y + c[5] * Y ** 2
    return trend, (2.0 * c[3], 2.0 * c[5], c[4])


def second_derivatives_fft(z: np.ndarray, dx: float, dy: float, padding=None):
    """(N_xx, N_yy, N_xy) in the Fourier domain: -kx^2, -ky^2 and -kx ky applied to the
    grid minus its least squares quadratic surface, whose exact (constant) second derivatives
    are added back.  Removing the quadratic keeps the edges of a strongly sloping geoid from
    ringing through the FFT."""
    from .fft import DEFAULT_PADDING, apply_filter
    pad = padding or DEFAULT_PADDING
    z = np.asarray(z, float)
    trend, (cxx, cyy, cxy) = _quadratic_trend(z, dx, dy)
    r = z - trend
    nxx = apply_filter(r, dx, dy, lambda KX, KY, K: -KX * KX, pad, keep_mean=False) + cxx
    nyy = apply_filter(r, dx, dy, lambda KX, KY, K: -KY * KY, pad, keep_mean=False) + cyy
    nxy = apply_filter(r, dx, dy, lambda KX, KY, K: -KX * KY, pad, keep_mean=False) + cxy
    return nxx, nyy, nxy


# ============================================================================ wavelength
def lowpass_sigma(cutoff: float) -> float:
    """Gaussian sigma (same unit as ``cutoff``) whose amplitude response is one half at the wavelength
    ``cutoff``: H = exp(-2 pi^2 sigma^2 / lambda^2) = 1/2, so sigma = cutoff sqrt(2 ln 2) / (2 pi)."""
    return float(cutoff) * np.sqrt(2.0 * np.log(2.0)) / (2.0 * np.pi)


def lowpass_response(wavelength, cutoff: float):
    """Share of the amplitude that the low pass keeps at ``wavelength`` (1/2 at ``cutoff``)."""
    s = lowpass_sigma(cutoff)
    lam = np.asarray(wavelength, float)
    with np.errstate(divide="ignore", over="ignore"):
        return np.exp(-2.0 * np.pi ** 2 * s * s / (lam * lam))


def lowpass(z: np.ndarray, dx: float, dy: float, cutoff: float, padding=None) -> np.ndarray:
    """Gaussian low pass in the Fourier domain, amplitude halved at the wavelength ``cutoff`` (units of
    dx, dy).  The least squares quadratic surface is removed first and added back unchanged (its second
    derivatives are constant, so this changes none of the curvatures), which keeps a sloping geoid from
    ringing at the edges.  Blank nodes are filled for the filter and blanked again.

    Within about two sigmas of the edge the result still depends on how the grid is extended: on a
    synthetic field the rms error of the Laplacian was 13% at one sigma, 2% at two and 0.2% at three
    sigmas from the edge (cubic padding), so :func:`geoid_stress` blanks a band of ``EDGE_SIGMAS``."""
    from .fft import DEFAULT_PADDING, apply_filter
    if cutoff <= 0:
        return np.asarray(z, float).copy()
    z = np.asarray(z, float)
    trend, _c = _quadratic_trend(z, dx, dy)
    s = lowpass_sigma(cutoff)
    out = apply_filter(z - trend, dx, dy, lambda KX, KY, K: np.exp(-0.5 * (s * K) ** 2),
                       padding or DEFAULT_PADDING, keep_mean=True)
    return out + trend


def edge_band(valid: np.ndarray, dx: float, dy: float, width: float) -> np.ndarray:
    """True at nodes closer than ``width`` (units of dx, dy) to the grid edge or to a blank node."""
    from scipy.ndimage import distance_transform_edt
    v = np.pad(np.asarray(valid, bool), 1, constant_values=False)
    d = distance_transform_edt(v, sampling=(dy, dx))[1:-1, 1:-1]
    return d < width


def curvature_share(z: np.ndarray, dx: float, dy: float, wavelength: float) -> float:
    """Share (0..1) of the variance of the geoid's Laplacian at wavelengths shorter than ``wavelength``
    (units of dx, dy), from the Hann tapered periodogram of the finite difference Laplacian.  Wavelengths
    longer than the grid are not resolved, so a grid smaller than ``wavelength`` gives a share near 1."""
    from .inpaint import fill as _fill
    z = np.asarray(z, float)
    if not np.isfinite(z).all():
        z, _m = _fill(z, "polyharmonic")
    nxx, nyy, _ = second_derivatives_fd(z, dx, dy)
    lap = (nxx + nyy)[1:-1, 1:-1]
    lap = lap - lap.mean()
    ny, nx = lap.shape
    w = np.hanning(ny)[:, None] * np.hanning(nx)[None, :]
    P = np.abs(np.fft.fft2(lap * w)) ** 2
    fx = np.fft.fftfreq(nx, d=dx)
    fy = np.fft.fftfreq(ny, d=dy)
    F = np.hypot(*np.meshgrid(fx, fy))
    ok = F > 0
    tot = P[ok].sum()
    if tot <= 0:
        return 0.0
    return float(P[ok & (F > 1.0 / wavelength)].sum() / tot)


# ============================================================================ stress
@dataclass
class GeoidStress:
    """Second derivatives and the local stress tensor at every node (rows south to north)."""

    grid: Grid                    # the geoid grid used (after optional smoothing)
    nxx: np.ndarray               # 1/m
    nyy: np.ndarray
    nxy: np.ndarray
    sxx: np.ndarray               # N/m (or MPa when thickness_km > 0), extension positive
    syy: np.ndarray
    sxy: np.ndarray
    s1: np.ndarray                # larger horizontal principal value (most tensile)
    s2: np.ndarray                # smaller horizontal principal value (most compressive horizontal)
    az1: np.ndarray               # azimuth of the s1 axis, degrees clockwise from north, 0..180
    szz: np.ndarray               # vertical deviatoric value -(s1 + s2)
    regime: np.ndarray            # 1 normal, 2 strike-slip, 3 thrust, 0 undefined
    max_shear: np.ndarray         # (max - min) / 2 of s1, s2, szz
    column: Tuple[float, float]   # column size used (m)
    k: float
    unit: str                     # "N/m" or "MPa"
    convention: str = "camelbeeck"
    method: str = "fd"
    meta: Dict[str, object] = field(default_factory=dict)

    @property
    def divergence(self) -> np.ndarray:
        """Trace of the horizontal tensor (s1 + s2): positive = local extension."""
        return self.s1 + self.s2

    @property
    def az_sh(self) -> np.ndarray:
        """Azimuth of the maximum horizontal compressive stress SH (the s2 axis)."""
        return np.mod(self.az1 + 90.0, 180.0)

    def curvature_mkm2(self, comp: str) -> np.ndarray:
        """N_xx, N_yy or N_xy in m/km^2 (the unit of both papers' figures)."""
        return {"xx": self.nxx, "yy": self.nyy, "xy": self.nxy}[comp] * 1e6

    def summary(self) -> str:
        d = self.divergence
        ok = np.isfinite(d)
        if not ok.any():
            return "No valid nodes."
        share_ext = 100.0 * float(np.mean(d[ok] > 0))
        counts = {REGIMES[c]: int(np.sum(self.regime == c)) for c in (1, 2, 3)}
        n = max(sum(counts.values()), 1)
        cx, cy = self.column
        lines = [f"K = g²/(2πG) = {self.k:.4g} N/m²; column {cx / 1000:.4g} x {cy / 1000:.4g} km; "
                 f"derivatives: {self.method.upper()}; sign: {self.convention}."]
        lines += self.wavelength_lines()
        lines.append(f"Divergence {np.nanmin(d):.3g} .. {np.nanmax(d):.3g} {self.unit}; extension at {share_ext:.0f}% "
                     f"of the nodes (about half is expected: local sources sum to zero).  Style: " +
                     ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in counts.items()) +
                     f".  Max shear up to {np.nanmax(self.max_shear):.3g} {self.unit}.")
        return "\n".join(lines)

    def wavelength_lines(self):
        """What the low pass did and how much of the input curvature is shorter than the cutoff (or 100 km)."""
        m = self.meta
        out = []
        cut = float(m.get("cutoff_km") or 0.0)
        if cut > 0:
            out.append(f"Low pass: Gaussian, amplitude halved at {cut:.4g} km (sigma {m['lowpass_sigma_km']:.3g} km); "
                       f"edge band of {m['edge_band_km']:.3g} km blanked; it keeps {100 * m['kept_rms']:.0f}% of the "
                       f"rms curvature.")
        share = m.get("share_below")
        if share is not None:
            lam = cut if cut > 0 else REFERENCE_WAVELENGTH_KM
            out.append(f"Input curvature at wavelengths shorter than {lam:.4g} km: {100 * share:.0f}% of its variance.")
            if cut <= 0 and share > 0.5:
                out.append("Most of it is shorter than the flexural wavelength, where isostasy does not hold and the "
                           "maps mostly show topography and shallow density: set a cutoff wavelength before reading "
                           "them as stress.")
        return out


def principal(sxx, syy, sxy):
    """Eigenvalues (s1 >= s2) and azimuth of the s1 axis (degrees from north, clockwise, 0..180)
    of the symmetric tensor [[sxx, sxy], [sxy, syy]] with x east and y north."""
    mean = 0.5 * (sxx + syy)
    rad = np.hypot(0.5 * (sxx - syy), sxy)
    s1, s2 = mean + rad, mean - rad
    theta = 0.5 * np.degrees(np.arctan2(2.0 * sxy, sxx - syy))   # counter-clockwise from east
    az1 = np.mod(90.0 - theta, 180.0)
    return s1, s2, az1


def anderson_regime(s1, s2, szz):
    """Tectonic style from tension positive principal values: vertical most compressive ->
    normal (1), vertical least compressive -> thrust (3), otherwise strike-slip (2)."""
    reg = np.full(np.shape(s1), 2, dtype=float)
    reg[szz < s2] = 1
    reg[szz > s1] = 3
    bad = ~(np.isfinite(s1) & np.isfinite(s2) & np.isfinite(szz)) | ((s1 == 0) & (s2 == 0))
    reg[bad] = 0
    return reg


def geoid_stress(grid: Grid, length_unit: str = "m", column_km: Optional[Tuple[float, float]] = None,
                 method: str = "fd", convention: str = "camelbeeck", thickness_km: float = 0.0,
                 smooth_sigma: float = 0.0, smooth_window: int = 0, padding=None,
                 g: float = G_SURFACE, G: float = G_NEWTON, cutoff_km: float = 0.0,
                 edge_sigmas: float = EDGE_SIGMAS) -> GeoidStress:
    """Local stress sources from a geoid height grid (metres).

    ``column_km``: (dx, dy) size of the lithospheric columns in km; None uses the grid spacing,
    as Camelbeeck et al. (2013) did (5 km columns on a 5 km grid).  The integrated stress scales
    with the square of this size, so results for different column sizes are not comparable.
    ``thickness_km`` > 0 divides the depth integrated stress by that thickness (MPa).
    ``cutoff_km`` > 0 low passes the geoid first (:func:`lowpass`, amplitude halved at that wavelength)
    and blanks the nodes within ``edge_sigmas`` Gaussian sigmas of the edge or of a blank.
    """
    if length_unit not in ("m", "km"):
        raise ValueError("length_unit must be 'm' or 'km'")
    if method not in DERIVATIVES:
        raise ValueError(f"method must be one of {tuple(DERIVATIVES)}")
    if convention not in CONVENTIONS:
        raise ValueError(f"convention must be one of {tuple(CONVENTIONS)}")
    if cutoff_km < 0:
        raise ValueError("The cutoff wavelength cannot be negative.")
    f = 1000.0 if length_unit == "km" else 1.0
    dx, dy = grid.dx * f, grid.dy * f
    z0 = np.asarray(grid.z, float)
    meta = {"length_unit": length_unit, "thickness_km": thickness_km, "smooth_sigma": smooth_sigma,
            "smooth_window": smooth_window, "cutoff_km": float(cutoff_km)}
    ref_km = cutoff_km if cutoff_km > 0 else REFERENCE_WAVELENGTH_KM
    try:
        meta["share_below"] = curvature_share(z0, dx, dy, ref_km * 1000.0)
    except Exception:            # too small a grid for a spectrum: report nothing rather than fail
        meta["share_below"] = None
    blank = None
    z = z0
    if cutoff_km > 0:
        sig = lowpass_sigma(cutoff_km * 1000.0)
        width = edge_sigmas * sig
        blank = edge_band(np.isfinite(z0), dx, dy, width) if width > 0 else ~np.isfinite(z0)
        if blank.all():
            raise ValueError(f"A {cutoff_km:g} km cutoff leaves no node: the edge band of {width / 1000:.3g} km "
                             f"(where the filter is unreliable) covers the whole grid. Use a shorter cutoff or a "
                             f"larger area.")
        z = lowpass(z0, dx, dy, cutoff_km * 1000.0, padding)
        meta.update(lowpass_sigma_km=sig / 1000.0, edge_band_km=width / 1000.0, edge_sigmas=edge_sigmas)
    if smooth_sigma > 0:
        z = gaussian_smooth(z, smooth_sigma, smooth_window)
    if method == "fd":
        nxx, nyy, nxy = second_derivatives_fd(z, dx, dy)
    else:
        nxx, nyy, nxy = second_derivatives_fft(z, dx, dy, padding)
    if blank is not None:
        rx, ry, _ = second_derivatives_fd(z0, dx, dy)
        keep = ~blank & np.isfinite(rx + ry) & np.isfinite(nxx + nyy)
        raw_rms = float(np.sqrt(np.mean((rx + ry)[keep] ** 2))) if keep.any() else 0.0
        meta["kept_rms"] = float(np.sqrt(np.mean((nxx + nyy)[keep] ** 2))) / raw_rms if raw_rms > 0 else 0.0
        nxx, nyy, nxy = (np.where(blank, np.nan, a) for a in (nxx, nyy, nxy))
    cx, cy = (dx, dy) if column_km is None else (float(column_km[0]) * 1000.0, float(column_km[1]) * 1000.0)
    if cx <= 0 or cy <= 0:
        raise ValueError("The column size must be positive.")
    k = k_factor(g, G)
    sign = -1.0 if convention == "camelbeeck" else 1.0
    sxx = sign * k * nxx * cx * cx
    syy = sign * k * nyy * cy * cy
    sxy = sign * k * nxy * cx * cy
    unit = "N/m"
    if thickness_km and thickness_km > 0:
        scale = 1.0 / (thickness_km * 1000.0) / 1e6      # N/m -> Pa -> MPa
        sxx, syy, sxy = sxx * scale, syy * scale, sxy * scale
        unit = "MPa"
    s1, s2, az1 = principal(sxx, syy, sxy)
    szz = -(s1 + s2)
    reg = anderson_regime(s1, s2, szz)
    smax = np.fmax(s1, szz)
    smin = np.fmin(s2, szz)
    used = Grid(z, grid.xmin, grid.xmax, grid.ymin, grid.ymax, name=grid.name, units=grid.units)
    return GeoidStress(used, nxx, nyy, nxy, sxx, syy, sxy, s1, s2, az1, szz, reg, 0.5 * (smax - smin),
                       (cx, cy), k, unit, convention, method, meta=meta)


OUTPUTS = {
    # key: (label, unit or None for the stress unit, function)
    "divergence": ("Divergence of the body force (local stress, + extension)", None, lambda r: r.divergence),
    "max_shear": ("Maximum shear stress (S_max - S_min)/2", None, lambda r: r.max_shear),
    "s1": ("Horizontal principal stress S1 (most tensile)", None, lambda r: r.s1),
    "s2": ("Horizontal principal stress S2 (most compressive)", None, lambda r: r.s2),
    "regime": ("Tectonic style (1 normal, 2 strike-slip, 3 thrust)", "",
               lambda r: np.where(np.isfinite(r.s1), r.regime, np.nan)),
    "az_sh": ("Azimuth of SH (degrees from north)", "deg", lambda r: np.where(np.isfinite(r.s1), r.az_sh, np.nan)),
    "nxx": ("N_xx", "m/km²", lambda r: r.curvature_mkm2("xx")),
    "nyy": ("N_yy", "m/km²", lambda r: r.curvature_mkm2("yy")),
    "nxy": ("N_xy", "m/km²", lambda r: r.curvature_mkm2("xy")),
    "geoid": ("Geoid height used", "m", lambda r: r.grid.z),
}


def output_grid(res: GeoidStress, key: str) -> Grid:
    label, unit, fn = OUTPUTS[key]
    g = res.grid
    return Grid(np.asarray(fn(res), float), g.xmin, g.xmax, g.ymin, g.ymax, name=key,
                units=res.unit if unit is None else unit)


TABLE_HEADER = ["x", "y", "geoid_m", "Nxx_m_km2", "Nyy_m_km2", "Nxy_m_km2", "Sxx", "Syy", "Sxy", "S1", "S2",
                "azimuth_S1_deg", "azimuth_SH_deg", "Szz", "divergence", "max_shear", "regime"]


def node_table(res: GeoidStress, step: int = 1) -> np.ndarray:
    """One row per node (every ``step``-th in both directions): the columns of TABLE_HEADER.
    Stress columns are in ``res.unit``; regime 1 normal, 2 strike-slip, 3 thrust."""
    X, Y = res.grid.meshgrid()
    sl = (slice(None, None, max(1, int(step))), slice(None, None, max(1, int(step))))
    cols = [X, Y, res.grid.z, res.curvature_mkm2("xx"), res.curvature_mkm2("yy"), res.curvature_mkm2("xy"),
            res.sxx, res.syy, res.sxy, res.s1, res.s2, res.az1, res.az_sh, res.szz, res.divergence,
            res.max_shear, res.regime]
    arr = np.column_stack([np.asarray(c)[sl].ravel() for c in cols])
    return arr[np.isfinite(arr[:, 9])]


def _block_mean(a: np.ndarray, step: int):
    """Mean of the finite values in each ``step`` x ``step`` block (blocks start at node 0) and their count."""
    a = np.asarray(a, float)
    ny, nx = a.shape
    b = np.pad(a, ((0, -ny % step), (0, -nx % step)), constant_values=np.nan)
    b = b.reshape(b.shape[0] // step, step, b.shape[1] // step, step)
    fin = np.isfinite(b)
    cnt = fin.sum(axis=(1, 3))
    tot = np.where(fin, b, 0.0).sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan), cnt


def sh_change(az_sh: np.ndarray) -> Tuple[float, int]:
    """Mean absolute difference (degrees, 0..90) of the SH azimuth between neighbouring arrows of a
    lattice (rows and columns), and the number of neighbour pairs.  Unrelated directions give 45 on
    average; arrows that follow a coherent field give much less."""
    a = np.asarray(az_sh, float)
    d = [np.abs(np.mod(a[:, 1:] - a[:, :-1] + 90.0, 180.0) - 90.0).ravel(),
         np.abs(np.mod(a[1:, :] - a[:-1, :] + 90.0, 180.0) - 90.0).ravel()]
    d = np.concatenate(d)
    d = d[np.isfinite(d)]
    return (float(d.mean()) if d.size else float("nan")), int(d.size)


def axes_overlay(res: GeoidStress, step: int = 0, max_arrows: int = 350, average: bool = True) -> dict:
    """Arrow data for maps: one arrow per cell of ``step`` x ``step`` nodes (automatic when 0).

    ``average`` (default) averages S_xx, S_yy and S_xy over the cell and takes the principal axes of
    that mean tensor, placed at the centre of the cell's valid nodes; a cell needs at least half of its
    nodes valid.  The mean tensor does not depend on the axes.  ``average=False`` takes the single
    node in the middle of each cell: where the field changes within less than the
    arrow spacing those arrows are aliased samples.

    The result also holds ``sh_change`` (mean SH azimuth difference between neighbouring arrows, 45
    for unrelated directions), ``pairs`` and ``nodes`` (valid nodes behind each arrow)."""
    g = res.grid
    if step <= 0:
        step = max(1, int(np.ceil(np.sqrt(g.nx * g.ny / float(max_arrows)))))
    X, Y = g.meshgrid()
    if average and step > 1:
        valid = np.isfinite(res.sxx) & np.isfinite(res.syy) & np.isfinite(res.sxy)
        mxx, cnt = _block_mean(np.where(valid, res.sxx, np.nan), step)
        myy, _ = _block_mean(np.where(valid, res.syy, np.nan), step)
        mxy, _ = _block_mean(np.where(valid, res.sxy, np.nan), step)
        bx, _ = _block_mean(np.where(valid, X, np.nan), step)
        by, _ = _block_mean(np.where(valid, Y, np.nan), step)
        keep = cnt >= 0.5 * step * step
        mxx, myy, mxy = (np.where(keep, a, np.nan) for a in (mxx, myy, mxy))
        s1, s2, az = principal(mxx, myy, mxy)
        x, y, fxx, fyy, nodes = bx, by, mxx, myy, cnt.astype(float)
    else:
        sl = (slice(step // 2, None, step), slice(step // 2, None, step))
        x, y = X[sl], Y[sl]
        s1, s2, az = res.s1[sl], res.s2[sl], res.az1[sl]
        fxx, fyy = res.sxx[sl], res.syy[sl]
        nodes = np.ones_like(x, dtype=float)
    lattice_sh = np.where(np.isfinite(s1) & np.isfinite(s2), np.mod(az + 90.0, 180.0), np.nan)
    change, pairs = sh_change(lattice_sh)
    s1, s2, az, x, y, fxx, fyy, nodes = (np.asarray(a).ravel() for a in (s1, s2, az, x, y, fxx, fyy, nodes))
    ok = np.isfinite(s1) & np.isfinite(s2) & np.isfinite(x) & np.isfinite(y)
    return {"x": x[ok], "y": y[ok], "s1": s1[ok], "s2": s2[ok], "az1": az[ok], "fxx": fxx[ok], "fyy": fyy[ok],
            "nodes": nodes[ok], "spacing": step * min(g.dx, g.dy), "unit": res.unit, "step": step,
            "average": bool(average and step > 1), "sh_change": change, "pairs": pairs}


def arrows_text(ov: dict, length_unit: str = "m") -> str:
    """One line on how the arrows were made and how coherent they are."""
    if not ov or len(ov.get("x", [])) == 0:
        return ""
    how = (f"averaged over cells of {ov['step']} x {ov['step']} nodes" if ov.get("average")
           else f"one node every {ov['step']} nodes")
    line = f"Arrows: {len(ov['x'])}, {how} ({ov['spacing']:.4g} {length_unit} apart)."
    if ov.get("pairs", 0) >= 4 and np.isfinite(ov.get("sh_change", np.nan)):
        line += (f"  Neighbouring SH directions differ by {ov['sh_change']:.0f}° on average "
                 f"(45° for unrelated directions).")
    return line


ARROWS_HEADER = "x,y,S1,S2,azimuth_S1_deg,azimuth_SH_deg,nodes"


def arrows_table(ov: dict) -> np.ndarray:
    """The arrows as rows of ARROWS_HEADER (nodes: valid nodes averaged, 1 for single node arrows)."""
    return np.column_stack([ov["x"], ov["y"], ov["s1"], ov["s2"], ov["az1"], np.mod(ov["az1"] + 90.0, 180.0),
                            ov.get("nodes", np.ones(len(ov["x"])))])


# ============================================================================ input
def read_points(path: str, columns: Optional[Tuple[int, int, int]] = None, sheet: Optional[str] = None):
    """X, Y and geoid height from an Excel sheet or a text table (.dat, .txt, .csv, .xyz).

    Returns (x, y, n, header) where header lists the column names found (or letters).
    Columns are found by name (x/east/easting/utm_x, y/north/northing/utm_y, geoid/n/undulation/
    height) unless ``columns`` (zero based indices) is given; otherwise the first three numeric
    columns are used."""
    from ..gravred.fielddata import header_key, read_raw_rows
    import os
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xlsm") and sheet is None:
        from ..gravred.fielddata import guess_sheet
        sheet = guess_sheet(path)
    rows = read_raw_rows(path, sheet)
    rows = [r for r in rows if any(v not in (None, "") for v in r)]
    if not rows:
        raise ValueError("The file holds no rows.")

    def num(v):
        if v is None or v == "":
            return np.nan
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
        try:
            return float(str(v).strip().replace(",", "."))
        except ValueError:
            return None

    def numeric_row(r):
        vals = [num(v) for v in r]
        return sum(1 for v in vals if v is not None and np.isfinite(v)) >= 3 and all(v is not None for v in vals[:3])

    h = 0
    while h < len(rows) and not numeric_row(rows[h]):
        h += 1
    if h >= len(rows):
        raise ValueError("No rows with three numbers found.")
    header = [str(v) if v is not None else "" for v in rows[h - 1]] if h > 0 else []
    data = [[num(v) for v in r] for r in rows[h:]]
    ncol = max(len(r) for r in data)
    arr = np.full((len(data), ncol), np.nan)
    for i, r in enumerate(data):
        for j, v in enumerate(r):
            if v is not None:
                arr[i, j] = v
    if not header or len(header) < ncol:
        header = (header + [""] * ncol)[:ncol]
    names = [header_key(hh) for hh in header]
    if columns is None:
        def find(cands, exclude):
            for c in cands:
                for j, nm in enumerate(names):
                    if j not in exclude and nm == c:
                        return j
            for c in cands:
                if len(c) >= 3:
                    for j, nm in enumerate(names):
                        if j not in exclude and nm.startswith(c):
                            return j
            return None
        ix = find(["x", "utmx", "xutm", "east", "easting", "e", "dogu", "saga", "lon", "longitude"], set())
        ycands = ["y", "utmy", "yutm", "north", "northing", "kuzey", "yukari", "lat", "latitude"]
        if ix is not None and names[ix] in ("e", "east", "easting"):
            ycands.append("n")          # E, N: N is the northing here, not the geoid
        iy = find(ycands, {ix})
        iz = find(["geoid", "geoidheight", "geoidheights", "n", "undulation", "geoidundulation", "height",
                   "h", "z", "value", "jeoid"], {ix, iy})
        numeric = [j for j in range(ncol) if np.isfinite(arr[:, j]).mean() > 0.9]
        rest = [j for j in numeric if j not in (ix, iy, iz)]
        ix = ix if ix is not None else rest.pop(0)
        iy = iy if iy is not None else rest.pop(0)
        iz = iz if iz is not None else rest.pop(0)
        columns = (ix, iy, iz)
    ix, iy, iz = columns
    x, y, n = arr[:, ix], arr[:, iy], arr[:, iz]
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(n)
    labels = [hh or chr(ord("A") + j) for j, hh in enumerate(header)]
    return x[ok], y[ok], n[ok], labels, tuple(int(c) for c in columns)


def regular_grid_from_points(x, y, z, tol: float = 1e-6) -> Optional[Grid]:
    """The grid when the points fill a complete regular grid (any order), else None."""
    x, y, z = map(np.asarray, (x, y, z))
    span = max(np.ptp(x), np.ptp(y), 1.0)
    q = span * tol
    xu = np.unique(np.round(x / q) * q)
    yu = np.unique(np.round(y / q) * q)
    if xu.size < 4 or yu.size < 4 or xu.size * yu.size != z.size:
        return None
    dxs, dys = np.diff(xu), np.diff(yu)
    if np.ptp(dxs) > 1e-3 * dxs.mean() or np.ptp(dys) > 1e-3 * dys.mean():
        return None
    ix = np.searchsorted(xu, np.round(x / q) * q)
    iy = np.searchsorted(yu, np.round(y / q) * q)
    zz = np.full((yu.size, xu.size), np.nan)
    zz[iy, ix] = z
    if np.isnan(zz).any():
        return None
    return Grid(zz, xu[0], xu[-1], yu[0], yu[-1])


def looks_geographic(x, y) -> bool:
    """True when x, y look like longitude and latitude in degrees (a span of a few degrees within the
    ranges of both), which this tool cannot use: derivatives need projected coordinates."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return bool(x.size and -180.0 <= x.min() and x.max() <= 360.0 and -90.0 <= y.min() and y.max() <= 90.0
                and np.ptp(x) < 60.0 and np.ptp(y) < 60.0)


def suggest_spacing(x, y) -> float:
    """Median distance to the nearest other point."""
    from scipy.spatial import cKDTree
    pts = np.column_stack([x, y])
    if len(pts) < 3:
        return 1.0
    d, _ = cKDTree(pts).query(pts, k=2)
    return float(np.median(d[:, 1]))


GRIDDING = {
    "rbf_tps": ("Thin plate spline (recommended: smallest error of the second derivatives)",
                dict(method="rbf", kernel="thin_plate_spline", smoothness=0.0, neighbors=200)),
    "cubic": ("Clough-Tocher cubic (fast)", dict(method="cubic")),
    "mincurv": ("Minimum curvature, no tension", dict(method="mincurv", tension=0.0)),
    "linear": ("Delaunay linear (not advised: kinks at the triangle edges)", dict(method="linear")),
}


def _largest_rectangle(mask: np.ndarray):
    """(r0, r1, c0, c1) inclusive bounds of the largest all True axis-aligned rectangle."""
    ny, nx = mask.shape
    heights = np.zeros(nx, int)
    best, out = 0, (0, ny - 1, 0, nx - 1)
    for r in range(ny):
        heights = np.where(mask[r], heights + 1, 0)
        stack = []
        for c in range(nx + 1):
            h = heights[c] if c < nx else 0
            start = c
            while stack and stack[-1][1] >= h:
                s0, hh = stack.pop()
                area = hh * (c - s0)
                if area > best:
                    best, out = area, (r - hh + 1, r, s0, c - 1)
                start = s0
            stack.append((start, h))
    return out


def grid_points(x, y, z, spacing: Optional[float] = None, method: str = "rbf_tps", area: str = "inside"):
    """Regular grid of the geoid heights.

    Points that already fill a regular grid are used as they are.  Otherwise (e.g. a geographic
    model grid projected to UTM) they are interpolated on a grid of ``spacing`` (median distance to
    the nearest point when None).  ``area="inside"`` keeps the largest rectangle inside the data, so
    no node is extrapolated; ``"box"`` keeps the bounding box and blanks the nodes outside the data.
    Returns (grid, description).
    """
    from . import gridding as GD
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    reg = regular_grid_from_points(x, y, z)
    if reg is not None and (spacing is None or abs(spacing - reg.dx) <= 1e-6 * reg.dx):
        return reg, f"The points form a regular {reg.nx} x {reg.ny} grid; used as given (no interpolation)."
    if method not in GRIDDING:
        raise ValueError(f"method must be one of {tuple(GRIDDING)}")
    h = float(spacing) if spacing else suggest_spacing(x, y)
    if h <= 0:
        raise ValueError("The grid spacing must be positive.")
    nx = int(np.floor(np.ptp(x) / h)) + 1
    ny = int(np.floor(np.ptp(y) / h)) + 1
    if nx * ny > 4_000_000:
        raise ValueError(f"{nx} x {ny} nodes is too many; use a larger spacing.")
    if nx < 4 or ny < 4:
        raise ValueError("The spacing leaves fewer than 4 nodes in a direction.")
    xs = x.min() + np.arange(nx) * h
    ys = y.min() + np.arange(ny) * h
    from scipy.spatial import Delaunay
    tri = Delaunay(np.column_stack([x, y]))
    XS, YS = np.meshgrid(xs, ys)
    inside = tri.find_simplex(np.column_stack([XS.ravel(), YS.ravel()])) >= 0
    inside = inside.reshape(XS.shape)
    if area == "inside":
        r0, r1, c0, c1 = _largest_rectangle(inside)
        xs, ys = xs[c0:c1 + 1], ys[r0:r1 + 1]
        inside = inside[r0:r1 + 1, c0:c1 + 1]
        if xs.size < 4 or ys.size < 4:
            raise ValueError("The data cover too small an area for this spacing.")
    label, opts = GRIDDING[method]
    opts = dict(opts)
    m = opts.pop("method")
    g = GD.grid_scattered(x, y, z, xs.size, ys.size, xs[0], xs[-1], ys[0], ys[-1], method=m, **opts)
    zz = np.asarray(g.z, float).copy()
    zz[~inside] = np.nan
    out = Grid(zz, xs[0], xs[-1], ys[0], ys[-1], name="geoid")
    blanks = int(np.isnan(zz).sum())
    desc = (f"{len(x)} scattered points gridded by {label.split(' (')[0].lower()} on {xs.size} x {ys.size} nodes, "
            f"spacing {h:.6g}" + (f"; {blanks} nodes outside the data blanked." if blanks else "."))
    return out, desc
