"""Tools added to the menus of Potensoft 1.0: separation, edges, derivatives, spectra and grid utilities.

Registered into :data:`potensoft.gui.operations.OPERATIONS` when that module
is imported.  The numerical work is in :mod:`potensoft.core.separation`,
:mod:`potensoft.core.enhance`, :mod:`potensoft.core.spectrum` and
:mod:`potensoft.core.gridops`; docs/ADDED_TOOLS.md gives the method, the
conventions and the source of each.
"""
from __future__ import annotations

import numpy as np

from ..core import enhance as EN
from ..core import gridops as GO
from ..core import separation as SEP
from ..core.fft import Padding
from ..core.spectrum import autocorrelation_map, spectrum_maps
from .operations import DETREND, OpResult, Operation, Param, register

PAD = dict(uses_padding=True)
GM = "Gravity & Magnetic Tools"
ED = "Edge Detection Tools"
_HMETHOD = Param("hmethod", "Horizontal derivatives", "choice", "fd",
                 choices=[("fd", "Central differences"), ("fft", "FFT")])
_SAVE_ALL = Param("save_all", "Also save the other grids", "bool", False)


def _pad(padding):
    return padding or Padding()


# ============================================================================ regional / residual: FEM
def _fem(grid, n_nodes=8, mode="node", window=3, nodes="", outside="blank", **kw):
    pts = SEP.parse_nodes(nodes, int(n_nodes))
    r = SEP.fem_regional(grid, int(n_nodes), pts, mode, int(window), outside)
    res = OpResult([(r.regional, "regional"), (r.residual, "residual")], r.report())
    res.extra["nodes"] = r.nodes
    res.extra["tables"] = [("nodes", ["node", "x", "y", "value"],
                            np.column_stack([np.arange(1, len(r.nodes) + 1), r.nodes, r.values]))]
    return res


register(Operation(
    "sep_fem", "Finite Element Regional (FEM)", (GM, "Regional-Residual Separation", "Finite Element Method"), _fem, [
        Param("n_nodes", "Element", "choice", 8, choices=[(8, "8 nodes, quadratic (Mallick and Sharma)"),
                                                          (12, "12 nodes, cubic")]),
        Param("mode", "Node values", "choice", "node", choices=list(SEP.NODE_MODES.items())),
        Param("window", "Window for node values (cells, odd)", "int", 3, 1, 51),
        Param("nodes", "Node positions 'x y; x y; ...' (blank = grid corners and edge points)", "text", "",
              help="Anticlockwise from the south west corner. Click near a node on the input preview to move it."),
        Param("outside", "Grid nodes outside the element", "choice", "blank",
              choices=[("blank", "Blank"), ("extrapolate", "Extrapolate")]),
    ], dialog="pick_nodes",
    help="Regional field from the values at the nodes of one serendipity element and its shape functions "
         "(Mallick and Sharma, 1999; Kaftan et al., 2005). The regional is the first output, the residual the second; "
         "the node table is saved as CSV. Put the nodes where the field is regional, not on anomalies: click on the "
         "input map to move the nearest node. A window statistic (local plane fit recommended) keeps one noisy "
         "reading from tilting the whole regional.",
    keywords="fem finite element regional residual separation mallick sharma kaftan serendipity node"))


# ============================================================================ Hilbert transforms, gradient tensor
def _hilbert(grid, detrend=False, padding=None, **kw):
    hx, hy = EN.hilbert_transforms(grid, _pad(padding), detrend)
    return OpResult([(hx, "hilbert x"), (hy, "hilbert y")])


register(Operation("gm_hilbert", "Hilbert Transforms (Hx, Hy)", (GM, "Hilbert Transforms"), _hilbert, [DETREND],
                   help="Generalised Hilbert transforms with multipliers -i kx/|k| and -i ky/|k| (Nabighian, 1984). "
                        "With this sign the vertical derivative equals Hx(dx) + Hy(dy).",
                   keywords="hilbert riesz nabighian generalized monogenic", **PAD))


def _tensor(grid, length_unit="m", detrend=False, padding=None, **kw):
    t = EN.gradient_tensor(grid, length_unit, _pad(padding), detrend)
    unit = {"m": "Eotvos", "km": "Eotvos"}.get(length_unit, "mGal per length unit")
    return OpResult([(t["zz"], "Tzz")] + [(t[c], "T" + c) for c in ("xx", "xy", "xz", "yy", "yz")],
                    f"Tensor components in {unit}; Txx + Tyy + Tzz = 0.")


register(Operation("gm_tensor", "Gravity Gradient Tensor", (GM, "Gravity Gradient Tensor"), _tensor, [
    Param("length_unit", "Grid length unit", "choice", "m", choices=[("m", "metres (output in Eotvos)"),
                                                                     ("km", "kilometres (output in Eotvos)"),
                                                                     ("other", "other (mGal per unit)")]),
    DETREND],
    help="All six gradients of a gravity anomaly (mGal) computed in the wavenumber domain: Txx, Txy, Txz, Tyy, "
         "Tyz, Tzz, z down.",
    keywords="tensor gradiometry eotvos ftg txx tzz", **PAD))


# ============================================================================ second vertical derivative operators
def _svd(grid, operator="elkins", detrend=False, **kw):
    if operator == "laplace_fd":
        return OpResult([(EN.second_vertical_laplace_fd(grid, detrend), "result")])
    return OpResult([(EN.second_vertical_operator(grid, operator, detrend), "result")])


register(Operation("der_svd_ops", "Second Vertical Derivative (classical operators)",
                   ("Derivatives", "Second Vertical Derivative (operators)"), _svd, [
                       Param("operator", "Operator", "choice", "elkins", choices=[
                           ("elkins", "Elkins: (44 g0 + 16 c1 - 12 c2 - 48 c5) / (62 s^2)"),
                           ("baranov", "Baranov: (144 g0 - 185 c1 + 40 c2 + c5) / (25 s^2)"),
                           ("haalck", "Haalck: (12 g0 - 8 c1 - 4 c2) / (4 s^2)"),
                           ("laplace", "5-point Laplace: 4 (g0 - c1) / s^2"),
                           ("laplace_fd", "-(gxx + gyy) by central differences")]),
                       DETREND],
                   help="Grid operators for d2g/dz2 = -(gxx + gyy) from ring means around each node: c1 at distance s, "
                        "c2 at s sqrt 2, c5 at s sqrt 5 (s the node spacing; square cells needed). They are local and "
                        "need no FFT; the border band is blank. Each gives exactly -4 for g = x^2 + y^2. The FFT "
                        "derivative (dz Derivative, order 2) is the accurate one; these are kept for comparison "
                        "with published maps.",
                   keywords="second vertical derivative elkins baranov haalck laplace svd operator"))


# ============================================================================ edge enhancement
def _localwn(grid, detrend=False, hmethod="fd", save_all=False, padding=None, **kw):
    r = EN.local_wavenumber(grid, _pad(padding), detrend, hmethod)
    outs = [(r["result"], "result")]
    if save_all:
        outs.append((r["depth"], "depth (1 over k)"))
    return OpResult(outs, "Local wavenumber in radians per length unit; over a contact the depth is about 1 / k at "
                          "its maximum.")


register(Operation("edge_localwn", "Local Wavenumber", (ED, "Local Wavenumber"), _localwn,
                   [DETREND, _HMETHOD, Param("save_all", "Also save 1 / k (depth for a contact)", "bool", False)],
                   help="k = (fxz fx + fyz fy + fzz fz) / (fx^2 + fy^2 + fz^2) (Smith et al., 1998). Maxima trace "
                        "contacts; 1 / k at a maximum estimates the depth of a contact.",
                   keywords="local wavenumber spi source parameter imaging depth", **PAD))


def _nstd(grid, window=3, detrend=False, hmethod="fd", padding=None, **kw):
    return OpResult([(EN.normalized_standard_deviation(grid, int(window), _pad(padding), detrend, hmethod), "result")])


register(Operation("edge_nstd", "Normalized Standard Deviation (NSTD)", (ED, "Normalized Standard Deviation"), _nstd,
                   [Param("window", "Window (nodes, odd)", "int", 3, 3, 51), DETREND, _HMETHOD],
                   help="std(dz) / (std(dx) + std(dy) + std(dz)) in a moving window (Cooper and Cowan, 2008). Larger "
                        "windows smooth more; the border band of half a window is blank.",
                   keywords="nstd normalized standard deviation edges cooper cowan", **PAD))


def _tdx(grid, detrend=False, hmethod="fd", padding=None, **kw):
    return OpResult([(EN.balanced_horizontal_derivative(grid, _pad(padding), detrend, hmethod), "result")])


register(Operation("edge_tdx", "Balanced Horizontal Derivative (TDX)", (ED, "Balanced Horizontal Derivative"), _tdx,
                   [DETREND, _HMETHOD],
                   help="TDX = atan(THDR / |dz|) (Cooper and Cowan, 2006): 0 to pi/2, highest over edges whatever the "
                        "amplitude of the anomaly.",
                   keywords="tdx balanced horizontal derivative phase edges", **PAD))


def _curv(grid, detrend=False, hmethod="fd", save_all=False, padding=None, **kw):
    r = EN.profile_curvature(grid, _pad(padding), detrend, hmethod)
    outs = [(r["result"], "result")]
    if save_all:
        outs += [(r["balanced"], "balanced profile curvature"), (r["balanced_as"], "balanced analytic signal"),
                 (r["as"], "analytic signal")]
    return OpResult(outs)


register(Operation("edge_curv", "Profile Curvature", (ED, "Profile Curvature"), _curv,
                   [DETREND, _HMETHOD, Param("save_all", "Also save balanced curvature, balanced and plain analytic "
                                                         "signal", "bool", False)],
                   help="Curvature of the field surface along the gradient, (fxx fx^2 + 2 fxy fx fy + fyy fy^2) / "
                        "(p (1 + p)^1.5), p = fx^2 + fy^2. The 1 + p term mixes data and length units, so read the "
                        "pattern, not the values. The balanced versions divide by the local amplitude from the 2-D "
                        "Hilbert transforms and equalise weak and strong anomalies.",
                   keywords="profile curvature balanced analytic signal", **PAD))


def _nfg(grid, depth=0.0, regularization=0.0, detrend=False, padding=None, **kw):
    return OpResult([(EN.normalized_full_gradient(grid, depth, regularization, _pad(padding), detrend), "result")])


register(Operation("edge_nfg", "Normalized Full Gradient (map at one depth)", (ED, "Normalized Full Gradient"), _nfg, [
    Param("depth", "Depth (length units, 0 = the observation level)", "length", 0.0, 0.0),
    Param("regularization", "Downward stabilisation alpha (0 = none)", "float", 0.0, 0.0, decimals=6),
    DETREND],
    help="Analytic signal of the field continued down to the depth, divided by its mean over the map. Values well "
         "above 1 point to sources near that depth. For profiles, Profile > Profile Processing Tools has the full NFG "
         "section (Berezkin's method).",
    keywords="nfg normalized full gradient berezkin depth", **PAD))


def _maxspot(grid, apply_to="hgm", min_level=2, exact=False, max_points=None, min_fraction=0.05, padding=None, **kw):
    src = grid
    if apply_to == "hgm":
        from ..core.edges import horizontal_gradient_magnitude
        src = horizontal_gradient_magnitude(grid)["result"]
    pts = EN.maxspot(src, int(min_level), bool(exact), max_points, float(min_fraction or 0.0))
    out = EN.maxspot_grid(grid, pts)
    res = OpResult([(out, "maxspot")], f"{len(pts)} maxima found (columns x, y, value, significance in the CSV table).")
    res.extra["points"] = (pts[:, 0], pts[:, 1], pts[:, 3], "Maxspot significance")
    res.extra["tables"] = [("maxspot", ["x", "y", "value", "significance"], pts)]
    return res


register(Operation("edge_maxspot", "Maxspot: Locate Gradient Maxima", (ED, "Maxspot (gradient maxima)"), _maxspot, [
    Param("apply_to", "Search maxima of", "choice", "hgm",
          choices=[("hgm", "the horizontal gradient magnitude of the grid"), ("grid", "the grid itself")]),
    Param("min_level", "Smallest significance (1 to 4)", "int", 2, 1, 4,
          help="Maxima of significance 1 also appear on the flanks of every anomaly (rows or columns crossing "
               "its slope); from 2 on they follow the contacts."),
    Param("exact", "Only this significance", "bool", False),
    Param("max_points", "Largest number of maxima (blank = all)", "int", None, 1, 10 ** 7, optional=True),
    Param("min_fraction", "Ignore maxima lower than this fraction of the highest (0 = keep all)",
          "float", 0.05, 0.0, 1.0),
],
    help="Blakely and Simpson (1986): each node is compared with its neighbours along the row, the column and both "
         "diagonals; the number of directions in which it is a maximum is its significance (1 to 4), and a parabola "
         "gives the position and height of the maximum. Use the horizontal gradient of a pseudo gravity or gravity "
         "grid to trace contacts. The points are shown on the map and saved as a CSV table.",
    keywords="maxspot blakely simpson maxima horizontal gradient contacts lineaments"))


IMG = (ED, "Image Edge Detectors")


def _sobel(grid, **kw):
    return OpResult([(EN.sobel_magnitude(grid), "result")])


def _multi(grid, levels=3, **kw):
    return OpResult([(EN.multi_edge(grid, int(levels)), "result")])


def _log(grid, sigma=2.0, **kw):
    return OpResult([(EN.log_edges(grid, sigma), "result")])


def _canny(grid, sigma=1.414, **kw):
    return OpResult([(EN.canny_edges(grid, sigma), "result")])


register(Operation("edge_sobel", "Sobel Gradient Magnitude", IMG + ("Sobel",), _sobel, [],
                   help="Gradient magnitude from the 3 x 3 Sobel kernels, scaled to data units per length unit. The "
                        "outer ring of nodes is blank.", keywords="sobel edge image"))
register(Operation("edge_multi", "Multi-scale Sobel Edges", IMG + ("Multi Edge",), _multi,
                   [Param("levels", "Levels", "int", 3, 1, 10)],
                   help="Sobel responses smoothed level by level with a binomial kernel, keeping "
                        "the smaller response at each node, so that only edges present at every scale stay strong.",
                   keywords="multi edge sobel wavelet scale"))
register(Operation("edge_log", "Laplacian of Gaussian Edges", IMG + ("Laplacian of Gaussian",), _log,
                   [Param("sigma", "Gaussian sigma (cells)", "float", 2.0, 0.3, 50.0)],
                   help="Zero crossings of the Laplacian of Gaussian (Marr and Hildreth, 1980) with MATLAB's default "
                        "threshold: 1 on edges, 0 elsewhere.", keywords="log marr hildreth zero crossing edge"))
register(Operation("edge_canny", "Canny Edges", IMG + ("Canny",), _canny,
                   [Param("sigma", "Gaussian sigma (cells)", "float", 1.414, 0.3, 50.0)],
                   help="Canny (1986) detector with MATLAB's default thresholds (70 % of nodes below the high threshold, "
                        "low = 0.4 high): 1 on edges, 0 elsewhere.", keywords="canny edge image"))


# ============================================================================ spectrum maps and autocorrelation
def _spec2d(grid, window="hann", padding=None, **kw):
    a, p = spectrum_maps(grid, None if window == "hann" else _pad(padding))
    return OpResult([(a, "amplitude spectrum"), (p, "power spectrum")],
                    "Axes: frequency in cycles per length unit (east, north), zero at the centre.")


register(Operation("an_spec2d", "2-D Amplitude and Power Spectrum Maps", ("Analysis", "2-D Spectrum Maps"), _spec2d, [
    Param("window", "Edge treatment", "choice", "hann", choices=[("hann", "Hann window, no padding"),
                                                                 ("pad", "Padding as set below")])],
    help="log10(|F| / N + 1) and log10(|F|^2 / N + 1) of the mean-removed grid. Directional trends show as elongated "
         "patterns through the centre.", keywords="spectrum 2d amplitude power fft map", **PAD))


def _autocorr(grid, max_lag=0.5, **kw):
    return OpResult([(autocorrelation_map(grid, max_lag), "autocorrelation")],
                    "Lags in length units; 1 at zero lag.")


register(Operation("an_autocorr", "Autocorrelation Map", ("Analysis", "Autocorrelation Map"), _autocorr, [
    Param("max_lag", "Largest lag (fraction of the grid size)", "float", 0.5, 0.05, 1.0)],
    help="Normalised linear autocorrelation of the mean-removed grid (zero padded, divided by the number of "
         "overlapping nodes). Its shape shows the typical size and the elongation of anomalies.",
    keywords="autocorrelation correlation lag anisotropy"))


# ============================================================================ grid utilities
def _extend(grid, padding=None, **kw):
    return OpResult([(GO.extend_grid(grid, _pad(padding)), "extended grid")],
                    "The grid as the FFT tools see it after padding (choose the method below).")


register(Operation("grid_extend", "Extend (Pad) Grid", ("Grid", "Extend (Pad) Grid"), _extend, [],
                   help="Writes the grid with the padding that the FFT tools add, for use in other programs or to see "
                        "what a padding method does.",
                   keywords="expand augment pad extend fft border", **PAD))
