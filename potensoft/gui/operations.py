"""Registry of every processing operation exposed in the GUI.

Each :class:`Operation` declares its menu location (mirroring Potensoft's
menus), its parameters and a ``run`` function returning one or more output
grids.  The generic operation dialog builds its form and live preview from
this description, so every MATLAB GUI has a counterpart here.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ..core import edges as ED
from ..core import filters_freq as FF
from ..core import filters_spatial as FS
from ..core import gridops as GO
from ..core import noise as NZ
from ..core import restoration as RS
from ..core import transforms as TR
from ..core.fft import DIRECTION_PADDING, Padding
from ..core.grid import Grid
from ..core.trend import remove_trend, trend_equation


@dataclass
class Param:
    name: str
    label: str
    kind: str = "float"         # float, int, freq, angle, length, choice, bool, text, kernel, grid, point
    default: object = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    choices: Optional[List] = None      # list of values or (value, label) pairs
    help: str = ""
    optional: bool = False
    decimals: Optional[int] = None


@dataclass
class OpResult:
    outputs: List[Tuple[Grid, str]]          # (grid, role) ; first is the main result
    message: str = ""
    extra: dict = field(default_factory=dict)


@dataclass
class Operation:
    id: str
    title: str
    menu: Tuple[str, ...]
    run: Callable[..., OpResult]
    params: List[Param] = field(default_factory=list)
    preview: str = "grid"               # 'grid', 'freq' (filter response + spectrum), 'kernel', 'none'
    response: Optional[Callable] = None  # for preview 'freq': f(grid, params) -> H(KX, KY, K)
    help: str = ""
    legacy: str = ""
    uses_padding: bool = False
    padding: Padding = field(default_factory=Padding)     # the edge treatment the dialog starts with
    defaults: Optional[Callable[[Grid], dict]] = None
    dialog: str = "generic"
    keywords: str = ""
    spectrum_of_output: bool = True     # preview 'freq': also draw the spectrum of the first output
    spectrum_zoom: float = 0.0          # preview 'freq': > 0 ends the spectrum at this times the highest cut-off
                                        # and the |H| map at half of that
    out_name: str = ""                  # default output suffix; empty: from the title

    def default_params(self, grid: Optional[Grid] = None) -> dict:
        d = {p.name: p.default for p in self.params}
        if grid is not None and self.defaults is not None:
            d.update(self.defaults(grid))
        return d


# Tools that Potensoft 1.0 did not have.  The dialogs and the tool reference of the guide say so.
ADDED_TOOLS = frozenset(
    "an_autocorr an_spec2d der_svd_ops edge_canny edge_curv edge_localwn edge_log edge_maxspot edge_multi edge_nfg "
    "edge_nstd edge_sobel edge_tdx geoid_stress ggm_tc gm_hilbert gm_tensor gravred grid_digitize grid_extend "
    "grid_matrix grid_trim iface_fwd iface_inv import_global model2d model3d prof_tools sep_fem".split())

OPERATIONS: Dict[str, Operation] = {}
MENU_ORDER = [
    "Gravity Reduction", "3-D Modeling", "2-D Modeling", "Grid", "Profile", "Spatial Domain Filters",
    "Frequency Domain Filters",
    "Gravity & Magnetic Tools", "Derivatives", "Edge Detection Tools", "Euler Decon & Wavelet Trans.", "Analysis",
]


def register(op: Operation) -> Operation:
    OPERATIONS[op.id] = op
    return op


def _one(g: Grid, role="result", msg="") -> OpResult:
    return OpResult([(g, role)], msg)


PAD = dict(uses_padding=True)
PAD_DIRECTION = dict(uses_padding=True, padding=DIRECTION_PADDING)   # operators that divide by a direction factor
DETREND = Param("detrend", "Remove first-order trend", "bool", False)
DETREND_ON = Param("detrend", "Remove first-order trend", "bool", True,
                   help="Potensoft removed a linear trend before this transformation.  The plane is not added back: untick "
                        "this for a grid whose regional field was already removed.")
INC = Param("inc", "Geomagnetic inclination (deg)", "angle", 55.0, -90, 90)
DEC = Param("dec", "Geomagnetic declination (deg)", "angle", 5.0, -360, 360)
MINC = Param("mag_inc", "Magnetisation inclination (blank = induced)", "angle", None, -90, 90, optional=True)
MDEC = Param("mag_dec", "Magnetisation declination (blank = induced)", "angle", None, -360, 360, optional=True)


# ============================================================================ frequency filters
def _freq_op(key: str):
    spec = FF.FILTERS[key]
    params = []
    for p in spec.params:
        kind = p["kind"]
        if kind == "choice":
            params.append(Param(p["name"], p["label"], "choice", p["default"], choices=p["choices"]))
        elif kind == "int":
            params.append(Param(p["name"], p["label"], "int", p["default"], p.get("minimum"), p.get("maximum")))
        elif kind == "angle":
            params.append(Param(p["name"], p["label"], "angle", p["default"], -360, 360))
        elif kind == "length":
            params.append(Param(p["name"], p["label"], "length", p["default"], 0.0, None))
        else:
            params.append(Param(p["name"], p["label"], "freq", p["default"], 0.0, None, optional=p.get("optional", False)))
    params.append(Param("save_filter", "Also save the filter grids", "bool", False, help="Writes |H| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option)."))

    def run(grid, padding=None, **kw):
        save = kw.pop("save_filter", False)
        out = FF.filter_grid(grid, key, padding=padding or Padding(), **kw)
        res = [(out, "result")]
        if save:
            from ..core.fft import filter_response_grid, impulse_response
            resp = FF.build_response(key, grid, **kw)
            fx, fy, H = filter_response_grid(grid.shape, grid.dx, grid.dy, resp, padding or Padding())
            res.append((Grid(H.real, fx[0], fx[-1], fy[0], fy[-1], name=f"{key}_frequency"), "filter (frequency)"))
            k = impulse_response(grid.shape, grid.dx, grid.dy, resp)
            res.append((grid.copy(z=k, name=f"{key}_spatial"), "filter (spatial)"))
        return OpResult(res, f"H(f): {spec.formula}")

    def response(grid, params):
        kw = {k: v for k, v in params.items() if k != "save_filter"}
        return FF.build_response(key, grid, **kw)

    group = spec.group
    menu = ("Frequency Domain Filters", group, spec.title) if group else ("Frequency Domain Filters", spec.title)
    title = f"{spec.title} ({group.replace(' Filters', '')})" if group else spec.title
    register(Operation(f"ff_{key}", title, menu, run, params, preview="freq", response=response,
                       help=f"Response: {spec.formula}.  "
                            "Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).",
                       legacy=spec.legacy, defaults=lambda g, k=key: FF.scaled_defaults(k, g),
                       keywords="fft filter " + group, **PAD))


for _key in ["ideal_lp", "ideal_hp", "ideal_bp", "ideal_bs", "tanh_lp", "tanh_hp", "tanh_bp", "tanh_bs",
             "gauss_lp", "gauss_hp", "butter_lp", "butter_hp", "log", "cosroll_lp", "cosroll_hp",
             "dircos_reject", "dircos_pass", "dir_pass", "dir_reject", "bell_lp", "bell_hp", "strike"]:
    _freq_op(_key)


def _wiener(grid, sigma=1.0, gamma=10.0, alpha=1.0, blur_size=10, demo_blur=True, **kw):
    out, blurred = RS.wiener_restore(grid, sigma, gamma, alpha, int(blur_size), 16.0, demo_blur)
    res = [(out, "result")]
    if blurred is not None:
        res.append((blurred, "blurred input"))
    return OpResult(res)


register(Operation("ff_wiener", "Wiener Filter", ("Frequency Domain Filters", "Wiener Filter"), _wiener, [
    Param("sigma", "Sigma (noise level)", "float", 1.0, 0.0),
    Param("gamma", "Gamma (max. inverse gain)", "float", 10.0, 1e-6),
    Param("alpha", "Alpha (1 = Wiener, 0 = inverse)", "float", 1.0, 0.0, 1.0),
    Param("blur_size", "Blur kernel size (cells)", "int", 10, 1, 50),
    Param("demo_blur", "Blur the input first (Potensoft behaviour)", "bool", True),
], help="Wiener restoration as in Potensoft: a box blur of the given size (divided by 16) is "
        "deconvolved.  Untick the first option to deconvolve the input itself.", legacy="wiener.m"))


def _wiener_smooth(grid, size=5, **kw):
    return _one(RS.wiener_smooth(grid, int(size)))


register(Operation("ff_wiener_adaptive", "Adaptive Wiener Smoothing",
                   ("Frequency Domain Filters", "Adaptive Wiener Smoothing"), _wiener_smooth,
                   [Param("size", "Window size (cells)", "int", 5, 3, 51)],
                   help="Local-statistics Wiener noise filter (scipy.signal.wiener).  New in PotensoftPy."))


# ============================================================================ spatial filters
SP_BOUNDARY = Param("boundary", "Boundary", "choice", "replicate",
                    choices=[(k, v) for k, v in FS.BOUNDARY_LABELS.items()])
SP_OPER = Param("operation", "Operation", "choice", "conv", choices=[("conv", "Convolution"), ("corr", "Correlation")])


def _spatial_op(key):
    pre = FS.PRESETS[key]

    def run(grid, kernel=None, boundary="replicate", operation="conv", normalize=pre.normalize, **kw):
        k = np.asarray(kernel if kernel is not None else pre.array, dtype=float)
        return _one(FS.convolve_grid(grid, k, boundary, operation, normalize, key))

    register(Operation(f"sf_{key}", f"{pre.group.replace(' Filters', '')}: {pre.title}",
                       ("Spatial Domain Filters", pre.group, pre.title), run, [
                           Param("kernel", "Kernel", "kernel", [list(r) for r in pre.kernel]),
                           Param("normalize", "Normalise kernel by its sum", "bool", pre.normalize),
                           SP_BOUNDARY, SP_OPER],
                       preview="kernel", legacy=pre.legacy, keywords="convolution kernel 3x3",
                       help="3x3 convolution filter (MATLAB imfilter semantics).  Edit the cells to modify it."))


for _key in FS.PRESETS:
    _spatial_op(_key)


def _user_kernel(grid, kernel=None, boundary="replicate", operation="conv", normalize=False, **kw):
    return _one(FS.convolve_grid(grid, np.asarray(kernel, dtype=float), boundary, operation, normalize, "user"))


register(Operation("sf_user", "User Defined Filter", ("Spatial Domain Filters", "User Defined Filters"),
                   _user_kernel, [Param("kernel", "Kernel (up to 11 x 11)", "kernel", [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
                                        maximum=11),
                                  Param("normalize", "Normalise kernel by its sum", "bool", False),
                                  SP_BOUNDARY, SP_OPER],
                   preview="kernel", legacy="spatial_user_defined.m"))


# ============================================================================ gravity & magnetic tools
def _quiet(fn, *args):
    """Run a transformation whose low inclination warning the dialog shows as a message instead."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TR.LowInclinationWarning)
        return fn(*args)


def _rtp(grid, inc, dec, mag_inc=None, mag_dec=None, detrend=True, padding=None, **kw):
    return _one(_quiet(TR.reduction_to_pole, grid, inc, dec, mag_inc, mag_dec, detrend, padding or DIRECTION_PADDING),
                msg=TR.low_inclination_message("Reduction to the pole", inc, inc if mag_inc is None else mag_inc))


def _rte(grid, inc, dec, mag_inc=None, mag_dec=None, detrend=False, padding=None, **kw):
    return _one(TR.reduction_to_equator(grid, inc, dec, mag_inc, mag_dec, detrend, padding or DIRECTION_PADDING))


def _theta_resp(grid, p):
    tf = TR.direction_theta(p["inc"], p["dec"])
    tm = TR.direction_theta(p["inc"] if p.get("mag_inc") is None else p["mag_inc"],
                            p["dec"] if p.get("mag_dec") is None else p["mag_dec"])
    return lambda KX, KY, K: 1.0 / (tf(KX, KY, K) * tm(KX, KY, K))


GM = "Gravity & Magnetic Tools"
register(Operation("gm_rtp", "Reduction to the Pole", (GM, "RTP"), _rtp, [INC, DEC, MINC, MDEC, DETREND_ON],
                   preview="freq", response=_theta_resp, legacy="RTP.m, reduction_pole.m",
                   help="H = 1 / (Theta_m Theta_f).  Leave the magnetisation direction blank for induced magnetisation.  "
                        "Unstable near the magnetic equator: the tool warns for induced sources below an inclination of "
                        "18 degrees and refuses below 1.8 degrees; use the reduction to the equator there.",
                   keywords="rtp pole reduction magnetic", **PAD_DIRECTION))
register(Operation("gm_rte", "Reduction to the Equator", (GM, "RTE"), _rte, [INC, DEC, MINC, MDEC, DETREND],
                   legacy="RTE.m, reduction_equator.m", help="H = Theta_f0 Theta_m0 / (Theta_f Theta_m).  Stable at every inclination.",
                   keywords="rte equator", **PAD_DIRECTION))


def _pg(grid, inc, dec, density, magnetization, mag_inc=None, mag_dec=None, detrend=True, padding=None, **kw):
    low = TR.low_inclination_message("Pseudo gravity", inc, inc if mag_inc is None else mag_inc)
    return _one(_quiet(TR.pseudo_gravity, grid, inc, dec, density, magnetization, mag_inc, mag_dec, detrend,
                       padding or DIRECTION_PADDING),
                msg="Result in mGal (input nT, lengths in m)." + (" " + low if low else ""))


def _pm(grid, inc, dec, density, magnetization, mag_inc=None, mag_dec=None, detrend=True, padding=None, **kw):
    return _one(TR.pseudo_magnetic(grid, inc, dec, density, magnetization, mag_inc, mag_dec, detrend, padding or Padding()),
                msg="Result in nT (input mGal, lengths in m).")


_DEN = Param("density", "Density contrast (g/cm3)", "float", 0.5, 1e-6)
_MAG = Param("magnetization", "Magnetisation intensity (emu/cm3 = gauss)", "float", 0.002, 1e-9, decimals=6)
register(Operation("gm_pseudograv", "Pseudo-gravity", (GM, "PseudoGravity"), _pg,
                   [INC, DEC, _DEN, _MAG, MINC, MDEC, DETREND_ON], legacy="pseudo_gravity.m, pse_grav.m",
                   help="Poisson relation: g = (G rho / J) * vertical integral of RTP(T).  1 emu/cm3 = 1000 A/m.",
                   **PAD_DIRECTION))
register(Operation("gm_pseudomag", "Pseudo-magnetic", (GM, "PseudoMagnetic"), _pm,
                   [INC, DEC, _DEN, _MAG, MINC, MDEC, DETREND_ON], legacy="pseudo_magnetic.m, pse_mag.m",
                   help="Inverse of pseudo-gravity: T = (J / G rho) * Theta_m Theta_f * dg/dz.", **PAD))


def _cont(grid, distance, regularization=0.0, padding=None, **kw):
    return _one(TR.continuation(grid, distance, padding or Padding(), regularization))


register(Operation("gm_cont", "Downward & Upward Continuation", (GM, "Downward & Upward Continuation"), _cont, [
    Param("distance", "Distance (ground units): negative = upward, positive = downward", "float", -100.0),
    Param("regularization", "Downward stabilisation alpha (0 = none)", "float", 0.0, 0.0, decimals=6),
], preview="freq", response=lambda g, p: (lambda KX, KY, K: np.exp(K * p["distance"]) /
                                          ((1 + p.get("regularization", 0) * K ** 2 * np.exp(K * p["distance"]))
                                           if p["distance"] > 0 else 1.0)),
    legacy="cont.m, upward_continuation.m, downward_continuation.m", keywords="continuation upward downward",
    defaults=lambda g: {"distance": -2 * g.dx}, **PAD))


def _layer(grid, z_top, z_bottom, normalize=True, detrend=True, padding=None, **kw):
    return _one(TR.layer_filter(grid, z_top, z_bottom, normalize, detrend, padding or Padding()))


register(Operation("gm_layer", "Earth Gravity Filter (layer)", (GM, "Earth Gravity Filter"), _layer, [
    Param("z_top", "Depth to the top of the layer", "length", 100.0, 0.0),
    Param("z_bottom", "Depth to the bottom of the layer", "length", 500.0, 0.0),
    Param("normalize", "Normalise to unit gain at k = 0", "bool", True),
    DETREND_ON], preview="freq",
    response=lambda g, p: (lambda KX, KY, K: np.where(K > 0, (np.exp(-K * p["z_top"]) - np.exp(-K * p["z_bottom"])) /
                                                      (K * (p["z_bottom"] - p["z_top"])), 1.0)),
    legacy="grav_earth.m, gravity_earth_filter.m",
    defaults=lambda g: {"z_top": 2 * g.dx, "z_bottom": 10 * g.dx}, **PAD))


def _vint(grid, order=1.0, detrend=False, padding=None, **kw):
    return _one(TR.vertical_integration(grid, order, detrend, padding or Padding()))


register(Operation("gm_vint", "Vertical Integration", (GM, "Vertical Integration"), _vint, [
    Param("order", "Order of integration", "float", 1.0, 0.1, 5.0), DETREND], legacy="vert_integration.m, dz_vert.m", **PAD))


def _tmi(grid, source="T", target="Z", inc=55.0, dec=5.0, detrend=True, padding=None, **kw):
    low = TR.low_inclination_message("A conversion from the total field", inc) if source == "T" != target else ""
    return _one(_quiet(TR.component_transform, grid, source, target, inc, dec, detrend, padding or DIRECTION_PADDING),
                msg=low)


_COMP = [(c, TR.COMPONENT_LABELS[c]) for c in TR.COMPONENTS]
register(Operation("gm_tmi", "TMI Transformations", (GM, "TMI Transformations"), _tmi, [
    Param("source", "Conversion from", "choice", "T", choices=_COMP),
    Param("target", "Conversion to", "choice", "Z", choices=_COMP), INC, DEC, DETREND_ON],
    legacy="TMI_Trans.m, transformation_*_to_*.m",
    help="Conversions from X or Y are approximate: the spectral line perpendicular to that component carries no "
         "information.", **PAD_DIRECTION))


def _sun(grid, elevation=45.0, light_x=None, light_y=None, detrend=False, **kw):
    g = remove_trend(grid, 1)[0] if detrend else grid
    lx = 0.5 * (grid.xmin + grid.xmax) if light_x is None else light_x
    ly = 0.5 * (grid.ymin + grid.ymax) if light_y is None else light_y
    return _one(RS.radial_sunshading(g, elevation, lx, ly))


register(Operation("gm_sun", "Radial Sunshading", (GM, "Radial Sunshading"), _sun, [
    Param("elevation", "Sun elevation (deg)", "angle", 45.0, 0, 90),
    Param("light_x", "Light centre x (click the preview)", "float", None, optional=True),
    Param("light_y", "Light centre y (click the preview)", "float", None, optional=True),
    DETREND], legacy="sun_shading.m, circlesun.m", dialog="pick_point",
    help="Click the input preview to place the light source (Potensoft: left click inside the image)."))


def _hill(grid, azimuth=315.0, elevation=45.0, exaggeration=1.0, **kw):
    return _one(RS.hillshade(grid, azimuth, elevation, exaggeration))


register(Operation("gm_hill", "Directional Hillshade", (GM, "Directional Hillshade"), _hill, [
    Param("azimuth", "Light azimuth (deg from north)", "angle", 315.0, 0, 360),
    Param("elevation", "Light elevation (deg)", "angle", 45.0, 0, 90),
    Param("exaggeration", "Vertical exaggeration", "float", 1.0, 1e-9)], help="Standard hillshade (not part of Potensoft 1.0): light from the given azimuth and elevation."))


def _trend(grid, order=1, save_trend=True, **kw):
    from ..core.separation import trend_statistics
    from ..core.trend import N_TERMS, fit_trend
    order = int(order)
    trend, coef, scaling, _ = fit_trend(grid, order, return_scaled=True)
    base = grid.name.rsplit(".", 1)[0] if grid.name else "grid"
    resid = grid.copy(z=grid.z - trend, name=f"{base}_detrend{order}")
    outs = [(resid, "residual")]
    if save_trend:
        outs.append((grid.copy(z=trend, name=f"{base}_trend{order}"), "trend surface"))
    msg = trend_equation(coef, order, scaling)
    if order > 0:
        msg += "\n" + trend_statistics(grid.z, trend, N_TERMS[order]).report()
    return OpResult(outs, msg)


register(Operation("gm_trend", "Trend Remove", (GM, "Trend Remove"), _trend, [
    Param("order", "Trend order", "choice", 1, choices=[(0, "0 (mean)"), (1, "1 (plane)"), (2, "2"), (3, "3"),
                                                        (4, "4"), (5, "5"), (6, "6")]),
    Param("save_trend", "Save trend surface (the regional)", "bool", True)],
    legacy="trendrem.m, remove_trend.m",
    help="Least-squares polynomial surface (orders 0 to 6); the residual is the "
         "first output and the trend (regional) the second. The equation is given in map coordinates up to order 3 "
         "and in scaled coordinates above. R^2, the F statistic of the regression and the correlation between data "
         "and regional are reported.", keywords="polynomial fitting regional residual separation trend"))


# ============================================================================ derivatives
def _dx(grid, order=1, method="fd", detrend=False, padding=None, **kw):
    return _one(TR.derivative_x(grid, int(order), method, detrend, padding or Padding()))


def _dy(grid, order=1, method="fd", detrend=False, padding=None, **kw):
    return _one(TR.derivative_y(grid, int(order), method, detrend, padding or Padding()))


def _dz(grid, order=1.0, detrend=False, padding=None, **kw):
    return _one(TR.derivative_z(grid, order, detrend, padding or Padding()))


_METHOD = Param("method", "Method", "choice", "fd", choices=[("fd", "Central differences (Potensoft)"), ("fft", "FFT")])
register(Operation("der_dx", "dx Derivative", ("Derivatives", "dx Derivative"), _dx,
                   [Param("order", "Order of derivative", "choice", 1, choices=[1, 2, 3, 4]), _METHOD, DETREND],
                   legacy="dx_derivative.m", **PAD))
register(Operation("der_dy", "dy Derivative", ("Derivatives", "dy Derivative"), _dy,
                   [Param("order", "Order of derivative", "choice", 1, choices=[1, 2, 3, 4]), _METHOD, DETREND],
                   legacy="dy_derivative.m", **PAD))
register(Operation("der_dz", "dz Derivative", ("Derivatives", "dz Derivative"), _dz,
                   [Param("order", "Order of derivative (fractional allowed)", "float", 1.0, 0.1, 4.0), DETREND],
                   preview="freq", response=lambda g, p: (lambda KX, KY, K: K ** p["order"]),
                   legacy="dz_derivative.m, dzder.m", **PAD))


# ============================================================================ edge detection
def _edge(key):
    title, fn = ED.EDGE_TOOLS[key]
    params = [DETREND, Param("save_components", "Save dx dy dz grids", "bool", False)]
    if key == "tilt":
        params.insert(1, Param("degrees", "Output in degrees", "bool", False))

    def run(grid, detrend=False, save_components=False, degrees=False, padding=None, **kw):
        kwargs = dict(detrend=detrend, padding=padding or Padding())
        if key == "tilt":
            kwargs["degrees"] = degrees
        r = fn(grid, **kwargs)
        outs = [(r["result"], "result")]
        if save_components:
            for c in ("dx", "dy", "dz"):
                if c in r and r[c] is not None:
                    outs.append((r[c], c))
        return OpResult(outs)

    legacy = {"hgm": "hor_grad.m", "as": "as.m", "tilt": "tilt.m", "tilt_der": "tilt_der.m",
              "theta": "theta.m", "hta": "hta.m"}[key]
    register(Operation(f"edge_{key}", title, ("Edge Detection Tools", title), run, params, legacy=legacy, **PAD))


for _key in ED.EDGE_TOOLS:
    _edge(_key)


# ============================================================================ wavelet
def _wavelet(grid, level=1, wavelet="db1", **kw):
    r = RS.wavelet_decomposition(grid, int(level), wavelet)
    names = [("approximation_full", "approximation (full resolution)"), ("detail_full", "details (full resolution)"),
             ("coefficients", "approximation coefficients"), ("horizontal", "horizontal coefficients"),
             ("vertical", "vertical coefficients"), ("diagonal", "diagonal coefficients"),
             ("analytic_signal", "wavelet analytic signal")]
    return OpResult([(r[k], role) for k, role in names if r.get(k) is not None])


register(Operation("wav", "Wavelet Transform", ("Euler Decon & Wavelet Trans.", "Wavelet Transform"), _wavelet, [
    Param("level", "Decomposition level", "int", 1, 1, 8),
    Param("wavelet", "Wavelet type", "choice", "db1", choices=list(RS.WAVELETS))],
    legacy="wavelet_decon.m", help="2D discrete wavelet decomposition (wavedec2)."))


# ============================================================================ grid menu operations
def _smooth(grid, mode="refine", levels=1, method="linear", nx=None, ny=None, size=3, dx=None, dy=None, **kw):
    if mode == "refine":
        return _one(GO.refine_grid(grid, int(levels), method))
    if mode == "resample":
        return _one(GO.resample_grid(grid, int(nx or grid.nx), int(ny or grid.ny), method))
    if mode == "spacing":
        return _one(GO.resample_to_spacing(grid, float(dx or grid.dx), float(dy or dx or grid.dy), method))
    return _one(GO.smooth_grid(grid, int(size), mode))


register(Operation("grid_smooth", "Smooth / Resample", ("Grid", "Smooth"), _smooth, [
    Param("mode", "Operation", "choice", "refine", choices=[
        ("refine", "Refine nodes (interp2)"), ("resample", "Resample to nx by ny"),
        ("spacing", "Resample to a spacing dx, dy"),
        ("gaussian", "Gaussian smoothing"), ("mean", "Moving mean"), ("median", "Moving median")]),
    Param("levels", "Refinement levels (2^n - 1 new nodes)", "int", 1, 0, 6),
    Param("method", "Interpolation", "choice", "linear", choices=["nearest", "linear", "cubic", "quintic"]),
    Param("nx", "Columns (resample)", "int", None, 2, 20000, optional=True),
    Param("ny", "Rows (resample)", "int", None, 2, 20000, optional=True),
    Param("size", "Window size (smoothing)", "int", 3, 2, 101),
    Param("dx", "Spacing dx (resample to spacing)", "float", None, 0.0, optional=True),
    Param("dy", "Spacing dy (blank = dx)", "float", None, 0.0, optional=True)], legacy="smooth_grid.m",
    defaults=lambda g: {"nx": g.nx, "ny": g.ny, "dx": g.dx}))


def _transform(grid, operation="rotate", angle=90, **kw):
    return _one(GO.transform_grid(grid, operation, int(angle)))


register(Operation("grid_transform", "Transform", ("Grid", "Transform"), _transform, [
    Param("operation", "Operation", "choice", "rotate", choices=[("rotate", "Rotation (counter-clockwise)"),
                                                                  ("flipx", "Flip X"), ("flipy", "Flip Y")]),
    Param("angle", "Angle", "choice", 90, choices=[90, 180, 270])], legacy="transform_grid.m"))


def _coords(grid, xmin, xmax, ymin, ymax, **kw):
    return _one(GO.set_extent(grid, xmin, xmax, ymin, ymax).copy(name=(grid.name.rsplit('.', 1)[0] + "_coords")))


register(Operation("grid_coords", "Set Coordinates", ("Grid", "Set Coordinates"), _coords, [
    Param("xmin", "x min", "float", 0.0), Param("xmax", "x max", "float", 1.0),
    Param("ymin", "y min", "float", 0.0), Param("ymax", "y max", "float", 1.0)],
    defaults=lambda g: dict(xmin=g.xmin, xmax=g.xmax, ymin=g.ymin, ymax=g.ymax)))


def _fill(grid, method="polyharmonic", iterations=50, **kw):
    from ..core.fft import fill_blanks
    from ..core.inpaint import polyharmonic_fill
    if method == "polyharmonic":
        z, m = polyharmonic_fill(grid.z, 3)
    elif method == "mincurv":
        z, m = polyharmonic_fill(grid.z, 2)
    else:
        z, m = fill_blanks(grid.z, int(iterations))
    return _one(grid.copy(z=z, name=grid.name.rsplit('.', 1)[0] + "_filled"), msg=f"{int(m.sum())} blank nodes filled")


register(Operation("grid_fill", "Fill Blanks", ("Grid", "Fill Blanks"), _fill, [
    Param("method", "Method", "choice", "polyharmonic", choices=[
        ("polyharmonic", "Smooth polyharmonic, continuous curvature (recommended)"),
        ("mincurv", "Minimum curvature"),
        ("nearest", "Nearest value + smoothing iterations")]),
    Param("iterations", "Smoothing iterations (nearest only)", "int", 50, 0, 10000)],
    help="Fills blank nodes. The polyharmonic surface honours every valid node and keeps slope and "
         "curvature continuous across the data boundary. Filled areas are interpolations, not data: "
         "use them for display or as an FFT input, not for interpretation.",
    keywords="inpaint interpolate holes nan"))


def _trim(grid, cells=2, border=True, blanks=True, **kw):
    out = GO.blank_edge_band(grid, int(cells), bool(border), bool(blanks))
    n = int(np.isfinite(grid.z).sum() - np.isfinite(out.z).sum())
    return _one(out, msg=f"{n} nodes blanked")


register(Operation("grid_trim", "Blank Edge Band", ("Grid", "Blank Edge Band"), _trim, [
    Param("cells", "Band width (cells)", "int", 2, 0, 500),
    Param("border", "Along the grid border", "bool", True),
    Param("blanks", "Around blank areas", "bool", True)],
    help="Blanks the nodes closest to the data boundary. Derivative and other FFT results there depend "
         "on the unknown field outside the data and are the least reliable part of the map: about 2 to 3 "
         "cells for first derivatives, more for second derivatives (docs/EDGE_EFFECTS.md).",
    keywords="trim crop edge border band mask"))


def _noise(grid, kind="normal", scale=1.0, mean=0.0, variance=0.04, seed=None, save_noise=False, **kw):
    noisy, n = NZ.add_noise(grid, kind, scale, mean, variance, None if seed in (None, "") else int(seed))
    outs = [(noisy, "noisy grid")]
    if save_noise:
        outs.append((n, "noise"))
    return OpResult(outs)


register(Operation("grid_noise", "Noise Generator", ("Grid", "Noise Generator"), _noise, [
    Param("kind", "Noise type", "choice", "normal", choices=list(NZ.NOISE_TYPES.items())),
    Param("scale", "Multiplication factor / counts per unit", "float", 1.0, 0.0),
    Param("mean", "Mean (Gaussian white noise)", "float", 0.0),
    Param("variance", "Variance (Gaussian, speckle)", "float", 0.04, 0.0, decimals=6),
    Param("seed", "Random seed (blank = random)", "int", None, 0, 2 ** 31 - 1, optional=True),
    Param("save_noise", "Also save the noise grid", "bool", False)], legacy="Noise_generator.m"))


# ============================================================================ analysis
def _spectrum_op(grid, **kw):
    return OpResult([], "See the spectrum plot.")


register(Operation("an_spectrum", "Radially Averaged Power Spectrum", ("Analysis", "Radially Averaged Power Spectrum"),
                   _spectrum_op, [], preview="none", dialog="spectrum",
                   help="Radial spectrum with Spector and Grant depth estimates from selected slope segments.",
                   keywords="spectrum depth spector grant power"))

# entries handled by dedicated dialogs (listed so menus and the command palette know them)
SPECIAL = [
    ("grid_data", "Grid Data", ("Grid", "Grid Data"), "gridding", "grid_data.m, gridfit.m", "gridding xyz scattered"),
    ("grid_math", "Math Expression", ("Grid", "Math Expression"), "math", "math_grid.m", "calculator arithmetic"),
    ("grid_extract", "Extract Grid", ("Grid", "Extract Grid"), "extract", "extract_grid.m", "subset crop window"),
    ("grid_convert", "Convert", ("Grid", "Convert"), "convert", "convert_grid.m", "format surfer geosoft"),
    ("grid_2data", "Grid2data", ("Grid", "Grid2data"), "grid2data", "grid2dat.m", "xyz export ascii"),
    ("grid_info", "Grid Info", ("Grid", "Grid Info"), "info", "Grid_info.m", "statistics histogram"),
    ("prof_single", "Grid Profile", ("Profile", "Grid Profile"), "profile", "grid_profile.m", "cross section"),
    ("prof_multi", "Multi Grid Profile", ("Profile", "Multi Grid Profile"), "profile_multi", "multi_grid_profile.m",
     "cross section several grids"),
    ("mod_grav", "3-D Gravity Modeling", ("3-D Modeling", "3-D Gravity Modeling"), "model_grav",
     "gravity_modeling.m, multi_prism.m, one_prism.m", "prism forward"),
    ("mod_mag", "3-D Magnetic Modeling", ("3-D Modeling", "3-D Magnetic Modeling"), "model_mag",
     "magnetic_modeling.m, multi_prism.m, one_prism.m", "prism forward"),
    ("euler", "3D Euler Deconvolution", ("Euler Decon & Wavelet Trans.", "3D Euler Deconvolution"), "euler",
     "euler_decon.m", "depth source structural index"),
    ("gravred", "Raw Gravity to Complete Bouguer", ("Gravity Reduction", "Raw Gravity to Complete Bouguer"),
     "gravred", "",
     "cg5 scintrex reading drift tide base loop free air bouguer terrain correction srtm dem density nettleton parasnis"),
    ("import_global", "Import Global Model Grid", ("Grid", "Import Global Model Grid"), "import_global", "",
     "icgem gdf wgm2012 xgm2019e eigen egm2008 emag2 longitude latitude degrees geographic utm project reproject "
     "metres global model"),
    ("model2d", "2-D Profile Modelling and Inversion", ("2-D Modeling", "2-D Profile Modelling and Inversion"),
     "model2d", "",
     "profile line inversion occam focused marquardt talwani polygon cells mesh fence slice "
     "density susceptibility section euler layered"),
    ("model3d", "3-D Mesh Modelling and Inversion", ("3-D Modeling", "3-D Mesh Modelling and Inversion"),
     "model3d", "",
     "areal 3d inversion mesh prism occam focused density susceptibility equivalent layer euler "
     "slices voxel pspyd"),
    ("ggm_tc", "Terrain Correction of a GGM Grid", ("Gravity Reduction", "Terrain Correction of a GGM Grid"),
     "ggm_tc", "", "icgem gravity_anomaly_bg eigen xgm egm2008 complete bouguer terrain srtm"),
    ("prof_tools", "Profile Processing Tools", ("Profile", "Profile Processing Tools"), "profile_tools",
     "",
     "profile rtp rte pseudo gravity continuation derivative hilbert analytic signal polynomial running average "
     "interpolate crop flip spectrum nfg normalized full gradient berezkin finite element"),
    ("grid_digitize", "Digitize Map Image", ("Grid", "Digitize Map Image"), "digitize",
     "", "digitise digitize scan image contour map didger points"),
    ("geoid_stress", "Local Stress from Geoid Heights", ("Analysis", "Local Stress from Geoid Heights"),
     "geoid_stress", "",
     "geoid undulation stress tensor lithosphere gravitational potential energy gpe camelbeeck oruc balkan "
     "second derivative extension compression tectonic style shmax sh principal axes arrows eigen-6c4 "
     "low pass cutoff wavelength flexural isostasy filter"),
    ("grid_matrix", "Matrix Text Import and Export", ("Grid", "Matrix Text Import and Export"), "matrix",
     "", "matrix ascii text rows import export"),
]
for _id, _title, _menu, _dlg, _legacy, _kw in SPECIAL:
    register(Operation(_id, _title, _menu, lambda grid, **kw: OpResult([]), [], preview="none", dialog=_dlg,
                       legacy=_legacy, keywords=_kw))


# Short descriptions for the tools whose definitions above carry none.  Shown in the dialogs, as menu status
# tips and in the tool reference of docs/HOW_TO_USE.md.
HELP = {
    "grid_smooth": "Refine inserts 2^n - 1 interpolated nodes between neighbouring nodes; Resample sets a new number "
                   "of columns and rows over the same extent; Gaussian (sigma = window / 3), moving mean and moving "
                   "median smooth with a window of the given size.",
    "grid_transform": "Rotates the grid by 90, 180 or 270 degrees counter-clockwise, or flips it along x or y.",
    "grid_coords": "Gives the grid new corner coordinates. The node values are not changed.",
    "grid_noise": "Adds synthetic noise of the chosen type, for testing filters. A seed makes the noise repeatable.",
    "sf_user": "Your own convolution kernel, up to 11 x 11 cells: set the rows and columns, type the weights and choose whether "
               "they are divided by their sum.",
    "gm_cont": "H = exp(k h), h the distance. A negative distance continues upward (smoother, as if measured higher); a positive "
               "distance continues downward, which amplifies short wavelengths and noise: use the stabilisation "
               "alpha.",
    "gm_layer": "Response of a horizontal layer between two depths, (exp(-k z1) - exp(-k z2)) / k, divided by "
                "(z2 - z1) when normalised: it keeps the wavelengths that sources in that depth band produce.",
    "gm_vint": "Vertical integral of order n, H = |k|^-n (the zero wavenumber set to 0). Order 1 turns a vertical "
               "gradient back into the field.",
    "der_dx": "Derivative along x (east) of order 1 to 4, by central differences (as Potensoft) or by FFT.",
    "der_dy": "Derivative along y (north) of order 1 to 4, by central differences (as Potensoft) or by FFT.",
    "der_dz": "Vertical derivative H = |k|^n with z positive down; fractional orders are allowed.",
    "edge_hgm": "Total horizontal gradient sqrt(dx^2 + dy^2). Its maxima lie over steep source boundaries.",
    "edge_as": "Amplitude of the 3-D analytic signal sqrt(dx^2 + dy^2 + dz^2) (Roest et al., 1992).",
    "edge_tilt": "Tilt angle atan(dz / sqrt(dx^2 + dy^2)) (Miller and Singh, 1994): positive over the source, zero "
                 "near its edges. Radians unless degrees are chosen.",
    "edge_tilt_der": "Total horizontal gradient of the tilt angle (Verduzco et al., 2004).",
    "edge_theta": "Theta map: cos(theta) = horizontal gradient / analytic signal (Wijns et al., 2005).",
    "edge_hta": "Hyperbolic tilt angle, real part of atanh(dz / sqrt(dx^2 + dy^2)) (Cooper, 2009).",
    "grid_data": "Interpolates scattered x, y, z data onto a regular grid (gridfit, Delaunay, Clough-Tocher, "
                 "nearest neighbour or thin-plate spline).",
    "grid_math": "Builds a new grid from up to six grids of the same size with an expression such as C = A - B.",
    "grid_extract": "Cuts a rectangular part out of a grid: drag a rectangle on the map or type the limits.",
    "grid_convert": "Writes a grid in another format: Surfer ASCII or binary, Geosoft, NumPy or XYZ.",
    "grid_2data": "Writes the grid nodes as x y z columns in a text file.",
    "grid_info": "Size, extent, spacing and statistics of a grid, with its map and histogram.",
    "import_global": "Projects a longitude and latitude grid (ICGEM .gdf, WGM2012, any geographic grid) onto a grid "
                     "in metres (UTM or transverse Mercator).",
    "prof_single": "Samples a grid along a profile drawn on the map or typed as vertices.",
    "prof_multi": "Samples several grids along the same profiles.",
    "mod_grav": "Gravity and gravity gradients of right rectangular prisms on a grid of stations.",
    "mod_mag": "Total field and its components over magnetised right rectangular prisms on a grid of stations.",
    "model3d": "Areal gravity and magnetic data: 3-D prism mesh, forward modelling and inversion, equivalent layer, "
               "3-D Euler deconvolution, slices, 3-D view and exports.",
    "model2d": "Gravity and magnetic profiles: 2-D cell and polygon models, forward modelling and inversion of one "
               "line or all lines, 2-D Euler deconvolution, fence diagram and horizontal slices.",
    "euler": "Solutions of Euler's homogeneity equation in moving windows (Reid et al., 1990), shown on the map "
             "and saved as a table.",
    "gravred": "From gravimeter readings to the complete Bouguer anomaly in four steps: readings (tide, drift, "
               "base ties), positions and heights, terrain correction, anomalies.",
    "ggm_tc": "Terrain correction for a simple Bouguer anomaly grid from the ICGEM calculation service, giving "
              "the complete Bouguer anomaly.",
    "prof_tools": "Processing of single profiles: reductions to the pole and equator, pseudo gravity and pseudo "
                  "magnetic, continuation, derivatives, Hilbert transform, analytic signal, polynomial and finite "
                  "element regionals, running average, resampling, cropping, spectrum, and the normalised full "
                  "gradient (NFG) section.",
    "geoid_stress": "Local stress sources from the second derivatives of geoid heights (Camelbeeck et al., "
                    "2013): reads X, Y and geoid heights from Excel or a text file (or a grid), grids them, "
                    "optionally low passes them to a cutoff wavelength, and maps the divergence of the body force "
                    "(local extension or compression), the maximum shear, the tectonic style, the SH azimuth and "
                    "the principal axes as arrows averaged over cells.",
    "grid_digitize": "Digitises points from a scanned map: tie the image to map coordinates by its corner limits or "
                     "by control points, click points with their value (for example along contours) and save them "
                     "as x, y, value for Grid Data.",
    "grid_matrix": "Reads a text file holding only grid values (one row per line, coordinates given separately), "
                   "or writes a grid that way.",
}
for _id, _text in HELP.items():
    if not OPERATIONS[_id].help:
        OPERATIONS[_id].help = _text


from . import operations_added  # noqa: E402,F401  (registers the added tools)
from . import operations_interface  # noqa: E402,F401  (density interface: Parker-Oldenburg)


def menu_tree():
    """Nested dict of menu -> submenu -> [operation ids] in registration order."""
    tree: Dict = {}
    for op in OPERATIONS.values():
        node = tree
        for part in op.menu[:-1]:
            node = node.setdefault(part, {})
        node.setdefault("__ops__", []).append(op.id)
    return tree
