"""Registry of the profile processing tools (Profile > Profile Processing Tools).

Each tool takes an equally spaced profile (distance s, values v) and returns
:class:`ProfileResult`.  The dialog in :mod:`potensoft.gui.dialogs.profile_tools`
builds its form from the parameters, as the grid tools do.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from ..core import profile_tools as PT
from ..core.separation import NODE_MODES, fem_regional_profile
from .operations import Param


@dataclass
class ProfileResult:
    series: List[tuple] = field(default_factory=list)    # (role, s, v)
    message: str = ""
    section: Optional[PT.NFGResult] = None
    table: Optional[tuple] = None                         # (header, array)
    spectrum: Optional[tuple] = None                      # (k, P, fit) for the spectrum plot


@dataclass
class ProfileTool:
    id: str
    title: str
    group: str
    run: Callable[..., ProfileResult]
    params: List[Param] = field(default_factory=list)
    fft: bool = False
    help: str = ""

    def defaults(self) -> dict:
        return {p.name: p.default for p in self.params}


PROFILE_TOOLS: Dict[str, ProfileTool] = {}
GROUPS = ["Magnetic transformations", "Continuation and derivatives", "Regional and residual", "Smoothing and sampling",
          "Analysis"]


def _reg(tool: ProfileTool):
    PROFILE_TOOLS[tool.id] = tool
    return tool


INC = Param("inc", "Geomagnetic inclination (deg)", "angle", 55.0, -90, 90)
DEC = Param("dec", "Geomagnetic declination (deg)", "angle", 5.0, -360, 360)
AZ = Param("azimuth", "Profile azimuth (deg from north; set from the profile ends)", "angle", 0.0, -360, 360,
           help="Direction of increasing distance. A 2-D source sees the field direction through cos(D - azimuth).")
MINC = Param("mag_inc", "Magnetisation inclination (blank = induced)", "angle", None, -90, 90, optional=True)
MDEC = Param("mag_dec", "Magnetisation declination (blank = induced)", "angle", None, -360, 360, optional=True)
DEN = Param("density", "Density contrast (g/cm3)", "float", 0.5, 1e-6)
MAG = Param("magnetization", "Magnetisation intensity (emu/cm3)", "float", 0.002, 1e-9, decimals=6)


def _one(role, s, v, msg=""):
    return ProfileResult([(role, s, v)], msg)


# ============================================================================ magnetic transformations
_reg(ProfileTool("rtp", "Reduction to the pole", GROUPS[0],
                 lambda s, v, ds, padding, inc, dec, azimuth, mag_inc=None, mag_dec=None, **k:
                 _one("RTP", s, PT.reduce_to_pole(v, ds, inc, dec, azimuth, mag_inc, mag_dec, padding)),
                 [INC, DEC, AZ, MINC, MDEC], True, "H = 1 / (Theta_m Theta_f), Theta = sin I + i cos I cos(D - azimuth) "
                 "sgn(k). Unstable when the effective inclination is small."))
_reg(ProfileTool("rte", "Reduction to the equator", GROUPS[0],
                 lambda s, v, ds, padding, inc, dec, azimuth, mag_inc=None, mag_dec=None, **k:
                 _one("RTE", s, PT.reduce_to_equator(v, ds, inc, dec, azimuth, mag_inc, mag_dec, padding)),
                 [INC, DEC, AZ, MINC, MDEC], True, "H = Theta_f0 Theta_m0 / (Theta_f Theta_m)."))
_reg(ProfileTool("pseudograv", "Pseudo gravity", GROUPS[0],
                 lambda s, v, ds, padding, inc, dec, azimuth, density, magnetization, mag_inc=None, mag_dec=None, **k:
                 _one("pseudo gravity", s, PT.pseudo_gravity(v, ds, inc, dec, density, magnetization, azimuth, mag_inc,
                                                             mag_dec, padding), "mGal for nT input with lengths in m."),
                 [INC, DEC, AZ, DEN, MAG, MINC, MDEC], True, "Poisson relation, g = (G rho / J) |k|^-1 RTP(T)."))
_reg(ProfileTool("pseudomag", "Pseudo magnetic", GROUPS[0],
                 lambda s, v, ds, padding, inc, dec, azimuth, density, magnetization, mag_inc=None, mag_dec=None, **k:
                 _one("pseudo magnetic", s, PT.pseudo_magnetic(v, ds, inc, dec, density, magnetization, azimuth,
                                                               mag_inc, mag_dec, padding),
                      "nT for mGal input with lengths in m."),
                 [INC, DEC, AZ, DEN, MAG, MINC, MDEC], True, "Inverse of pseudo gravity."))

# ============================================================================ continuation and derivatives
_reg(ProfileTool("cont", "Upward / downward continuation", GROUPS[1],
                 lambda s, v, ds, padding, distance, regularization=0.0, **k:
                 _one("continued", s, PT.continuation(v, ds, distance, padding, regularization)),
                 [Param("distance", "Distance: negative = upward, positive = downward", "float", -50.0),
                  Param("regularization", "Downward stabilisation alpha (0 = none)", "float", 0.0, 0.0, decimals=6)],
                 True, "exp(-|k| h) upward, exp(|k| h) (optionally stabilised) downward."))
_reg(ProfileTool("dx1", "First horizontal derivative", GROUPS[1],
                 lambda s, v, ds, padding, method="fd", **k:
                 _one("dx", s, PT.derivative_x(v, ds, 1, method, padding)),
                 [Param("method", "Method", "choice", "fd", choices=[("fd", "Central differences"), ("fft", "FFT")])],
                 True, "Central differences (f(i+1) - f(i-1)) / (2 dx), or i k in the wavenumber domain."))
_reg(ProfileTool("dx2", "Second horizontal derivative", GROUPS[1],
                 lambda s, v, ds, padding, method="fd", **k:
                 _one("dxx", s, PT.second_derivative_x_fd(v, ds) if method == "fd" else
                      PT.derivative_x(v, ds, 2, "fft", padding)),
                 [Param("method", "Method", "choice", "fd", choices=[("fd", "Finite differences"), ("fft", "FFT")])],
                 True, ""))
_reg(ProfileTool("dz1", "First vertical derivative", GROUPS[1],
                 lambda s, v, ds, padding, method="fft", **k:
                 _one("dz", s, PT.derivative_z(v, ds, 1.0, padding) if method == "fft" else
                      PT.derivative_z_hilbert(v, ds, padding)),
                 [Param("method", "Method", "choice", "fft", choices=[("fft", "FFT, |k|"),
                                                                     ("hilbert", "Hilbert transform of dx")])],
                 True, "For 2-D fields both are the same operator; they differ only in how dx is computed."))
_reg(ProfileTool("dz2", "Second vertical derivative", GROUPS[1],
                 lambda s, v, ds, padding, **k: _one("dzz", s, PT.derivative_z(v, ds, 2.0, padding)), [], True,
                 "|k|^2."))
_reg(ProfileTool("vint", "Vertical integral", GROUPS[1],
                 lambda s, v, ds, padding, order=1.0, **k: _one("vertical integral", s,
                                                                PT.vertical_integral(v, ds, order, padding)),
                 [Param("order", "Order", "float", 1.0, 0.1, 5.0)], True, "|k|^-n (zero wavenumber set to 0)."))
_reg(ProfileTool("as", "Analytic signal amplitude", GROUPS[1],
                 lambda s, v, ds, padding, hmethod="fd", **k: _one("analytic signal", s,
                                                                   PT.analytic_signal(v, ds, padding, hmethod)),
                 [Param("hmethod", "Horizontal derivative", "choice", "fd",
                        choices=[("fd", "Central differences"), ("fft", "FFT")])], True,
                 "sqrt(dx^2 + dz^2); its maxima lie over the edges of 2-D sources."))
_reg(ProfileTool("hilbert", "Hilbert transform", GROUPS[1],
                 lambda s, v, ds, padding, **k: _one("Hilbert", s, PT.hilbert(v, ds, padding)), [], True,
                 "Multiplier -i sgn(k), the imaginary part of MATLAB's hilbert."))


# ============================================================================ regional and residual
def _poly(s, v, ds, padding, order=1, **k):
    reg, res, r = PT.polynomial_fit(s, v, int(order))
    return ProfileResult([("residual", s, res), ("regional", s, reg)],
                         f"Polynomial of order {int(order)}; correlation data/regional r = {r:.4f}")


_reg(ProfileTool("poly", "Polynomial fitting", GROUPS[2], _poly,
                 [Param("order", "Order", "int", 1, 0, 12)], False,
                 "Least squares polynomial in distance; residual first, regional second."))


def _fem1(s, v, ds, padding, n_nodes=3, mode="node", window=3, **k):
    reg, pos, vals = fem_regional_profile(s, v, int(n_nodes), None, mode, int(window))
    ok = np.isfinite(v) & np.isfinite(reg)
    r = float(np.corrcoef(v[ok], reg[ok])[0, 1]) if np.ptp(reg[ok]) > 0 else float("nan")
    msg = "Nodes (distance, value): " + "; ".join(f"{p:.6g}, {q:.6g}" for p, q in zip(pos, vals))
    return ProfileResult([("residual", s, v - reg), ("regional", s, reg)], msg + f"\nr = {r:.4f}")


_reg(ProfileTool("fem1d", "Finite element regional (1-D)", GROUPS[2], _fem1, [
    Param("n_nodes", "Element", "choice", 3, choices=[(2, "2 nodes, linear"), (3, "3 nodes, quadratic"),
                                                     (4, "4 nodes, cubic")]),
    Param("mode", "Node values", "choice", "node", choices=list(NODE_MODES.items())),
    Param("window", "Window for node values (samples, odd)", "int", 3, 1, 101)], False,
    "One Lagrange element over the profile, the 1-D counterpart of the grid FEM: the regional is fixed by the values "
    "at the ends (and the middle or third points)."))


def _runavg(s, v, ds, padding, window=5, **k):
    sm = PT.running_average(v, int(window))
    return ProfileResult([("smoothed", s, sm), ("residual", s, v - sm)])


_reg(ProfileTool("runavg", "Running average", GROUPS[3], _runavg,
                 [Param("window", "Window (samples, odd)", "int", 5, 1, 1001)], False,
                 "Centred running mean, so nothing is shifted; the window shrinks at the ends."))


def _interp(s, v, ds, padding, spacing=None, method="linear", **k):
    sn, vn = PT.to_uniform(s, v, spacing or ds, method)
    return ProfileResult([("resampled", sn, vn)], f"{len(sn)} samples every {(spacing or ds):.6g}")


_reg(ProfileTool("interp", "Interpolate to a new spacing", GROUPS[3], _interp,
                 [Param("spacing", "New spacing", "float", None, 0.0, optional=True),
                  Param("method", "Interpolation", "choice", "linear",
                        choices=[("linear", "Linear"), ("cubic", "Cubic spline"), ("pchip", "Shape preserving cubic")])],
                 False, ""))


def _extend(s, v, ds, padding, method="cubic", **k):
    mean = float(np.mean(v))
    p, off = PT.pad_1d(v - mean, method)
    sn = s[0] + ds * (np.arange(p.size) - off)
    return ProfileResult([("extended", sn, p + mean)], f"{v.size} -> {p.size} samples")


_reg(ProfileTool("extend", "Extend (pad)", GROUPS[3], _extend,
                 [Param("method", "Padding", "choice", "cubic", choices=list(PT.PAD1D_LABELS.items()))], False,
                 "The profile as the FFT tools see it after padding."))


def _crop(s, v, ds, padding, dmin=None, dmax=None, **k):
    lo = s[0] if dmin is None else dmin
    hi = s[-1] if dmax is None else dmax
    sel = (s >= lo - 1e-9 * ds) & (s <= hi + 1e-9 * ds)
    if sel.sum() < 2:
        raise ValueError("fewer than two samples in that range")
    return ProfileResult([("cropped", s[sel], v[sel])])


_reg(ProfileTool("crop", "Crop", GROUPS[3], _crop,
                 [Param("dmin", "From distance", "float", None, optional=True),
                  Param("dmax", "To distance", "float", None, optional=True)], False, ""))
_reg(ProfileTool("flip", "Flip", GROUPS[3],
                 lambda s, v, ds, padding, **k: ProfileResult([("flipped", s, v[::-1])],
                                                              "Values reversed against distance."), [], False, ""))


# ============================================================================ analysis
def _stats(s, v, ds, padding, **k):
    st = PT.statistics(s, v)
    return ProfileResult([], "\n".join(f"{a}: {b:.6g}" if isinstance(b, float) else f"{a}: {b}" for a, b in st.items()))


_reg(ProfileTool("stats", "Statistics", GROUPS[4], _stats, [], False, ""))


def _spectrum(s, v, ds, padding, kmin=None, kmax=None, **k):
    kk, P = PT.power_spectrum(v, ds)
    lo = kk[0] if kmin is None else kmin
    hi = kk[-1] if kmax is None else kmax
    sel = (kk >= lo) & (kk <= hi) & (P > 0)
    msg = ""
    fit = None
    if sel.sum() >= 3:
        slope, icpt = np.polyfit(kk[sel], np.log(P[sel]), 1)
        depth = -slope / 2.0
        fit = (kk[sel], slope * kk[sel] + icpt)
        msg = f"ln P = {slope:.4g} k + {icpt:.4g} over k = {lo:.4g} to {hi:.4g} rad/unit; depth (-slope / 2) = {depth:.4g}"
    return ProfileResult([], msg, spectrum=(kk, P, fit),
                         table=(["k_rad_per_unit", "power", "ln_power"], np.column_stack([kk, P, np.log(P + 1e-300)])))


_reg(ProfileTool("spectrum", "Power spectrum and depth", GROUPS[4], _spectrum,
                 [Param("kmin", "Fit from k (rad/unit; blank = lowest)", "float", None, 0.0, optional=True),
                  Param("kmax", "Fit to k (rad/unit; blank = highest)", "float", None, 0.0, optional=True)], False,
                 "Power of the Hann windowed profile against angular wavenumber; a straight segment of ln P gives the "
                 "mean depth of its sources, h = -slope / 2 (Spector and Grant)."))


def _nfg(s, v, ds, padding, harmonics=30, zmax=None, dz=None, smoothing=1.0, remove_line=True, scan=False,
         coefficients="trapezoid", **k):
    r = PT.nfg_section(s, v, int(harmonics), zmax, dz, smoothing, remove_line, coefficients)
    msg = (f"N = {r.harmonics}: largest NFG {r.max_value:.4g} at distance {r.max_x:.6g}, depth {r.max_depth:.6g}")
    table = None
    if scan:
        Ns = sorted(set(int(n) for n in np.unique(np.linspace(2, max(4, 2 * int(harmonics)), 12).round())))
        tab = PT.nfg_harmonic_scan(s, v, Ns, zmax, dz, smoothing, remove_line, coefficients)
        table = (["harmonics", "max_nfg", "distance", "depth"], tab)
        msg += "\nHarmonic scan (N, max NFG, distance, depth):\n" + "\n".join(
            f"{int(a)}  {b:.4g}  {c:.6g}  {d:.6g}" for a, b, c, d in tab)
    return ProfileResult([], msg, section=r, table=table)


_reg(ProfileTool("nfg", "Normalized full gradient (NFG) section", GROUPS[4], _nfg, [
    Param("harmonics", "Number of harmonics N", "int", 30, 1, 2000),
    Param("zmax", "Largest depth (blank = half the profile length)", "float", None, 0.0, optional=True),
    Param("dz", "Depth step (blank = sample spacing)", "float", None, 0.0, optional=True),
    Param("smoothing", "Lanczos smoothing exponent m", "float", 1.0, 0.0, 10.0),
    Param("remove_line", "Remove the line joining the ends", "bool", True,
          help="The sine series forces zero at both ends; without this, the end values cause ripples."),
    Param("coefficients", "Fourier coefficients", "choice", "trapezoid",
          choices=[("trapezoid", "Trapezoidal sine sum"), ("filon", "Filon weighted sum, shifted one sample")]),
    Param("scan", "Also scan the number of harmonics", "bool", False)], False,
    "Berezkin's normalised full gradient: the field is expanded in a sine series of N harmonics, continued downward "
    "with Lanczos smoothing, and |grad| is divided by its mean at each depth. Closed maxima mark source centres; "
    "choose N where the largest NFG stops changing (scan)."))
