"""Density interface tools: depth from gravity (Parker-Oldenburg) and gravity of an interface (Parker).

Registered into :data:`potensoft.gui.operations.OPERATIONS` when that module is
imported.  The numerical work is in :mod:`potensoft.core.interface`; the method,
its conventions and its tests are described in docs/INTERFACE_INVERSION.md.
"""
from __future__ import annotations

import numpy as np

from ..core import interface as IF
from ..core.fft import Padding
from .operations import OpResult, Operation, Param, register

MENU = ("3-D Modeling", "Density Interface")
_UNIT = Param("length_unit", "Length unit", "choice", "m",
              choices=[("m", "metres (UTM)"), ("km", "kilometres")],
              help="Unit of the grid coordinates and depths. It only scales the Bouguer factor 2 pi G drho: with the "
                   "wrong unit the relief is off by 1000.")
_DRHO = Param("drho", "Density contrast (g/cm3)", "float", 0.4, -3.0, 3.0, decimals=3,
              help="Density below the interface minus density above it. Mantle minus lower crust about 0.3 to 0.5; "
                   "basement minus sediments 0.2 to 0.6. "
                   "Positive when the lower layer is denser: a positive anomaly then means a shallower interface.")


def _response(grid, params):
    f1, f2 = params.get("f_pass"), params.get("f_cut")

    def H(KX, KY, K):
        if not (f1 and f2 and f2 > f1 > 0):
            return np.zeros_like(K)
        return IF.cosine_lowpass(K / (2 * np.pi), f1, f2)
    return H


def _invert(grid, z0=None, drho=0.4, f_pass=None, f_cut=None, length_unit="m", tol=None, max_iter=100,
            save_all=True, padding=None, **kw):
    if not z0 or not f_pass or not f_cut:
        raise ValueError("Give the mean depth z0 and both band frequencies")
    r = IF.invert_interface(grid, float(z0), float(drho), float(f_pass), float(f_cut), length_unit,
                            padding or Padding(), tol if tol else None, int(max_iter))
    outs = [(r.depth, "interface depth")]
    if save_all:
        outs += [(r.forward, "forward anomaly"), (r.filtered, "inverted anomaly"), (r.misfit, "misfit")]
    res = OpResult(outs, r.report())
    it = np.arange(1, len(r.terms) + 1)
    res.extra["tables"] = [("convergence", ["iteration", "rms_update", "series_terms"],
                            np.column_stack([it, r.history[:len(it)], r.terms]))] if len(it) else []
    return res


register(Operation(
    "iface_inv", "Interface Depth Inversion (Parker-Oldenburg)", MENU + ("Interface Depth Inversion (Parker-Oldenburg)",),
    _invert, [
        Param("z0", "Mean depth z0", "length", None, 0.0,
              help="Mean depth of the interface below the observation plane, in the grid's length unit. The mean "
                   "anomaly is attributed "
                   "to it. The starting value is the Spector and Grant depth of the lowest wavenumbers: check it "
                   "against the Radially Averaged Power Spectrum tool and any seismic depths."),
        _DRHO,
        Param("f_pass", "Full pass up to", "freq", None, 0.0,
              help="Frequency (cycles per unit) up to which the anomaly is inverted unchanged: wavelengths longer "
                   "than 1 / f."),
        Param("f_cut", "Cut-off at", "freq", None, 0.0,
              help="Frequency (cycles per unit) above which the anomaly is removed: wavelengths shorter than 1 / f (half cosine between the two). The depth is "
                   "downward continued by exp(2 pi f z0): keep that gain moderate (it is reported), or noise and "
                   "shallow sources turn into large relief."),
        _UNIT,
        Param("tol", "Stop at RMS change", "length", None, 0.0,
              help="Stop when a full update would change the depth by less than this, RMS over the data area, in "
                   "the grid's length unit; blank = z0 / 10000."),
        Param("max_iter", "Maximum iterations", "int", 100, 1, 1000),
        Param("save_all", "Save forward, inverted and misfit grids", "bool", True,
              help="Also save the forward anomaly of the depth, the band passed anomaly that was inverted, and their "
                   "difference."),
    ],
    preview="freq", response=_response, defaults=IF.suggest_parameters, uses_padding=True,
    spectrum_of_output=False, spectrum_zoom=4.0, out_name="iface_depth",
    help="Depth of a density interface (Moho, basement) from a gravity anomaly in mGal: Parker's (1973) series "
         "rearranged by Oldenburg (1974) and iterated to a fixed point, with depth positive down and the sign "
         "of the even terms as Gao and Sun (2019) corrected it. The anomaly is band passed (drag the two lines "
         "on the spectrum); the data are padded, not tapered inside the grid. If the iteration diverges it is "
         "restarted with a half and then a quarter step (same solution). Outputs: depth, the forward "
         "anomaly of that depth, the anomaly that was inverted and their difference, and the convergence table. "
         "Remove the effects of other sources (sediments, regional field) first: the method puts all of the "
         "passed anomaly on one interface with one density contrast. Method, conventions and "
         "validation: docs/INTERFACE_INVERSION.md.",
    keywords="moho basement depth interface parker oldenburg 3dinver gravity inversion crust mantle sediment "
             "relief density contrast fft"))


def _forward(grid, drho=0.4, kind="depth", obs=0.0, z0=None, length_unit="m", padding=None, **kw):
    if kind == "elevation":         # depth below the observation plane = plane elevation - interface elevation
        grid = grid.copy(z=float(obs or 0.0) - grid.z)
    g, text = IF.interface_gravity(grid, float(drho), None if z0 in (None, "") else float(z0), length_unit,
                                   padding or Padding())
    return OpResult([(g, "interface gravity")], text)


def _forward_defaults(grid):
    """Depths if every value is positive; otherwise elevations, with the observation plane at 0 when the whole
    surface is below it, else one relief range above its highest point."""
    lo, hi = float(np.nanmin(grid.z)), float(np.nanmax(grid.z))
    if lo > 0:
        return dict(kind="depth", obs=0.0)
    return dict(kind="elevation", obs=0.0 if hi < 0 else float(f"{hi + (hi - lo):.3g}"))


register(Operation(
    "iface_fwd", "Interface Gravity (Parker)", MENU + ("Interface Gravity (Parker)",), _forward, [
        _DRHO,
        Param("kind", "The grid holds", "choice", "depth",
              choices=[("depth", "Depths (positive down)"), ("elevation", "Elevations (positive up)")],
              help="Depths below the observation plane, or elevations of the interface. Many Moho and basement "
                   "models are elevations, negative below sea level."),
        Param("obs", "Plane elevation", "float", 0.0,
              help="Elevation of the observation plane, used only for elevation input: depth = this elevation minus "
                   "the interface elevation; 0 for data reduced to sea level."),
        Param("z0", "Reference depth", "length", None, 0.0, optional=True,
              help="The anomaly is relative to a flat interface at this depth; blank = the mean depth."),
        _UNIT,
    ],
    uses_padding=True, defaults=_forward_defaults, out_name="iface_gravity",
    help="Gravity anomaly (mGal) on the observation plane of an interface given as a depth grid (positive "
         "down) or an elevation grid (positive up), in the grid's length unit, by Parker's (1973) series "
         "summed until it converges. Use it to compute the effect of a Moho or basement model, for example "
         "to strip it from a Bouguer anomaly. Outside the grid the relief is continued by the padding.",
    keywords="moho basement interface parker forward gravity effect stripping layer relief elevation fft"))
