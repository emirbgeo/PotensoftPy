"""Stress arrows on a map: principal axes, SH bars by tectonic style, or the (Sxx, Syy) components."""
from __future__ import annotations

import numpy as np

EXT_COLOR = "#D62728"       # extension (tension)
COMP_COLOR = "#1F5FD6"      # compression
STYLE_COLORS = {1: "#D62728", 2: "#2CA02C", 3: "#1F5FD6"}   # normal, strike-slip, thrust (World Stress Map colours)

ARROW_STYLES = {
    "axes": "Principal axes: outward arrows extension, inward arrows compression",
    "sh": "SH direction, coloured by tectonic style (normal red, strike-slip green, thrust blue)",
    "components": "(Sxx, Syy) as one vector, as plotted by Oruç and Balkan (2021); depends on the axes",
    "none": "No arrows",
}


def _unit(az_deg):
    a = np.radians(az_deg)
    return np.sin(a), np.cos(a)      # east, north


def draw_stress_arrows(ax, ov: dict, style: str = "axes", scale: float = 1.0, legend: bool = True,
                       text_color: str = "black"):
    """Draw the overlay ``ov`` (from :func:`potensoft.core.geoid_stress.axes_overlay`) on ``ax``.

    Arrow lengths are in proportion to the values: the 98th percentile of the magnitudes is drawn
    ``0.45 * scale`` arrow spacings long (so a few extreme nodes do not shrink all the others);
    longer ones are capped at 1.3 times that.  Returns a one line description of the scale.
    """
    if not ov or style == "none" or len(ov.get("x", [])) == 0:
        return ""
    x, y = np.asarray(ov["x"]), np.asarray(ov["y"])
    s1, s2, az1 = np.asarray(ov["s1"]), np.asarray(ov["s2"]), np.asarray(ov["az1"])
    L = 0.45 * float(ov.get("spacing", 1.0)) * max(scale, 1e-6)
    unit = ov.get("unit", "N/m")
    kw = dict(angles="xy", scale_units="xy", scale=1.0, width=0.0034, headwidth=3.6, headlength=4.0,
              headaxislength=3.6, minlength=0.05, zorder=6)

    def ref(mag):
        m = np.asarray(mag, float)
        m = m[np.isfinite(m)]
        if m.size == 0:
            return 1.0
        return float(np.percentile(m, 98)) or float(m.max()) or 1.0
    if style == "components":
        u, v = np.asarray(ov["fxx"]), np.asarray(ov["fyy"])
        mag = np.hypot(u, v)
        vmax = ref(mag)
        f = 2.0 * L / vmax * np.minimum(1.0, 1.3 * vmax / np.where(mag > 0, mag, 1.0))
        ax.quiver(x, y, u * f, v * f, color=text_color, pivot="tail", **kw)
        return f"Arrows: (Sxx, Syy); arrow of {2 * L:.4g} = {vmax:.3g} {unit}"
    if style == "sh":
        sh = s2                                   # most compressive horizontal value
        mag = np.abs(sh)
        vmax = ref(mag)
        e, n = _unit(np.mod(az1 + 90.0, 180.0))
        half = L * np.minimum(mag / vmax, 1.3)
        szz = -(s1 + s2)
        reg = np.where(szz < s2, 1, np.where(szz > s1, 3, 2))
        segs, cols = [], []
        for k in range(len(x)):
            segs.append([(x[k] - e[k] * half[k], y[k] - n[k] * half[k]), (x[k] + e[k] * half[k], y[k] + n[k] * half[k])])
            cols.append(STYLE_COLORS[int(reg[k])])
        from matplotlib import patheffects
        from matplotlib.collections import LineCollection
        edge = "#111827" if text_color.lower() in ("black", "#000000", "#111827", "k") else "#F8FAFC"
        lc = LineCollection(segs, colors=cols, linewidths=2.0, zorder=6, capstyle="round")
        lc.set_path_effects([patheffects.withStroke(linewidth=3.6, foreground=edge)])
        ax.add_collection(lc)
        if legend:
            from matplotlib.lines import Line2D
            h = [Line2D([], [], color=STYLE_COLORS[i], lw=2, label=t)
                 for i, t in ((1, "normal"), (2, "strike-slip"), (3, "thrust"))]
            ax.legend(handles=h, loc="lower right", fontsize=7, framealpha=0.8, title="SH, style", title_fontsize=7)
        return f"Bars: SH direction; half length {L:.4g} = |SH| {vmax:.3g} {unit}"
    # principal axes
    vmax = ref(np.maximum(np.abs(s1), np.abs(s2)))
    for s, az in ((s1, az1), (s2, np.mod(az1 + 90.0, 180.0))):
        e, n = _unit(az)
        ln = L * np.minimum(np.abs(s) / vmax, 1.3)
        u, v = e * ln, n * ln
        ten = s > 0
        com = ~ten
        if ten.any():
            for sg in (1.0, -1.0):
                ax.quiver(x[ten], y[ten], sg * u[ten], sg * v[ten], color=EXT_COLOR, pivot="tail", **kw)
        if com.any():
            for sg in (1.0, -1.0):
                ax.quiver(x[com], y[com], sg * u[com], sg * v[com], color=COMP_COLOR, pivot="tip", **kw)
    if legend:
        from matplotlib.lines import Line2D
        h = [Line2D([], [], color=EXT_COLOR, lw=2, label="← → extension"),
             Line2D([], [], color=COMP_COLOR, lw=2, label="→ ← compression")]
        ax.legend(handles=h, loc="lower right", fontsize=7, framealpha=0.8)
    return f"Arrows: principal axes; arrow of {L:.4g} = {vmax:.3g} {unit}"
