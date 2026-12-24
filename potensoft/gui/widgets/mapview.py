"""Map document widget: renders grids, prism models and profiles with matplotlib.

Covers Potensoft's map types (plot, contour, filled contour, post, vector,
pseudocolor, image, surface, surface with contour, mesh, plan, depth
projection and voxel views), their property tabs (General, axes, ticks,
contour, image, view, font) and context menus (copy, title, labels, box,
distance and azimuth, colormap tool).
"""
from __future__ import annotations

import contextlib
import io
from dataclasses import asdict, dataclass, field
from typing import List, Optional

import numpy as np
from matplotlib import colors as mcolors
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QBuffer, QIODevice, Qt, Signal
from PySide6.QtGui import QAction, QGuiApplication, QImage
from PySide6.QtWidgets import (QButtonGroup, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QMenu,
                               QSizePolicy, QToolButton, QVBoxLayout, QWidget)

from ...core.fft import fill_blanks
from ...core.grid import Grid
from ...core.prism import PrismModel
from ...core.profiles import Profile, distance_azimuth
from ..icons import icon

GRID_MAP_TYPES = [
    ("image", "Image", "image"), ("pcolor", "Pseudocolor", "pcolor"), ("contour", "Contour", "contour"),
    ("filled", "Filled contour", "filled"), ("shaded", "Shaded relief", "shaded"), ("vector", "Vector", "vector"),
    ("post", "Post", "post"), ("surface", "Surface", "surface"), ("surfc", "Surface + contour", "surfc"),
    ("mesh", "Mesh", "mesh"),
]
MODEL_MAP_TYPES = [("plan", "Plan view", "plan"), ("projection", "Depth projections", "projection"),
                   ("voxel", "Voxel (3D)", "voxel")]
PROFILE_MAP_TYPES = [("plot", "Profile plot", "profile")]
def _register_anatolia():
    """'anatolia': a diverging palette for signed anomalies, blue, cyan, white, yellow, red."""
    import matplotlib
    from matplotlib.colors import LinearSegmentedColormap
    if "anatolia" in matplotlib.colormaps:
        return
    cm = LinearSegmentedColormap.from_list("anatolia", ["#1F3BFF", "#35E6FF", "#FFFFFF", "#FFE94A", "#E8112D"], N=256)
    matplotlib.colormaps.register(cm)
    matplotlib.colormaps.register(cm.reversed())


_register_anatolia()


def _register_tectonic():
    """Three colours for the tectonic style grids of the geoid stress tool (1 normal, 2 strike-slip, 3 thrust),
    the colours of the World Stress Map; use with limits 0.5 and 3.5."""
    import matplotlib
    from matplotlib.colors import ListedColormap
    if "tectonic" not in matplotlib.colormaps:
        cm = ListedColormap(["#D62728", "#2CA02C", "#1F5FD6"], name="tectonic")
        matplotlib.colormaps.register(cm)
        matplotlib.colormaps.register(cm.reversed())


_register_tectonic()

COLORMAPS = ["turbo", "jet", "anatolia", "viridis", "cividis", "plasma", "magma", "inferno", "RdBu_r", "seismic", "coolwarm",
             "Spectral_r", "terrain", "gist_earth", "gray", "hot", "bone", "cool", "hsv", "prism", "spring",
             "summer", "winter", "nipy_spectral", "twilight", "tectonic"]


@dataclass
class MapSettings:
    # general
    title: str = ""
    cmap: str = "turbo"
    reverse_cmap: bool = False
    color_scale: str = "linear"          # linear, equalize
    auto_limits: bool = True
    vmin: float = 0.0
    vmax: float = 1.0
    colorbar: bool = True
    colorbar_label: str = ""
    background: str = ""                 # empty = theme default
    box: bool = True
    show_grid: bool = False
    border_width: float = 1.0
    aspect_equal: bool = True
    # axes
    xlabel: str = "Easting"
    ylabel: str = "Northing"
    auto_xlim: bool = True
    xlim: tuple = (0.0, 1.0)
    auto_ylim: bool = True
    ylim: tuple = (0.0, 1.0)
    xscale: str = "linear"
    yscale: str = "linear"
    xreverse: bool = False
    yreverse: bool = False
    tick_direction: str = "out"
    minor_ticks: bool = False
    hide_xticklabels: bool = False
    hide_yticklabels: bool = False
    # contour
    contour_mode: str = "count"          # count, interval
    contour_count: int = 15
    contour_interval: float = 1.0
    contour_min: Optional[float] = None
    contour_max: Optional[float] = None
    contour_color: str = "auto"          # auto (theme), black, white, colormap or a colour name
    contour_width: float = 0.7
    contour_style: str = "solid"
    contour_labels: bool = True
    contour_label_size: float = 7.0
    contour_overlay: bool = True         # lines over filled contours
    # image
    interpolation: str = "nearest"
    shading: str = "flat"                # flat, gouraud
    # shaded relief
    sun_azimuth: float = 315.0
    sun_elevation: float = 45.0
    relief_exaggeration: float = 1.0
    relief_blend: str = "soft"           # soft, overlay, hsv
    # vector / post
    vector_step: int = 0                 # 0 = automatic
    vector_scale: float = 0.0            # 0 = automatic
    vector_color: str = "black"
    post_marker: str = "o"
    post_size: float = 12.0
    # 3D view
    azimuth: float = -37.5
    elevation: float = 30.0
    perspective: bool = False
    z_exaggeration: float = 1.0
    max_3d_nodes: int = 160
    # fonts
    font_family: str = "DejaVu Sans"
    font_size: float = 9.0
    title_size: float = 11.0
    font_weight: str = "normal"
    # profile
    line_color: str = "#0E7490"
    line_width: float = 1.6
    line_marker: str = ""
    profile_axis: str = "distance"       # distance, x, y

    def as_dict(self):
        return asdict(self)


class MplCanvas(FigureCanvasQTAgg):
    def __init__(self, parent=None, figsize=(6, 5)):
        self.figure = Figure(figsize=figsize, layout="constrained")
        super().__init__(self.figure)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(200, 160)


def copy_figure_to_clipboard(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor="white")
    img = QImage.fromData(buf.getvalue(), "PNG")
    QGuiApplication.clipboard().setImage(img)


def _equalize_norm(z, vmin, vmax):
    v = z[np.isfinite(z)]
    v = v[(v >= vmin) & (v <= vmax)]
    if v.size < 2:
        return mcolors.Normalize(vmin, vmax)
    q = np.quantile(v, np.linspace(0, 1, 257))
    q = np.unique(q)
    if q.size < 3:
        return mcolors.Normalize(vmin, vmax)
    return mcolors.BoundaryNorm(q, 256)


class MapView(QWidget):
    """A document tab showing one grid, model or profile set."""

    cursorMoved = Signal(str)
    settingsChanged = Signal()
    info = Signal(str)

    def __init__(self, item, kind: str = "grid", title: str = "", parent=None, theme: str = "light"):
        super().__init__(parent)
        self.item = item
        self.kind = kind
        self.title = title
        self.theme = theme
        self.settings = MapSettings()
        if kind == "model":
            self.map_type = "plan"
            self.settings.xlabel, self.settings.ylabel = "Easting", "Northing"
        elif kind == "profile":
            self.map_type = "plot"
            self.settings.xlabel, self.settings.ylabel = "Distance", "Value"
            self.settings.aspect_equal = False
            self.profile_index = 0
        else:
            self.map_type = "image"
            if isinstance(item, Grid) and item.units:
                self.settings.colorbar_label = item.units
        self.overlay_points = None            # optional (x, y, label) overlay, e.g. Euler solutions
        self.overlay_label = "Euler depth"
        self.overlay_stress = None            # optional {"ov": arrows, "style": ..., "scale": ...} (geoid stress)
        self._dist_points: List = []
        self._measuring = False
        self._image = None
        self._build()
        self.redraw()

    # ------------------------------------------------------------------ UI
    def _build(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)
        bar = QHBoxLayout()
        bar.setSpacing(2)
        self.type_group = QButtonGroup(self)
        self.type_group.setExclusive(True)
        types = {"grid": GRID_MAP_TYPES, "model": MODEL_MAP_TYPES, "profile": PROFILE_MAP_TYPES}[self.kind]
        self.type_buttons = {}
        self._icon_buttons = []
        from ..theme import PALETTES
        icol = PALETTES.get(self.theme, PALETTES["light"])["text"]
        self._icol = icol
        for key, label, ic in types:
            b = QToolButton(self)
            b.setIcon(icon(ic, icol))
            self._icon_buttons.append((b, ic))
            b.setToolTip(label)
            b.setCheckable(True)
            b.setChecked(key == self.map_type)
            b.setAutoRaise(True)
            b.clicked.connect(lambda _=False, k=key: self.set_map_type(k))
            self.type_group.addButton(b)
            self.type_buttons[key] = b
            bar.addWidget(b)
        bar.addSpacing(10)
        self.canvas = MplCanvas(self)
        self.nav = NavigationToolbar2QT(self.canvas, self)
        self.nav.hide()
        for name, tip, fn, checkable in (("home", "Reset view", self.nav.home, False),
                                         ("zoom", "Zoom to rectangle", self.nav.zoom, True),
                                         ("pan", "Pan", self.nav.pan, True),
                                         ("ruler", "Distance and azimuth", self.start_measure, True),
                                         ("copy", "Copy map to clipboard", lambda: self.copy_to_clipboard(), False),
                                         ("export", "Export map as image", self.export_dialog, False)):
            b = QToolButton(self)
            b.setIcon(icon(name, icol))
            self._icon_buttons.append((b, name))
            b.setToolTip(tip)
            b.setAutoRaise(True)
            b.setCheckable(checkable)
            b.clicked.connect(fn)
            if name == "ruler":
                self.measure_button = b
            bar.addWidget(b)
        bar.addStretch(1)
        self.prev_btn = self.next_btn = None
        if self.kind == "profile":
            self.prev_btn = QToolButton(self); self.prev_btn.setText("<")
            self.next_btn = QToolButton(self); self.next_btn.setText(">")
            self.prof_label = QLabel("", self)
            self.prev_btn.clicked.connect(lambda: self.step_profile(-1))
            self.next_btn.clicked.connect(lambda: self.step_profile(+1))
            for w in (self.prev_btn, self.prof_label, self.next_btn):
                bar.addWidget(w)
        self.caption = QLabel(self.title, self)
        self.caption.setObjectName("Muted")
        bar.addWidget(self.caption)
        lay.addLayout(bar)
        lay.addWidget(self.canvas, 1)
        self.canvas.mpl_connect("motion_notify_event", self._on_move)
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self.canvas.setContextMenuPolicy(Qt.CustomContextMenu)
        self.canvas.customContextMenuRequested.connect(self._context_menu)

    def set_theme(self, name: str):
        from ..theme import PALETTES
        self.theme = name
        col = PALETTES.get(name, PALETTES["light"])["text"]
        for b, ic in self._icon_buttons:
            b.setIcon(icon(ic, col))
        self.redraw()

    @contextlib.contextmanager
    def paper(self):
        """Draw the map in the light theme while it is saved, copied or printed: a picture always has a
        white background, and in the dark theme the light text would be lost on it."""
        old = self.theme
        if old == "light":
            yield
            return
        self.theme = "light"
        self.redraw()
        try:
            yield
        finally:
            self.theme = old
            self.redraw()

    def copy_to_clipboard(self):
        with self.paper():
            copy_figure_to_clipboard(self.canvas.figure)

    def set_map_type(self, key: str):
        self.map_type = key
        if key in self.type_buttons:
            self.type_buttons[key].setChecked(True)
        self.redraw()
        self.settingsChanged.emit()

    # ------------------------------------------------------------------ drawing
    def _cmap(self):
        name = self.settings.cmap + ("_r" if self.settings.reverse_cmap else "")
        try:
            import matplotlib
            return matplotlib.colormaps[name]
        except KeyError:
            import matplotlib
            return matplotlib.colormaps["turbo"]

    def _limits(self, z):
        if self.settings.auto_limits or self.settings.vmax <= self.settings.vmin:
            v = z[np.isfinite(z)]
            if v.size == 0:
                return 0.0, 1.0
            lo, hi = float(v.min()), float(v.max())
            if hi == lo:
                hi = lo + 1.0
            return lo, hi
        return self.settings.vmin, self.settings.vmax

    def _norm(self, z):
        lo, hi = self._limits(z)
        if self.settings.color_scale == "equalize":
            return _equalize_norm(z, lo, hi)
        return mcolors.Normalize(lo, hi)

    def _line_color(self):
        c = self.settings.contour_color
        if c == "auto":
            from ..theme import PALETTES
            return "#111827" if self.theme == "light" else "#E2E8F0"
        return c

    def _contour_levels(self, z):
        s = self.settings
        lo, hi = self._limits(z)
        if s.contour_min is not None:
            lo = s.contour_min
        if s.contour_max is not None:
            hi = s.contour_max
        if s.contour_mode == "interval" and s.contour_interval > 0:
            n = (hi - lo) / s.contour_interval
            if n > 500:
                return np.linspace(lo, hi, 500)
            start = np.ceil(lo / s.contour_interval) * s.contour_interval
            return np.arange(start, hi + 0.5 * s.contour_interval, s.contour_interval)
        return np.linspace(lo, hi, max(2, int(s.contour_count)))

    def redraw(self):
        import matplotlib as mpl
        from ..theme import mpl_style
        s = self.settings
        style = mpl_style(self.theme)
        style.update({"font.family": [s.font_family, "DejaVu Sans"], "font.size": s.font_size,
                      "axes.titlesize": s.title_size, "font.weight": s.font_weight,
                      "xtick.direction": s.tick_direction, "ytick.direction": s.tick_direction})
        with mpl.rc_context(style):
            fig = self.canvas.figure
            fig.clear()
            fig.set_facecolor(style["figure.facecolor"])
            try:
                if self.kind == "grid":
                    self._draw_grid(fig)
                elif self.kind == "model":
                    self._draw_model(fig)
                else:
                    self._draw_profile(fig)
            except Exception as exc:   # keep the window alive, report the problem
                fig.clear()
                ax = fig.add_subplot(111)
                ax.text(0.5, 0.5, f"Cannot draw this map:\n{exc}", ha="center", va="center", transform=ax.transAxes)
                ax.set_axis_off()
            self.canvas.draw_idle()

    def _decorate_2d(self, ax):
        s = self.settings
        ax.set_title(s.title or self.title, fontsize=s.title_size)
        ax.set_xlabel(s.xlabel)
        ax.set_ylabel(s.ylabel)
        if s.aspect_equal and self.kind != "profile":
            ax.set_aspect("equal", adjustable="box")
        if not s.auto_xlim:
            ax.set_xlim(*s.xlim)
        if not s.auto_ylim:
            ax.set_ylim(*s.ylim)
        try:
            ax.set_xscale(s.xscale)
            ax.set_yscale(s.yscale)
        except ValueError:
            pass
        if s.xreverse:
            ax.invert_xaxis()
        if s.yreverse:
            ax.invert_yaxis()
        if s.minor_ticks:
            ax.minorticks_on()
        if s.show_grid:
            ax.grid(True, alpha=0.6)
        else:
            ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(s.box)
            sp.set_linewidth(s.border_width)
        if s.hide_xticklabels:
            ax.set_xticklabels([])
        if s.hide_yticklabels:
            ax.set_yticklabels([])
        from ..theme import PALETTES
        ax.set_facecolor(s.background or PALETTES.get(self.theme, PALETTES["light"])["plot_bg"])
        if s.xscale == s.yscale == "linear":
            try:
                ax.ticklabel_format(useOffset=False, style="plain", axis="both")
            except AttributeError:
                pass

    def _colorbar(self, fig, mappable, ax):
        if self.settings.colorbar and mappable is not None:
            cb = fig.colorbar(mappable, ax=ax, shrink=0.85, pad=0.02)
            cb.set_label(self.settings.colorbar_label)

    def _draw_grid(self, fig):
        g: Grid = self.item
        s = self.settings
        z = g.z
        cmap = self._cmap()
        norm = self._norm(z)
        t = self.map_type
        if t in ("surface", "surfc", "mesh"):
            return self._draw_3d(fig, g)
        ax = fig.add_subplot(111)
        self._ax = ax
        X, Y = g.meshgrid()
        m = None
        if t == "image":
            m = ax.imshow(z, origin="lower", extent=(g.xmin - g.dx / 2, g.xmax + g.dx / 2, g.ymin - g.dy / 2, g.ymax + g.dy / 2),
                          cmap=cmap, norm=norm, interpolation=s.interpolation, aspect="auto")
        elif t == "pcolor":
            zz = np.ma.masked_invalid(z)
            m = ax.pcolormesh(X, Y, zz, cmap=cmap, norm=norm, shading="gouraud" if s.shading == "gouraud" else "nearest")
        elif t == "contour":
            lv = self._contour_levels(z)
            zz = np.ma.masked_invalid(z)
            colors = None if s.contour_color == "colormap" else self._line_color()
            m = ax.contour(X, Y, zz, levels=lv, cmap=cmap if colors is None else None, norm=norm if colors is None else None,
                           colors=colors, linewidths=s.contour_width, linestyles=s.contour_style)
            if s.contour_labels:
                ax.clabel(m, inline=True, fontsize=s.contour_label_size, fmt="%.4g")
            if colors is not None:
                m = None
        elif t == "filled":
            lv = self._contour_levels(z)
            zz = np.ma.masked_invalid(z)
            m = ax.contourf(X, Y, zz, levels=lv, cmap=cmap, norm=mcolors.Normalize(lv[0], lv[-1]), extend="both")
            if s.contour_overlay:
                c = ax.contour(X, Y, zz, levels=lv, colors=self._line_color() if s.contour_color != "colormap" else "black",
                               linewidths=s.contour_width * 0.7, linestyles=s.contour_style)
                if s.contour_labels:
                    ax.clabel(c, inline=True, fontsize=s.contour_label_size, fmt="%.4g")
        elif t == "shaded":
            from matplotlib.colors import LightSource
            zf, mask = fill_blanks(z)
            ls = LightSource(azdeg=s.sun_azimuth, altdeg=s.sun_elevation)
            gy_, gx_ = np.gradient(zf, g.dy, g.dx)
            slope = np.hypot(gx_, gy_)
            ref = float(np.percentile(slope[slope > 0], 50)) if np.any(slope > 0) else 1.0
            auto = 1.0 / (ref or 1.0)  # median slope of order one whatever the data units
            blend = s.relief_blend if s.relief_blend in ("soft", "overlay", "hsv") else "soft"
            rgb = ls.shade(zf, cmap=cmap, norm=norm, vert_exag=auto * s.relief_exaggeration, blend_mode=blend,
                           dx=g.dx, dy=g.dy)
            if mask.any():
                rgb[mask] = (1, 1, 1, 0)
            ax.imshow(rgb, origin="lower", extent=(g.xmin, g.xmax, g.ymin, g.ymax), aspect="auto")
            import matplotlib.cm as cm
            m = cm.ScalarMappable(norm=norm, cmap=cmap)
        elif t == "vector":
            m = ax.imshow(z, origin="lower", extent=(g.xmin, g.xmax, g.ymin, g.ymax), cmap=cmap, norm=norm,
                          interpolation="bilinear", aspect="auto", alpha=0.65)
            zf, _ = fill_blanks(z)
            gy, gx = np.gradient(zf, g.dy, g.dx)
            step = s.vector_step or max(1, int(max(g.nx, g.ny) / 30))
            sl = (slice(None, None, step), slice(None, None, step))
            ax.quiver(X[sl], Y[sl], gx[sl], gy[sl], color=s.vector_color, angles="xy",
                      scale=None if s.vector_scale <= 0 else s.vector_scale, width=0.0025)
        elif t == "post":
            step = max(1, int(np.ceil(np.sqrt(g.nx * g.ny / 6000.0))))
            sl = (slice(None, None, step), slice(None, None, step))
            m = ax.scatter(X[sl].ravel(), Y[sl].ravel(), c=z[sl].ravel(), s=s.post_size, marker=s.post_marker,
                           cmap=cmap, norm=norm, edgecolors="none")
        self._decorate_2d(ax)
        if self.overlay_points is not None:
            px, py, pv = self.overlay_points
            sc = ax.scatter(px, py, c=pv, s=22, cmap="viridis_r", edgecolors="black", linewidths=0.4, zorder=5)
            fig.colorbar(sc, ax=ax, shrink=0.85, pad=0.02, label=self.overlay_label)
        if self.overlay_stress:
            from .stress_arrows import draw_stress_arrows
            o = self.overlay_stress
            draw_stress_arrows(ax, o.get("ov"), o.get("style", "axes"), o.get("scale", 1.0),
                               text_color="#111827" if self.theme == "light" else "#E2E8F0")
        self._colorbar(fig, m, ax)
        self._draw_measure(ax)

    def _draw_3d(self, fig, g: Grid):
        s = self.settings
        ax = fig.add_subplot(111, projection="3d")
        self._ax = ax
        step = max(1, int(np.ceil(max(g.nx, g.ny) / s.max_3d_nodes)))
        X, Y = g.meshgrid()
        X, Y, Z = X[::step, ::step], Y[::step, ::step], g.z[::step, ::step]
        Zm = np.ma.masked_invalid(Z)
        cmap = self._cmap()
        norm = self._norm(g.z)
        m = None
        if self.map_type in ("surface", "surfc"):
            m = ax.plot_surface(X, Y, Zm, cmap=cmap, norm=norm, linewidth=0, antialiased=True, rcount=Z.shape[0],
                                ccount=Z.shape[1])
            if self.map_type == "surfc":
                zmin = np.nanmin(Z)
                ax.contour(X, Y, Zm, levels=self._contour_levels(g.z), zdir="z",
                           offset=zmin - 0.25 * (np.nanmax(Z) - zmin), cmap=cmap, norm=norm)
                ax.set_zlim(zmin - 0.25 * (np.nanmax(Z) - zmin), np.nanmax(Z))
        else:
            ax.plot_wireframe(X, Y, Zm, rcount=min(Z.shape[0], 60), ccount=min(Z.shape[1], 60),
                              color=self.settings.line_color, linewidth=0.5)
        ax.view_init(elev=s.elevation, azim=s.azimuth)
        ax.set_proj_type("persp" if s.perspective else "ortho")
        try:
            rx, ry = np.ptp(X), np.ptp(Y)
            ax.set_box_aspect((rx, ry, max(rx, ry) * 0.35 * s.z_exaggeration))
        except Exception:
            pass
        ax.set_title(s.title or self.title, fontsize=s.title_size)
        ax.set_xlabel(s.xlabel)
        ax.set_ylabel(s.ylabel)
        ax.set_zlabel(s.colorbar_label or "Value")
        self._colorbar(fig, m, ax)

    def _draw_model(self, fig):
        model: PrismModel = self.item
        s = self.settings
        palette = ["#2563EB", "#DC2626", "#16A34A", "#CA8A04", "#0891B2", "#9333EA", "#475569", "#EA580C"]
        if self.map_type == "plan":
            ax = fig.add_subplot(111)
            self._ax = ax
            for i, p in enumerate(model.prisms):
                ex, ny_ = p.corners()
                col = p.color or palette[i % len(palette)]
                ax.fill(ex, ny_, alpha=0.35, color=col)
                ax.plot(ex, ny_, color=col, lw=1.5)
                ax.text(p.east, p.north, p.name or f"P{i + 1}", ha="center", va="center", fontsize=8)
            ax.set_xlim(model.xmin, model.xmax)
            ax.set_ylim(model.ymin, model.ymax)
            self._decorate_2d(ax)
            self._draw_measure(ax)
        elif self.map_type == "projection":
            ax1 = fig.add_subplot(211)
            ax2 = fig.add_subplot(212)
            self._ax = ax1
            zmax = max([p.bottom for p in model.prisms] + [1.0])
            for i, p in enumerate(model.prisms):
                col = p.color or palette[i % len(palette)]
                ex, ny_ = p.corners()
                ax1.fill([ex.min(), ex.max(), ex.max(), ex.min()], [p.top, p.top, p.bottom, p.bottom], color=col, alpha=0.4)
                ax2.fill([ny_.min(), ny_.max(), ny_.max(), ny_.min()], [p.top, p.top, p.bottom, p.bottom], color=col, alpha=0.4)
            for ax, lab, lim in ((ax1, "Easting", (model.xmin, model.xmax)), (ax2, "Northing", (model.ymin, model.ymax))):
                ax.set_xlim(*lim)
                ax.set_ylim(zmax * 1.1, 0)
                ax.set_xlabel(lab)
                ax.set_ylabel(f"Depth ({model.length_unit})")
                ax.grid(True, alpha=0.4)
            ax1.set_title(s.title or f"{self.title}: x-depth and y-depth projections", fontsize=s.title_size)
        else:
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection
            ax = fig.add_subplot(111, projection="3d")
            self._ax = ax
            for i, p in enumerate(model.prisms):
                col = p.color or palette[i % len(palette)]
                ex, ny_ = p.corners()
                bot = [(ex[k], ny_[k], -p.bottom) for k in range(4)]
                top = [(ex[k], ny_[k], -p.top) for k in range(4)]
                faces = [bot, top] + [[bot[k], bot[(k + 1) % 4], top[(k + 1) % 4], top[k]] for k in range(4)]
                ax.add_collection3d(Poly3DCollection(faces, facecolors=col, alpha=0.45, edgecolors="#1E293B", linewidths=0.6))
            zmax = max([p.bottom for p in model.prisms] + [1.0])
            ax.set_xlim(model.xmin, model.xmax)
            ax.set_ylim(model.ymin, model.ymax)
            ax.set_zlim(-zmax * 1.1, 0)
            ax.set_xlabel("Easting"); ax.set_ylabel("Northing"); ax.set_zlabel("-Depth")
            ax.view_init(elev=s.elevation, azim=s.azimuth)
            ax.set_title(s.title or self.title, fontsize=s.title_size)

    def _draw_profile(self, fig):
        profiles: List[Profile] = self.item
        s = self.settings
        ax = fig.add_subplot(111)
        self._ax = ax
        if not profiles:
            return
        self.profile_index = max(0, min(self.profile_index, len(profiles) - 1))
        p = profiles[self.profile_index]
        xaxis = {"distance": p.distance, "x": p.x, "y": p.y}[s.profile_axis]
        for i, (name, v) in enumerate(p.values.items()):
            if len(p.values) > 1:
                ax2 = ax if i == 0 else ax.twinx() if i == 1 else ax
                ax2.plot(xaxis, v, lw=s.line_width, marker=s.line_marker or None, label=name)
            else:
                ax.plot(xaxis, v, color=s.line_color, lw=s.line_width, marker=s.line_marker or None, label=name)
        ax.legend(loc="best", fontsize=8)
        s.xlabel = {"distance": "Distance", "x": "x", "y": "y"}[s.profile_axis]
        self._decorate_2d(ax)
        if self.prev_btn is not None:
            self.prof_label.setText(f"profile {self.profile_index + 1} / {len(profiles)}")

    def step_profile(self, d):
        self.profile_index += d
        self.redraw()

    # ------------------------------------------------------------------ interaction
    def _on_move(self, ev):
        if ev.inaxes is None or ev.xdata is None:
            return
        txt = f"x = {ev.xdata:.6g}   y = {ev.ydata:.6g}"
        if self.kind == "grid" and self.map_type not in ("surface", "surfc", "mesh"):
            v = self.item.value_at(np.array(ev.xdata), np.array(ev.ydata))
            if np.isfinite(v):
                txt += f"   z = {float(v):.6g}"
        if self._measuring and len(self._dist_points) == 1:
            d, a = distance_azimuth(self._dist_points[0], (ev.xdata, ev.ydata))
            txt += f"   distance = {d:.6g}   azimuth = {a:.2f}°"
        self.cursorMoved.emit(txt)

    def start_measure(self, checked=True):
        self._measuring = bool(checked)
        self._dist_points = []
        if self._measuring:
            if self.nav.mode:
                self.nav.zoom() if "zoom" in str(self.nav.mode) else self.nav.pan()
            self.info.emit("Distance and azimuth: click the first point, then the second point.")
        self.redraw()

    def _on_click(self, ev):
        if not self._measuring or ev.inaxes is None or ev.button != 1:
            return
        self._dist_points.append((ev.xdata, ev.ydata))
        if len(self._dist_points) == 2:
            d, a = distance_azimuth(*self._dist_points)
            self.info.emit(f"Distance = {d:.6g}   Azimuth = {a:.2f}° (clockwise from north)")
            self._measure_result = (d, a)
            self._measuring = False
            self.measure_button.setChecked(False)
        self.redraw()

    def _draw_measure(self, ax):
        pts = self._dist_points
        if not pts:
            return
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, "o-", color="#DC2626", lw=1.8, ms=5, zorder=6)
        if len(pts) == 2 and hasattr(self, "_measure_result"):
            d, a = self._measure_result
            ax.annotate(f"{d:.4g}\n{a:.1f}°", ((xs[0] + xs[1]) / 2, (ys[0] + ys[1]) / 2), color="#DC2626",
                        fontsize=8, ha="center", bbox=dict(boxstyle="round", fc="white", ec="#DC2626", alpha=0.85))

    def _context_menu(self, pos):
        menu = QMenu(self)
        a = menu.addAction(icon("copy"), "Copy to Clipboard")
        a.triggered.connect(lambda: self.copy_to_clipboard())
        menu.addAction(icon("export"), "Export Figure As...").triggered.connect(self.export_dialog)
        menu.addSeparator()
        menu.addAction("Title...").triggered.connect(lambda: self._ask_text("title", "Enter New Title:"))
        menu.addAction("X-label...").triggered.connect(lambda: self._ask_text("xlabel", "Enter New X-label:"))
        menu.addAction("Y-label...").triggered.connect(lambda: self._ask_text("ylabel", "Enter New Y-label:"))
        box = menu.addAction("Box")
        box.setCheckable(True)
        box.setChecked(self.settings.box)
        box.triggered.connect(lambda c: self._set("box", c))
        grid = menu.addAction("Grid lines")
        grid.setCheckable(True)
        grid.setChecked(self.settings.show_grid)
        grid.triggered.connect(lambda c: self._set("show_grid", c))
        menu.addSeparator()
        menu.addAction(icon("ruler"), "Distance and Azimuth").triggered.connect(lambda: (self.measure_button.setChecked(True), self.start_measure(True)))
        if self.kind == "grid":
            cm = menu.addMenu(icon("palette"), "Colormap")
            for name in COLORMAPS[:14]:
                act = cm.addAction(name)
                act.triggered.connect(lambda _=False, n=name: self._set("cmap", n))
            rev = menu.addAction("Reverse colormap")
            rev.setCheckable(True)
            rev.setChecked(self.settings.reverse_cmap)
            rev.triggered.connect(lambda c: self._set("reverse_cmap", c))
            eq = menu.addAction("Histogram equalised colours")
            eq.setCheckable(True)
            eq.setChecked(self.settings.color_scale == "equalize")
            eq.triggered.connect(lambda c: self._set("color_scale", "equalize" if c else "linear"))
        menu.exec(self.canvas.mapToGlobal(pos))

    def _ask_text(self, attr, prompt):
        text, ok = QInputDialog.getText(self, "PotensoftPy", prompt, text=getattr(self.settings, attr) or "")
        if ok:
            self._set(attr, text)

    def _set(self, attr, value):
        setattr(self.settings, attr, value)
        self.redraw()
        self.settingsChanged.emit()

    def export_dialog(self):
        path, flt = QFileDialog.getSaveFileName(
            self, "Export Figure As", (self.title or "map").rsplit(".", 1)[0] + ".png",
            "PNG image (*.png);;JPEG image (*.jpg);;TIFF image (*.tiff);;Bitmap (*.bmp);;PDF (*.pdf);;"
            "SVG vector (*.svg);;Encapsulated PostScript (*.eps)")
        if path:
            self.export(path)

    def export(self, path, dpi=300):
        with self.paper():
            self._export(path, dpi)

    def _export(self, path, dpi):
        ext = path.rsplit(".", 1)[-1].lower()
        if ext == "bmp":
            buf = io.BytesIO()
            self.canvas.figure.savefig(buf, format="png", dpi=dpi, facecolor="white")
            QImage.fromData(buf.getvalue(), "PNG").save(path, "BMP")
        else:
            self.canvas.figure.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight")
        self.info.emit(f"Map exported to {path}")

    def print_map(self):
        from PySide6.QtPrintSupport import QPrintDialog, QPrinter
        from PySide6.QtGui import QPainter
        printer = QPrinter(QPrinter.HighResolution)
        dlg = QPrintDialog(printer, self)
        if dlg.exec():
            buf = io.BytesIO()
            with self.paper():
                self.canvas.figure.savefig(buf, format="png", dpi=300, facecolor="white")
            img = QImage.fromData(buf.getvalue(), "PNG")
            painter = QPainter(printer)
            rect = painter.viewport()
            size = img.size()
            size.scale(rect.size(), Qt.KeepAspectRatio)
            painter.setViewport(rect.x(), rect.y(), size.width(), size.height())
            painter.setWindow(img.rect())
            painter.drawImage(0, 0, img)
            painter.end()
