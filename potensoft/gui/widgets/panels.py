"""Side panels: project explorer and map properties."""
from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QFontComboBox, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMenu, QPushButton, QScrollArea,
                               QSpinBox, QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from ..icons import icon
from .common import muted
from .mapview import COLORMAPS, MapView, MplCanvas


class ProjectPanel(QWidget):
    """Tree of grid, model and profile files (Potensoft's left bar)."""

    openRequested = Signal(str, str)        # kind, path
    actionRequested = Signal(str, str, str)  # action, kind, path

    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        self.header = QLabel("No project")
        self.header.setObjectName("Subtitle")
        self.header.setWordWrap(True)
        lay.addWidget(self.header)
        self.path_label = muted("")
        lay.addWidget(self.path_label)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter files...")
        self.filter.textChanged.connect(self.refresh)
        lay.addWidget(self.filter)
        self.icon_color = "#334155"
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.itemDoubleClicked.connect(self._open)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._menu)
        lay.addWidget(self.tree, 1)
        state.itemsChanged.connect(self.refresh)
        state.projectChanged.connect(self.refresh)
        self.refresh()

    def refresh(self):
        st = self.state
        self.tree.clear()
        if st.project is None:
            self.header.setText("No project open")
            self.path_label.setText("Create or open a project, or open a grid directly.")
            return
        name = st.project.name + (" *" if st.dirty else "")
        self.header.setText(name)
        self.path_label.setText(st.project.path)
        filt = self.filter.text().lower().strip()
        for kind, title, ic, paths in (("grid", "Grid Files", "grid", st.grid_paths()),
                                       ("model", "Model Files", "model", st.model_paths()),
                                       ("profile", "Profile Files", "profile", st.profile_paths())):
            top = QTreeWidgetItem([f"{title}  ({len(paths)})"])
            top.setIcon(0, icon("folder", self.icon_color))
            top.setFlags(top.flags() & ~Qt.ItemIsSelectable)
            self.tree.addTopLevelItem(top)
            for p in paths:
                base = os.path.basename(p)
                if filt and filt not in base.lower():
                    continue
                it = QTreeWidgetItem([base])
                it.setIcon(0, icon(ic, self.icon_color))
                it.setData(0, Qt.UserRole, (kind, p))
                it.setToolTip(0, p + ("" if os.path.exists(p) else "   (missing)"))
                if not os.path.exists(p):
                    it.setForeground(0, Qt.red)
                top.addChild(it)
            top.setExpanded(True)

    def _open(self, item, col):
        d = item.data(0, Qt.UserRole)
        if d:
            self.openRequested.emit(*d)

    def _menu(self, pos):
        item = self.tree.itemAt(pos)
        if item is None or not item.data(0, Qt.UserRole):
            return
        kind, path = item.data(0, Qt.UserRole)
        m = QMenu(self)
        m.addAction(icon("image", self.icon_color), "Open").triggered.connect(lambda: self.openRequested.emit(kind, path))
        if kind == "grid":
            m.addAction(icon("info", self.icon_color), "Grid Info").triggered.connect(lambda: self.actionRequested.emit("info", kind, path))
            m.addAction(icon("export", self.icon_color), "Convert / Save As...").triggered.connect(lambda: self.actionRequested.emit("convert", kind, path))
        m.addAction(icon("folder", self.icon_color), "Show in folder").triggered.connect(lambda: self.actionRequested.emit("reveal", kind, path))
        m.addSeparator()
        m.addAction(icon("trash", self.icon_color), "Remove from project").triggered.connect(lambda: self.actionRequested.emit("remove", kind, path))
        m.exec(self.tree.mapToGlobal(pos))


class PropertiesPanel(QWidget):
    """Map properties (Potensoft's double-click tab menus), bound to the active MapView."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.view: MapView = None
        self._updating = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        self.placeholder = muted("Open a map to edit its properties.")
        lay.addWidget(self.placeholder)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        lay.addWidget(self.tabs, 1)
        self.w = {}
        self._build()
        self.tabs.setVisible(False)

    # ---------------------------------------------------------------- widgets
    def _add(self, form, key, widget, label):
        self.w[key] = widget
        form.addRow(label, widget)
        if isinstance(widget, QCheckBox):
            widget.toggled.connect(self._changed)
        elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            widget.valueChanged.connect(self._changed)
        elif isinstance(widget, QComboBox):
            widget.currentIndexChanged.connect(self._changed)
        elif isinstance(widget, QLineEdit):
            widget.editingFinished.connect(self._changed)

    def _dbl(self, lo=-1e12, hi=1e12, dec=4, step=1.0):
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(dec)
        s.setSingleStep(step)
        s.setKeyboardTracking(False)
        return s

    def _combo(self, items):
        c = QComboBox()
        for it in items:
            v, l = it if isinstance(it, tuple) else (it, it)
            c.addItem(l, v)
        return c

    def _page(self, title):
        page = QWidget()
        form = QFormLayout(page)
        form.setLabelAlignment(Qt.AlignRight)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(page)
        self.tabs.addTab(sc, title)
        return form

    def _build(self):
        f = self._page("General")
        self._add(f, "title", QLineEdit(), "Title:")
        self._add(f, "cmap", self._combo(COLORMAPS), "Colormap:")
        self._add(f, "reverse_cmap", QCheckBox("Reverse"), "")
        self._add(f, "color_scale", self._combo([("linear", "Linear"), ("equalize", "Histogram equalised")]), "Colour scale:")
        self._add(f, "auto_limits", QCheckBox("Automatic colour limits"), "")
        self._add(f, "vmin", self._dbl(), "Minimum:")
        self._add(f, "vmax", self._dbl(), "Maximum:")
        self._add(f, "colorbar", QCheckBox("Show colour bar"), "")
        self._add(f, "colorbar_label", QLineEdit(), "Colour bar label:")
        self._add(f, "box", QCheckBox("Box"), "")
        self._add(f, "show_grid", QCheckBox("Grid lines"), "")
        self._add(f, "aspect_equal", QCheckBox("Equal axis scale"), "")
        self._add(f, "border_width", self._dbl(0, 10, 1, 0.5), "Axes border width:")
        self.bg_btn = QPushButton("Choose...")
        self.bg_btn.clicked.connect(self._choose_bg)
        f.addRow("Background:", self.bg_btn)
        self.hist = MplCanvas(self, figsize=(3, 1.6))
        self.hist.setMinimumHeight(120)
        f.addRow(self.hist)

        f = self._page("Axes")
        self._add(f, "xlabel", QLineEdit(), "X label:")
        self._add(f, "ylabel", QLineEdit(), "Y label:")
        self._add(f, "auto_xlim", QCheckBox("Automatic x limits"), "")
        self._add(f, "xmin", self._dbl(), "x from:")
        self._add(f, "xmax", self._dbl(), "x to:")
        self._add(f, "auto_ylim", QCheckBox("Automatic y limits"), "")
        self._add(f, "ymin", self._dbl(), "y from:")
        self._add(f, "ymax", self._dbl(), "y to:")
        self._add(f, "xscale", self._combo(["linear", "log"]), "X scale:")
        self._add(f, "yscale", self._combo(["linear", "log"]), "Y scale:")
        self._add(f, "xreverse", QCheckBox("Reverse x"), "")
        self._add(f, "yreverse", QCheckBox("Reverse y"), "")
        self._add(f, "tick_direction", self._combo(["out", "in", "inout"]), "Tick direction:")
        self._add(f, "minor_ticks", QCheckBox("Minor ticks"), "")
        self._add(f, "hide_xticklabels", QCheckBox("X labels off"), "")
        self._add(f, "hide_yticklabels", QCheckBox("Y labels off"), "")

        f = self._page("Contour")
        self._add(f, "contour_mode", self._combo([("count", "Number of levels"), ("interval", "Fixed interval")]), "Levels:")
        cc = QSpinBox(); cc.setRange(2, 500)
        self._add(f, "contour_count", cc, "Number of levels:")
        self._add(f, "contour_interval", self._dbl(1e-12, 1e12, 6, 1.0), "Interval:")
        self._add(f, "contour_color", self._combo([("auto", "Automatic"), ("black", "Black"), ("white", "White"), ("colormap", "Colormap"),
                                                   ("#475569", "Slate"), ("#0E7490", "Teal"), ("#DC2626", "Red")]), "Line colour:")
        self._add(f, "contour_width", self._dbl(0.1, 10, 1, 0.1), "Line width:")
        self._add(f, "contour_style", self._combo(["solid", "dashed", "dotted", "dashdot"]), "Line style:")
        self._add(f, "contour_labels", QCheckBox("Label contours"), "")
        self._add(f, "contour_label_size", self._dbl(4, 30, 1, 0.5), "Label size:")
        self._add(f, "contour_overlay", QCheckBox("Lines over filled contours"), "")

        f = self._page("Image")
        self._add(f, "interpolation", self._combo(["nearest", "bilinear", "bicubic", "spline16", "lanczos"]), "Interpolation:")
        self._add(f, "shading", self._combo([("flat", "Flat"), ("gouraud", "Interpolated")]), "Pseudocolor shading:")
        self._add(f, "sun_azimuth", self._dbl(0, 360, 1, 5), "Relief sun azimuth:")
        self._add(f, "sun_elevation", self._dbl(0, 90, 1, 5), "Relief sun elevation:")
        self._add(f, "relief_exaggeration", self._dbl(1e-6, 1e9, 4, 1), "Relief exaggeration:")
        self._add(f, "relief_blend", self._combo([("soft", "Soft light"), ("overlay", "Overlay"), ("hsv", "HSV")]), "Relief blending:")
        vs = QSpinBox(); vs.setRange(0, 1000)
        self._add(f, "vector_step", vs, "Vector spacing (0 = auto):")
        self._add(f, "vector_scale", self._dbl(0, 1e12, 4, 1), "Vector scale (0 = auto):")
        self._add(f, "post_marker", self._combo(["o", "s", "^", "v", "D", "+", "x", "*", "."]), "Post marker:")
        self._add(f, "post_size", self._dbl(0.5, 200, 1, 1), "Post marker size:")

        f = self._page("View")
        self._add(f, "azimuth", self._dbl(-360, 360, 1, 5), "Rotation (azimuth):")
        self._add(f, "elevation", self._dbl(-90, 90, 1, 5), "Tilt (elevation):")
        self._add(f, "perspective", QCheckBox("Perspective projection"), "")
        self._add(f, "z_exaggeration", self._dbl(0.01, 100, 2, 0.1), "Vertical exaggeration:")
        m3 = QSpinBox(); m3.setRange(20, 1000)
        self._add(f, "max_3d_nodes", m3, "Max. 3D nodes per side:")
        self._add(f, "profile_axis", self._combo([("distance", "Distance"), ("x", "x coordinate"), ("y", "y coordinate")]), "Profile x axis:")
        self._add(f, "line_width", self._dbl(0.1, 10, 1, 0.2), "Line width:")
        self._add(f, "line_marker", self._combo(["", "o", ".", "s", "^", "+", "x"]), "Line marker:")

        f = self._page("Font")
        fc = QFontComboBox()
        self.w["font_family"] = fc
        f.addRow("Font name:", fc)
        fc.currentFontChanged.connect(self._changed)
        self._add(f, "font_size", self._dbl(5, 30, 1, 0.5), "Font size:")
        self._add(f, "title_size", self._dbl(5, 40, 1, 0.5), "Title size:")
        self._add(f, "font_weight", self._combo(["light", "normal", "bold"]), "Weight:")

    # ---------------------------------------------------------------- binding
    def bind(self, view: MapView):
        self.view = view
        self.placeholder.setVisible(view is None)
        self.tabs.setVisible(view is not None)
        if view is None:
            return
        self._updating = True
        s = view.settings
        for k, w in self.w.items():
            if k in ("xmin", "xmax", "ymin", "ymax"):
                continue
            v = getattr(s, k, None)
            if isinstance(w, QCheckBox):
                w.setChecked(bool(v))
            elif isinstance(w, QFontComboBox):
                from PySide6.QtGui import QFont
                w.setCurrentFont(QFont(v))
            elif isinstance(w, QComboBox):
                i = w.findData(v)
                if i >= 0:
                    w.setCurrentIndex(i)
            elif isinstance(w, QSpinBox):
                w.setValue(int(v))
            elif isinstance(w, QDoubleSpinBox):
                w.setValue(float(v))
            elif isinstance(w, QLineEdit):
                w.setText(str(v or ""))
        lim = self._data_limits()
        self.w["xmin"].setValue(s.xlim[0] if not s.auto_xlim else lim[0])
        self.w["xmax"].setValue(s.xlim[1] if not s.auto_xlim else lim[1])
        self.w["ymin"].setValue(s.ylim[0] if not s.auto_ylim else lim[2])
        self.w["ymax"].setValue(s.ylim[1] if not s.auto_ylim else lim[3])
        if s.auto_limits and view.kind == "grid":
            z = view.item.z
            self.w["vmin"].setValue(float(np.nanmin(z)))
            self.w["vmax"].setValue(float(np.nanmax(z)))
        self._updating = False
        self._draw_hist()

    def _data_limits(self):
        v = self.view
        if v.kind == "grid":
            return v.item.extent
        if v.kind == "model":
            m = v.item
            return (m.xmin, m.xmax, m.ymin, m.ymax)
        return (0.0, 1.0, 0.0, 1.0)

    def _changed(self, *args):
        if self._updating or self.view is None:
            return
        s = self.view.settings
        for k, w in self.w.items():
            if k in ("xmin", "xmax", "ymin", "ymax"):
                continue
            if isinstance(w, QCheckBox):
                val = w.isChecked()
            elif isinstance(w, QFontComboBox):
                val = w.currentFont().family()
            elif isinstance(w, QComboBox):
                val = w.currentData()
            elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
                val = w.value()
            else:
                val = w.text()
            setattr(s, k, val)
        s.xlim = (self.w["xmin"].value(), self.w["xmax"].value())
        s.ylim = (self.w["ymin"].value(), self.w["ymax"].value())
        if not s.auto_limits:
            s.vmin, s.vmax = self.w["vmin"].value(), self.w["vmax"].value()
        self.view.redraw()
        self._draw_hist()

    def _choose_bg(self):
        if self.view is None:
            return
        from PySide6.QtGui import QColor
        c = QColorDialog.getColor(QColor(self.view.settings.background), self, "Axes background colour")
        if c.isValid():
            self.view.settings.background = c.name()
            self.view.redraw()

    def _draw_hist(self):
        from ..theme import PALETTES
        fig = self.hist.figure
        fig.clear()
        pal = PALETTES.get(getattr(self.view, "theme", "light"), PALETTES["light"])
        fig.set_facecolor(pal["plot_bg"])
        if self.view is None or self.view.kind != "grid":
            self.hist.draw_idle()
            return
        ax = fig.add_subplot(111)
        z = self.view.item.z
        v = z[np.isfinite(z)]
        import matplotlib
        cmap = matplotlib.colormaps.get(self.view.settings.cmap + ("_r" if self.view.settings.reverse_cmap else ""),
                                        matplotlib.colormaps["turbo"])
        n, bins, patches = ax.hist(v, bins=80)
        lo, hi = self.view._limits(z)
        for b, p in zip(bins, patches):
            p.set_facecolor(cmap(np.clip((b - lo) / (hi - lo + 1e-300), 0, 1)))
        ax.axvline(lo, color=pal["plot_line"], lw=1)
        ax.axvline(hi, color=pal["plot_line"], lw=1)
        ax.set_yticks([])
        ax.set_facecolor(pal["plot_bg"])
        ax.tick_params(labelsize=7, colors=pal["plot_fg"])
        for sp in ax.spines.values():
            sp.set_color(pal["muted"])
        ax.set_title("Histogram", fontsize=8, color=pal["plot_fg"])
        self.hist.draw_idle()
