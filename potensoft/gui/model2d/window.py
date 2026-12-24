"""2-D Profile Modelling and Inversion window.

Top: observed and calculated anomaly of the current line, and the difference.
Bottom: the model section, editable with the mouse (paint, select, magic wand,
fix cells, limits, boundaries, polygons).  Left: the inversion settings of the
current data kind.  Every long computation runs in the background.
"""
from __future__ import annotations

import copy
import os
import threading

import numpy as np
from matplotlib.path import Path as MplPath
from matplotlib.widgets import EllipseSelector, LassoSelector, RectangleSelector
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QCursor, QGuiApplication, QKeySequence
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QInputDialog,
                               QLabel, QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea,
                               QSplitter, QToolBar, QVBoxLayout, QWidget)

from ... import APP_NAME, __version__
from ...model2d import processing as PR
from ...model2d import project as PJ
from ...io import datafile as DF
from ...model2d.data import Survey
from ...model2d.inversion import (DC_MODES, METHODS, NORMS, REFERENCES, TRADEOFFS, InversionSettings, invert,
                                  methods_paragraph, smallest_bound)
from ...model2d.model import DATA_UNIT, PROPERTY, forward, station_coords
from ...model2d.polygons import PolygonModel, cells_to_polygons, invert_polygons, layered_model
from ..icons import icon
from ..widgets.common import muted, run_async
from ..widgets.mapview import MplCanvas
from . import dialogs as DG
from . import views as VW
from ..widgets.fit import WrappingMenus

EDIT_MODES = [
    ("inspect", "Inspect"), ("paint", "Paint cells (Shift +/- %)"), ("rect", "Select: rectangle"),
    ("ellipse", "Select: ellipse"), ("lasso", "Select: free form"), ("wand", "Select: magic wand"),
    ("boundary", "Draw boundary (right click ends)"), ("poly_add", "Polygon: add (right click closes)"),
    ("poly_move", "Polygon: move node"), ("poly_node", "Polygon: add node on edge"),
    ("poly_delnode", "Polygon: delete node"), ("poly_del", "Polygon: delete"), ("poly_props", "Polygon: properties"),
]
POLY_MODES = ["P", "Z", "X", "ZX", "PZ", "PZX"]


class _Progress(QObject):
    step = Signal(str)


class Model2DWindow(WrappingMenus, QMainWindow):
    resultsReady = Signal(list)

    def __init__(self, state=None, parent=None, theme="light", project=None):
        super().__init__(parent)
        self.state = state
        self.theme = theme
        self.project = project or PJ.Project2D()
        self.kind = "grav"
        self.current = None
        self.selection = None
        self.undo_stack = []
        self.busy = False
        self.cancel_flag = threading.Event()
        self.last_result = {}
        self.euler = None
        self.overlay = None
        self.boundary_draft = []
        self.poly_draft = []
        self.drag_vertex = None
        self.selector = None
        self.progress = _Progress()
        self.progress.step.connect(self._status)
        self.setWindowTitle(f"2-D Profile Modelling and Inversion  ·  {APP_NAME}")
        self.resize(1500, 950)
        self._build()
        self._build_menus()
        self._refresh_menu_bar()
        self._refresh_lines()

    # ================================================================== layout
    def _build(self):
        tb = QToolBar("Main")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.addToolBar(tb)
        tb.addWidget(QLabel(" Line: "))
        self.line_box = QComboBox()
        self.line_box.setMinimumWidth(110)
        self.line_box.currentIndexChanged.connect(self._line_changed)
        tb.addWidget(self.line_box)
        tb.addWidget(QLabel("  Data: "))
        self.kind_box = QComboBox()
        self.kind_box.addItem("Gravity", "grav"); self.kind_box.addItem("Magnetic", "mag")
        self.kind_box.currentIndexChanged.connect(self._kind_changed)
        tb.addWidget(self.kind_box)
        tb.addSeparator()
        for txt, ic, fn, tip in (("Forward", "run", self.do_forward, "Calculate the anomaly of the model (Space)"),
                                 ("Invert line", "run", self.run_line, "Invert the current line"),
                                 ("Invert all lines", "run", self.run_all, "Invert every line with the same settings"),
                                 ("Stop", "close", self.stop, "Stop after the current iteration or line"),
                                 ("Undo", "home", self.undo, "Undo the last change of the model (Ctrl+Z)"),
                                 ("Fence 3-D", "voxel", self.show_fence, "3-D fence diagram of the line models"),
                                 ("Slices", "plan", self.show_slices, "Horizontal slices between lines"),
                                 ("Euler 2-D", "derivative", self.show_euler, "2-D Euler deconvolution of the line")):
            a = QAction(icon(ic, self.theme), txt, self)
            a.setToolTip(tip)
            a.triggered.connect(fn)
            tb.addAction(a)
            if txt == "Forward":
                a.setShortcut(QKeySequence(Qt.Key_Space))
            if txt == "Undo":
                a.setShortcut(QKeySequence.Undo)
        central = QSplitter(Qt.Horizontal)
        self.setCentralWidget(central)
        central.addWidget(self._settings_panel())
        right = QSplitter(Qt.Vertical)
        self.data_canvas = MplCanvas(self, (10, 3.6))
        right.addWidget(self.data_canvas)
        sec = QWidget()
        sv = QVBoxLayout(sec)
        sv.setContentsMargins(0, 0, 0, 0)
        sv.addLayout(self._edit_bar())
        self.section_canvas = MplCanvas(self, (10, 5))
        sv.addWidget(self.section_canvas, 1)
        right.addWidget(sec)
        right.setSizes([330, 600])
        central.addWidget(right)
        central.setSizes([450, 1150])
        self.section_canvas.mpl_connect("button_press_event", self._press)
        self.section_canvas.mpl_connect("motion_notify_event", self._motion)
        self.section_canvas.mpl_connect("button_release_event", self._release)
        self.data_canvas.mpl_connect("button_press_event", self._data_press)
        self.statusBar().showMessage("Open data: File, Import profile data (table) or Open data file (.pspyd).")

    def _edit_bar(self):
        h = QHBoxLayout()
        self.mode_box = QComboBox()
        for k, lab in EDIT_MODES:
            self.mode_box.addItem(lab, k)
        self.mode_box.currentIndexChanged.connect(self._mode_changed)
        self.value_box = DG.dspin(0.1, -1e6, 1e6, 4, step=0.01)
        self.value_box.setToolTip("Current value: painted into cells, used by 'Set'")
        self.pct = DG.dspin(10.0, 0.1, 1000, 1, " %")
        self.pct.setToolTip("Change with Shift + left (increase) or Shift + right click (decrease)")
        h.addWidget(QLabel("Mouse:")); h.addWidget(self.mode_box)
        h.addWidget(QLabel("Value:")); h.addWidget(self.value_box); h.addWidget(self.pct)
        for txt, fn in (("Set", self.sel_set), ("Fix", lambda: self.sel_fix(True)), ("Free", lambda: self.sel_fix(False)),
                        ("Cell setup...", self.sel_setup), ("Clear selection", self.sel_clear)):
            b = QPushButton(txt)
            b.clicked.connect(fn)
            h.addWidget(b)
        self.display = QComboBox()
        for k, lab in (("block", "Blocks"), ("smooth", "Smooth"), ("contour", "Contours")):
            self.display.addItem(lab, k)
        self.display.currentIndexChanged.connect(lambda _: self.draw_section())
        self.full_mesh = QCheckBox("Whole mesh")
        self.full_mesh.toggled.connect(lambda _: self.draw_section())
        self.xz = QCheckBox("X = Z")
        self.xz.toggled.connect(lambda _: self.draw_section())
        h.addStretch(1)
        h.addWidget(self.display); h.addWidget(self.full_mesh); h.addWidget(self.xz)
        return h

    def _settings_panel(self):
        w = QWidget()
        v = QVBoxLayout(w)
        t = QLabel("Program setup")
        t.setObjectName("Title")
        v.addWidget(t)
        self.w = {}
        g = QGroupBox("Inversion")
        f = QFormLayout(g)

        def combo(key, items):
            c = QComboBox()
            for k, lab in items.items():
                c.addItem(lab, k)
            c.currentIndexChanged.connect(self._settings_changed)
            self.w[key] = c
            return c

        def num(key, lo, hi, dec, suffix="", special=None):
            s = DG.dspin(0.0, lo, hi, dec, suffix)
            if special:
                s.setSpecialValueText(special)
            s.valueChanged.connect(self._settings_changed)
            self.w[key] = s
            return s

        def chk(key, text):
            c = QCheckBox(text)
            c.toggled.connect(self._settings_changed)
            self.w[key] = c
            return c
        f.addRow("Algorithm:", combo("method", METHODS))
        f.addRow("Stabiliser:", combo("norm", NORMS))
        f.addRow("Trade-off:", combo("tradeoff", TRADEOFFS))
        f.addRow("Smoothing factor:", num("smoothing", 0, 1e12, 5))
        f.addRow("Iterations:", num("iterations", 1, 500, 0))
        f.addRow("Data uncertainty:", num("uncertainty", 1e-9, 1e9, 4))
        f.addRow("Plus relative uncertainty:", num("relative_uncertainty", 0, 100, 2, " %"))
        f.addRow(chk("use_point_sd", "Use uncertainties from the data where given"))
        f.addRow("Target normalised misfit:", num("target_chi", 0.01, 100, 3))
        v.addWidget(g)
        g = QGroupBox("Model")
        f = QFormLayout(g)
        f.addRow("Min value:", num("lower", -1e6, 1e6, 5))
        f.addRow("Max value:", num("upper", -1e6, 1e6, 5))
        f.addRow(chk("apply_limits", "Apply the limits to every free cell when running"))
        f.addRow("Horizontal smoothing weight:", num("horizontal_weight", 0, 1e6, 4))
        f.addRow("Vertical smoothing weight:", num("vertical_weight", 0, 1e6, 4))
        f.addRow("Smallness (stabiliser cp):", num("smallness", 0, 1e6, 6))
        w_ = num("support_weight", 0, 1e9, 3)
        w_.setToolTip("Weight of the minimum support term relative to the smoothing, used by the L0 "
                      "stabiliser. It must dominate the smoothing (default 100); near 0 the L0 "
                      "inversion returns the smooth model.")
        f.addRow("Minimum support weight (L0):", w_)
        f.addRow("Depth weighting exponent:", num("depth_beta", 0, 6, 2, special="off"))
        f.addRow("Reference model:", combo("reference", REFERENCES))
        f.addRow("Minimum support threshold e (L0):", num("threshold", 1e-9, 1e6, 5))
        w_ = num("edge_threshold", 0, 1e6, 6, special="auto")
        w_.setToolTip("Threshold on the contrast between neighbouring cells for the L1 stabiliser and "
                      "the focused algorithm. auto: 10 % of the 95th percentile of the contrasts of "
                      "the first, smooth model.")
        f.addRow("Edge threshold (L1, focused):", w_)
        f.addRow("DC shift:", combo("dc", DC_MODES))
        f.addRow("Layered term weight:", num("layered_weight", 0, 1e6, 4, special="off"))
        f.addRow("Layered term window (cells):", num("layered_window", 1, 200, 0))
        f.addRow("Group cells along x:", num("group_x", 1, 64, 0))
        f.addRow("Group cells along z:", num("group_z", 1, 64, 0))
        v.addWidget(g)
        g = QGroupBox("Stop criteria and robustness")
        f = QFormLayout(g)
        f.addRow("RMS stop:", num("rms_stop", 0, 1e9, 4, special="off"))
        f.addRow("Stop when misfit grows by:", num("reduction_stop", 0, 1000, 1, " %", special="off"))
        f.addRow(chk("robust", "Robust weighting (Huber) of data with spikes"))
        f.addRow("Polygon inversion mode:", self._poly_mode())
        self.joint = QCheckBox("Polygons: fit gravity and magnetic data together")
        self.joint.setToolTip("Densities fit the gravity, susceptibilities the magnetic data, and vertex moves both, "
                              "each weighted by its uncertainty (both data kinds needed on the line)")
        f.addRow(self.joint)
        v.addWidget(g)
        g = QGroupBox("Several lines (Invert all lines)")
        f = QFormLayout(g)
        self.same_dc = QCheckBox("Same DC shift for every line, fixed")
        self.same_dc.setChecked(True)
        self.same_dc.setToolTip("A DC shift fitted per line lets each line's background float on its own, which "
                                "shows as level jumps between lines in the fence diagram and the slices.")
        self.same_dc_value = DG.dspin(0.0, -1e9, 1e9, 4)
        b = QPushButton("Median of all lines")
        b.clicked.connect(self._median_dc)
        r = QHBoxLayout(); r.addWidget(self.same_dc_value); r.addWidget(b)
        f.addRow(self.same_dc)
        f.addRow("DC shift:", r)
        v.addWidget(g)
        r = QHBoxLayout()
        b = QPushButton("Smallest feasible limit")
        b.setToolTip("Smallest symmetric limit with which some model fits the data to the target RMS (Parker, 1974)")
        b.clicked.connect(self.feasible_limit)
        r.addWidget(b)
        b = QPushButton("Invert")
        b.clicked.connect(self.run_line)
        r.addWidget(b)
        v.addLayout(r)
        self.result_box = QPlainTextEdit()
        self.result_box.setReadOnly(True)
        self.result_box.setMinimumHeight(170)
        v.addWidget(self.result_box)
        v.addStretch(1)
        sa = QScrollArea()
        sa.setWidget(w)
        sa.setWidgetResizable(True)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sa.setMinimumWidth(440)
        self._load_settings()
        return sa

    def _poly_mode(self):
        self.poly_mode = QComboBox()
        for m in POLY_MODES:
            self.poly_mode.addItem({"P": "P: properties", "Z": "Z: node depths", "X": "X: node positions",
                                    "ZX": "ZX: geometry", "PZ": "PZ: properties and depths",
                                    "PZX": "PZX: properties and geometry"}[m], m)
        return self.poly_mode

    # ================================================================== menus
    def _build_menus(self):
        mb = self.menuBar()

        def act(menu, text, fn, shortcut=None, checkable=False):
            a = QAction(text, self)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            a.setCheckable(checkable)
            a.triggered.connect(fn)
            menu.addAction(a)
            return a
        m = mb.addMenu("&File")
        act(m, "Import profile data (text or Excel)...", self.import_table, "Ctrl+I")
        act(m, "Add profile data to the project...", lambda: self.import_table(add=True))
        act(m, "Open data file (.pspyd)...", self.open_data)
        m.addSeparator()
        act(m, "Open project...", self.open_project, "Ctrl+O")
        act(m, "Save project", self.save_project, "Ctrl+S")
        act(m, "Save project as...", lambda: self.save_project(ask=True))
        m.addSeparator()
        act(m, "Export line: cells, data, settings (CSV, JSON)...", self.export_line)
        act(m, "Export all lines...", self.export_all)
        act(m, "Export line to Excel...", self.export_xlsx)
        act(m, "Export section as a grid (opens in PotensoftPy)...", self.export_section_grid)
        act(m, "Export model to DXF...", self.export_dxf)
        act(m, "Save data file (.pspyd, observed and calculated)...", self.save_data)
        act(m, "Save picture...", self.save_picture)
        m.addSeparator()
        act(m, "Close", self.close)
        m = mb.addMenu("&Options")
        act(m, "Observation settings...", self.observation_settings)
        act(m, "Mesh constructor...", self.mesh_constructor)
        act(m, "Data editor...", self.data_editor)
        act(m, "Set survey lines...", self.survey_lines)
        act(m, "Cell summarisation...", self.cell_summary)
        m.addSeparator()
        act(m, "Remove all boundaries", self.clear_boundaries)
        t = m.addMenu("Topography")
        act(t, "Smooth topography...", self.smooth_topo)
        act(t, "Remove topography (elevation 0)", self.remove_topo)
        act(t, "Restore topography", self.restore_topo)
        m = mb.addMenu("Op&erations")
        self.all_lines_ops = act(m, "Apply operations to every line", lambda: None, checkable=True)
        m.addSeparator()
        act(m, "Free air and Bouguer (simple)...", self.op_bouguer)
        act(m, "Subtract median", self.op_median)
        act(m, "Subtract value...", self.op_value)
        act(m, "Subtract median in window...", self.op_window)
        act(m, "Reduce to a level (field from height)...", self.op_level)
        act(m, "Horizontal derivative", lambda: self.op_transform("dx"))
        act(m, "Vertical derivative", lambda: self.op_transform("dz"))
        act(m, "Reduce to the pole (magnetic)", lambda: self.op_transform("rtp"))
        act(m, "Smooth data...", self.op_smooth)
        act(m, "Denoise (remove spikes)", self.op_despike)
        act(m, "Calculated to observed", self.op_calc_to_obs)
        act(m, "Return to original data", self.op_original)
        m.addSeparator()
        act(m, "Downward continuation pseudo-section...", self.show_pseudo)
        act(m, "2-D Euler deconvolution...", self.show_euler)
        m = mb.addMenu("&Modeling")
        g = QActionGroup(self)
        self.mode_cells = act(m, "Cell model", lambda: self.set_mode("cells"), checkable=True)
        self.mode_polys = act(m, "Polygon model", lambda: self.set_mode("polygons"), checkable=True)
        g.addAction(self.mode_cells); g.addAction(self.mode_polys)
        self.mode_cells.setChecked(True)
        m.addSeparator()
        act(m, "Layered media setup...", self.layered_setup)
        act(m, "Polygons from the cell model", self.cells_to_polys)
        act(m, "Remove all polygons", self.remove_polygons)
        act(m, "Clear the cell model (zero)", self.clear_model)
        m = mb.addMenu("&Buffer")
        act(m, "Save model to the buffer...", self.buffer_save)
        act(m, "Open buffer", self.buffer_open)
        m = mb.addMenu("&Inversion")
        act(m, "Invert line", self.run_line, "F5")
        act(m, "Invert all lines", self.run_all, "Shift+F5")
        act(m, "Stop", self.stop)
        act(m, "View iterations...", self.view_iterations)
        act(m, "Smallest feasible limit", self.feasible_limit)
        act(m, "Methods paragraph", self.show_methods)
        m = mb.addMenu("&View")
        act(m, "3-D fence diagram", self.show_fence)
        act(m, "Horizontal slices", self.show_slices)
        act(m, "Graphics map", self.show_graphics_map)
        act(m, "Buffer", self.buffer_open)
        m = mb.addMenu("&Help")
        from ..widgets.docviewer import show_doc
        act(m, "How to use this window", lambda: show_doc("HOW_TO_USE.md", self, "7. 2-D Profile Modelling"), "F1")
        act(m, "Methods and validation", lambda: show_doc("MODELLING_2D.md", self))

    # ================================================================== helpers
    def _status(self, text):
        self.statusBar().showMessage(text)

    @property
    def line(self):
        if self.current is None:
            return None
        try:
            return self.project.survey.line(self.current)
        except KeyError:
            return None

    @property
    def lm(self):
        if self.current is None:
            return None
        return self.project.model(self.current)

    @property
    def settings(self) -> InversionSettings:
        return self.project.inversion[self.kind]

    def _lines_for_ops(self):
        if self.all_lines_ops.isChecked():
            return list(self.project.survey.lines)
        return [self.line] if self.line is not None else []

    def _need_line(self):
        if self.line is None:
            QMessageBox.information(self, APP_NAME, "Import profile data first (File menu).")
            return False
        if self.busy:
            QMessageBox.information(self, APP_NAME, "A computation is running; wait or press Stop.")
            return False
        return True

    def _push_undo(self):
        lm = self.lm
        if lm is None:
            return
        self.undo_stack.append((self.current, copy.deepcopy(lm.props), copy.deepcopy(lm.polygons), lm.mode,
                                lm.labels.copy() if lm.labels is not None else None))
        del self.undo_stack[:-30]

    def undo(self):
        if not self.undo_stack:
            return
        name, props, polys, mode, labels = self.undo_stack.pop()
        lm = self.project.models.get(name)
        if lm is None:
            return
        lm.props, lm.polygons, lm.mode, lm.labels = props, polys, mode, labels
        if name == self.current:
            self.redraw()

    def _refresh_lines(self, keep=None):
        self.line_box.blockSignals(True)
        self.line_box.clear()
        for n in self.project.survey.names():
            self.line_box.addItem(n)
        self.line_box.blockSignals(False)
        names = self.project.survey.names()
        if names:
            target = keep if keep in names else (self.current if self.current in names else names[0])
            self.line_box.setCurrentText(target)
            self.current = target
            self._line_changed()
        else:
            self.current = None
            self.redraw()

    def _line_changed(self, *_):
        self.current = self.line_box.currentText() or None
        self.selection = None
        self.euler = None
        self.overlay = None
        if self.line is not None:
            if self.line.values(self.kind) is None:
                other = "mag" if self.kind == "grav" else "grav"
                if self.line.values(other) is not None:
                    self.kind_box.setCurrentIndex(0 if other == "grav" else 1)
                    return
            lm = self.lm
            self.mode_polys.setChecked(lm.mode == "polygons")
            self.mode_cells.setChecked(lm.mode != "polygons")
        self.redraw()

    def _kind_changed(self, *_):
        self.kind = self.kind_box.currentData()
        self._load_settings()
        self.redraw()

    def _load_settings(self):
        st = self.settings
        for k, wdg in self.w.items():
            wdg.blockSignals(True)
            val = getattr(st, k)
            if isinstance(wdg, QComboBox):
                i = wdg.findData(val)
                wdg.setCurrentIndex(max(i, 0))
            elif isinstance(wdg, QCheckBox):
                wdg.setChecked(bool(val))
            else:
                if k == "uncertainty":
                    val = st.sigma0()
                wdg.setValue(0.0 if val is None else float(val))
            wdg.blockSignals(False)
        unit = DATA_UNIT[self.kind]
        for k in ("uncertainty", "rms_stop"):
            self.w[k].setSuffix(f" {unit}")
        punit = PROPERTY[self.kind][1]
        for k in ("lower", "upper", "threshold"):
            self.w[k].setSuffix(f" {punit}")

    def _median_dc(self):
        from ...model2d.inversion import common_dc
        self.same_dc_value.setValue(common_dc(self.project.survey, self.kind))

    def _settings_changed(self, *_):
        st = self.settings
        for k, wdg in self.w.items():
            if isinstance(wdg, QComboBox):
                setattr(st, k, wdg.currentData())
            elif isinstance(wdg, QCheckBox):
                setattr(st, k, wdg.isChecked())
            else:
                v = wdg.value()
                if k in ("iterations", "layered_window", "group_x", "group_z"):
                    v = int(v)
                if k in ("rms_stop", "reduction_stop") and v == 0:
                    v = None
                setattr(st, k, v)

    # ================================================================== drawing
    def redraw(self):
        self.draw_data()
        self.draw_section()

    def draw_data(self, extra=None):
        fig = self.data_canvas.figure
        fig.clear()
        ln = self.line
        if ln is None or ln.values(self.kind) is None:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            self.data_canvas.draw_idle()
            return
        if getattr(ln, "borehole", False):
            self._draw_borehole(fig, ln, extra)
            return
        gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.05)
        ax = fig.add_subplot(gs[0])
        axr = fig.add_subplot(gs[1], sharex=ax)
        d = ln.values(self.kind)
        sd = ln.sd(self.kind) if (ln.grav_sd if self.kind == "grav" else ln.mag_sd) is not None else \
            np.full(len(ln), self.settings.sigma0())
        bad = ~np.isfinite(sd) | ~np.isfinite(d)
        color = "tab:red" if self.kind == "grav" else "tab:blue"
        ax.plot(ln.s, d, "o-", color=color, ms=3, lw=0.8, label="observed", mfc="white")
        if bad.any():
            ax.plot(ln.s[bad], np.where(np.isfinite(d[bad]), d[bad], np.nan), "x", color="k", ms=7, label="rejected")
        lm = self.lm
        calc = forward(ln, lm, self.kind)
        ax.plot(ln.s, calc, "-", color="k", lw=1.2, label="calculated")
        if extra is not None:
            ax.plot(ln.s, extra[0], "--", color="tab:green", lw=1.2, label=extra[1])
        ax.set_ylabel(DATA_UNIT[self.kind])
        ax.legend(loc="best", fontsize=8, frameon=False)
        ax.tick_params(labelbottom=False)
        r = d - calc
        ok = np.isfinite(r) & ~bad
        axr.axhline(0, color="0.6", lw=0.6)
        sig = np.where(np.isfinite(sd), sd, np.nan)
        axr.fill_between(ln.s, -sig, sig, color="0.85", lw=0, step="mid")
        axr.plot(ln.s[ok], r[ok], ".", color="k", ms=3)
        axr.set_ylabel("diff.")
        axr.set_xlabel("Distance along the line (m)")
        if ok.any():
            rms = np.sqrt(np.mean(r[ok] ** 2))
            i = np.flatnonzero(ok)[np.argmax(np.abs(r[ok]))]
            ax.set_title(f"Line {ln.name}: RMS {rms:.4g} {DATA_UNIT[self.kind]}, largest {abs(r[i]):.4g} at "
                         f"{ln.s[i]:.0f} m  (RMS = sqrt(mean((observed - calculated)^2)), DC "
                         f"{ln.obs.dc_grav if self.kind == 'grav' else ln.obs.dc_mag:.4g})", loc="left", fontsize=9)
        self.data_canvas.draw_idle()

    def _draw_borehole(self, fig, ln, extra=None):
        """A borehole line: the readings against the sensor elevation, and the difference."""
        gs = fig.add_gridspec(1, 2, width_ratios=[3, 1], wspace=0.05)
        ax = fig.add_subplot(gs[0])
        axr = fig.add_subplot(gs[1], sharey=ax)
        d = ln.values(self.kind)
        e = ln.sensor_elevation(self.kind)
        calc = forward(ln, self.lm, self.kind)
        color = "tab:red" if self.kind == "grav" else "tab:blue"
        ax.plot(d, e, "o", color=color, ms=3, mfc="white", label="observed")
        ax.plot(calc, e, "-", color="k", lw=1.2, label="calculated")
        if extra is not None:
            ax.plot(extra[0], e, "--", color="tab:green", lw=1.2, label=extra[1])
        ax.axhline(float(np.max(ln.z)), color="0.5", lw=0.8)
        ax.set_xlabel(DATA_UNIT[self.kind]); ax.set_ylabel("Sensor elevation (m)")
        ax.legend(loc="best", fontsize=8, frameon=False)
        r = d - calc
        ok = np.isfinite(r)
        axr.axvline(0, color="0.6", lw=0.6)
        axr.plot(r[ok], e[ok], ".", color="k", ms=3)
        axr.set_xlabel("diff.")
        axr.tick_params(labelleft=False)
        if ok.any():
            ax.set_title(f"Borehole line {ln.name}: RMS {np.sqrt(np.mean(r[ok] ** 2)):.4g} {DATA_UNIT[self.kind]} "
                         "(sensors inside magnetised cells measure B, which includes mu0 M)", loc="left", fontsize=9)
        self.data_canvas.draw_idle()

    def _limits(self):
        if self.kind == "grav":
            vals = [m.props["grav"].values for m in self.project.models.values()]
            a = float(np.percentile(np.abs(np.concatenate(vals)), 99)) if vals else 0.1
            a = a if a > 0 else max(abs(self.settings.lower), abs(self.settings.upper)) / 4
            return -a, a
        vals = [m.props["mag"].values for m in self.project.models.values()]
        hi = float(np.percentile(np.concatenate(vals), 99)) if vals else 0.01
        lo = float(np.percentile(np.concatenate(vals), 1)) if vals else 0.0
        hi = hi if hi > lo else lo + 1e-3
        return min(lo, 0.0), hi

    def draw_section(self):
        fig = self.section_canvas.figure
        fig.clear()
        self.selector = None
        ln, lm = self.line, self.lm
        ax = fig.add_subplot(111)
        self.sec_ax = ax
        if ln is None or lm is None:
            self.section_canvas.draw_idle()
            return
        mesh = lm.mesh
        X = np.broadcast_to(mesh.xnode, mesh.znode.shape)
        E = -mesh.znode
        vals = lm.props[self.kind].values.reshape(mesh.nl, mesh.nc)
        vmin, vmax = self._limits()
        cmap = "RdBu_r" if self.kind == "grav" else "magma"
        mode = self.display.currentData()
        if mode == "block":
            im = ax.pcolormesh(X, E, vals, cmap=cmap, vmin=vmin, vmax=vmax, shading="flat",
                               edgecolors="0.85" if mesh.n < 4000 else "none", linewidth=0.1)
        else:
            xc, zc = mesh.centers
            Xc, Ec = xc.reshape(mesh.nl, mesh.nc), -zc.reshape(mesh.nl, mesh.nc)
            if mode == "smooth":
                im = ax.pcolormesh(Xc, Ec, vals, cmap=cmap, vmin=vmin, vmax=vmax, shading="gouraud")
            else:
                im = ax.contourf(Xc, Ec, vals, levels=np.linspace(vmin, vmax, 21), cmap=cmap, extend="both")
        if lm.mode == "polygons" and lm.polygons is not None:
            from matplotlib.patches import Polygon as MPoly
            import matplotlib
            cm_ = matplotlib.colormaps[cmap]
            norm = matplotlib.colors.Normalize(vmin, vmax)
            for p in lm.polygons.polygons:
                P = lm.polygons.V[p.vertices]
                val = p.density if self.kind == "grav" else p.susceptibility
                ax.add_patch(MPoly(np.c_[P[:, 0], -P[:, 1]], closed=True, fc=cm_(norm(val)), ec="k", lw=1.0,
                                   alpha=0.9))
                c = P.mean(axis=0)
                ax.text(c[0], -c[1], f"{p.name}\n{val:.3g}", fontsize=7, ha="center", va="center")
            V = lm.polygons.V
            if len(V):
                free = ~lm.polygons.fixed_vertex
                ax.plot(V[free, 0], -V[free, 1], "s", ms=3, color="k", mfc="w")
                ax.plot(V[~free, 0], -V[~free, 1], "s", ms=3, color="k")
        p = lm.props[self.kind]
        xc, zc = mesh.centers
        if p.fixed.any():
            ax.plot(xc[p.fixed], -zc[p.fixed], ".", color="k", ms=2)
        if self.selection is not None and self.selection.any():
            ax.plot(xc[self.selection], -zc[self.selection], "s", ms=3, mfc="none", mec="lime", mew=0.8)
        if lm.labels is not None and self.settings.method == "blocks":
            ax.contour(xc.reshape(mesh.nl, mesh.nc), -zc.reshape(mesh.nl, mesh.nc),
                       lm.labels.reshape(mesh.nl, mesh.nc), colors="k", linewidths=0.3,
                       levels=np.unique(lm.labels)[:200] + 0.5)
        for b in self.settings.boundaries:
            b = np.asarray(b)
            ax.plot(b[:, 0], -b[:, 1], "--", color="tab:green", lw=1.5)
        if self.boundary_draft:
            b = np.array(self.boundary_draft)
            ax.plot(b[:, 0], -b[:, 1], "o--", color="tab:green", lw=1)
        if self.poly_draft:
            b = np.array(self.poly_draft)
            ax.plot(b[:, 0], -b[:, 1], "o-", color="tab:orange", lw=1)
        xs, zs = station_coords(ln, self.kind)
        ax.plot(ln.s, ln.z, "-", color="k", lw=0.8)
        ax.plot(xs, -zs, "v", color="k", ms=3)
        if self.euler is not None and self.euler.x0.size:
            ax.scatter(self.euler.x0, -self.euler.z0, c=self.euler.index, cmap="viridis", s=12, vmin=0, vmax=3,
                       edgecolors="k", linewidths=0.3, zorder=5)
        if not self.full_mesh.isChecked() and getattr(ln, "borehole", False) and mesh.settings.x_min is not None:
            ax.set_xlim(mesh.settings.x_min, mesh.settings.x_max)
        elif not self.full_mesh.isChecked():
            pad = 2 * ln.spacing
            ax.set_xlim(ln.s.min() - pad, ln.s.max() + pad)
        else:
            ax.set_xlim(mesh.xnode[0], mesh.xnode[-1])
        ax.set_ylim(E[-1].min(), max(E[0].max(), np.max(-zs)) + 0.05 * (E[0].max() - E[-1].min()))
        if self.xz.isChecked():
            ax.set_aspect("equal", adjustable="box")
        prop, unit = PROPERTY[self.kind]
        fig.colorbar(im, ax=ax, label=f"{prop} ({unit})", shrink=0.9, pad=0.01)
        ax.set_xlabel("Distance along the line (m)")
        ax.set_ylabel("Elevation (m)")
        sat = lm.results.get(self.kind, {}).get("stats", {}).get("saturation", {})
        txt = mesh.describe().split(";")[0]
        if sat.get("n_at_limit"):
            txt += f"; {sat['n_at_limit']} cells at a limit"
        ax.set_title(txt, loc="left", fontsize=8)
        self._make_selector()
        self.section_canvas.draw_idle()

    # ================================================================== mouse on the section
    def _mode_changed(self, *_):
        self.boundary_draft = []
        self.poly_draft = []
        mode = self.mode_box.currentData()
        if mode.startswith("poly") and self.lm is not None and self.lm.mode != "polygons":
            self.set_mode("polygons")
        self._make_selector()
        self.section_canvas.draw_idle()

    def _make_selector(self):
        mode = self.mode_box.currentData()
        ax = getattr(self, "sec_ax", None)
        self.selector = None
        if ax is None or self.lm is None:
            return
        if mode == "rect":
            self.selector = RectangleSelector(ax, self._rect_done, useblit=False, button=[1], interactive=False)
        elif mode == "ellipse":
            self.selector = EllipseSelector(ax, self._ellipse_done, useblit=False, button=[1], interactive=False)
        elif mode == "lasso":
            self.selector = LassoSelector(ax, self._lasso_done, button=[1])

    def _cells_in(self, test):
        xc, zc = self.lm.mesh.centers
        return test(xc, -zc)

    def _add_selection(self, sel):
        if self.selection is None:
            self.selection = sel
        else:
            self.selection = self.selection | sel
        self.draw_section()
        self._status(f"{int(self.selection.sum())} cells selected")

    def _rect_done(self, e1, e2):
        x0, x1 = sorted([e1.xdata, e2.xdata]); y0, y1 = sorted([e1.ydata, e2.ydata])
        self._add_selection(self._cells_in(lambda x, y: (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)))

    def _ellipse_done(self, e1, e2):
        cx, cy = (e1.xdata + e2.xdata) / 2, (e1.ydata + e2.ydata) / 2
        a, b = abs(e2.xdata - e1.xdata) / 2 or 1e-9, abs(e2.ydata - e1.ydata) / 2 or 1e-9
        self._add_selection(self._cells_in(lambda x, y: ((x - cx) / a) ** 2 + ((y - cy) / b) ** 2 <= 1))

    def _lasso_done(self, verts):
        path = MplPath(verts)
        self._add_selection(self._cells_in(lambda x, y: path.contains_points(np.c_[x, y])))

    def _cell_at(self, x, y):
        mesh = self.lm.mesh
        c = int(np.searchsorted(mesh.xnode, x) - 1)
        if c < 0 or c >= mesh.nc:
            return None
        zt = np.array([np.interp(x, mesh.xnode, mesh.znode[k]) for k in range(mesh.nl + 1)])
        l = int(np.searchsorted(zt, -y) - 1)
        if l < 0 or l >= mesh.nl:
            return None
        return l * mesh.nc + c

    def _press(self, ev):
        if ev.inaxes is not getattr(self, "sec_ax", None) or ev.xdata is None or self.lm is None or self.busy:
            return
        if self.section_canvas.toolbar is not None and getattr(self.section_canvas.toolbar, "mode", ""):
            return
        mode = self.mode_box.currentData()
        x, y = ev.xdata, ev.ydata
        lm = self.lm
        p = lm.props[self.kind]
        if mode == "paint":
            i = self._cell_at(x, y)
            if i is None:
                return
            self._push_undo()
            idx = np.flatnonzero(self.selection) if self.selection is not None and self.selection[i] else [i]
            shift = bool(ev.key and "shift" in ev.key)
            for k in idx:
                if p.fixed[k]:
                    continue
                if shift:
                    f = 1 + self.pct.value() / 100 if ev.button == 1 else 1 - self.pct.value() / 100
                    p.values[k] = np.clip(p.values[k] * f if p.values[k] != 0 else
                                          (self.pct.value() / 100 * (1 if ev.button == 1 else -1) *
                                           max(abs(p.upper[k]), 1e-6)), p.lower[k], p.upper[k])
                elif ev.button == 1:
                    p.values[k] = self.value_box.value()
                elif ev.button == 3:
                    self.value_box.setValue(p.values[k])
            self.redraw()
        elif mode == "wand":
            i = self._cell_at(x, y)
            if i is None:
                return
            from ...model2d.cellsum import magic_wand
            tol = 0.05 * max(np.ptp(p.values), 1e-12)
            self._add_selection(magic_wand(lm.mesh, p.values, i, tol))
        elif mode == "inspect":
            i = self._cell_at(x, y)
            if i is not None and ev.button == 3:
                self.value_box.setValue(p.values[i])
        elif mode == "boundary":
            if ev.button == 1:
                self.boundary_draft.append((x, -y))
            elif ev.button == 3 and len(self.boundary_draft) >= 2:
                self.settings.boundaries.append(list(self.boundary_draft))
                self.boundary_draft = []
                self._status("Boundary added: the smoothing is cut across it in the next inversion")
            self.draw_section()
        elif mode.startswith("poly"):
            self._poly_press(ev, mode, x, -y)

    def _poly_press(self, ev, mode, s, z):
        lm = self.lm
        if lm.polygons is None:
            mesh = lm.mesh
            lm.polygons = PolygonModel(np.zeros((0, 2)), border=(None, None, None),
                                       extension=mesh.settings.edge_extension)
        pm = lm.polygons
        snap = 0.6 * self.line.spacing
        if mode == "poly_add":
            if ev.button == 1:
                self.poly_draft.append((s, z))
            elif ev.button == 3 and len(self.poly_draft) >= 3:
                self._push_undo()
                try:
                    val = self.value_box.value()
                    pm.add_polygon(self.poly_draft, density=val if self.kind == "grav" else 0.0,
                                   susceptibility=val if self.kind == "mag" else 0.0, snap=snap)
                except ValueError as e:
                    QMessageBox.warning(self, APP_NAME, str(e))
                self.poly_draft = []
            self.redraw()
        elif mode == "poly_move":
            k, d = pm.nearest_vertex(s, z)
            if k is not None and d <= snap:
                self._push_undo()
                self.drag_vertex = k
        elif mode == "poly_node":
            best = None
            for pi, p in enumerate(pm.polygons):
                n = len(p.vertices)
                for ei in range(n):
                    a, b = pm.V[p.vertices[ei]], pm.V[p.vertices[(ei + 1) % n]]
                    t = np.clip(np.dot([s - a[0], z - a[1]], b - a) / max(np.dot(b - a, b - a), 1e-12), 0, 1)
                    q = a + t * (b - a)
                    dd = np.hypot(q[0] - s, q[1] - z)
                    if best is None or dd < best[0]:
                        best = (dd, pi, ei, q)
            if best is not None and best[0] <= snap:
                self._push_undo()
                pm.insert_vertex_on_edge(best[1], best[2], *best[3])
                self.redraw()
        elif mode == "poly_delnode":
            k, d = pm.nearest_vertex(s, z)
            if k is not None and d <= snap:
                self._push_undo()
                try:
                    pm.remove_vertex(k)
                except ValueError as e:
                    QMessageBox.warning(self, APP_NAME, str(e))
                self.redraw()
        elif mode == "poly_del":
            i = pm.polygon_at(s, z)
            if i is not None:
                self._push_undo()
                pm.remove_polygon(i)
                self.redraw()
        elif mode == "poly_props":
            i = pm.polygon_at(s, z)
            if i is not None:
                self._push_undo()
                if DG.PolygonDialog(pm.polygons[i], self).exec():
                    self.redraw()

    def _motion(self, ev):
        if ev.inaxes is None or ev.xdata is None or self.lm is None:
            return
        if self.drag_vertex is not None and ev.button == 1:
            self.lm.polygons.V[self.drag_vertex] = (ev.xdata, -ev.ydata)
            self.draw_section()
            return
        i = self._cell_at(ev.xdata, ev.ydata) if ev.inaxes is getattr(self, "sec_ax", None) else None
        txt = f"distance {ev.xdata:.1f} m, elevation {ev.ydata:.1f} m"
        if i is not None:
            p = self.lm.props[self.kind]
            l, c = divmod(i, self.lm.mesh.nc)
            txt += (f"  |  cell layer {l}, column {c}: {p.values[i]:.5g} {PROPERTY[self.kind][1]} "
                    f"[{p.lower[i]:g}, {p.upper[i]:g}]{' fixed' if p.fixed[i] else ''}")
        self._status(txt)

    def _release(self, ev):
        if self.drag_vertex is not None:
            pm = self.lm.polygons
            if not pm.valid():
                QMessageBox.warning(self, APP_NAME, "The move makes a polygon cross itself; undone.")
                self.undo()
            self.drag_vertex = None
            self.redraw()

    def _data_press(self, ev):
        ln = self.line
        if ev.inaxes is None or ln is None or ev.button != 3 or ev.xdata is None:
            return
        if getattr(ln, "borehole", False):
            i = int(np.argmin(np.abs(ln.sensor_elevation(self.kind) - ev.ydata)))
        else:
            i = int(np.argmin(np.abs(ln.s - ev.xdata)))
        menu = QMenu(self)
        a_bad = menu.addAction(f"Bad point (station at {ln.s[i]:.0f} m)")
        a_good = menu.addAction("Good point")
        a_rem = menu.addAction("Remove point")
        chosen = menu.exec(QCursor.pos())
        key = "grav_sd" if self.kind == "grav" else "mag_sd"
        arr = getattr(ln, key)
        if chosen == a_bad or chosen == a_good:
            if arr is None:
                arr = np.full(len(ln), np.nan)
            arr = np.asarray(arr, float).copy()
            arr[i] = np.inf if chosen == a_bad else np.nan
            setattr(ln, key, arr)
        elif chosen == a_rem:
            keep = np.ones(len(ln), bool)
            keep[i] = False
            new = ln.subset(keep)
            new.original = {k: (None if v is None else np.asarray(v)[keep]) for k, v in ln.original.items()}
            idx = self.project.survey.lines.index(ln)
            self.project.survey.lines[idx] = new
            self.project.rebuild_mesh(new.name, self.project.mesh_settings[new.name])
        self.redraw()

    # ================================================================== selection tools
    def sel_clear(self):
        self.selection = None
        self.draw_section()

    def _selected(self):
        if self.selection is None or not self.selection.any():
            QMessageBox.information(self, APP_NAME, "Select cells first (rectangle, ellipse, free form or magic wand).")
            return None
        return self.selection

    def sel_set(self):
        s = self._selected()
        if s is None:
            return
        self._push_undo()
        p = self.lm.props[self.kind]
        p.values[s & ~p.fixed] = self.value_box.value()
        self.redraw()

    def sel_fix(self, fixed):
        s = self._selected()
        if s is None:
            return
        self._push_undo()
        self.lm.props[self.kind].fixed[s] = fixed
        self.draw_section()

    def sel_setup(self):
        s = self._selected()
        if s is None:
            return
        p = self.lm.props[self.kind]
        i = np.flatnonzero(s)[0]
        dlg = DG.CellDialog(p.values[i], p.lower[i], p.upper[i], p.fixed[i], self)
        if dlg.exec():
            self._push_undo()
            if dlg.set_value.isChecked():
                p.values[s] = dlg.value.value()
            p.lower[s], p.upper[s] = dlg.lower.value(), dlg.upper.value()
            p.fixed[s] = dlg.fixed.isChecked()
            p.values = np.clip(p.values, p.lower, p.upper)
            self.settings.apply_limits = False
            self._load_settings()
            self.redraw()
            self._status("Cell limits set; 'Apply the limits to every free cell' was switched off so they are kept")

    # ================================================================== file
    def import_table(self, add=False):
        dlg = DG.ImportTableDialog(self)
        if not dlg.exec() or dlg.survey is None:
            return
        self._take_survey(dlg.survey, add)

    def open_data(self):
        p, _ = QFileDialog.getOpenFileName(self, "PotensoftPy data file", "", "PotensoftPy data (*.pspyd);;All (*)")
        if not p:
            return
        try:
            sv = DF.load_survey2d(p)
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, f"Cannot read: {e}")
            return
        self._take_survey(sv, False)

    def _take_survey(self, sv: Survey, add):
        if add and self.project.survey.lines:
            names = set(self.project.survey.names())
            for ln in sv.lines:
                while ln.name in names:
                    ln.name += "b"
                names.add(ln.name)
                self.project.survey.lines.append(ln)
        else:
            self.project = PJ.Project2D(survey=sv)
        self.undo_stack = []
        msg = "\n".join(ln.describe() for ln in sv.lines)
        if sv.notes:
            msg += "\n\n" + "\n".join(sv.notes)
        self.result_box.setPlainText(msg)
        if not self.project.survey.has("grav") and self.project.survey.has("mag"):
            self.kind_box.setCurrentIndex(1)
        self._refresh_lines()

    def open_project(self):
        p, _ = QFileDialog.getOpenFileName(self, "2-D project", "", "PotensoftPy 2-D project (*.pspy2d *.p2d)")
        if not p:
            return
        try:
            self.project = PJ.Project2D.load(p)
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, f"Cannot open: {e}")
            return
        self.undo_stack = []
        self._load_settings()
        self._refresh_lines()

    def save_project(self, ask=False):
        p = self.project.path
        if ask or not p:
            if p and p.lower().endswith(".p2d"):
                p = p[:-4] + DF.PROJECT2D_EXT
            p, _ = QFileDialog.getSaveFileName(self, "Save 2-D project", p or "project" + DF.PROJECT2D_EXT,
                                               "PotensoftPy 2-D project (*.pspy2d)")
            if not p:
                return
        self.project.save(p)
        self._status(f"Saved {p}")

    def export_line(self):
        if not self._need_line():
            return
        folder = QFileDialog.getExistingDirectory(self, "Folder for the export")
        if folder:
            paths = PJ.export_line(self.project, self.current, folder)
            self._status(f"Wrote {len(paths)} files to {folder}")

    def export_all(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder for the export")
        if not folder:
            return
        n = 0
        for name in self.project.models:
            n += len(PJ.export_line(self.project, name, folder))
        self._status(f"Wrote {n} files to {folder}")

    def export_xlsx(self):
        if not self._need_line():
            return
        p, _ = QFileDialog.getSaveFileName(self, "Excel workbook", f"line_{self.current}.xlsx", "Excel (*.xlsx)")
        if not p:
            return
        kinds = [k for k in ("grav", "mag") if self.line.values(k) is not None]
        PJ.write_xlsx(p, {"cells": PJ.cell_table(self.line, self.lm, kinds), "data": PJ.data_table(self.line, self.lm, kinds)})
        self._status(f"Saved {p}")

    def export_section_grid(self):
        if not self._need_line():
            return
        p, _ = QFileDialog.getSaveFileName(self, "Section grid", f"line_{self.current}_{self.kind}_section.grd",
                                           "Surfer grid (*.grd)")
        if not p:
            return
        from ...io.grids import write_grid
        write_grid(p, PJ.section_grid(self.line, self.lm, self.kind))
        self.resultsReady.emit([p])

    def export_dxf(self):
        if not self._need_line():
            return
        p, _ = QFileDialog.getSaveFileName(self, "DXF", f"line_{self.current}.dxf", "DXF (*.dxf)")
        if p:
            PJ.write_dxf(p, self.line, self.lm, self.kind)

    def save_data(self):
        if self.line is None:
            return
        p, _ = QFileDialog.getSaveFileName(self, "PotensoftPy data file", "data" + DF.DATA_EXT,
                                           "PotensoftPy data (*.pspyd)")
        if not p:
            return
        calc = {}
        for n, lm in self.project.models.items():
            ln = self.project.survey.line(n)
            calc[n] = {k: forward(ln, lm, k) for k in ("grav", "mag") if ln.values(k) is not None}
        DF.write_lines(p, self.project.survey, calc or None)
        self._status(f"Saved the data (observed, and calculated for every modelled line) to {p}")

    def save_picture(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save picture", f"line_{self.current}.png", "PNG (*.png)")
        if not p:
            return
        base, ext = os.path.splitext(p)
        self.data_canvas.figure.savefig(base + "_data" + ext, dpi=200)
        self.section_canvas.figure.savefig(base + "_section" + ext, dpi=200)

    # ================================================================== options
    def observation_settings(self):
        if not self._need_line():
            return
        dlg = DG.ObservationDialog(self.line, self)
        if dlg.exec():
            lines = self.project.survey.lines if dlg.all_lines.isChecked() else [self.line]
            for ln in lines:
                dlg.apply_to(ln, include_dc=ln is self.line)
            self.redraw()

    def mesh_constructor(self):
        if not self._need_line():
            return
        st = self.project.mesh_settings.get(self.current) or self.lm.mesh.settings
        dlg = DG.MeshDialog(self.line, st, self, self.project, self.kind)
        if dlg.exec():
            ms = dlg.settings()
            names = self.project.survey.names() if dlg.all_lines.isChecked() else [self.current]
            for n in names:
                s = copy.deepcopy(ms)
                if n != self.current:
                    s.x_min = s.x_max = None
                self.project.rebuild_mesh(n, s, keep_model=dlg.keep.isChecked())
            self.undo_stack = []
            self.redraw()
            self.result_box.setPlainText(self.lm.mesh.describe())

    def data_editor(self):
        if not self._need_line():
            return
        if DG.DataEditorDialog(self.line, self).exec():
            self.redraw()

    def survey_lines(self):
        dlg = DG.SurveyLinesDialog(self.project.survey, self)
        dlg.exec()
        for n in list(self.project.models):
            if n not in self.project.survey.names():
                self.project.models.pop(n)
        self._refresh_lines()

    def cell_summary(self):
        if not self._need_line():
            return
        dlg = DG.CellSummaryDialog(self.lm.mesh, self.lm.props[self.kind].values, self)
        if dlg.exec():
            self._push_undo()
            mode, labels, vals = dlg.result()
            if mode == "blocks":
                self.lm.labels = labels
                self.lm.props[self.kind].values = vals
                self.result_box.setPlainText(f"{labels.max() + 1} blocks. Choose the Blocks algorithm to fit one value "
                                             "per block.")
            else:
                self.lm.props[self.kind].values = vals
            self.redraw()

    def clear_boundaries(self):
        self.settings.boundaries = []
        self.draw_section()

    def smooth_topo(self):
        if not self._need_line():
            return
        r, ok = QInputDialog.getDouble(self, APP_NAME, "Smoothing radius (m):", 2 * self.line.spacing, 0.01, 1e7, 1)
        if ok:
            self.line.z = PR.smooth_local_quadratic(self.line.s, self.line.z, r)
            self.project.rebuild_mesh(self.current, self.project.mesh_settings[self.current])
            self.redraw()

    def remove_topo(self):
        if not self._need_line():
            return
        for ln in self._lines_for_ops():
            ln.z = np.zeros(len(ln))
            if ln.name in self.project.models:
                self.project.rebuild_mesh(ln.name, self.project.mesh_settings[ln.name])
        self.redraw()

    def restore_topo(self):
        for ln in self._lines_for_ops():
            if ln.original.get("z") is not None:
                ln.z = ln.original["z"].copy()
                if ln.name in self.project.models:
                    self.project.rebuild_mesh(ln.name, self.project.mesh_settings[ln.name])
        self.redraw()

    # ================================================================== operations
    def _apply_values(self, fn, label):
        lines = self._lines_for_ops()
        if not lines:
            return
        n = 0
        for ln in lines:
            v = ln.values(self.kind)
            if v is None:
                continue
            ln.keep_original()
            ln.set_values(self.kind, fn(ln, np.asarray(v, float)))
            ln.history.append(label)
            n += 1
        self._status(f"{label}: {n} line{'s' if n != 1 else ''}")
        self.redraw()

    def op_bouguer(self):
        if self.kind != "grav":
            QMessageBox.information(self, APP_NAME, "This operation applies to gravity data.")
            return
        rho, ok = QInputDialog.getDouble(self, APP_NAME, "Slab density (g/cm3; > 50 read as kg/m3):", 2.67, 0.0,
                                         5000.0, 3)
        if ok:
            self._apply_values(lambda ln, v: PR.free_air_bouguer(v, ln.z, rho), f"free air and Bouguer, {rho:g}")

    def op_median(self):
        self._apply_values(lambda ln, v: PR.subtract_median(v)[0], "median subtracted")

    def op_value(self):
        if self.line is None:
            return
        val, ok = QInputDialog.getDouble(self, APP_NAME, "Value to subtract:",
                                         float(np.nanmedian(self.line.values(self.kind))), -1e9, 1e9, 4)
        if ok:
            self._apply_values(lambda ln, v: v - val, f"{val:g} subtracted")

    def op_window(self):
        k, ok = QInputDialog.getInt(self, APP_NAME, "Half width of the window (points):", 10, 3, 10000)
        if ok:
            self._apply_values(lambda ln, v: v - PR.moving_background(v, k), f"moving background ({k} points) subtracted")

    def op_level(self):
        if self.line is None:
            return
        lev, ok = QInputDialog.getDouble(self, APP_NAME, "Elevation of the level (m):", float(np.max(self.line.z)) + 10,
                                         -1e5, 1e6, 1)
        if not ok:
            return
        for ln in self._lines_for_ops():
            if ln.values(self.kind) is None:
                continue
            ln.keep_original()
            new, el = PR.reduce_to_level(ln, self.kind, lev)
            ln.set_values(self.kind, new)
            ln.obs_elev[self.kind] = np.full(len(ln), lev)
            ln.history.append(f"reduced to the level {lev:g} m (equivalent sources, fit {el.misfit_rms:.3g})")
        self.redraw()

    def op_transform(self, what):
        ln = self.line
        if ln is None or ln.values(self.kind) is None:
            return
        if what == "rtp" and self.kind != "mag":
            QMessageBox.information(self, APP_NAME, "Reduction to the pole applies to magnetic data.")
            return
        fn = {"dx": PR.horizontal_derivative, "dz": PR.vertical_derivative}.get(what)
        new, el = (PR.reduce_to_pole(ln) if what == "rtp" else fn(ln, self.kind))
        label = {"dx": "horizontal derivative", "dz": "vertical derivative", "rtp": "reduced to the pole"}[what]
        self.draw_data(extra=(new, label))
        r = QMessageBox.question(self, APP_NAME, f"{label.capitalize()} computed from equivalent sources (fit "
                                 f"{el.misfit_rms:.3g} {DATA_UNIT[self.kind]}). Replace the observed data with it?")
        if r == QMessageBox.Yes:
            ln.keep_original()
            ln.set_values(self.kind, new)
            if what == "dz":
                if self.kind == "grav":
                    ln.obs.grav_type = "dz"
                else:
                    ln.obs.mag_type = "dz"
                ln.obs.grav_gradient_base = ln.obs.mag_gradient_base = 1e-3
            if what == "rtp":
                ln.obs.inclination, ln.obs.declination, ln.obs.azimuth = 90.0, 0.0, 0.0
            ln.history.append(label)
        self.redraw()

    def op_smooth(self):
        if self.line is None:
            return
        r, ok = QInputDialog.getDouble(self, APP_NAME, "Smoothing radius R (m):", 2 * self.line.spacing, 0.001, 1e8, 2)
        if not ok:
            return
        new = PR.smooth_local_quadratic(self.line.s, self.line.values(self.kind), r)
        self.draw_data(extra=(new, f"smoothed, R = {r:g} m"))
        if QMessageBox.question(self, APP_NAME, "Replace the observed data with the smoothed values?") == QMessageBox.Yes:
            self._apply_values(lambda ln, v: PR.smooth_local_quadratic(ln.s, v, r), f"smoothed, R = {r:g} m")
        else:
            self.redraw()

    def op_despike(self):
        def f(ln, v):
            out, flag = PR.despike(v)
            return out
        self._apply_values(f, "spikes removed")

    def op_calc_to_obs(self):
        self._apply_values(lambda ln, v: forward(ln, self.project.model(ln.name), self.kind),
                           "calculated values copied to observed")

    def op_original(self):
        for ln in self._lines_for_ops():
            ln.return_to_original()
        self.redraw()

    # ================================================================== modelling
    def set_mode(self, mode):
        lm = self.lm
        if lm is None:
            return
        lm.mode = mode
        if mode == "polygons" and lm.polygons is None:
            lm.polygons = PolygonModel(np.zeros((0, 2)), extension=lm.mesh.settings.edge_extension)
        self.mode_polys.setChecked(mode == "polygons")
        self.mode_cells.setChecked(mode != "polygons")
        self.redraw()

    def layered_setup(self):
        if not self._need_line():
            return
        dlg = DG.LayeredDialog(self)
        if not dlg.exec():
            return
        th, rho, chi = dlg.values()
        self._push_undo()
        mesh = self.lm.mesh
        self.lm.polygons = layered_model(self.line, th, rho, chi, dlg.sub.value(),
                                         x_range=(mesh.xnode[0], mesh.xnode[-1]),
                                         follow_topography=dlg.follow.isChecked(),
                                         extension=mesh.settings.edge_extension)
        self.set_mode("polygons")

    def cells_to_polys(self):
        if not self._need_line():
            return
        v = self.lm.props[self.kind].values
        a = float(np.percentile(np.abs(v), 90)) or 1e-3
        self._push_undo()
        self.lm.polygons = cells_to_polygons(self.lm, self.kind, [-a / 2, a / 2])
        self.set_mode("polygons")

    def remove_polygons(self):
        if self.lm is None:
            return
        self._push_undo()
        self.lm.polygons = PolygonModel(np.zeros((0, 2)), extension=self.lm.mesh.settings.edge_extension)
        self.redraw()

    def clear_model(self):
        if self.lm is None:
            return
        self._push_undo()
        p = self.lm.props[self.kind]
        p.values[~p.fixed] = 0.0
        self.redraw()

    def buffer_save(self):
        if self.lm is None:
            return
        name, ok = QInputDialog.getText(self, APP_NAME, "Name of the buffered model (settings, comments):",
                                        text=f"{METHODS[self.settings.method].split(' (')[0]}, "
                                             f"{self.settings.lower:g} to {self.settings.upper:g}")
        if ok:
            self.lm.push_buffer(name, self.kind)

    def buffer_open(self):
        if self.lm is not None:
            VW.BufferWindow(self.line, self.lm, self).show()

    # ================================================================== computation
    def do_forward(self):
        self.redraw()

    def stop(self):
        self.cancel_flag.set()
        self._status("Stopping after the current step...")

    def _begin(self):
        self.busy = True
        self.cancel_flag.clear()

    def _end(self):
        self.busy = False

    def run_line(self):
        if not self._need_line():
            return
        ln, lm, kind = self.line, self.lm, self.kind
        if ln.values(kind) is None:
            QMessageBox.information(self, APP_NAME, "This line has no data of the current kind.")
            return
        self._push_undo()
        st = copy.deepcopy(self.settings)
        self._begin()
        self._status(f"Inverting line {ln.name}...")
        prog = self.progress
        if lm.mode == "polygons":
            mode = self.poly_mode.currentData()
            joint = self.joint.isChecked()
            unc = {k: self.project.inversion[k].sigma0() for k in ("grav", "mag")} if joint else st.sigma0()

            def job():
                return ("poly", invert_polygons(ln, lm.polygons, "joint" if joint else kind, mode, st.iterations, unc,
                                                fit_dc=st.dc == "invert",
                                                progress=lambda i, n, h: prog.step.emit(
                                                    f"iteration {i}/{n}: RMS {h['rms']:.4g}")))
        else:
            def job():
                return ("cells", invert(ln, lm, st, progress=lambda i, n, h: prog.step.emit(
                    f"iteration {i}/{n}: RMS {h['rms']:.4g} {DATA_UNIT[kind]}"), cancelled=self.cancel_flag.is_set))
        run_async(job, self._line_done, self._failed)

    def _line_done(self, out):
        self._end()
        what, res = out
        if what == "poly":
            h = res["history"]
            if res.get("joint"):
                self.result_box.setPlainText(
                    f"Joint polygon inversion ({self.poly_mode.currentData()}): {len(h)} iterations; gravity RMS "
                    f"{res['rms']['grav']:.4g} mGal (DC {res['dc']['grav']:.4g}), magnetic RMS {res['rms']['mag']:.4g} "
                    f"nT (DC {res['dc']['mag']:.4g}); normalised misfit {h[-1]['chi']:.3g}" if h else "no iteration")
            else:
                self.result_box.setPlainText(
                    f"Polygon inversion ({self.poly_mode.currentData()}): {len(h)} iterations, RMS {res['rms']:.4g} "
                    f"{res['unit']}, DC {res['dc']:.4g}")
        else:
            self.last_result[(self.current, self.kind)] = res
            self.result_box.setPlainText(self._result_text(res))
        self.redraw()
        self._status("Done")

    def _result_text(self, res):
        s = res.stats
        unit = DATA_UNIT[res.kind]
        lines = [f"{METHODS[res.settings['method']]}, {res.settings['norm']}, {len(res.history)} iteration(s), "
                 f"{res.seconds:.1f} s",
                 f"Misfit: RMS {s.get('rms', float('nan')):.4g} {unit} (sqrt of the mean squared difference); "
                 f"largest {s.get('max_abs', float('nan')):.4g} {unit} at {s.get('max_at_s', 0):.0f} m "
                 f"({s.get('max_at_station', '')})",
                 f"Normalised misfit {s.get('chi', float('nan')):.3g} (target {res.settings['target_chi']:g}); "
                 f"{s.get('within_uncertainty_percent', float('nan')):.0f} % of points within their uncertainty",
                 f"Trade-off lambda {res.lam:.4g} (smoothing factor {res.mu:.4g}); DC {res.dc:.4g} {unit}",
                 f"Mean relative difference {s.get('relative_percent', float('nan')):.3g} % "
                 f"(100 mean |diff/observed|, dominated by points near zero)"]
        sat = s.get("saturation", {})
        lines.append(f"Cells at a limit: {sat.get('n_at_limit', 0)} of {sat.get('n_free', 0)} "
                     f"({sat.get('share_percent', 0):.1f} %)"
                     + (f", {sat['depth_range'][0]:.0f} to {sat['depth_range'][1]:.0f} m deep, "
                        f"{sat['s_range'][0]:.0f} to {sat['s_range'][1]:.0f} m along the line"
                        if sat.get("n_at_limit") else ""))
        lines += ["", *res.messages]
        return "\n".join(lines)

    def _failed(self, msg):
        self._end()
        QMessageBox.warning(self, APP_NAME, msg)
        self._status("Failed")

    def run_all(self):
        if not self.project.survey.lines or self.busy:
            return
        from ...model2d.inversion import common_dc, invert_lines
        kind = self.kind
        st = copy.deepcopy(self.settings)
        names = [ln.name for ln in self.project.survey.lines if ln.values(kind) is not None]
        for n in names:
            self.project.model(n)
        same = None
        if self.same_dc.isChecked():
            if self.same_dc_value.value() == 0.0:
                self.same_dc_value.setValue(common_dc(self.project.survey, kind))
            same = self.same_dc_value.value()
        poly = [n for n in names if self.project.models[n].mode == "polygons"]
        cells = [n for n in names if n not in poly]
        self._begin()
        prog = self.progress
        pj = self.project

        def job():
            out = {}
            res = invert_lines(pj.survey, pj.models, st, cells, same,
                               progress=lambda i, n, name: prog.step.emit(f"Line {name} ({i + 1} of {n})..."),
                               cancelled=self.cancel_flag.is_set)
            for n, r in res.items():
                out[n] = (r.stats.get("rms"), r.stats.get("chi"), r.stats["saturation"]["n_at_limit"], r.dc)
                self.last_result[(n, kind)] = r
            for n in poly:
                r = invert_polygons(pj.survey.line(n), pj.models[n].polygons, kind, "P", st.iterations, st.sigma0())
                out[n] = (r["rms"], None, "polygons", r["dc"])
            return out

        def done(out):
            self._end()
            unit = DATA_UNIT[kind]
            txt = [f"{len(out)} lines inverted with the same settings"
                   + (f", DC shift {same:.4g} {unit} fixed on every line:" if same is not None else
                      ", DC handled per line (levels may differ between lines):")]
            for n, (rms, chi, sat, dc) in out.items():
                txt.append(f"  line {n}: RMS {rms:.4g} {unit}" + (f", normalised {chi:.3g}, {sat} cells at a limit"
                                                                  if chi is not None else "")
                           + (f", DC {dc:.4g}" if same is None else ""))
            txt.append("\nThe fence diagram and slices are pseudo-3-D: see View.")
            self.result_box.setPlainText("\n".join(txt))
            self.redraw()
            self._status("Done")
        run_async(job, done, self._failed)

    def feasible_limit(self):
        if not self._need_line():
            return
        ln, lm, kind = self.line, self.lm, self.kind
        tol = self.settings.sigma0() * self.settings.target_chi
        self._begin()
        self._status("Computing the smallest feasible limit...")

        def done(b):
            self._end()
            p_unit = PROPERTY[kind][1]
            self.result_box.appendPlainText(
                f"\nSmallest feasible symmetric limit on this mesh for an RMS misfit of {tol:.3g} {DATA_UNIT[kind]}: "
                f"{b:.4g} {p_unit} (Parker, 1974; the DC shift removed). Limits below it cannot fit the data; a "
                "deeper base lowers it.")
            self._status("Done")
        run_async(lambda: smallest_bound(ln, lm, kind, tol), done, self._failed)

    def view_iterations(self):
        res = self.last_result.get((self.current, self.kind))
        if res is None:
            QMessageBox.information(self, APP_NAME, "Invert the line first.")
            return
        dlg = DG.IterationsDialog(res.history, DATA_UNIT[self.kind], self)

        def restore(i):
            self._push_undo()
            self.lm.props[self.kind].values = res.history[i]["model"].copy()
            self.redraw()
        dlg.restore.connect(restore)
        dlg.show()

    def show_methods(self):
        res = self.last_result.get((self.current, self.kind))
        if res is None:
            QMessageBox.information(self, APP_NAME, "Invert the line first.")
            return
        txt = methods_paragraph(self.line, self.lm, res)
        QGuiApplication.clipboard().setText(txt)
        QMessageBox.information(self, APP_NAME, txt + "\n\n(Copied to the clipboard.)")

    # ================================================================== views
    def show_fence(self):
        if not self.project.models:
            QMessageBox.information(self, APP_NAME, "Invert one or more lines first.")
            return
        VW.FenceWindow(self.project, self.kind, self).show()

    def show_slices(self):
        if len(self.project.models) < 2:
            QMessageBox.information(self, APP_NAME, "Slices need models of at least two lines.")
            return
        w = VW.SlicesWindow(self.project, self.kind, self)
        w.resultsReady.connect(self.resultsReady.emit)
        w.show()

    def show_graphics_map(self):
        VW.GraphicsMapWindow(self.project, self.kind, self).show()

    def show_euler(self):
        if self.line is None or self.line.values(self.kind) is None:
            return
        w = VW.Euler2DWindow(self.line, self.kind, self)

        def overlay(sol):
            self.euler = sol
            self.draw_section()
        w.solutionsReady.connect(overlay)
        w.show()

    def show_pseudo(self):
        if self.line is None or self.line.values(self.kind) is None:
            return
        VW.PseudoSectionWindow(self.line, self.kind, self).show()
