"""3-D Mesh Modelling and Inversion window.

Top: the data in plan (observed, calculated or the difference) and the
observed and calculated curves of one survey line.  Bottom: a slice of the
model (plan at a layer, or a vertical section along a mesh row or column),
editable with the mouse.  Left: the inversion settings of the current data
kind.  Every long computation runs in the background.
"""
from __future__ import annotations

import copy
import os
import threading

import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.path import Path as MplPath
from matplotlib.widgets import LassoSelector, RectangleSelector
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QAction, QCursor, QGuiApplication, QKeySequence
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QInputDialog,
                               QLabel, QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea,
                               QSlider, QSplitter, QToolBar, QVBoxLayout, QWidget)

from ... import APP_NAME
from ...model2d.inversion import (DC_MODES, METHODS, NORMS, REFERENCES, TRADEOFFS, InversionSettings, invert,
                                  smallest_bound)
from ...model2d.model import DATA_UNIT, PROPERTY
from ...model3d import processing as PR
from ...model3d import project as PJ
from ...model3d.data import Survey3D, read_any, synthetic_survey
from ...model3d.model import Model3D, add_body, forward, station_coords
from ..icons import icon
from ..model2d import dialogs as DG2
from ..widgets.common import muted, run_async
from ..widgets.mapview import MplCanvas
from . import dialogs as DG
from . import views as VW
from ..widgets.fit import WrappingMenus

EDIT_MODES = [("inspect", "Inspect / pick slice"), ("paint", "Paint cells (Shift +/- %)"),
              ("rect", "Select: rectangle"), ("lasso", "Select: free form"), ("wand", "Select: magic wand")]
DEFAULT_3D = {"grav": dict(depth_beta=2.0), "mag": dict(depth_beta=3.0, lower=0.0, upper=0.2)}


class _Progress(QObject):
    step = Signal(str)


class Model3DWindow(WrappingMenus, QMainWindow):
    resultsReady = Signal(list)

    def __init__(self, state=None, parent=None, theme="light", project=None):
        super().__init__(parent)
        self.state, self.theme = state, theme
        self.project = project
        self.kind = "grav"
        self.orient = "XY"
        self.index = 0
        self.selection = None
        self.undo_stack = []
        self.busy = False
        self.cancel_flag = threading.Event()
        self.last_result = {}
        self.euler = None
        self.selector = None
        self.progress = _Progress()
        self.progress.step.connect(self._status)
        self.setWindowTitle(f"3-D Mesh Modelling and Inversion  ·  {APP_NAME}")
        self.resize(1550, 980)
        self._build()
        self._build_menus()
        self._refresh_menu_bar()
        self._project_changed()

    # ================================================================== layout
    def _build(self):
        tb = QToolBar("Main")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.addToolBar(tb)
        tb.addWidget(QLabel(" Data: "))
        self.kind_box = QComboBox()
        self.kind_box.addItem("Gravity", "grav"); self.kind_box.addItem("Magnetic", "mag")
        self.kind_box.currentIndexChanged.connect(self._kind_changed)
        tb.addWidget(self.kind_box)
        tb.addSeparator()
        for txt, ic, fn, tip in (("Forward", "run", self.do_forward, "Calculate the field of the model (Space)"),
                                 ("Invert", "run", self.run_inversion, "Invert the data of the current kind (F5)"),
                                 ("Stop", "close", self.stop, "Stop after the current iteration"),
                                 ("Undo", "home", self.undo, "Undo the last change of the model (Ctrl+Z)"),
                                 ("Equivalent layer", "derivative", self.show_layer, "Equivalent layer, derivatives, "
                                                                                     "RTP, upward continuation"),
                                 ("Euler 3-D", "derivative", self.show_euler, "3-D Euler deconvolution"),
                                 ("3-D view", "voxel", self.show_3d, "Cross-planes or cells beyond a threshold")):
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
        top = QWidget()
        tv = QVBoxLayout(top)
        tv.setContentsMargins(0, 0, 0, 0)
        h = QHBoxLayout()
        self.plan_what = QComboBox()
        for k, lab in (("obs", "Observed"), ("calc", "Calculated"), ("diff", "Observed minus calculated")):
            self.plan_what.addItem(lab, k)
        self.plan_what.currentIndexChanged.connect(lambda _: self.draw_data())
        self.line_box = QComboBox()
        self.line_box.currentIndexChanged.connect(lambda _: self.draw_data())
        h.addWidget(QLabel("Plan:")); h.addWidget(self.plan_what)
        h.addWidget(QLabel("  Line for the curves:")); h.addWidget(self.line_box)
        h.addStretch(1)
        tv.addLayout(h)
        self.data_canvas = MplCanvas(self, (11, 3.8))
        tv.addWidget(self.data_canvas, 1)
        right.addWidget(top)
        sec = QWidget()
        sv = QVBoxLayout(sec)
        sv.setContentsMargins(0, 0, 0, 0)
        sv.addLayout(self._edit_bar())
        sv.addLayout(self._slice_bar())
        self.section_canvas = MplCanvas(self, (11, 5))
        sv.addWidget(self.section_canvas, 1)
        right.addWidget(sec)
        right.setSizes([360, 620])
        central.addWidget(right)
        central.setSizes([450, 1200])
        self.section_canvas.mpl_connect("button_press_event", self._press)
        self.section_canvas.mpl_connect("motion_notify_event", self._motion)
        self.data_canvas.mpl_connect("button_press_event", self._data_press)
        self.statusBar().showMessage("Open data: File, Import areal data, Open data file (.pspyd) or Create "
                                     "synthetic survey.")

    def _edit_bar(self):
        h = QHBoxLayout()
        self.mode_box = QComboBox()
        for k, lab in EDIT_MODES:
            self.mode_box.addItem(lab, k)
        self.mode_box.currentIndexChanged.connect(lambda _: self._make_selector())
        self.value_box = DG2.dspin(0.1, -1e6, 1e6, 5, step=0.01)
        self.pct = DG2.dspin(10.0, 0.1, 1000, 1, " %")
        h.addWidget(QLabel("Mouse:")); h.addWidget(self.mode_box)
        h.addWidget(QLabel("Value:")); h.addWidget(self.value_box); h.addWidget(self.pct)
        for txt, fn in (("Set", self.sel_set), ("Fix", lambda: self.sel_fix(True)), ("Free", lambda: self.sel_fix(False)),
                        ("Cell setup...", self.sel_setup), ("Clear selection", self.sel_clear)):
            b = QPushButton(txt)
            b.clicked.connect(fn)
            h.addWidget(b)
        h.addStretch(1)
        return h

    def _slice_bar(self):
        h = QHBoxLayout()
        self.orient_box = QComboBox()
        for k, lab in (("XY", "Plan at a layer (XY)"), ("XZ", "Section along x (row, XZ)"),
                       ("YZ", "Section along y (column, YZ)")):
            self.orient_box.addItem(lab, k)
        self.orient_box.currentIndexChanged.connect(self._orient_changed)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self._index_changed)
        self.slice_label = QLabel("")
        self.display = QComboBox()
        self.display.addItem("Blocks", "block"); self.display.addItem("Smooth", "smooth")
        self.display.currentIndexChanged.connect(lambda _: self.draw_section())
        self.core_only = QCheckBox("Core only")
        self.core_only.setChecked(True)
        self.core_only.toggled.connect(lambda _: self.draw_section())
        h.addWidget(QLabel("Slice:")); h.addWidget(self.orient_box); h.addWidget(self.slider, 1)
        h.addWidget(self.slice_label); h.addWidget(self.display); h.addWidget(self.core_only)
        return h

    def _settings_panel(self):
        w = QWidget()
        v = QVBoxLayout(w)
        t = QLabel("Program setup")
        t.setObjectName("Title")
        v.addWidget(t)
        self.w = {}

        def combo(key, items):
            c = QComboBox()
            for k, lab in items.items():
                c.addItem(lab, k)
            c.currentIndexChanged.connect(self._settings_changed)
            self.w[key] = c
            return c

        def num(key, lo, hi, dec, suffix="", special=None):
            s = DG2.dspin(0.0, lo, hi, dec, suffix)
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
        g = QGroupBox("Inversion")
        f = QFormLayout(g)
        f.addRow("Algorithm:", combo("method", METHODS))
        f.addRow("Stabiliser:", combo("norm", NORMS))
        f.addRow("Trade-off:", combo("tradeoff", TRADEOFFS))
        f.addRow("Smoothing factor:", num("smoothing", 0, 1e12, 5))
        f.addRow("Iterations:", num("iterations", 1, 500, 0))
        f.addRow("Data uncertainty:", num("uncertainty", 1e-9, 1e9, 4))
        f.addRow("Plus relative uncertainty:", num("relative_uncertainty", 0, 100, 2, " %"))
        f.addRow(chk("use_point_sd", "Use uncertainties and weights from the data"))
        f.addRow("Target normalised misfit:", num("target_chi", 0.01, 100, 3))
        v.addWidget(g)
        g = QGroupBox("Model")
        f = QFormLayout(g)
        f.addRow("Min value:", num("lower", -1e6, 1e6, 5))
        f.addRow("Max value:", num("upper", -1e6, 1e6, 5))
        f.addRow(chk("apply_limits", "Apply the limits to every free cell when running"))
        f.addRow("Horizontal smoothing weight (x and y):", num("horizontal_weight", 0, 1e6, 4))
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
        f.addRow("Group cells along y:", num("group_y", 1, 64, 0))
        f.addRow("Group cells along z:", num("group_z", 1, 64, 0))
        b = QPushButton("Grouping table by layer...")
        b.clicked.connect(self.grouping_table)
        f.addRow(b)
        v.addWidget(g)
        g = QGroupBox("Stop criteria and robustness")
        f = QFormLayout(g)
        f.addRow("RMS stop:", num("rms_stop", 0, 1e9, 4, special="off"))
        f.addRow("Stop when misfit grows by:", num("reduction_stop", 0, 1000, 1, " %", special="off"))
        f.addRow(chk("robust", "Robust weighting (Huber) of data with spikes"))
        v.addWidget(g)
        r = QHBoxLayout()
        b = QPushButton("Smallest feasible limit")
        b.setToolTip("Smallest symmetric limit with which some model fits the data to the target RMS (Parker, 1974)")
        b.clicked.connect(self.feasible_limit)
        r.addWidget(b)
        b = QPushButton("Invert")
        b.clicked.connect(self.run_inversion)
        r.addWidget(b)
        v.addLayout(r)
        self.result_box = QPlainTextEdit()
        self.result_box.setReadOnly(True)
        self.result_box.setMinimumHeight(190)
        v.addWidget(self.result_box)
        v.addWidget(muted("Depth weighting is on by default (exponent 2 for gravity, 3 for magnetics, the forms of "
                          "Li and Oldenburg): without it a smooth 3-D model puts its sources just under the stations."))
        v.addStretch(1)
        sa = QScrollArea()
        sa.setWidget(w)
        sa.setWidgetResizable(True)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sa.setMinimumWidth(440)
        return sa

    # ================================================================== menus
    def _build_menus(self):
        mb = self.menuBar()

        def act(menu, text, fn, shortcut=None):
            a = QAction(text, self)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            a.triggered.connect(fn)
            menu.addAction(a)
            return a
        m = mb.addMenu("&File")
        act(m, "Import areal data (text or Excel)...", self.import_table, "Ctrl+I")
        act(m, "Open data file (.pspyd)...", self.open_data)
        act(m, "Create synthetic survey...", self.synthetic)
        m.addSeparator()
        act(m, "Open project...", self.open_project, "Ctrl+O")
        act(m, "Save project", self.save_project, "Ctrl+S")
        act(m, "Save project as...", lambda: self.save_project(ask=True))
        m.addSeparator()
        act(m, "Import 2-D line models as the start model (.pspy2d)...", self.import_2d)
        m.addSeparator()
        act(m, "Export model cells (XYZV, CSV)...", self.export_xyzv)
        act(m, "Export model to VTK (ParaView)...", self.export_vtk)
        act(m, "Export plan slices as grids (open in PotensoftPy)...", self.export_slices)
        act(m, "Export data and model to Excel...", self.export_xlsx)
        act(m, "Save data file (.pspyd, observed and calculated)...", self.save_data)
        act(m, "Save picture...", self.save_picture)
        m.addSeparator()
        act(m, "Close", self.close)
        m = mb.addMenu("&Options")
        act(m, "Observation settings...", self.observation_settings)
        act(m, "Mesh constructor...", self.mesh_constructor)
        act(m, "Cell grouping table...", self.grouping_table)
        act(m, "Cell summarisation...", self.cell_summary)
        act(m, "Set a body by coordinates...", self.body)
        m = mb.addMenu("Op&erations")
        act(m, "Bouguer and free air...", self.op_bouguer)
        act(m, "Subtract incident field", self.op_incident)
        act(m, "Subtract median", lambda: self._apply_values(PR.subtract_value(self._d()), "median subtracted"))
        act(m, "Subtract value...", self.op_value)
        act(m, "Smooth data...", self.op_smooth)
        act(m, "Equivalent layer, derivatives, RTP, upward continuation...", self.show_layer)
        act(m, "Calculated to measured", self.op_calc_to_obs)
        act(m, "Return to original data", self.op_original)
        m = mb.addMenu("&Modeling")
        act(m, "Clear the model (zero)", self.clear_model)
        act(m, "Free every cell", self.free_all)
        act(m, "Save model to the buffer...", self.buffer_save)
        act(m, "Open buffer", self.buffer_open)
        m = mb.addMenu("&Inversion")
        act(m, "Invert", self.run_inversion, "F5")
        act(m, "Stop", self.stop)
        act(m, "View iterations...", self.view_iterations)
        act(m, "Smallest feasible limit", self.feasible_limit)
        act(m, "Methods paragraph", self.show_methods)
        m = mb.addMenu("&View")
        act(m, "3-D view", self.show_3d)
        act(m, "Euler deconvolution 3-D", self.show_euler)
        m = mb.addMenu("&Help")
        from ..widgets.docviewer import show_doc
        act(m, "How to use this window", lambda: show_doc("HOW_TO_USE.md", self, "8. 3-D Mesh Modelling"), "F1")
        act(m, "Methods and validation", lambda: show_doc("MODELLING_3D.md", self))

    # ================================================================== helpers
    def _status(self, text):
        self.statusBar().showMessage(text)

    @property
    def survey(self) -> Survey3D:
        return None if self.project is None else self.project.survey

    @property
    def model(self) -> Model3D:
        return None if self.project is None else self.project.model

    @property
    def settings(self) -> InversionSettings:
        if self.project is None:
            return InversionSettings(kind=self.kind, **DEFAULT_3D[self.kind])
        st = self.project.settings.get(self.kind)
        if st is None:
            st = InversionSettings(kind=self.kind, **DEFAULT_3D[self.kind])
            self.project.settings[self.kind] = st
        return st

    def _d(self):
        return np.asarray(self.survey.values(self.kind), float)

    def _need(self, data=True):
        if self.project is None:
            QMessageBox.information(self, APP_NAME, "Open data first (File menu).")
            return False
        if self.busy:
            QMessageBox.information(self, APP_NAME, "A computation is running; wait or press Stop.")
            return False
        if data and self.survey.values(self.kind) is None:
            QMessageBox.information(self, APP_NAME, "There are no data of the current kind.")
            return False
        return True

    def _push_undo(self):
        if self.model is None:
            return
        self.undo_stack.append((copy.deepcopy(self.model.props), None if self.model.labels is None else
                                self.model.labels.copy()))
        del self.undo_stack[:-20]

    def undo(self):
        if self.undo_stack and self.model is not None:
            self.model.props, self.model.labels = self.undo_stack.pop()
            self.redraw()

    def take_project(self, project):
        self.project = project
        self.undo_stack = []
        self.last_result = {}
        self.euler = None
        self.selection = None
        self._project_changed()

    def _project_changed(self):
        self.line_box.blockSignals(True)
        self.line_box.clear()
        if self.project is not None:
            for lid in self.survey.lines():
                self.line_box.addItem(str(lid), lid)
            if self.survey.values(self.kind) is None:
                other = "mag" if self.kind == "grav" else "grav"
                if self.survey.values(other) is not None:
                    self.kind = other
                    self.kind_box.blockSignals(True)
                    self.kind_box.setCurrentIndex(0 if other == "grav" else 1)
                    self.kind_box.blockSignals(False)
        self.line_box.blockSignals(False)
        self._load_settings()
        self._orient_changed()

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
                wdg.setCurrentIndex(max(wdg.findData(val), 0))
            elif isinstance(wdg, QCheckBox):
                wdg.setChecked(bool(val))
            else:
                if k == "uncertainty":
                    val = st.sigma0()
                wdg.setValue(0.0 if val is None else float(val))
            wdg.blockSignals(False)
        for k in ("uncertainty", "rms_stop"):
            self.w[k].setSuffix(f" {DATA_UNIT[self.kind]}")
        for k in ("lower", "upper", "threshold"):
            self.w[k].setSuffix(f" {PROPERTY[self.kind][1]}")

    def _settings_changed(self, *_):
        st = self.settings
        for k, wdg in self.w.items():
            if isinstance(wdg, QComboBox):
                setattr(st, k, wdg.currentData())
            elif isinstance(wdg, QCheckBox):
                setattr(st, k, wdg.isChecked())
            else:
                v = wdg.value()
                if k in ("iterations", "layered_window", "group_x", "group_y", "group_z"):
                    v = int(v)
                if k in ("rms_stop", "reduction_stop") and v == 0:
                    v = None
                setattr(st, k, v)

    # ================================================================== slices
    def _orient_changed(self, *_):
        self.orient = self.orient_box.currentData()
        m = self.model
        n = 1
        if m is not None:
            n = {"XY": m.mesh.nl, "XZ": m.mesh.ny, "YZ": m.mesh.nx}[self.orient]
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(n - 1, 0))
        if self.orient != "XY" and m is not None:
            self.slider.setValue(n // 2)
        elif m is not None:
            self.slider.setValue(min(self.slider.value(), n - 1))
        self.slider.blockSignals(False)
        self.index = self.slider.value()
        self.selection = None
        self.redraw()

    def _index_changed(self, v):
        self.index = int(v)
        self.draw_section()

    # ================================================================== drawing
    def redraw(self):
        self.draw_data()
        self.draw_section()

    def _calc(self):
        return forward(self.survey, self.model, self.kind)

    def draw_data(self):
        fig = self.data_canvas.figure
        fig.clear()
        sv = self.survey
        if sv is None or sv.values(self.kind) is None:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            self.data_canvas.draw_idle()
            return
        gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.4], wspace=0.25)
        ax = fig.add_subplot(gs[0])
        self.plan_ax = ax
        d = self._d()
        calc = self._calc()
        what = self.plan_what.currentData()
        unit = DATA_UNIT[self.kind]
        if what == "obs":
            v, cmap, lim = d, "viridis", (None, None)
        elif what == "calc":
            v, cmap, lim = calc, "viridis", (float(np.nanmin(d)), float(np.nanmax(d)))
        else:
            v, cmap = d - calc, "RdBu_r"
            lim = VW.symmetric(v)
        im = VW.plan_scatter(ax, sv.x, sv.y, v, cmap, *lim)
        fig.colorbar(im, ax=ax, label=unit, shrink=0.9, pad=0.01)
        bad = self._bad_points()
        if bad.any():
            ax.plot(sv.x[bad], sv.y[bad], "x", color="r", ms=5)
        m = self.model.mesh
        cm = m.core_mask()
        jy, jx = np.nonzero(cm)
        corners = [(m.xnode[jx.min()], m.ynode[jy.min()]), (m.xnode[jx.max() + 1], m.ynode[jy.min()]),
                   (m.xnode[jx.max() + 1], m.ynode[jy.max() + 1]), (m.xnode[jx.min()], m.ynode[jy.max() + 1])]
        e, n = m.to_map([c[0] for c in corners] + [corners[0][0]], [c[1] for c in corners] + [corners[0][1]])
        ax.plot(e, n, "-", color="0.4", lw=0.8)
        self._slice_trace(ax)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("Easting (m)", fontsize=8); ax.set_ylabel("Northing (m)", fontsize=8)
        ax.tick_params(labelsize=7)
        ok = np.isfinite(d - calc) & ~bad
        rms = float(np.sqrt(np.mean((d - calc)[ok] ** 2))) if ok.any() else float("nan")
        ax.set_title(f"{self.plan_what.currentText()}; RMS {rms:.4g} {unit}", loc="left", fontsize=8)
        # line curves
        axl = fig.add_subplot(gs[1])
        lid = self.line_box.currentData()
        if lid is not None:
            idx = sv.line_index(lid)
            if idx.size >= 2:
                from ...model2d.data import fit_line_path, project_to_path
                path = fit_line_path(sv.x[idx], sv.y[idx])
                s, _ = project_to_path(sv.x[idx], sv.y[idx], path)
                o = np.argsort(s)
                s, idx = s[o] - s[o].min(), idx[o]
                axl.plot(s, d[idx], "o", ms=3, mfc="white", color="tab:red" if self.kind == "grav" else "tab:blue",
                         label="observed")
                axl.plot(s, calc[idx], "-", color="k", lw=1.2, label="calculated")
                axl.legend(fontsize=8, frameon=False)
                axl.set_xlabel(f"Distance along line {lid} (m)", fontsize=8)
                axl.set_ylabel(unit, fontsize=8)
                axl.tick_params(labelsize=7)
                ax.plot(sv.x[idx], sv.y[idx], "-", color="k", lw=1.0)
        self.data_canvas.draw_idle()

    def _bad_points(self):
        sv = self.survey
        w = sv.weight(self.kind)
        sd = sv.sd(self.kind)
        bad = np.zeros(len(sv), bool)
        if w is not None:
            bad |= np.asarray(w) <= 0
        if sd is not None:
            bad |= np.isinf(sd)
        return bad

    def _slice_trace(self, ax):
        m = self.model.mesh
        if self.orient == "XZ":
            y = 0.5 * (m.ynode[self.index] + m.ynode[self.index + 1])
            e, n = m.to_map([m.xnode[0], m.xnode[-1]], [y, y])
        elif self.orient == "YZ":
            x = 0.5 * (m.xnode[self.index] + m.xnode[self.index + 1])
            e, n = m.to_map([x, x], [m.ynode[0], m.ynode[-1]])
        else:
            return
        ax.plot(e, n, "--", color="tab:orange", lw=1.2)

    def _core_ranges(self):
        m = self.model.mesh
        p = int(m.settings.pad_cells) if self.core_only.isChecked() else 0
        return (p, m.nx - p), (p, m.ny - p)

    def _slice_cells(self):
        """Polygons (in the slice's drawing coordinates) and cell indices of the current slice."""
        m = self.model.mesh
        (x0, x1), (y0, y1) = self._core_ranges()
        polys, idx = [], []
        if self.orient == "XY":
            k = self.index
            for jy in range(y0, y1):
                for jx in range(x0, x1):
                    xs = [m.xnode[jx], m.xnode[jx + 1], m.xnode[jx + 1], m.xnode[jx]]
                    ys = [m.ynode[jy], m.ynode[jy], m.ynode[jy + 1], m.ynode[jy + 1]]
                    e, n = m.to_map(xs, ys)
                    polys.append(np.c_[e, n]); idx.append(m.index(k, jy, jx))
        elif self.orient == "XZ":
            iy = self.index
            for k in range(m.nl):
                for jx in range(x0, x1):
                    zt, zb = -m.znode[k, iy, jx], -m.znode[k + 1, iy, jx]
                    polys.append(np.array([[m.xnode[jx], zt], [m.xnode[jx + 1], zt], [m.xnode[jx + 1], zb],
                                           [m.xnode[jx], zb]])); idx.append(m.index(k, iy, jx))
        else:
            ix = self.index
            for k in range(m.nl):
                for jy in range(y0, y1):
                    zt, zb = -m.znode[k, jy, ix], -m.znode[k + 1, jy, ix]
                    polys.append(np.array([[m.ynode[jy], zt], [m.ynode[jy + 1], zt], [m.ynode[jy + 1], zb],
                                           [m.ynode[jy], zb]])); idx.append(m.index(k, jy, ix))
        return polys, np.asarray(idx, int)

    def draw_section(self):
        fig = self.section_canvas.figure
        fig.clear()
        self.selector = None
        ax = fig.add_subplot(111)
        self.sec_ax = ax
        if self.model is None:
            self.section_canvas.draw_idle()
            return
        m = self.model.mesh
        p = self.model.props[self.kind]
        polys, idx = self._slice_cells()
        self._cells, self._polys = idx, polys
        (x0, x1), (y0, y1) = self._core_ranges()
        V = p.values.reshape(m.nl, m.ny, m.nx)[:, y0:y1, x0:x1]
        vmin, vmax = VW.value_limits(self.kind, V)
        cmap = VW.cmap_for(self.kind)
        if self.display.currentData() == "smooth" and self.orient == "XY":
            E, N = m.plan_centers
            Z = p.values.reshape(m.nl, m.ny, m.nx)[self.index]
            im = ax.pcolormesh(E[y0:y1, x0:x1], N[y0:y1, x0:x1], Z[y0:y1, x0:x1], shading="gouraud", cmap=cmap,
                               vmin=vmin, vmax=vmax)
        else:
            pc = PolyCollection(polys, array=p.values[idx], cmap=cmap, edgecolors="0.85" if len(idx) < 3000 else "none",
                                linewidths=0.1)
            pc.set_clim(vmin, vmax)
            ax.add_collection(pc)
            im = pc
        P = np.concatenate(polys) if polys else np.zeros((1, 2))
        sv = self.survey
        if p.fixed[idx].any():
            c = np.array([q.mean(axis=0) for q in polys])
            ax.plot(c[p.fixed[idx], 0], c[p.fixed[idx], 1], ".", color="k", ms=2)
        if self.selection is not None and self.selection[idx].any():
            c = np.array([q.mean(axis=0) for q in polys])
            s = self.selection[idx]
            ax.plot(c[s, 0], c[s, 1], "s", ms=3, mfc="none", mec="lime", mew=0.8)
        xs, ys, zs = station_coords(sv, self.kind, m)
        if self.orient == "XY":
            ax.plot(sv.x, sv.y, ".", color="k", ms=2)
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_xlabel("Easting (m)"); ax.set_ylabel("Northing (m)")
            dep = m.depths
            title = (f"Layer {self.index + 1} of {m.nl}: {dep[self.index]:.0f} to {dep[self.index + 1]:.0f} m below "
                     "the surface")
            if self.euler is not None and self.euler.x.size:
                zc = -0.5 * (m.znode[self.index] + m.znode[self.index + 1])
                sel = np.abs(-self.euler.depth - np.nanmean(zc)) <= max(np.diff(dep)[self.index], 1.0)
                ax.scatter(self.euler.x[sel], self.euler.y[sel], c="w", edgecolors="k", s=20, zorder=5)
        else:
            if self.orient == "XZ":
                c0, cc = ys, 0.5 * (m.ynode[self.index] + m.ynode[self.index + 1])
                h = np.diff(m.ynode)[self.index]
                near = np.abs(c0 - cc) <= h
                ax.plot(xs[near], -zs[near], "v", color="k", ms=3)
                title = f"Section along x, row {self.index + 1} of {m.ny} (y = {cc:.0f} m in the mesh frame)"
                ax.set_xlabel("Distance along the mesh x axis (m)")
            else:
                c0, cc = xs, 0.5 * (m.xnode[self.index] + m.xnode[self.index + 1])
                h = np.diff(m.xnode)[self.index]
                near = np.abs(c0 - cc) <= h
                ax.plot(ys[near], -zs[near], "v", color="k", ms=3)
                title = f"Section along y, column {self.index + 1} of {m.nx} (x = {cc:.0f} m in the mesh frame)"
                ax.set_xlabel("Distance along the mesh y axis (m)")
            ax.set_ylabel("Elevation (m)")
            if self.euler is not None and self.euler.x.size:
                ex, ey = m.to_local(self.euler.x, self.euler.y)
                a, b = (ey, ex) if self.orient == "XZ" else (ex, ey)
                sel = np.abs(a - cc) <= 2 * h
                ax.scatter(b[sel], -self.euler.depth[sel], c="w", edgecolors="k", s=20, zorder=5)
        ax.set_xlim(P[:, 0].min(), P[:, 0].max())
        ax.set_ylim(P[:, 1].min(), P[:, 1].max() + (0 if self.orient == "XY" else 0.03 * np.ptp(P[:, 1])))
        prop, unit = PROPERTY[self.kind]
        fig.colorbar(im, ax=ax, label=f"{prop} ({unit})", shrink=0.9, pad=0.01)
        sat = self.model.results.get(self.kind, {}).get("stats", {}).get("saturation", {})
        if sat.get("n_at_limit"):
            title += f"; {sat['n_at_limit']} cells at a limit"
        ax.set_title(title, loc="left", fontsize=8)
        self.slice_label.setText(f"{self.index + 1}")
        self._make_selector()
        self.section_canvas.draw_idle()

    # ================================================================== mouse
    def _make_selector(self):
        mode = self.mode_box.currentData()
        ax = getattr(self, "sec_ax", None)
        self.selector = None
        if ax is None or self.model is None:
            return
        if mode == "rect":
            self.selector = RectangleSelector(ax, self._rect_done, useblit=False, button=[1], interactive=False)
        elif mode == "lasso":
            self.selector = LassoSelector(ax, self._lasso_done, button=[1])

    def _centres(self):
        return np.array([q.mean(axis=0) for q in self._polys])

    def _add_selection(self, local_mask):
        sel = np.zeros(self.model.mesh.n, bool)
        sel[self._cells[local_mask]] = True
        self.selection = sel if self.selection is None else self.selection | sel
        self.draw_section()
        self._status(f"{int(self.selection.sum())} cells selected")

    def _rect_done(self, e1, e2):
        x0, x1 = sorted([e1.xdata, e2.xdata]); y0, y1 = sorted([e1.ydata, e2.ydata])
        c = self._centres()
        self._add_selection((c[:, 0] >= x0) & (c[:, 0] <= x1) & (c[:, 1] >= y0) & (c[:, 1] <= y1))

    def _lasso_done(self, verts):
        self._add_selection(MplPath(verts).contains_points(self._centres()))

    def _cell_at(self, x, y):
        for q, i in zip(self._polys, self._cells):
            if MplPath(q).contains_point((x, y)):
                return int(i)
        return None

    def _press(self, ev):
        if ev.inaxes is not getattr(self, "sec_ax", None) or ev.xdata is None or self.model is None or self.busy:
            return
        if self.section_canvas.toolbar is not None and getattr(self.section_canvas.toolbar, "mode", ""):
            return
        mode = self.mode_box.currentData()
        i = self._cell_at(ev.xdata, ev.ydata)
        if i is None:
            return
        p = self.model.props[self.kind]
        if mode == "paint":
            self._push_undo()
            idx = np.flatnonzero(self.selection) if self.selection is not None and self.selection[i] else [i]
            shift = bool(ev.key and "shift" in ev.key)
            for k in idx:
                if p.fixed[k]:
                    continue
                if shift:
                    f = 1 + self.pct.value() / 100 if ev.button == 1 else 1 - self.pct.value() / 100
                    p.values[k] = np.clip(p.values[k] * f if p.values[k] != 0 else
                                          self.pct.value() / 100 * (1 if ev.button == 1 else -1) *
                                          max(abs(p.upper[k]), 1e-6), p.lower[k], p.upper[k])
                elif ev.button == 1:
                    p.values[k] = self.value_box.value()
                elif ev.button == 3:
                    self.value_box.setValue(p.values[k])
            self.redraw()
        elif mode == "wand":
            from ...model2d.cellsum import magic_wand
            tol = 0.05 * max(np.ptp(p.values), 1e-12)
            sel = magic_wand(self.model.mesh, p.values, i, tol)
            self.selection = sel if self.selection is None else self.selection | sel
            self.draw_section()
            self._status(f"{int(self.selection.sum())} cells selected (connected in 3-D)")
        elif mode == "inspect":
            if ev.button == 3:
                self.value_box.setValue(p.values[i])
            elif ev.dblclick:
                k, iy, ix = self.model.mesh.kji(i)
                target = {"XY": ("XZ", iy), "XZ": ("YZ", ix), "YZ": ("XY", k)}[self.orient]
                self.orient_box.setCurrentIndex(self.orient_box.findData(target[0]))
                self.slider.setValue(int(target[1]))

    def _motion(self, ev):
        if ev.inaxes is not getattr(self, "sec_ax", None) or ev.xdata is None or self.model is None:
            return
        i = self._cell_at(ev.xdata, ev.ydata)
        txt = f"{ev.xdata:.1f}, {ev.ydata:.1f} m"
        if i is not None:
            p = self.model.props[self.kind]
            k, iy, ix = self.model.mesh.kji(i)
            txt += (f"  |  cell layer {k + 1}, row {iy + 1}, column {ix + 1}: {p.values[i]:.5g} "
                    f"{PROPERTY[self.kind][1]} [{p.lower[i]:g}, {p.upper[i]:g}]{' fixed' if p.fixed[i] else ''}"
                    "  (double click: cross section through this cell)")
        self._status(txt)

    def _data_press(self, ev):
        sv = self.survey
        if sv is None or ev.inaxes is not getattr(self, "plan_ax", None) or ev.xdata is None:
            return
        i = int(np.argmin((sv.x - ev.xdata) ** 2 + (sv.y - ev.ydata) ** 2))
        if ev.button == 1:
            m = self.model.mesh
            iy, ix = m.column_of(np.array([ev.xdata]), np.array([ev.ydata]))
            if iy[0] >= 0:
                if self.orient == "XZ":
                    self.slider.setValue(int(iy[0]))
                elif self.orient == "YZ":
                    self.slider.setValue(int(ix[0]))
            j = self.line_box.findData(sv.line[i])
            if j >= 0:
                self.line_box.setCurrentIndex(j)
            return
        if ev.button != 3:
            return
        menu = QMenu(self)
        a_bad = menu.addAction(f"Bad point (station {sv.station[i] if sv.station else i + 1})")
        a_good = menu.addAction("Good point")
        chosen = menu.exec(QCursor.pos())
        if chosen not in (a_bad, a_good):
            return
        w = sv.weight(self.kind)
        w = np.ones(len(sv)) if w is None else np.asarray(w, float).copy()
        w[i] = 0.0 if chosen == a_bad else 1.0
        setattr(sv, f"{self.kind}_weight", w)
        self.draw_data()

    # ================================================================== selection tools
    def sel_clear(self):
        self.selection = None
        self.draw_section()

    def _selected(self):
        if self.selection is None or not self.selection.any():
            QMessageBox.information(self, APP_NAME, "Select cells first (rectangle, free form or magic wand).")
            return None
        return self.selection

    def sel_set(self):
        s = self._selected()
        if s is None:
            return
        self._push_undo()
        p = self.model.props[self.kind]
        p.values[s & ~p.fixed] = self.value_box.value()
        self.redraw()

    def sel_fix(self, fixed):
        s = self._selected()
        if s is None:
            return
        self._push_undo()
        self.model.props[self.kind].fixed[s] = fixed
        self.draw_section()

    def sel_setup(self):
        s = self._selected()
        if s is None:
            return
        p = self.model.props[self.kind]
        i = np.flatnonzero(s)[0]
        dlg = DG2.CellDialog(p.values[i], p.lower[i], p.upper[i], p.fixed[i], self)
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
    def _new_project(self, sv: Survey3D):
        try:
            pj = PJ.Project3D.new(sv)
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, f"Cannot build the mesh: {e}")
            return
        self.take_project(pj)
        m = pj.model.mesh
        msg = [f"{len(sv)} stations, {len(sv.lines())} lines; data: {', '.join(sv.kinds) or 'none'}",
               "Mesh: " + m.describe(),
               f"Sensitivities: {m.memory_mb(len(sv)):.0f} MB per data kind"]
        msg += sv.notes
        self.result_box.setPlainText("\n".join(msg))

    def import_table(self):
        from ...model3d import data as D3
        dlg = DG2.ImportTableDialog(self, module=D3, areal=True)
        if dlg.exec() and dlg.survey is not None:
            self._new_project(dlg.survey)

    def open_data(self):
        p, _ = QFileDialog.getOpenFileName(self, "PotensoftPy data file", "", "PotensoftPy data (*.pspyd);;All files (*)")
        if not p:
            return
        try:
            sv = read_any(p)
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, f"Cannot read: {e}")
            return
        self._new_project(sv)

    def synthetic(self):
        dlg = DG.SyntheticDialog(self)
        if dlg.exec():
            sv = synthetic_survey(dlg.x0.value(), dlg.x1.value(), dlg.y0.value(), dlg.y1.value(), dlg.nx.value(),
                                  dlg.ny.value(), dlg.el.value())
            self._new_project(sv)

    def open_project(self):
        p, _ = QFileDialog.getOpenFileName(self, "3-D project", "", "PotensoftPy 3-D project (*.pspy3d *.p3d)")
        if not p:
            return
        try:
            self.take_project(PJ.Project3D.load(p))
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, f"Cannot open: {e}")

    def save_project(self, ask=False):
        if self.project is None:
            return
        p = self.project.path
        if ask or not p:
            from ...io.datafile import PROJECT3D_EXT
            if p and p.lower().endswith(".p3d"):
                p = p[:-4] + PROJECT3D_EXT
            p, _ = QFileDialog.getSaveFileName(self, "Save 3-D project", p or "project" + PROJECT3D_EXT,
                                               "PotensoftPy 3-D project (*.pspy3d)")
            if not p:
                return
        self.project.save(p)
        self._status(f"Saved {p}")

    def import_2d(self):
        if not self._need(data=False):
            return
        p, _ = QFileDialog.getOpenFileName(self, "2-D project", "", "PotensoftPy 2-D project (*.pspy2d *.p2d)")
        if not p:
            return
        from ...model2d.project import Project2D
        try:
            p2 = Project2D.load(p)
            self._push_undo()
            n = PJ.from_line_models(self.model, p2.survey, p2.models, self.kind)
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, str(e))
            return
        self.redraw()
        self.result_box.setPlainText(f"{n} cells set from {len(p2.models)} line models (interpolated between lines, "
                                     "layer by layer at the layer's depth below the surface). Use it as the start or "
                                     "reference model.")

    def export_xyzv(self):
        if self.model is None:
            return
        p, _ = QFileDialog.getSaveFileName(self, "Model cells", f"model3d_{self.kind}.csv", "CSV (*.csv)")
        if p:
            PJ.write_xyzv(p, self.model, self.kind, self.core_only.isChecked())
            self._status(f"Saved {p}")

    def export_vtk(self):
        if self.model is None:
            return
        p, _ = QFileDialog.getSaveFileName(self, "VTK", "model3d.vtk", "VTK (*.vtk)")
        if p:
            PJ.write_vtk(p, self.model, core_only=self.core_only.isChecked())
            self._status(f"Saved {p}")

    def export_slices(self):
        if self.model is None:
            return
        m = self.model.mesh
        top = float(np.nanmax(m.surface))
        txt, ok = QInputDialog.getText(self, APP_NAME, "Elevations of the slices (m a.s.l., comma separated):",
                                       text=", ".join(f"{top - d:.0f}" for d in m.depths[1:-1:max(m.nl // 4, 1)]))
        if not ok:
            return
        try:
            levels = [float(t) for t in txt.replace(";", ",").split(",") if t.strip()]
        except ValueError:
            QMessageBox.warning(self, APP_NAME, "Give numbers separated by commas.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Folder for the grids")
        if not folder:
            return
        paths = PJ.write_surfer_slices(folder, self.model, self.kind, levels)
        self.resultsReady.emit(paths)
        self._status(f"Wrote {len(paths)} grids to {folder}")

    def export_xlsx(self):
        if self.model is None:
            return
        p, _ = QFileDialog.getSaveFileName(self, "Excel workbook", "model3d.xlsx", "Excel (*.xlsx)")
        if p:
            PJ.write_xlsx(p, {"data": PJ.data_table(self.survey, self.model),
                              "cells": PJ.cell_table(self.model, self.kind, core_only=True)})
            self._status(f"Saved {p}")

    def save_data(self):
        if self.project is None:
            return
        p, _ = QFileDialog.getSaveFileName(self, "PotensoftPy data file", "data.pspyd", "PotensoftPy data (*.pspyd)")
        if p:
            PJ.export_data(p, self.survey, self.model)
            self._status(f"Saved the data (observed and calculated) to {p}")

    def save_picture(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save picture", "model3d.png", "PNG (*.png)")
        if not p:
            return
        base, ext = os.path.splitext(p)
        self.data_canvas.figure.savefig(base + "_data" + ext, dpi=200)
        self.section_canvas.figure.savefig(base + "_slice" + ext, dpi=200)

    # ================================================================== options
    def observation_settings(self):
        if not self._need(data=False):
            return
        if DG.ObservationDialog3D(self.survey, self).exec():
            self.redraw()

    def mesh_constructor(self):
        if not self._need(data=False):
            return
        n = max(len(self.survey), 1)
        dlg = DG.MeshDialog3D(self.survey, self.model.mesh.settings, n, self)
        if not dlg.exec():
            return
        from ...model3d.mesh import build_mesh3d
        try:
            mesh = build_mesh3d(self.survey, dlg.settings())
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, str(e))
            return
        if dlg.keep.isChecked():
            self.model.remesh(mesh)
        else:
            self.project.model = Model3D.new(mesh)
        self.undo_stack = []
        self.selection = None
        self._orient_changed()
        self.result_box.setPlainText(mesh.describe())

    def grouping_table(self):
        if self.model is None:
            return
        dlg = DG.GroupingDialog(self.model.mesh.nl, self.settings.group_table, self)
        if dlg.exec():
            self.settings.group_table = dlg.table()
            self._status(f"Grouping table: {'set for ' + str(len(dlg.table())) + ' layers' if dlg.table() else 'off'}")

    def cell_summary(self):
        if self.model is None:
            return
        dlg = DG2.CellSummaryDialog(self.model.mesh, self.model.props[self.kind].values, self)
        if dlg.exec():
            self._push_undo()
            mode, labels, vals = dlg.result()
            if mode == "blocks":
                self.model.labels = labels
                self.result_box.setPlainText(f"{labels.max() + 1} blocks. Choose the Blocks algorithm to fit one "
                                             "value per block.")
            self.model.props[self.kind].values = vals
            self.redraw()

    def body(self):
        if not self._need(data=False):
            return
        dlg = DG.BodyDialog(self.survey, self.kind, self)
        if dlg.exec():
            self._push_undo()
            n = add_body(self.model, self.kind, dlg.val.value(), dlg.e0.value(), dlg.e1.value(), dlg.n0.value(),
                         dlg.n1.value(), dlg.top.value(), dlg.bot.value())
            self._status(f"{n} cells set")
            self.redraw()

    # ================================================================== operations
    def _apply_values(self, new, label):
        if not self._need():
            return
        self.survey.set_values(self.kind, new, f"{self.kind}: {label}")
        self._status(label)
        self.redraw()

    def op_bouguer(self):
        if self.kind != "grav":
            QMessageBox.information(self, APP_NAME, "This operation applies to gravity data.")
            return
        rho, ok = QInputDialog.getDouble(self, APP_NAME, "Intermediate layer density (kg/m3):", 2670.0, 0.0, 5000.0, 1)
        if ok:
            self._apply_values(PR.bouguer_free_air(self.survey, rho), f"Bouguer and free air, {rho:g} kg/m3")

    def op_incident(self):
        if self.kind != "mag":
            QMessageBox.information(self, APP_NAME, "This operation applies to magnetic data.")
            return
        self._apply_values(PR.subtract_incident(self.survey), f"normal field {self.survey.obs.field_nT:g} nT subtracted")

    def op_value(self):
        if not self._need():
            return
        val, ok = QInputDialog.getDouble(self, APP_NAME, "Value to subtract:", float(np.nanmedian(self._d())), -1e9,
                                         1e9, 4)
        if ok:
            self._apply_values(self._d() - val, f"{val:g} subtracted")

    def op_smooth(self):
        if not self._need():
            return
        r, ok = QInputDialog.getDouble(self, APP_NAME, "Smoothing radius R (m), from the original data:",
                                       2 * self.survey.spacing, 0.001, 1e8, 2)
        if ok:
            orig = self.survey.original.get(self.kind, self._d())
            self._apply_values(PR.local_quadratic(self.survey.x, self.survey.y, orig, r),
                               f"smoothed (local quadratic, R = {r:g} m)")

    def op_calc_to_obs(self):
        if self.model is not None:
            self._apply_values(self._calc(), "calculated values copied to measured")

    def op_original(self):
        if self.project is not None:
            self.survey.restore(self.kind)
            self.redraw()

    # ================================================================== modelling
    def clear_model(self):
        if self.model is None:
            return
        self._push_undo()
        p = self.model.props[self.kind]
        p.values[~p.fixed] = 0.0
        self.redraw()

    def free_all(self):
        if self.model is None:
            return
        self._push_undo()
        self.model.props[self.kind].fixed[:] = False
        self.draw_section()

    def buffer_save(self):
        if self.model is None:
            return
        st = self.settings
        name, ok = QInputDialog.getText(self, APP_NAME, "Name of the buffered model:",
                                        text=f"{METHODS[st.method].split(' (')[0]}, {st.lower:g} to {st.upper:g}")
        if ok:
            self.model.push_buffer(name, self.kind)

    def buffer_open(self):
        if self.model is not None:
            w = VW.BufferWindow3D(self.survey, self.model, self)
            w.restored.connect(self.redraw)
            w.show()

    # ================================================================== computation
    def do_forward(self):
        self.redraw()

    def stop(self):
        self.cancel_flag.set()
        self._status("Stopping after the current step...")

    def _failed(self, msg):
        self.busy = False
        QMessageBox.warning(self, APP_NAME, msg)
        self._status("Failed")

    def run_inversion(self):
        if not self._need():
            return
        sv, model, kind = self.survey, self.model, self.kind
        mb = model.mesh.memory_mb(len(sv))
        if mb > 1500 and QMessageBox.question(
                self, APP_NAME, f"The sensitivity matrix needs {mb:.0f} MB and the inversion several times that. "
                                "Continue? (Coarser cells, fewer layers or decimated data make it smaller.)"
        ) != QMessageBox.Yes:
            return
        self._push_undo()
        st = copy.deepcopy(self.settings)
        self.busy = True
        self.cancel_flag.clear()
        self._status("Computing the sensitivities and inverting...")
        prog = self.progress

        def job():
            return invert(sv, model, st, progress=lambda i, n, h: prog.step.emit(
                f"iteration {i}/{n}: RMS {h['rms']:.4g} {DATA_UNIT[kind]}"), cancelled=self.cancel_flag.is_set)
        run_async(job, self._done, self._failed)

    def _done(self, res):
        self.busy = False
        self.last_result[res.kind] = res
        self.result_box.setPlainText(self._result_text(res))
        self.redraw()
        self._status("Done")

    def _result_text(self, res):
        s = res.stats
        unit = DATA_UNIT[res.kind]
        lines = [f"{METHODS[res.settings['method']]}, {res.settings['norm']}, {len(res.history)} iteration(s), "
                 f"{res.seconds:.1f} s",
                 f"Misfit: RMS {s.get('rms', float('nan')):.4g} {unit}; largest {s.get('max_abs', float('nan')):.4g} "
                 f"{unit} at station {s.get('max_at_station', '')} (line {s.get('max_at_line', '')})",
                 f"Normalised misfit {s.get('chi', float('nan')):.3g} (target {res.settings['target_chi']:g}); "
                 f"{s.get('within_uncertainty_percent', float('nan')):.0f} % of stations within their uncertainty",
                 f"Trade-off lambda {res.lam:.4g} (smoothing factor {res.mu:.4g}); DC {res.dc:.4g} {unit}"]
        sat = s.get("saturation", {})
        lines.append(f"Cells at a limit: {sat.get('n_at_limit', 0)} of {sat.get('n_free', 0)} "
                     f"({sat.get('share_percent', 0):.1f} %)"
                     + (f", {sat['depth_range'][0]:.0f} to {sat['depth_range'][1]:.0f} m below the surface"
                        if sat.get("n_at_limit") else ""))
        lines += ["", *res.messages]
        return "\n".join(lines)

    def feasible_limit(self):
        if not self._need():
            return
        sv, model, kind = self.survey, self.model, self.kind
        tol = self.settings.sigma0() * self.settings.target_chi
        self.busy = True
        self._status("Computing the smallest feasible limit...")

        def done(b):
            self.busy = False
            self.result_box.appendPlainText(
                f"\nSmallest feasible symmetric limit on this mesh for an RMS misfit of {tol:.3g} {DATA_UNIT[kind]}: "
                f"{b:.4g} {PROPERTY[kind][1]} (Parker, 1974; the DC shift removed). Limits below it cannot fit the "
                "data.")
            self._status("Done")
        run_async(lambda: smallest_bound(sv, model, kind, tol), done, self._failed)

    def view_iterations(self):
        res = self.last_result.get(self.kind)
        if res is None:
            QMessageBox.information(self, APP_NAME, "Invert first.")
            return
        dlg = DG2.IterationsDialog(res.history, DATA_UNIT[self.kind], self)

        def restore(i):
            self._push_undo()
            self.model.props[self.kind].values = res.history[i]["model"].copy()
            self.redraw()
        dlg.restore.connect(restore)
        dlg.show()

    def show_methods(self):
        res = self.last_result.get(self.kind)
        if res is None:
            QMessageBox.information(self, APP_NAME, "Invert first.")
            return
        txt = PJ.methods_paragraph(self.survey, self.model, res)
        QGuiApplication.clipboard().setText(txt)
        QMessageBox.information(self, APP_NAME, txt + "\n\n(Copied to the clipboard.)")

    # ================================================================== views
    def show_3d(self):
        if self.model is None:
            return
        m = self.model.mesh
        k = self.index if self.orient == "XY" else m.nl // 3
        iy = self.index if self.orient == "XZ" else m.ny // 2
        ix = self.index if self.orient == "YZ" else m.nx // 2
        VW.View3DWindow(self.survey, self.model, self.kind, self, (k, iy, ix)).show()

    def show_layer(self):
        if not self._need():
            return
        w = VW.EquivalentLayerWindow(self.survey, self.kind, self)

        def applied(kind, values, label):
            self.survey.set_values(kind, values, f"{kind}: {label}")
            self.redraw()
            self._status(label)
        w.applied.connect(applied)
        w.show()

    def show_euler(self):
        if not self._need():
            return
        w = VW.Euler3DWindow(self.survey, self.kind, 1.5 * float(self.model.mesh.depths[-1]), self)

        def overlay(sol):
            self.euler = sol
            self.draw_section()
        w.solutionsReady.connect(overlay)
        w.show()
