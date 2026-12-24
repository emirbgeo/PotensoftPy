"""3-D Gravity / Magnetic Modeling with right rectangular prisms
(gravity_modeling.m, magnetic_modeling.m, write_mod.m, plan.m, voxel_view.m,
projection_view.m).

Prisms are edited in a table or drawn as rectangles on the plan view; the
anomaly is recomputed live.  Models are saved as .pmod (JSON, keeps all
physical properties) or .mod (Potensoft geometry format).
"""
from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMessageBox, QPushButton,
                               QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from ... import APP_NAME
from ...core.prism import COMPONENT_INFO, Prism, PrismModel, model_grids
from ..state import OUTPUT_FORMATS
from ..widgets.common import debounce, muted, run_async
from ..widgets.mapview import MapView, MplCanvas

COLS = [("name", "Name"), ("east", "East (centre)"), ("north", "North (centre)"), ("size_east", "Size E"),
        ("size_north", "Size N"), ("top", "Top depth"), ("bottom", "Bottom depth"), ("density", "Density (g/cm3)"),
        ("magnetization", "Magn. (A/m)"), ("mag_inc", "Magn. inc"), ("mag_dec", "Magn. dec"), ("rotation", "Rotation")]


class ModelingDialog(QDialog):
    resultsReady = Signal(list)

    def __init__(self, state, magnetic=False, model: PrismModel = None, parent=None, theme="light"):
        super().__init__(parent)
        self.state = state
        self.magnetic = magnetic
        self.theme = theme
        self.result = {}
        self.setWindowTitle(("3-D Magnetic Modeling" if magnetic else "3-D Gravity Modeling") + f"  ·  {APP_NAME}")
        self.resize(1360, 820)
        self.model = model or PrismModel(prisms=[Prism(5.0, 5.0, 2.0, 3.0, 0.5, 2.0, density=0.3, magnetization=1.0,
                                                       mag_inc=55, mag_dec=4, name="P1")],
                                         xmin=0, xmax=10, ymin=0, ymax=10, nx=51, ny=51)
        self.timer = debounce(self, 350, self.compute)
        root = QHBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        root.addWidget(split)
        left = QWidget()
        lv = QVBoxLayout(left)
        t = QLabel(self.windowTitle().split("  ·")[0]); t.setObjectName("Title"); lv.addWidget(t)
        lv.addWidget(muted("Prism model (Mendonça and Meguid formulas, as in Potensoft).  Depths positive down.  "
                           "Length unit km: gravity in mGal, gradients in Eötvös; magnetics in nT."))
        ob = QGroupBox("Observation grid")
        of = QFormLayout(ob)
        self.w = {}

        def dbl(v, lo=-1e9, hi=1e9, dec=4):
            s = QDoubleSpinBox(); s.setRange(lo, hi); s.setDecimals(dec); s.setValue(v); s.setKeyboardTracking(False)
            s.valueChanged.connect(self._settings_changed)
            return s
        m = self.model
        self.w["xmin"] = dbl(m.xmin); self.w["xmax"] = dbl(m.xmax)
        self.w["ymin"] = dbl(m.ymin); self.w["ymax"] = dbl(m.ymax)
        self.w["nx"] = QSpinBox(); self.w["nx"].setRange(2, 2000); self.w["nx"].setValue(m.nx)
        self.w["ny"] = QSpinBox(); self.w["ny"].setRange(2, 2000); self.w["ny"].setValue(m.ny)
        for k in ("nx", "ny"):
            self.w[k].valueChanged.connect(self._settings_changed)
        self.w["height"] = dbl(m.height, -1e6, 1e6)
        self.unit = QComboBox(); self.unit.addItem("km", "km"); self.unit.addItem("m", "m")
        self.unit.setCurrentIndex(0 if m.length_unit == "km" else 1)
        self.unit.currentIndexChanged.connect(self._settings_changed)
        of.addRow("Easting from:", self.w["xmin"]); of.addRow("Easting to:", self.w["xmax"])
        of.addRow("Stations along easting:", self.w["nx"])
        of.addRow("Northing from:", self.w["ymin"]); of.addRow("Northing to:", self.w["ymax"])
        of.addRow("Stations along northing:", self.w["ny"])
        of.addRow("Observation height:", self.w["height"])
        of.addRow("Length unit:", self.unit)
        if magnetic:
            self.w["field_inc"] = dbl(m.field_inc, -90, 90, 2)
            self.w["field_dec"] = dbl(m.field_dec, -360, 360, 2)
            of.addRow("Geomagnetic inclination:", self.w["field_inc"])
            of.addRow("Geomagnetic declination:", self.w["field_dec"])
        lv.addWidget(ob)
        pb = QGroupBox("Prisms")
        pl = QVBoxLayout(pb)
        cols = [c for c in COLS if not (magnetic and c[0] == "density") and not (not magnetic and c[0] in ("magnetization", "mag_inc", "mag_dec"))]
        self.cols = cols
        self.table = QTableWidget(0, len(cols))
        self.table.setHorizontalHeaderLabels([c[1] for c in cols])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.itemChanged.connect(self._table_changed)
        pl.addWidget(self.table)
        row = QHBoxLayout()
        for txt, fn in (("Add prism", self.add_prism), ("Remove selected", self.remove_prism),
                        ("Draw on plan view", self.start_draw)):
            b = QPushButton(txt); b.clicked.connect(fn); row.addWidget(b)
        row.addStretch(1)
        pl.addLayout(row)
        lv.addWidget(pb, 1)
        outb = QGroupBox("Output")
        ofl = QFormLayout(outb)
        self.comp_checks = {}
        comps = ("tt", "tx", "ty", "tz") if magnetic else ("gz", "gzx", "gzy", "gzz")
        crow = QHBoxLayout()
        for c in comps:
            cb = QCheckBox(c)
            cb.setToolTip(COMPONENT_INFO[c][0])
            cb.setChecked(c in ("tt", "gz"))
            self.comp_checks[c] = cb
            crow.addWidget(cb)
        cw = QWidget(); cw.setLayout(crow); crow.setContentsMargins(0, 0, 0, 0)
        ofl.addRow("Components:", cw)
        self.fmt = QComboBox()
        for k, l, e in OUTPUT_FORMATS:
            self.fmt.addItem(l, k)
        ofl.addRow("Grid format:", self.fmt)
        self.show_comp = QComboBox()
        for c in comps:
            self.show_comp.addItem(COMPONENT_INFO[c][0], c)
        self.show_comp.currentIndexChanged.connect(self._draw_field)
        ofl.addRow("Preview component:", self.show_comp)
        lv.addWidget(outb)
        self.info = muted("")
        lv.addWidget(self.info)
        bb = QHBoxLayout()
        for txt, fn in (("Open model...", self.open_model), ("Save model...", self.save_model)):
            b = QPushButton(txt); b.clicked.connect(fn); bb.addWidget(b)
        bb.addStretch(1)
        sv = QPushButton("Save grids..."); sv.setObjectName("Primary"); sv.clicked.connect(self.save_grids)
        cl = QPushButton("Close"); cl.clicked.connect(self.close)
        bb.addWidget(cl); bb.addWidget(sv)
        lv.addLayout(bb)
        split.addWidget(left)
        self.tabs = QTabWidget()
        self.field_canvas = MplCanvas(self, figsize=(7, 6))
        self.tabs.addTab(self.field_canvas, "Computed field")
        self.plan_canvas = MplCanvas(self, figsize=(7, 6))
        self.tabs.addTab(self.plan_canvas, "Plan view (draw here)")
        self.proj_view = MapView(self.model, "model", "Depth projections", theme=theme)
        self.proj_view.set_map_type("projection")
        self.tabs.addTab(self.proj_view, "Depth projections")
        self.voxel_view = MapView(self.model, "model", "Voxel", theme=theme)
        self.voxel_view.set_map_type("voxel")
        self.tabs.addTab(self.voxel_view, "3D voxel")
        split.addWidget(self.tabs)
        split.setStretchFactor(1, 3)
        self._fill_table()
        self.compute()

    # ---------------------------------------------------------------- table
    def _fill_table(self):
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.model.prisms))
        for i, p in enumerate(self.model.prisms):
            for j, (k, _) in enumerate(self.cols):
                v = getattr(p, k)
                self.table.setItem(i, j, QTableWidgetItem(str(v) if k == "name" else f"{v:.6g}"))
        self.table.blockSignals(False)

    def _table_changed(self, item):
        i, j = item.row(), item.column()
        k = self.cols[j][0]
        p = self.model.prisms[i]
        try:
            setattr(p, k, item.text() if k == "name" else float(item.text().replace(",", ".")))
            item.setBackground(Qt.transparent)
        except ValueError:
            item.setBackground(Qt.red)
            return
        self.timer.start()

    def add_prism(self):
        m = self.model
        cx, cy = 0.5 * (m.xmin + m.xmax), 0.5 * (m.ymin + m.ymax)
        w = 0.15 * (m.xmax - m.xmin)
        h = 0.15 * (m.ymax - m.ymin)
        n = len(m.prisms) + 1
        m.prisms.append(Prism(cx, cy, w, h, 0.1 * w + 1e-3, 0.5 * w + 0.01, density=0.3, magnetization=1.0,
                              mag_inc=self.w["field_inc"].value() if self.magnetic else 90.0,
                              mag_dec=self.w["field_dec"].value() if self.magnetic else 0.0, name=f"P{n}"))
        self._fill_table()
        self.timer.start()

    def remove_prism(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            del self.model.prisms[r]
        self._fill_table()
        self.timer.start()

    # ---------------------------------------------------------------- settings
    def _settings_changed(self, *a):
        m = self.model
        for k in ("xmin", "xmax", "ymin", "ymax", "height"):
            setattr(m, k, self.w[k].value())
        m.nx, m.ny = self.w["nx"].value(), self.w["ny"].value()
        m.length_unit = self.unit.currentData()
        if self.magnetic:
            m.field_inc, m.field_dec = self.w["field_inc"].value(), self.w["field_dec"].value()
        self.timer.start()

    # ---------------------------------------------------------------- compute
    def _components(self):
        return tuple(c for c, cb in self.comp_checks.items() if cb.isChecked()) or (self.show_comp.currentData(),)

    def compute(self):
        m = self.model
        if m.xmax <= m.xmin or m.ymax <= m.ymin:
            self.info.setText("Coordinate ranges must increase.")
            return
        comps = tuple(sorted(set(self._components()) | {self.show_comp.currentData()}))

        def done(res):
            self.result = res
            self.info.setText(f"{len(m.prisms)} prism(s); {m.nx} x {m.ny} stations.")
            self._draw_field()

        def fail(e):
            self.info.setText("Error: " + e.split("\n")[0])

        run_async(lambda: model_grids(m, comps) if m.prisms else {}, done, fail)
        self._draw_plan()
        self.proj_view.redraw()
        self.voxel_view.redraw()

    def _draw_field(self, *a):
        fig = self.field_canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        c = self.show_comp.currentData()
        g = self.result.get(c)
        if g is not None:
            im = ax.imshow(g.z, origin="lower", extent=g.extent, cmap="turbo", aspect="equal")
            fig.colorbar(im, ax=ax, shrink=0.85, label=COMPONENT_INFO[c][1])
            for p in self.model.prisms:
                ex, ny_ = p.corners()
                ax.plot(ex, ny_, color="white", lw=1.2)
                ax.plot(ex, ny_, color="black", lw=0.6, ls="--")
            ax.set_title(COMPONENT_INFO[c][0])
            ax.set_xlabel("Easting"); ax.set_ylabel("Northing")
        self.field_canvas.draw_idle()

    def _draw_plan(self):
        from matplotlib.widgets import RectangleSelector
        fig = self.plan_canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        self.plan_ax = ax
        m = self.model
        palette = ["#2563EB", "#DC2626", "#16A34A", "#CA8A04", "#0891B2", "#9333EA"]
        for i, p in enumerate(m.prisms):
            ex, ny_ = p.corners()
            ax.fill(ex, ny_, color=palette[i % 6], alpha=0.35)
            ax.plot(ex, ny_, color=palette[i % 6])
            ax.text(p.east, p.north, p.name, ha="center", va="center")
        ax.set_xlim(m.xmin, m.xmax); ax.set_ylim(m.ymin, m.ymax)
        ax.set_aspect("equal")
        ax.set_xlabel("Easting"); ax.set_ylabel("Northing")
        ax.grid(True, alpha=0.3)
        ax.set_title("Plan view: press 'Draw on plan view', then drag a rectangle")
        self.selector = RectangleSelector(ax, self._drawn, useblit=False, button=[1], interactive=False)
        self.selector.set_active(getattr(self, "_drawing", False))
        self.plan_canvas.draw_idle()

    def start_draw(self):
        self._drawing = True
        self.tabs.setCurrentWidget(self.plan_canvas)
        self.selector.set_active(True)
        self.info.setText("Drag a rectangle on the plan view to add a prism.")

    def _drawn(self, e1, e2):
        x0, x1 = sorted((e1.xdata, e2.xdata))
        y0, y1 = sorted((e1.ydata, e2.ydata))
        if x1 - x0 <= 0 or y1 - y0 <= 0:
            return
        n = len(self.model.prisms) + 1
        w = max(x1 - x0, y1 - y0)
        self.model.prisms.append(Prism(0.5 * (x0 + x1), 0.5 * (y0 + y1), x1 - x0, y1 - y0, 0.1 * w + 1e-3, 0.6 * w,
                                       density=0.3, magnetization=1.0,
                                       mag_inc=self.model.field_inc, mag_dec=self.model.field_dec, name=f"P{n}"))
        self._drawing = False
        self._fill_table()
        self.compute()

    # ---------------------------------------------------------------- files
    def save_model(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save model", os.path.join(self.state.folder, "out.pmod"),
                                              "PotensoftPy model (*.pmod);;Potensoft model, geometry only (*.mod)")
        if path:
            import copy
            self.state.add_model(path, copy.deepcopy(self.model))
            self.resultsReady.emit([path])

    def open_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open model", self.state.folder, "Models (*.pmod *.mod)")
        if path:
            from ...io.projects import read_model
            self.model = read_model(path)
            m = self.model
            for k in ("xmin", "xmax", "ymin", "ymax", "height"):
                self.w[k].blockSignals(True); self.w[k].setValue(getattr(m, k)); self.w[k].blockSignals(False)
            self.w["nx"].setValue(m.nx); self.w["ny"].setValue(m.ny)
            self.proj_view.item = m
            self.voxel_view.item = m
            self._fill_table()
            self.compute()

    def save_grids(self):
        comps = self._components()
        missing = [c for c in comps if c not in self.result]
        if missing:
            self.result.update(model_grids(self.model, missing))
        folder = QFileDialog.getExistingDirectory(self, "Folder for the computed grids", self.state.folder)
        if not folder:
            return
        fmt = self.fmt.currentData()
        ext = dict((k, e) for k, _, e in OUTPUT_FORMATS)[fmt]
        paths = []
        for c in comps:
            g = self.result[c]
            path = self.state.unique_path(folder, f"{self.model.name}_{c}", ext)
            g.name = os.path.basename(path)
            self.state.save_result(g, path, fmt, add=True)
            paths.append(path)
        mpath = self.state.unique_path(folder, self.model.name, ".pmod")
        import copy
        self.state.add_model(mpath, copy.deepcopy(self.model))
        self.resultsReady.emit(paths)
        QMessageBox.information(self, APP_NAME, "Saved:\n" + "\n".join(os.path.basename(p) for p in paths + [mpath]))
