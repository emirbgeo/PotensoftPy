"""Dialogs of the 2-D modelling window: import, observation settings, mesh constructor, data editor,
survey lines, cell summarisation, layered media, polygon properties, buffer and iterations."""
from __future__ import annotations

import copy
import os

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QListWidget, QMessageBox, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from ... import APP_NAME
from ...gravred.fielddata import sheet_names
from ...model2d import data as DA
from ...model2d.mesh import MeshSettings, build_mesh, factor_for_base, layer_depths
from ...model2d.model import DATA_UNIT
from ..widgets.common import muted, run_async
from ..widgets.mapview import MplCanvas


def dspin(value=0.0, lo=-1e12, hi=1e12, dec=3, suffix="", step=None):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setValue(value)
    s.setKeyboardTracking(False)
    if suffix:
        s.setSuffix(suffix)
    if step:
        s.setSingleStep(step)
    return s


def ispin(value=0, lo=0, hi=100000):
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(int(value))
    s.setKeyboardTracking(False)
    return s


def buttons(dlg, ok="OK"):
    bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    bb.button(QDialogButtonBox.Ok).setText(ok)
    bb.accepted.connect(dlg.accept)
    bb.rejected.connect(dlg.reject)
    return bb


# ============================================================================ import
class ImportTableDialog(QDialog):
    """Import data from a text or Excel table; each column gets a role."""

    def __init__(self, parent=None, path=None, module=None, areal: bool = False):
        super().__init__(parent)
        self.mod = module or DA
        self.areal = areal
        self.setWindowTitle(f"Import {'areal' if areal else 'profile'} data  ·  {APP_NAME}")
        self.resize(1000, 640)
        self.survey = None
        self.header, self.rows = [], []
        v = QVBoxLayout(self)
        if areal:
            v.addWidget(muted("Any text (comma, semicolon, tab or space separated) or Excel table with a header row. "
                              "Give each column its role. X and Y are needed; a line number column is kept for "
                              "profile plots. Longitude and latitude are converted to UTM."))
        else:
            v.addWidget(muted("Any text (comma, semicolon, tab or space separated) or Excel table with a header row. "
                              "Give each column its role; a line number column splits the stations into lines. "
                              "Longitude and latitude are converted to UTM. Stations are projected on a straight line "
                              "fitted through each line (redraw lines later with Options, Set survey lines)."))
        row = QHBoxLayout()
        self.file = QLineEdit(path or "")
        b = QPushButton("Open...")
        b.clicked.connect(self.browse)
        self.sheet = QComboBox()
        self.sheet.currentIndexChanged.connect(lambda _: self.load())
        self.hrow = ispin(0, 0, 1000)
        self.hrow.setSpecialValueText("auto")
        self.hrow.valueChanged.connect(lambda _: self.load())
        row.addWidget(QLabel("File:")); row.addWidget(self.file, 1); row.addWidget(b)
        row.addWidget(QLabel("Sheet:")); row.addWidget(self.sheet)
        row.addWidget(QLabel("Header row:")); row.addWidget(self.hrow)
        v.addLayout(row)
        mid = QHBoxLayout()
        g = QGroupBox("Column roles")
        f = QFormLayout(g)
        self.role = {}
        for r in self.mod.ROLES:
            c = QComboBox()
            self.role[r] = c
            f.addRow(self.mod.ROLE_LABELS[r] + ":", c)
        self.from_station = QCheckBox("Line names from station names when there is no line column (L3-P12 is line L3)")
        self.from_station.setChecked(True)
        if not areal:
            f.addRow(self.from_station)
        mid.addWidget(g)
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        mid.addWidget(self.table, 1)
        v.addLayout(mid, 1)
        self.msg = muted("")
        v.addWidget(self.msg)
        v.addWidget(buttons(self, "Import"))
        if path:
            self._set_file(path)

    def browse(self):
        p, _ = QFileDialog.getOpenFileName(self, "Profile data", "", "Tables (*.csv *.txt *.dat *.xyz *.xlsx *.xlsm);;All files (*)")
        if p:
            self._set_file(p)

    def _set_file(self, p):
        self.file.setText(p)
        self.sheet.blockSignals(True)
        self.sheet.clear()
        for s in sheet_names(p):
            self.sheet.addItem(s)
        self.sheet.setEnabled(self.sheet.count() > 0)
        self.sheet.blockSignals(False)
        self.load()

    def load(self):
        p = self.file.text()
        if not p or not os.path.exists(p):
            return
        try:
            hr = None if self.hrow.value() == 0 else self.hrow.value() - 1
            self.header, self.rows = self.mod.read_table_rows(p, self.sheet.currentText() or None, hr)
        except Exception as e:
            self.msg.setText(f"Cannot read: {e}")
            return
        guess = self.mod.guess_roles(self.header)
        for r, c in self.role.items():
            c.blockSignals(True)
            c.clear()
            c.addItem("(none)", None)
            for i, h in enumerate(self.header):
                c.addItem(f"{i + 1}: {h}", i)
            if r in guess:
                c.setCurrentIndex(guess[r] + 1)
            c.blockSignals(False)
        n = min(len(self.rows), 30)
        self.table.setColumnCount(len(self.header))
        self.table.setRowCount(n)
        self.table.setHorizontalHeaderLabels([str(h) for h in self.header])
        for i in range(n):
            for j, val in enumerate(self.rows[i][:len(self.header)]):
                self.table.setItem(i, j, QTableWidgetItem("" if val is None else str(val)))
        self.msg.setText(f"{len(self.rows)} data rows")

    def roles(self):
        return {r: c.currentData() for r, c in self.role.items() if c.currentData() is not None}

    def accept(self):
        try:
            if self.areal:
                self.survey = self.mod.survey3d_from_rows(self.header, self.rows, self.roles(),
                                                          source=os.path.basename(self.file.text()))
            else:
                self.survey = DA.survey_from_rows(self.header, self.rows, self.roles(),
                                                  line_from_station=self.from_station.isChecked(),
                                                  source=os.path.basename(self.file.text()))
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, str(e))
            return
        super().accept()


# ============================================================================ observation settings
class ObservationDialog(QDialog):
    def __init__(self, line, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Observation settings, line {line.name}  ·  {APP_NAME}")
        o = line.obs
        v = QVBoxLayout(self)
        g = QGroupBox("Magnetic survey")
        f = QFormLayout(g)
        self.F = dspin(o.field_nT, 0, 1e6, 1, " nT")
        self.I = dspin(o.inclination, -90, 90, 2, " deg")
        self.D = dspin(o.declination, -360, 360, 2, " deg")
        self.az_auto = QCheckBox("from the line geometry")
        self.az_auto.setChecked(o.azimuth is None)
        self.az = dspin(line.azimuth, -360, 360, 2, " deg")
        self.az.setEnabled(o.azimuth is not None)
        self.az_auto.toggled.connect(lambda on: self.az.setEnabled(not on))
        self.mh = dspin(o.mag_sensor_height, -1e4, 1e5, 2, " m")
        self.mt = QComboBox(); self.mt.addItem("T, total field anomaly (nT)", "T"); self.mt.addItem("Vertical gradient of T (nT/m)", "dz")
        self.mt.setCurrentIndex(0 if o.mag_type == "T" else 1)
        self.mb = dspin(o.mag_gradient_base, 1e-3, 1e4, 3, " m")
        f.addRow("Normal field T0:", self.F); f.addRow("Inclination (down positive):", self.I)
        f.addRow("Declination (clockwise from north):", self.D)
        r = QHBoxLayout(); r.addWidget(self.az); r.addWidget(self.az_auto)
        f.addRow("Profile azimuth:", r)
        f.addRow("Sensor height above the relief:", self.mh); f.addRow("Data type:", self.mt)
        f.addRow("Gradient base:", self.mb)
        v.addWidget(g)
        g2 = QGroupBox("Gravity survey")
        f2 = QFormLayout(g2)
        self.gh = dspin(o.grav_sensor_height, -1e4, 1e5, 3, " m")
        self.gt = QComboBox(); self.gt.addItem("gz (mGal)", "gz"); self.gt.addItem("Vertical gradient of gz (mGal/m)", "dz")
        self.gt.setCurrentIndex(0 if o.grav_type == "gz" else 1)
        self.gb = dspin(o.grav_gradient_base, 1e-3, 1e4, 3, " m")
        self.dcg = dspin(o.dc_grav, -1e7, 1e7, 4, " mGal")
        self.dcm = dspin(o.dc_mag, -1e7, 1e7, 3, " nT")
        f2.addRow("Sensor height above the relief:", self.gh); f2.addRow("Data type:", self.gt)
        f2.addRow("Gradient base:", self.gb)
        f2.addRow("DC shift (gravity):", self.dcg); f2.addRow("DC shift (magnetic):", self.dcm)
        v.addWidget(g2)
        v.addWidget(muted("Vertical gradients are the field at the lower sensor minus the field at the upper "
                          "sensor, divided by the base (z down)."))
        self.all_lines = QCheckBox("Apply to every line (DC shifts stay per line)")
        v.addWidget(self.all_lines)
        v.addWidget(buttons(self))

    def apply_to(self, line, include_dc=True):
        o = line.obs
        o.field_nT, o.inclination, o.declination = self.F.value(), self.I.value(), self.D.value()
        o.azimuth = None if self.az_auto.isChecked() else self.az.value()
        o.mag_sensor_height, o.mag_type, o.mag_gradient_base = self.mh.value(), self.mt.currentData(), self.mb.value()
        o.grav_sensor_height, o.grav_type, o.grav_gradient_base = self.gh.value(), self.gt.currentData(), self.gb.value()
        if include_dc:
            o.dc_grav, o.dc_mag = self.dcg.value(), self.dcm.value()


# ============================================================================ mesh constructor
class MeshDialog(QDialog):
    def __init__(self, line, settings: MeshSettings, parent=None, project=None, kind="grav"):
        super().__init__(parent)
        self.setWindowTitle(f"Mesh constructor, line {line.name}  ·  {APP_NAME}")
        self.line = line
        self.project = project
        self.kind = kind
        s = copy.deepcopy(settings)
        v = QVBoxLayout(self)
        g = QGroupBox("X nodes (along the line)")
        f = QFormLayout(g)
        self.xmode = QComboBox(); self.xmode.addItem("At the stations (In points)", "in_points"); self.xmode.addItem("Uniform", "uniform")
        self.xmode.setCurrentIndex(0 if s.x_mode == "in_points" else 1)
        self.sub = ispin(s.subdivisions, 1, 20)
        self.nx = ispin(s.n_x_nodes, 3, 5000)
        self.xmin = dspin(s.x_min if s.x_min is not None else float(line.s.min()), -1e9, 1e9, 1, " m")
        self.xmax = dspin(s.x_max if s.x_max is not None else float(line.s.max()), -1e9, 1e9, 1, " m")
        self.pad = ispin(s.pad_cells, 0, 200)
        self.padf = dspin(s.pad_factor, 1.0, 3.0, 3)
        f.addRow("Nodes:", self.xmode); f.addRow("Cells between stations:", self.sub)
        f.addRow("Uniform nodes number:", self.nx); f.addRow("Minimum:", self.xmin); f.addRow("Maximum:", self.xmax)
        f.addRow("Padding columns each side:", self.pad); f.addRow("Padding growth factor:", self.padf)
        self.inf = QCheckBox("Infinite borders: lengthen the outer columns by")
        self.inf.setChecked(s.infinite_borders)
        self.ext = dspin(s.edge_extension / 1000, 0, 1e5, 1, " km")
        r = QHBoxLayout(); r.addWidget(self.inf); r.addWidget(self.ext)
        f.addRow(r)
        v.addWidget(g)
        g2 = QGroupBox("Z nodes (layers)")
        f2 = QFormLayout(g2)
        self.sh = dspin(s.start_h or 0.5 * line.spacing, 0.01, 1e6, 2, " m")
        self.fac = dspin(s.factor, 1.0, 3.0, 4, step=0.01)
        self.nl = ispin(s.n_layers, 1, 200)
        self.base = dspin(layer_depths(self.sh.value(), self.fac.value(), self.nl.value())[-1], 1, 1e7, 1, " m")
        self.topo = QCheckBox("Cells follow the topography (station elevations)")
        self.topo.setChecked(s.use_topography)
        self.tc = dspin(s.topo_coefficient, 0, 5, 2)
        f2.addRow("First layer thickness (StartH):", self.sh); f2.addRow("Factor:", self.fac)
        f2.addRow("Number of layers:", self.nl); f2.addRow("Base depth (sets the factor):", self.base)
        f2.addRow(self.topo); f2.addRow("Topography coefficient (0 parallel, 1 flat base):", self.tc)
        v.addWidget(g2)
        for w in (self.sh, self.fac, self.nl):
            w.valueChanged.connect(self._update_base)
        self.base.editingFinished.connect(self._from_base)
        for w in (self.xmode, ):
            w.currentIndexChanged.connect(self._describe)
        for w in (self.sub, self.nx, self.pad, self.nl):
            w.valueChanged.connect(self._describe)
        for w in (self.xmin, self.xmax, self.padf, self.ext, self.sh, self.fac, self.tc):
            w.valueChanged.connect(self._describe)
        self.desc = muted("")
        self.desc.setWordWrap(True)
        v.addWidget(self.desc)
        g3 = QGroupBox("Smallest feasible limit against base depth")
        f3 = QVBoxLayout(g3)
        f3.addWidget(muted("Before choosing the mesh: the smallest symmetric limit with which some model fits the "
                           "data to the tolerance, for several base depths (Parker, 1974). A shallow base needs "
                           "larger contrasts."))
        r3 = QHBoxLayout()
        self.tol = dspin(1.0, 1e-6, 1e6, 3, f" {DATA_UNIT[kind]} RMS")
        b = QPushButton("Compute")
        b.clicked.connect(self.bound_table)
        r3.addWidget(QLabel("Tolerance:")); r3.addWidget(self.tol); r3.addWidget(b); r3.addStretch(1)
        f3.addLayout(r3)
        self.btab = QTableWidget(0, 3)
        self.btab.setHorizontalHeaderLabels(["Base (m)", "Factor", "Smallest limit"])
        self.btab.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.btab.setMaximumHeight(150)
        f3.addWidget(self.btab)
        v.addWidget(g3)
        self.all_lines = QCheckBox("Apply to every line (each line's own stations)")
        v.addWidget(self.all_lines)
        self.keep = QCheckBox("Keep the current model (moved to the new mesh)")
        self.keep.setChecked(True)
        v.addWidget(self.keep)
        v.addWidget(buttons(self, "Build mesh"))
        self._describe()

    def _update_base(self):
        self.base.blockSignals(True)
        self.base.setValue(layer_depths(self.sh.value(), self.fac.value(), self.nl.value())[-1])
        self.base.blockSignals(False)

    def _from_base(self):
        self.fac.setValue(factor_for_base(self.sh.value(), self.nl.value(), self.base.value()))

    def settings(self) -> MeshSettings:
        return MeshSettings(x_mode=self.xmode.currentData(), subdivisions=self.sub.value(), n_x_nodes=self.nx.value(),
                            x_min=self.xmin.value(), x_max=self.xmax.value(), pad_cells=self.pad.value(),
                            pad_factor=self.padf.value(), start_h=self.sh.value(), factor=self.fac.value(),
                            n_layers=self.nl.value(), topo_coefficient=self.tc.value(),
                            use_topography=self.topo.isChecked(), infinite_borders=self.inf.isChecked(),
                            edge_extension=self.ext.value() * 1000)

    def _describe(self, *_):
        try:
            self.desc.setText(build_mesh(self.line, self.settings()).describe())
        except Exception as e:
            self.desc.setText(f"Cannot build: {e}")

    def bound_table(self):
        from ...model2d.inversion import bound_versus_base
        if self.line.values(self.kind) is None:
            QMessageBox.information(self, APP_NAME, "This line has no data of the current kind.")
            return
        base = self.base.value()
        bases = [0.5 * base, base, 1.5 * base, 2.0 * base]
        st = self.settings()
        tol = self.tol.value()
        self.btab.setRowCount(0)
        self.desc.setText("Computing the smallest feasible limits...")

        def done(rows):
            self.btab.setRowCount(len(rows))
            for i, r in enumerate(rows):
                for j, v in enumerate((f"{r['base']:.0f}", f"{r['factor']:.4f}", f"{r['bound']:.4g}")):
                    self.btab.setItem(i, j, QTableWidgetItem(v))
            self._describe()
        run_async(lambda: bound_versus_base(self.line, st, self.kind, tol, bases), done,
                  lambda e: QMessageBox.warning(self, APP_NAME, e))


# ============================================================================ data editor
class DataEditorDialog(QDialog):
    COLS = [("station", "Station"), ("s", "Distance (m)"), ("x", "X"), ("y", "Y"), ("z", "Elevation (m)"),
            ("grav", "Gravity (mGal)"), ("grav_sd", "Grav. uncertainty"), ("mag", "Magnetic (nT)"),
            ("mag_sd", "Mag. uncertainty")]

    def __init__(self, line, parent=None):
        super().__init__(parent)
        self.line = line
        self.setWindowTitle(f"Data editor, line {line.name}  ·  {APP_NAME}")
        self.resize(900, 600)
        v = QVBoxLayout(self)
        v.addWidget(muted("Edit values, coordinates, elevations and uncertainties. An uncertainty of 'inf' "
                          "rejects the point; an empty uncertainty uses the default."))
        self.t = QTableWidget(len(line), len(self.COLS))
        self.t.setHorizontalHeaderLabels([c[1] for c in self.COLS])
        for i in range(len(line)):
            for j, (k, _) in enumerate(self.COLS):
                if k == "station":
                    val = line.station[i] if line.station else str(i)
                else:
                    arr = getattr(line, k)
                    val = "" if arr is None or not np.isfinite(arr[i]) and not np.isinf(arr[i]) else (
                        "inf" if np.isinf(arr[i]) else f"{arr[i]:.10g}")
                self.t.setItem(i, j, QTableWidgetItem(val))
        v.addWidget(self.t, 1)
        v.addWidget(buttons(self, "Apply"))

    def accept(self):
        ln = self.line
        n = len(ln)
        for j, (k, _) in enumerate(self.COLS):
            vals = [self.t.item(i, j).text().strip() if self.t.item(i, j) else "" for i in range(n)]
            if k == "station":
                ln.station = vals
                continue
            arr = np.array([float(v) if v not in ("",) else np.nan for v in vals])
            if k in ("grav", "mag", "grav_sd", "mag_sd") and not np.isfinite(arr).any() and not np.isinf(arr).any():
                setattr(ln, k, None)
            else:
                setattr(ln, k, arr)
        ln.history.append("edited in the data editor")
        super().accept()


# ============================================================================ survey lines on a map
class SurveyLinesDialog(QDialog):
    """Draw lines on the map of all stations and take the stations within a band."""

    def __init__(self, survey, parent=None):
        super().__init__(parent)
        self.survey = survey
        self.setWindowTitle(f"Survey lines  ·  {APP_NAME}")
        self.resize(1150, 760)
        self.path = []
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        left.addWidget(muted("Left click adds points of a new line on the map, right click ends it. Stations of "
                             "every line within the band are projected on the new line."))
        self.list = QListWidget()
        self.list.currentRowChanged.connect(lambda _: self.draw())
        left.addWidget(self.list, 1)
        f = QFormLayout()
        self.band = dspin(max(np.median([ln.spacing for ln in survey.lines]) * 2, 1.0) if survey.lines else 100.0,
                          0.1, 1e7, 1, " m")
        self.name = QLineEdit(f"N{len(survey.lines) + 1}")
        f.addRow("Half width of the band:", self.band)
        f.addRow("Name of the new line:", self.name)
        left.addLayout(f)
        for txt, fn in (("Create line from the drawn path", self.create), ("Delete selected line", self.delete),
                        ("Refit straight path of selected line", self.refit), ("Clear drawn path", self.clear)):
            b = QPushButton(txt)
            b.clicked.connect(fn)
            left.addWidget(b)
        self.info = muted("")
        left.addWidget(self.info)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.accept)
        left.addWidget(bb)
        lw = QWidget(); lw.setLayout(left); lw.setMaximumWidth(340)
        root.addWidget(lw)
        self.canvas = MplCanvas(self, (8, 7))
        root.addWidget(self.canvas, 1)
        self.canvas.mpl_connect("button_press_event", self.click)
        self.refresh()

    def refresh(self):
        self.list.clear()
        for ln in self.survey.lines:
            self.list.addItem(ln.describe())
        self.draw()

    def draw(self):
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        for i, ln in enumerate(self.survey.lines):
            v = ln.grav if ln.grav is not None else ln.mag
            ax.scatter(ln.x, ln.y, c=v, s=14, cmap="viridis")
            p = ln.path
            sel = i == self.list.currentRow()
            ax.plot(p[:, 0], p[:, 1], "-", color="crimson" if sel else "0.3", lw=2 if sel else 1)
            ax.annotate(ln.name, p[0], fontsize=8)
        if self.path:
            P = np.array(self.path)
            ax.plot(P[:, 0], P[:, 1], "o-", color="tab:orange")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
        self.canvas.draw_idle()

    def click(self, ev):
        if ev.inaxes is None or ev.xdata is None:
            return
        if ev.button == 1:
            self.path.append((ev.xdata, ev.ydata))
        elif ev.button == 3 and len(self.path) >= 2:
            self.info.setText(f"Path with {len(self.path)} points ready: press 'Create line from the drawn path'.")
        self.draw()

    def clear(self):
        self.path = []
        self.draw()

    def create(self):
        if len(self.path) < 2:
            QMessageBox.information(self, APP_NAME, "Draw a path with at least two points first.")
            return
        try:
            ln = DA.line_from_points(self.name.text() or f"N{len(self.survey.lines) + 1}", self.survey,
                                     np.array(self.path), self.band.value())
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, str(e))
            return
        self.survey.lines.append(ln)
        self.path = []
        self.name.setText(f"N{len(self.survey.lines) + 1}")
        self.info.setText(ln.describe())
        self.refresh()

    def delete(self):
        i = self.list.currentRow()
        if i < 0:
            return
        self.survey.lines.pop(i)
        self.refresh()

    def refit(self):
        i = self.list.currentRow()
        if i < 0:
            return
        ln = self.survey.lines[i]
        ln.s = None
        DA.finish_line(ln)
        self.refresh()


# ============================================================================ cell summarisation
class CellSummaryDialog(QDialog):
    def __init__(self, mesh, values, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Cell summarisation  ·  {APP_NAME}")
        self.mesh, self.values = mesh, values
        v = QVBoxLayout(self)
        v.addWidget(muted("Blocks: neighbouring cells within the contrast join one block (for the Blocks "
                          "inversion). Smooth: cells are averaged with their neighbours."))
        f = QFormLayout()
        self.mode = QComboBox(); self.mode.addItem("Blocks", "blocks"); self.mode.addItem("Smooth", "smooth")
        span = float(np.ptp(values)) if np.ptp(values) > 0 else 1.0
        self.contrast = dspin(0.05 * span, 0, 1e6, 5)
        self.start = ispin(0, 0, mesh.nl - 1)
        self.factor = dspin(0.5, 0, 10, 3)
        self.end = ispin(mesh.nl - 1, 0, mesh.nl - 1)
        self.passes = ispin(1, 1, 50)
        f.addRow("Mode:", self.mode); f.addRow("Contrast factor:", self.contrast); f.addRow("Start layer:", self.start)
        f.addRow("Smooth factor:", self.factor); f.addRow("End layer:", self.end); f.addRow("Passes:", self.passes)
        v.addLayout(f)
        self.info = muted("")
        v.addWidget(self.info)
        v.addWidget(buttons(self, "Apply"))

    def result(self):
        from ...model2d import cellsum as CS
        if self.mode.currentData() == "blocks":
            lab = CS.blocks(self.mesh, self.values, self.contrast.value(), self.start.value())
            return "blocks", lab, CS.block_means(self.values, lab)
        return "smooth", None, CS.smooth(self.mesh, self.values, self.factor.value(), self.end.value(), self.passes.value())


# ============================================================================ layered media
class LayeredDialog(QDialog):
    def __init__(self, parent=None, n=3):
        super().__init__(parent)
        self.setWindowTitle(f"Layered media setup  ·  {APP_NAME}")
        v = QVBoxLayout(self)
        f = QFormLayout()
        self.n = ispin(n, 1, 30)
        self.sub = ispin(15, 2, 500)
        self.follow = QCheckBox("Top follows the topography")
        self.follow.setChecked(True)
        f.addRow("Number of layers:", self.n); f.addRow("Boundary nodes:", self.sub); f.addRow(self.follow)
        v.addLayout(f)
        self.t = QTableWidget(0, 3)
        self.t.setHorizontalHeaderLabels(["Thickness (m)", "Density (g/cm3)", "Susceptibility (SI)"])
        self.t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        v.addWidget(self.t)
        self.n.valueChanged.connect(self._rows)
        self._rows()
        v.addWidget(muted("The last layer reaches the bottom border; its thickness is not used. Boundary nodes "
                          "are shared, so the 'Z nodes' polygon inversion moves the interfaces."))
        v.addWidget(buttons(self, "Build"))

    def _rows(self):
        n = self.n.value()
        old = self.t.rowCount()
        self.t.setRowCount(n)
        for i in range(old, n):
            for j, val in enumerate((500.0 * (i + 1), 0.0, 0.0)):
                self.t.setItem(i, j, QTableWidgetItem(f"{val:g}"))

    def values(self):
        rows = [[float(self.t.item(i, j).text()) for j in range(3)] for i in range(self.t.rowCount())]
        a = np.array(rows)
        return a[:, 0], a[:, 1], a[:, 2]


class PolygonDialog(QDialog):
    def __init__(self, poly, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Polygon {poly.name}  ·  {APP_NAME}")
        self.poly = poly
        f = QFormLayout(self)
        self.name = QLineEdit(poly.name)
        self.rho = dspin(poly.density, -10, 10, 4)
        self.chi = dspin(poly.susceptibility, -10, 10, 6)
        self.fixed = QCheckBox("Properties fixed in the inversion")
        self.fixed.setChecked(poly.fixed)
        self.rlo = dspin(poly.density_limits[0], -10, 10, 4)
        self.rhi = dspin(poly.density_limits[1], -10, 10, 4)
        self.clo = dspin(poly.susceptibility_limits[0], -10, 10, 6)
        self.chi_hi = dspin(poly.susceptibility_limits[1], -10, 10, 6)
        f.addRow("Name:", self.name); f.addRow("Density contrast (g/cm3):", self.rho)
        f.addRow("Susceptibility (SI):", self.chi); f.addRow(self.fixed)
        f.addRow("Density limits:", self._pair(self.rlo, self.rhi))
        f.addRow("Susceptibility limits:", self._pair(self.clo, self.chi_hi))
        self.rem = dspin(poly.remanent_Am, -1e4, 1e4, 4, " A/m")
        self.rem_i = dspin(poly.rem_inclination, -90, 90, 2, " deg")
        self.rem_d = dspin(poly.rem_declination, -360, 360, 2, " deg")
        f.addRow("Remanent magnetisation:", self.rem)
        f.addRow("Remanence inclination, declination:", self._pair(self.rem_i, self.rem_d))
        f.addRow(muted("Remanence adds to the induced field and stays fixed in the inversion."))
        f.addRow(buttons(self))

    @staticmethod
    def _pair(a, b):
        w = QWidget(); h = QHBoxLayout(w); h.setContentsMargins(0, 0, 0, 0); h.addWidget(a); h.addWidget(b)
        return w

    def accept(self):
        p = self.poly
        p.name, p.density, p.susceptibility = self.name.text(), self.rho.value(), self.chi.value()
        p.fixed = self.fixed.isChecked()
        p.density_limits = (self.rlo.value(), self.rhi.value())
        p.susceptibility_limits = (self.clo.value(), self.chi_hi.value())
        p.remanent_Am, p.rem_inclination, p.rem_declination = self.rem.value(), self.rem_i.value(), self.rem_d.value()
        super().accept()


class CellDialog(QDialog):
    """Value, limits and fixing of the selected cells."""

    def __init__(self, value, lower, upper, fixed, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Cell setup  ·  {APP_NAME}")
        f = QFormLayout(self)
        self.value = dspin(value, -1e6, 1e6, 6)
        self.lower = dspin(lower, -1e6, 1e6, 6)
        self.upper = dspin(upper, -1e6, 1e6, 6)
        self.fixed = QCheckBox("Fixed")
        self.fixed.setChecked(bool(fixed))
        self.set_value = QCheckBox("Set the value")
        self.set_value.setChecked(True)
        f.addRow(self.set_value, self.value); f.addRow("Min value:", self.lower); f.addRow("Max value:", self.upper)
        f.addRow(self.fixed)
        f.addRow(buttons(self))


class IterationsDialog(QDialog):
    restore = Signal(int)

    def __init__(self, history, unit, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Iterations  ·  {APP_NAME}")
        self.resize(560, 380)
        v = QVBoxLayout(self)
        t = QTableWidget(len(history), 5)
        t.setHorizontalHeaderLabels(["Iteration", f"RMS ({unit})", "Normalised misfit", "Trade-off", "DC"])
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        for i, h in enumerate(history):
            for j, val in enumerate((h["iteration"], h.get("rms"), h.get("chi"), h.get("lam"), h.get("dc"))):
                t.setItem(i, j, QTableWidgetItem(f"{val:.5g}" if isinstance(val, float) else str(val)))
        v.addWidget(t)
        b = QPushButton("Restore the model of the selected iteration")
        b.clicked.connect(lambda: self.restore.emit(t.currentRow()) if t.currentRow() >= 0 else None)
        v.addWidget(b)
        self.table = t
