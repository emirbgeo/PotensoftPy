"""Dialogs of the 3-D modelling window: observation settings, mesh constructor, cell grouping table,
synthetic survey and the 2-D model import."""
from __future__ import annotations

import copy

import numpy as np
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView,
                               QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from ... import APP_NAME
from ...model3d.data import GRAV_TYPES, MAG_TYPES
from ...model3d.mesh import MeshSettings3D, build_mesh3d
from ..model2d.dialogs import buttons, dspin, ispin
from ..widgets.common import muted


class ObservationDialog3D(QDialog):
    """Options / Observation settings."""

    def __init__(self, survey, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Observation settings  ·  {APP_NAME}")
        self.survey = survey
        o = survey.obs
        v = QVBoxLayout(self)
        g = QGroupBox("Magnetic")
        f = QFormLayout(g)
        self.F = dspin(o.field_nT, 0, 1e6, 1, " nT")
        self.I = dspin(o.inclination, -90, 90, 3, " deg")
        self.D = dspin(o.declination, -360, 360, 3, " deg")
        self.mtype = QComboBox()
        for k, lab in MAG_TYPES.items():
            self.mtype.addItem(lab, k)
        self.mtype.setCurrentIndex(max(self.mtype.findData(o.mag_type), 0))
        self.mh = dspin(o.mag_height, -1e5, 1e5, 2, " m")
        self.mbase = dspin(o.mag_base, 1e-4, 1e4, 4, " m")
        self.dcm = dspin(o.dc_mag, -1e9, 1e9, 4, " nT")
        f.addRow("Normal field:", self.F); f.addRow("Inclination:", self.I); f.addRow("Declination:", self.D)
        f.addRow("Data type:", self.mtype); f.addRow("Sensor height:", self.mh); f.addRow("Gradient base:", self.mbase)
        f.addRow("DC shift:", self.dcm)
        v.addWidget(g)
        g = QGroupBox("Gravity")
        f = QFormLayout(g)
        self.gtype = QComboBox()
        for k, lab in GRAV_TYPES.items():
            self.gtype.addItem(lab, k)
        self.gtype.setCurrentIndex(max(self.gtype.findData(o.grav_type), 0))
        self.gh = dspin(o.grav_height, -1e5, 1e5, 2, " m")
        self.gbase = dspin(o.grav_base, 1e-4, 1e4, 4, " m")
        self.dcg = dspin(o.dc_grav, -1e9, 1e9, 4, " mGal")
        f.addRow("Data type:", self.gtype); f.addRow("Sensor height:", self.gh); f.addRow("Gradient base:", self.gbase)
        f.addRow("DC shift:", self.dcg)
        v.addWidget(g)
        self.absolute = QCheckBox("Sensor heights are absolute elevations (m a.s.l.), not heights above the ground")
        self.absolute.setChecked(o.height_mode == "absolute")
        v.addWidget(self.absolute)
        v.addWidget(muted("Per-station sensor heights imported from the data (gheight, mheight) replace these values "
                          "where given. The east and north components are along map axes, whatever the mesh angle."))
        v.addWidget(buttons(self))

    def accept(self):
        o = self.survey.obs
        o.field_nT, o.inclination, o.declination = self.F.value(), self.I.value(), self.D.value()
        o.mag_type, o.grav_type = self.mtype.currentData(), self.gtype.currentData()
        o.mag_height, o.grav_height = self.mh.value(), self.gh.value()
        o.mag_base, o.grav_base = self.mbase.value(), self.gbase.value()
        o.dc_mag, o.dc_grav = self.dcm.value(), self.dcg.value()
        o.height_mode = "absolute" if self.absolute.isChecked() else "relative"
        super().accept()


class MeshDialog3D(QDialog):
    """Mesh constructor: plan grid, padding, layers, topography."""

    def __init__(self, survey, settings: MeshSettings3D, n_data: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Mesh constructor  ·  {APP_NAME}")
        self.survey, self.n_data = survey, n_data
        s = copy.deepcopy(settings)
        v = QVBoxLayout(self)
        g = QGroupBox("Plan")
        f = QFormLayout(g)
        self.auto_angle = QCheckBox("Automatic (smallest box around the stations)")
        self.auto_angle.setChecked(s.angle is None)
        self.angle = dspin(s.angle or 0.0, -90, 90, 2, " deg")
        self.auto_cell = QCheckBox("Automatic (from the station density)")
        self.auto_cell.setChecked(False)
        self.cx = dspin(s.cell_x or 100.0, 0.01, 1e7, 2, " m")
        self.cy = dspin(s.cell_y or 100.0, 0.01, 1e7, 2, " m")
        self.maxcol = ispin(s.max_columns, 10, 200000)
        self.pad = ispin(s.pad_cells, 0, 50)
        self.padf = dspin(s.pad_factor, 1.0, 5.0, 3)
        self.margin = dspin(s.margin, 0, 1e7, 1, " m")
        self.inf = QCheckBox("Infinite borders: lengthen the outer cells by")
        self.inf.setChecked(s.infinite_borders)
        self.ext = dspin(s.edge_extension / 1000, 0, 1e4, 1, " km")
        f.addRow("Y axis azimuth:", self.angle); f.addRow("", self.auto_angle)
        f.addRow("Cell size x:", self.cx); f.addRow("Cell size y:", self.cy); f.addRow("", self.auto_cell)
        f.addRow("Largest number of core columns (automatic size):", self.maxcol)
        f.addRow("Padding cells:", self.pad); f.addRow("Padding growth:", self.padf)
        f.addRow("Margin around the stations:", self.margin)
        r = QHBoxLayout(); r.addWidget(self.inf); r.addWidget(self.ext)
        f.addRow(r)
        v.addWidget(g)
        g = QGroupBox("Layers")
        f = QFormLayout(g)
        self.nl = ispin(s.n_layers, 1, 100)
        self.h0 = dspin(s.start_h or 50.0, 0.01, 1e6, 2, " m")
        self.auto_h = QCheckBox("First layer: half the cell size")
        self.auto_h.setChecked(s.start_h is None)
        self.base = dspin(s.base_depth or 0.0, 0, 1e7, 1, " m")
        self.base.setSpecialValueText("automatic (a quarter of the survey size)")
        self.topo = QCheckBox("Use topography")
        self.topo.setChecked(s.use_topography)
        self.below = QCheckBox("Keep every sensor at its surveyed height (lowers column tops)")
        self.below.setToolTip("The top of a column is the surface at its centre.  Stations standing lower than that\n"
                              "would be lifted to it; this lowers the top to the lowest station instead.")
        self.below.setChecked(s.tops_below_stations)
        self.below.setEnabled(s.use_topography)
        self.topo.toggled.connect(self.below.setEnabled)
        self.tc = dspin(s.topo_coefficient, 0, 5, 2)
        f.addRow("Number of layers (Div number):", self.nl); f.addRow("First layer thickness:", self.h0)
        f.addRow("", self.auto_h); f.addRow("Base below the surface:", self.base)
        f.addRow(self.topo); f.addRow(self.below); f.addRow("Topography coefficient (0: parallel, 1: flat base):", self.tc)
        v.addWidget(g)
        self.keep = QCheckBox("Keep the current model (resampled to the new mesh)")
        self.keep.setChecked(True)
        v.addWidget(self.keep)
        self.info = muted("")
        v.addWidget(self.info)
        b = QPushButton("Preview")
        b.clicked.connect(self.preview)
        v.addWidget(b)
        v.addWidget(buttons(self, "Build mesh"))
        if s.cell_x is None:
            self.auto_cell.setChecked(True)
        self.preview()

    def settings(self) -> MeshSettings3D:
        return MeshSettings3D(
            angle=None if self.auto_angle.isChecked() else self.angle.value(),
            cell_x=None if self.auto_cell.isChecked() else self.cx.value(),
            cell_y=None if self.auto_cell.isChecked() else self.cy.value(),
            max_columns=self.maxcol.value(), pad_cells=self.pad.value(), pad_factor=self.padf.value(),
            margin=self.margin.value(), start_h=None if self.auto_h.isChecked() else self.h0.value(),
            factor=None, n_layers=self.nl.value(), base_depth=self.base.value() or None,
            use_topography=self.topo.isChecked(), tops_below_stations=self.below.isChecked(),
            topo_coefficient=self.tc.value(),
            infinite_borders=self.inf.isChecked(), edge_extension=self.ext.value() * 1000)

    def preview(self):
        try:
            m = build_mesh3d(self.survey, self.settings())
        except Exception as e:
            self.info.setText(f"Cannot build: {e}")
            return None
        mb = m.memory_mb(self.n_data)
        warn = ""
        if mb > 1500:
            warn = (f"  The sensitivity matrix needs {mb:.0f} MB and the inversion several times that: coarsen the "
                    "cells, cut layers or decimate the data.")
        elif mb > 400:
            warn = f"  The sensitivity matrix needs {mb:.0f} MB; an inversion will take minutes."
        self.info.setText(m.describe() + f". {self.n_data} data x {m.n} cells = {mb:.0f} MB of sensitivities." + warn)
        return m


class GroupingDialog(QDialog):
    """Cell grouping table: per layer, how many cells along x, y and z share one value."""

    def __init__(self, nl, table, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Cell grouping  ·  {APP_NAME}")
        self.resize(420, 520)
        v = QVBoxLayout(self)
        v.addWidget(muted("Cells merged along x, y and z in each layer share one value in the inversion. A layer with "
                          "z > 1 merges that many layers from it down. An empty table means no grouping."))
        self.t = QTableWidget(nl, 3)
        self.t.setHorizontalHeaderLabels(["in X", "in Y", "in Z"])
        self.t.setVerticalHeaderLabels([str(i + 1) for i in range(nl)])
        self.t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for i in range(nl):
            row = table[i] if table and i < len(table) else (1, 1, 1)
            for j in range(3):
                self.t.setItem(i, j, QTableWidgetItem(str(int(row[j]))))
        v.addWidget(self.t)
        r = QHBoxLayout()
        b = QPushButton("Coarser with depth")
        b.setToolTip("x and y merging grows by one every third layer")
        b.clicked.connect(self.coarser)
        r.addWidget(b)
        b = QPushButton("Clear")
        b.clicked.connect(self.clear)
        r.addWidget(b)
        v.addLayout(r)
        v.addWidget(buttons(self))

    def coarser(self):
        for i in range(self.t.rowCount()):
            g = 1 + i // 3
            self.t.item(i, 0).setText(str(g)); self.t.item(i, 1).setText(str(g)); self.t.item(i, 2).setText("1")

    def clear(self):
        for i in range(self.t.rowCount()):
            for j in range(3):
                self.t.item(i, j).setText("1")

    def table(self):
        out = []
        for i in range(self.t.rowCount()):
            try:
                out.append(tuple(max(int(float(self.t.item(i, j).text())), 1) for j in range(3)))
            except ValueError:
                out.append((1, 1, 1))
        if all(r == (1, 1, 1) for r in out):
            return []
        return out


class SyntheticDialog(QDialog):
    """Options / Create synthetic survey."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Synthetic survey  ·  {APP_NAME}")
        f = QFormLayout(self)
        self.x0 = dspin(0, -1e8, 1e8, 1, " m"); self.x1 = dspin(2000, -1e8, 1e8, 1, " m")
        self.y0 = dspin(0, -1e8, 1e8, 1, " m"); self.y1 = dspin(2000, -1e8, 1e8, 1, " m")
        self.nx = ispin(21, 2, 2000); self.ny = ispin(21, 2, 2000)
        self.el = dspin(0, -1e4, 1e5, 1, " m")
        self.kind = QComboBox(); self.kind.addItem("Gravity and magnetic", "both")
        f.addRow("East from:", self.x0); f.addRow("East to:", self.x1); f.addRow("North from:", self.y0)
        f.addRow("North to:", self.y1); f.addRow("Stations east:", self.nx); f.addRow("Stations north:", self.ny)
        f.addRow("Elevation:", self.el)
        f.addRow(muted("Data are zero: build a model, press Forward, then Operations, Calculated to measured."))
        f.addRow(buttons(self, "Create"))


class BodyDialog(QDialog):
    """Set the cells inside a box to a value (model editing by coordinates)."""

    def __init__(self, survey, kind, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Body by coordinates  ·  {APP_NAME}")
        f = QFormLayout(self)
        cx, cy = float(np.mean(survey.x)), float(np.mean(survey.y))
        w = 0.1 * max(np.ptp(survey.x), np.ptp(survey.y), 1.0)
        self.e0 = dspin(cx - w, -1e8, 1e8, 1, " m"); self.e1 = dspin(cx + w, -1e8, 1e8, 1, " m")
        self.n0 = dspin(cy - w, -1e8, 1e8, 1, " m"); self.n1 = dspin(cy + w, -1e8, 1e8, 1, " m")
        self.top = dspin(w, 0, 1e6, 1, " m"); self.bot = dspin(3 * w, 0, 1e6, 1, " m")
        self.val = dspin(0.3 if kind == "grav" else 0.05, -1e3, 1e3, 5)
        f.addRow("East from:", self.e0); f.addRow("East to:", self.e1); f.addRow("North from:", self.n0)
        f.addRow("North to:", self.n1); f.addRow("Top below the surface:", self.top)
        f.addRow("Bottom below the surface:", self.bot)
        f.addRow("Value:", self.val)
        f.addRow(buttons(self, "Set cells"))
