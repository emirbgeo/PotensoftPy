"""Import a global model grid (ICGEM .gdf, WGM2012 text grid, any longitude/latitude grid) and
project it onto a regular grid in metres (UTM or transverse Mercator)."""
from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
                               QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from ... import APP_NAME
from ...core import reproject as RP
from ..widgets.common import muted, run_async
from ..widgets.mapview import MplCanvas
from .gravred import CRSBox
from .tools import ToolDialog


class ImportGlobalGridDialog(ToolDialog):
    resultsReady = Signal(list)

    def __init__(self, state, parent=None, theme="light"):
        super().__init__("Import Global Model Grid", state, parent, theme)
        self.resize(1150, 720)
        self.src = None
        self.result = None
        root = QHBoxLayout(self)
        left = QWidget()
        lv = QVBoxLayout(left)
        t = QLabel("Global model grid to a grid in metres"); t.setObjectName("Title")
        lv.addWidget(t)
        lv.addWidget(muted("ICGEM calculation service grids (.gdf), WGM2012 or any other longitude/latitude grid "
                           "(text columns longitude, latitude, value; or a Surfer or Geosoft grid in degrees). "
                           "Filters, derivatives, continuation and Euler deconvolution need a grid in metres: "
                           "the grid is projected and resampled."))
        g = QGroupBox("Source grid")
        f = QFormLayout(g)
        row = QHBoxLayout()
        self.file = QLineEdit()
        b = QPushButton("Open..."); b.clicked.connect(self.browse)
        row.addWidget(self.file, 1); row.addWidget(b)
        f.addRow("File:", row)
        self.info = muted("")
        f.addRow(self.info)
        self.column = QSpinBox(); self.column.setRange(3, 50); self.column.setValue(3)
        self.column.setToolTip("Column holding the value (1 = longitude, 2 = latitude).")
        self.column.valueChanged.connect(lambda _: self.load(self.file.text(), keep_column=True))
        f.addRow("Value column:", self.column)
        lv.addWidget(g)
        g2 = QGroupBox("New grid")
        f2 = QFormLayout(g2)
        self.crsbox = CRSBox()
        self.crsbox.kind.removeItem(self.crsbox.kind.findData("geographic"))
        f2.addRow(self.crsbox)
        self.spacing = QDoubleSpinBox(); self.spacing.setRange(1, 1e6); self.spacing.setDecimals(1)
        self.spacing.setSuffix(" m"); self.spacing.setValue(2000)
        f2.addRow("Node spacing:", self.spacing)
        self.extent = QComboBox()
        self.extent.addItem("Largest rectangle inside the data (no blanks)", "inside")
        self.extent.addItem("Rectangle around all data (blank corners)", "all")
        f2.addRow("Area:", self.extent)
        self.order = QComboBox()
        self.order.addItem("Cubic spline (smooth derivatives)", 3)
        self.order.addItem("Bilinear", 1)
        f2.addRow("Interpolation:", self.order)
        lv.addWidget(g2)
        lv.addWidget(muted("The UTM zone is chosen from the centre of the grid; the Turkish TM3 system "
                           "(central meridians 27, 30, 33 ... scale 1) is under 'Transverse Mercator'. A spacing "
                           "finer than the model's resolution adds no information but keeps derivatives smooth."))
        self.go = QPushButton("Project and save"); self.go.setObjectName("Primary")
        self.go.clicked.connect(self.run)
        lv.addWidget(self.go)
        self.status = muted("")
        lv.addWidget(self.status)
        lv.addStretch(1)
        bb = QHBoxLayout()
        close = QPushButton("Close"); close.clicked.connect(self.close)
        bb.addStretch(1); bb.addWidget(close)
        lv.addLayout(bb)
        left.setMinimumWidth(470)
        root.addWidget(left, 0)
        self.canvas = MplCanvas(self, figsize=(7, 6))
        root.addWidget(self.canvas, 1)
        self._form = f
        self._show_column(False)

    def _show_column(self, show):
        self.column.setVisible(show)
        lab = self._form.labelForField(self.column)
        if lab is not None:
            lab.setVisible(show)

    def browse(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Global model grid", self.state.folder,
            "Longitude/latitude grids (*.gdf *.xyz *.txt *.dat *.csv *.grd);;All files (*)")
        if p:
            self.load(p)

    def load(self, path, keep_column=False):
        if not path:
            return
        self.file.setText(path)
        col = self.column.value() - 1 if keep_column else -1
        try:
            self.src = RP.read_geographic(path, col)
        except Exception as exc:
            self.src = None
            self.info.setText(f"Cannot read: {exc}")
            return
        m = self.src.meta
        ncols = int(m.get("columns", "3"))
        self._show_column(m.get("source_format") == "xyz" and ncols > 3)
        if not keep_column and m.get("source_format") == "xyz":
            self.column.blockSignals(True)
            self.column.setRange(3, max(ncols, 3))
            self.column.setValue(int(m.get("value_column", ncols)))
            self.column.blockSignals(False)
        what = " ".join(x for x in (m.get("modelname", ""), m.get("functional", ""),
                                    f"({self.src.units})" if self.src.units else "") if x)
        self.info.setText((what + ": " if what else "") + self.src.describe())
        lon_c = 0.5 * (self.src.lon[0] + self.src.lon[-1])
        lat_c = 0.5 * (self.src.lat[0] + self.src.lat[-1])
        zone, north = RP.utm_zone_for(lon_c, lat_c)
        self.crsbox.set_kind("utm")
        self.crsbox.zone.setValue(zone)
        self.crsbox.north.setCurrentIndex(0 if north else 1)
        self.spacing.setValue(RP.default_spacing(self.src))
        self._plot_source()

    def _plot_source(self):
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        s = self.src
        im = ax.imshow(s.z, origin="lower", cmap="turbo", extent=[s.lon[0], s.lon[-1], s.lat[0], s.lat[-1]],
                       aspect=1 / max(np.cos(np.radians(np.mean(s.lat))), 0.1))
        fig.colorbar(im, ax=ax, shrink=0.8, label=s.units or "value")
        ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
        ax.set_title(f"{s.name} (longitude/latitude)")
        self.canvas.draw_idle()

    def run(self):
        if self.src is None:
            QMessageBox.information(self, APP_NAME, "Open a longitude/latitude grid first.")
            return
        crs = self.crsbox.crs()
        src, h, ext, order = self.src, self.spacing.value(), self.extent.currentData(), self.order.currentData()
        self.go.setEnabled(False)
        self.status.setText("Projecting...")
        run_async(lambda: RP.project_grid(src, crs, h, ext, order), self._done, self._fail)

    def _fail(self, e):
        self.go.setEnabled(True)
        self.status.setText("")
        QMessageBox.critical(self, APP_NAME, f"Cannot project the grid:\n{e}")

    def _done(self, g):
        self.go.setEnabled(True)
        self.result = g
        folder = os.path.dirname(os.path.abspath(self.file.text()))
        if not os.access(folder, os.W_OK):
            folder = self.state.folder
        path = os.path.join(folder, g.name + ".grd")
        self.path = self.state.save_result(g, path, "surfer6", add=True)
        self.resultsReady.emit([self.path])
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        im = ax.imshow(g.z, origin="lower", cmap="turbo", extent=[g.xmin / 1000, g.xmax / 1000, g.ymin / 1000,
                                                                   g.ymax / 1000])
        fig.colorbar(im, ax=ax, shrink=0.8, label=g.units or "value")
        ax.set_xlabel("Easting (km)"); ax.set_ylabel("Northing (km)")
        ax.set_title(f"{g.name}: {g.nx} x {g.ny} nodes, {g.dx:g} m")
        self.canvas.draw_idle()
        blanks = int(np.isnan(g.z).sum())
        self.status.setText(f"Saved {os.path.basename(self.path)} ({g.meta['crs']}; {g.nx} x {g.ny} nodes"
                            + (f"; {blanks} blank nodes" if blanks else "") + ").")
