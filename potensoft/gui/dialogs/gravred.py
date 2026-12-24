"""Gravity reduction: raw relative readings to the complete Bouguer anomaly, and the terrain
correction of a global gravity model grid."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget,
                               QMessageBox, QPlainTextEdit, QPushButton, QRadioButton, QScrollArea, QSpinBox,
                               QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from ... import APP_NAME
from ...gravred import anomalies as AN
from ...gravred import dem as DM
from ...gravred import terrain as TR
from ...gravred.fielddata import (detect_header_row, guess_columns, guess_sheet, header_key, looks_like_cg5,
                                  read_cg5, read_coordinates, read_raw_rows, read_table, sheet_names)
from ...gravred.geodesy import CRS, HAYFORD_RADIUS
from ...gravred.reduction import (assign_sites, build_occupations, classic_drift, detect_bases, network_adjustment,
                                  quality_flags, strip_counter)
from ..widgets.common import muted, run_async
from ..widgets.mapview import MplCanvas
from .tools import ToolDialog

ROLES = [("station", "Station / point"), ("reading", "Reading (mGal)"), ("date", "Date"), ("time", "Time"),
         ("datetime", "Date and time"), ("type", "Base or station flag"), ("x", "X / easting / longitude"),
         ("y", "Y / northing / latitude"), ("z", "Elevation"), ("tide", "Tide applied"), ("sd", "SD")]


def _letter(i):
    """Spreadsheet column letter: 0 -> A, 27 -> AB."""
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def _short(v):
    import datetime as dt
    if isinstance(v, dt.datetime):
        return v.strftime("%Y-%m-%d %H:%M:%S").replace(" 00:00:00", "")
    if isinstance(v, (dt.date, dt.time)):
        return v.isoformat()
    if isinstance(v, float):
        return f"{v:.2f}".rstrip("0").rstrip(".") if abs(v) >= 1e4 else f"{v:.6g}"
    return str(v)[:16]


def _fmt(v, nd=3):
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else f"{v:.{nd}f}"
    return str(v)


class Poller:
    """Show the newest progress message of a worker thread in a label."""

    def __init__(self, label):
        self.msgs = []
        self.label = label
        self.timer = QTimer()
        self.timer.timeout.connect(self._tick)
        self.timer.start(300)

    def __call__(self, *args):
        if len(args) == 2 and all(isinstance(a, int) for a in args):
            self.msgs.append(f"Terrain correction: station {args[0]} of {args[1]}")
        else:
            self.msgs.append(str(args[0]) if args else "")

    def _tick(self):
        if self.msgs:
            self.label.setText(self.msgs[-1])

    def stop(self):
        self.timer.stop()


def box_around(lon, lat, r):
    """Geographic box around points, widened by r metres (as the DEM levels are cut)."""
    lon = np.asarray(lon, float); lat = np.asarray(lat, float)
    la0, la1 = np.nanmin(lat), np.nanmax(lat)
    cosl = max(math.cos(math.radians(0.5 * (la0 + la1))), 0.05)
    dlat = math.degrees(r / TR.R_MEAN) * 1.02 + 0.01
    return np.nanmin(lon) - dlat / cosl, np.nanmax(lon) + dlat / cosl, la0 - dlat, la1 + dlat


def fill_table(table: QTableWidget, header, rows, decimals=None):
    table.setSortingEnabled(False)
    table.clear()
    table.setColumnCount(len(header))
    table.setRowCount(len(rows))
    table.setHorizontalHeaderLabels([str(h) for h in header])
    decimals = decimals or {}
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            it = QTableWidgetItem(_fmt(v, decimals.get(header[j], 3)))
            if isinstance(v, (int, float, np.integer, np.floating)):
                it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            table.setItem(i, j, it)
    table.resizeColumnsToContents()
    table.setSortingEnabled(True)


class CRSBox(QWidget):
    """Choose geographic, UTM or transverse Mercator coordinates."""

    def __init__(self, parent=None):
        super().__init__(parent)
        f = QFormLayout(self)
        f.setContentsMargins(0, 0, 0, 0)
        self.kind = QComboBox()
        self.kind.addItem("Geographic: longitude, latitude (degrees)", "geographic")
        self.kind.addItem("UTM (WGS84 / ITRF)", "utm")
        self.kind.addItem("Transverse Mercator, e.g. Turkish TM3 (TUREF / ITRF96)", "tm")
        self.zone = QSpinBox(); self.zone.setRange(1, 60); self.zone.setValue(36)
        self.north = QComboBox(); self.north.addItems(["North", "South"])
        self.lon0 = QDoubleSpinBox(); self.lon0.setRange(-180, 180); self.lon0.setDecimals(4); self.lon0.setValue(30.0)
        self.k0 = QDoubleSpinBox(); self.k0.setRange(0.9, 1.1); self.k0.setDecimals(6); self.k0.setValue(1.0)
        self.fe = QDoubleSpinBox(); self.fe.setRange(-1e8, 1e8); self.fe.setDecimals(2); self.fe.setValue(500000.0)
        self.fn = QDoubleSpinBox(); self.fn.setRange(-1e8, 1e8); self.fn.setDecimals(2); self.fn.setValue(0.0)
        f.addRow("Coordinate system:", self.kind)
        f.addRow("UTM zone:", self.zone)
        f.addRow("Hemisphere:", self.north)
        f.addRow("Central meridian:", self.lon0)
        f.addRow("Scale factor:", self.k0)
        f.addRow("False easting / northing:", self._pair(self.fe, self.fn))
        self.kind.currentIndexChanged.connect(self._vis)
        self._form = f
        self._vis()

    @staticmethod
    def _pair(a, b):
        w = QWidget(); h = QHBoxLayout(w); h.setContentsMargins(0, 0, 0, 0); h.addWidget(a); h.addWidget(b)
        return w

    def _vis(self):
        k = self.kind.currentData()
        for w, show in ((self.zone, k == "utm"), (self.north, k == "utm"), (self.lon0, k == "tm"),
                        (self.k0, k == "tm"), (self.fe.parentWidget(), k == "tm")):
            w.setVisible(show)
            lab = self._form.labelForField(w)
            if lab is not None:
                lab.setVisible(show)

    def crs(self) -> CRS:
        k = self.kind.currentData()
        if k == "utm":
            return CRS.utm(self.zone.value(), self.north.currentIndex() == 0)
        if k == "tm":
            return CRS("tm", lon0=self.lon0.value(), k0=self.k0.value(), false_e=self.fe.value(),
                       false_n=self.fn.value())
        return CRS("geographic")

    def set_kind(self, kind):
        i = self.kind.findData(kind)
        if i >= 0:
            self.kind.setCurrentIndex(i)


class DEMBox(QGroupBox):
    """Elevation source: automatic SRTM download or local files."""

    def __init__(self, title="Elevation model", parent=None):
        super().__init__(title, parent)
        v = QVBoxLayout(self)
        self.dl = QRadioButton("Download 1\" elevation tiles automatically (AWS Terrain Tiles, SRTM based)")
        self.dl.setToolTip("Terrain Tiles on AWS (Mapzen/Tilezen), skadi layer: 1 x 1 degree SRTM-format tiles "
                           "stitched from open sources (mainly SRTM; ETOPO1 bathymetry). Heights above sea level. "
                           "Attribution: SRTM data courtesy of the U.S. Geological Survey; ETOPO1 courtesy of NOAA.")
        self.local = QRadioButton("Use elevation files on this computer")
        self.dl.setChecked(True)
        grp = QButtonGroup(self); grp.addButton(self.dl); grp.addButton(self.local)
        v.addWidget(self.dl)
        v.addWidget(muted(f"Cache: {DM.cache_dir()}"))
        v.addWidget(self.local)
        self.files = QListWidget(); self.files.setMaximumHeight(80)
        row = QHBoxLayout()
        add = QPushButton("Add files..."); add.clicked.connect(self._add)
        rem = QPushButton("Remove"); rem.clicked.connect(lambda: [self.files.takeItem(self.files.row(i))
                                                               for i in self.files.selectedItems()])
        row.addWidget(add); row.addWidget(rem); row.addStretch(1)
        v.addWidget(self.files)
        v.addLayout(row)
        v.addWidget(muted("SRTM tiles (.hgt, .hgt.gz, .zip), a GeoTIFF, or any grid. Grids and GeoTIFFs without a "
                          "recognised coordinate system use the system below."))
        self.crsbox = CRSBox()
        v.addWidget(self.crsbox)

    def _add(self):
        ps, _ = QFileDialog.getOpenFileNames(self, "Elevation files", "",
                                             "Elevation (*.hgt *.gz *.zip *.tif *.tiff *.grd *.dat *.xyz);;All files (*)")
        for p in ps:
            self.files.addItem(p)
        if ps:
            self.local.setChecked(True)

    def confirm_download(self, parent, lon0, lon1, lat0, lat1) -> bool:
        """Tell the user how many tiles a download needs before starting it."""
        if not self.dl.isChecked():
            return True
        names = DM.tiles_for_bbox(lon0, lon1, lat0, lat1)
        folder = DM.cache_dir()
        missing = [n for n in names if not os.path.exists(os.path.join(folder, n + ".hgt.gz"))]
        if not missing:
            return True
        return QMessageBox.question(
            parent, APP_NAME,
            f"{len(missing)} of the {len(names)} SRTM tiles this area needs are not in the cache and will be "
            f"downloaded now (roughly 5 to 25 MB each; tiles over open sea do not exist and are skipped). "
            f"They are kept in\n{folder}\nfor the next run. Continue?") == QMessageBox.Yes

    def source(self) -> DM.DEMSource:
        if self.dl.isChecked():
            return DM.TileSource(download=True)
        paths = [self.files.item(i).text() for i in range(self.files.count())]
        if not paths:
            raise ValueError("Add at least one elevation file, or choose the automatic download")
        tiles = [p for p in paths if DM.TILE_RE.search(os.path.basename(p))
                 and p.lower().endswith((".hgt", ".gz", ".zip"))]
        others = [p for p in paths if p not in tiles]
        if tiles and others:
            raise ValueError("Use either SRTM tiles or one other elevation file, not both")
        if tiles:
            return DM.TileSource(tiles)
        if len(others) > 1:
            raise ValueError("Several non tile files: merge them first (one GeoTIFF or grid)")
        try:
            return DM.open_dem(others[0])
        except ValueError:
            return DM.open_dem(others[0], self.crsbox.crs())


# ===================================================================== raw to Bouguer
class GravityReductionDialog(ToolDialog):
    resultsReady = Signal(list)

    def __init__(self, state, parent=None, theme="light"):
        super().__init__("Gravity Reduction", state, parent, theme)
        self.resize(1320, 860)
        self.fd = None
        self.rows = None
        self.drift = None
        self.st = None            # dict of station arrays
        self.terrain = None
        self.anom = None
        root = QHBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        root.addWidget(split)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(4, 4, 4, 4)
        t = QLabel("Raw gravity to complete Bouguer anomaly"); t.setObjectName("Title")
        lv.addWidget(t)
        lv.addWidget(muted("Work through the four steps from left to right. Each step shows its result on the "
                           "right; the report collects every check."))
        self.steps = QTabWidget()
        self.steps.addTab(self._scroll(self._step_field()), "1 Readings")
        self.steps.addTab(self._scroll(self._step_coords()), "2 Positions")
        self.steps.addTab(self._scroll(self._step_terrain()), "3 Terrain")
        self.steps.addTab(self._scroll(self._step_anomalies()), "4 Anomalies")
        lv.addWidget(self.steps, 1)
        self.status = muted("")
        lv.addWidget(self.status)
        bb = QHBoxLayout()
        close = QPushButton("Close"); close.clicked.connect(self.close)
        bb.addStretch(1); bb.addWidget(close)
        lv.addLayout(bb)
        left.setMinimumWidth(560)
        split.addWidget(left)
        right = QTabWidget()
        self.canvas = MplCanvas(self, figsize=(7, 6))
        self.table = QTableWidget(); self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.report = QPlainTextEdit(); self.report.setReadOnly(True)
        right.addTab(self.canvas, "Plot")
        right.addTab(self.table, "Table")
        right.addTab(self.report, "Report")
        self.right = right
        split.addWidget(right)
        split.setSizes([600, 760])
        self._report = {}
        self._restore_settings()

    # ------------------------------------------------------------------ remembered settings
    def _persisted(self):
        c = self.crsbox
        return [("tide", self.tide), ("utc", self.utc), ("stat", self.stat), ("lastn", self.lastn),
                ("gap", self.gap), ("method", self.method), ("base_prefix", self.base_prefix),
                ("dayfirst", self.dayfirst), ("crs_kind", c.kind), ("crs_zone", c.zone), ("crs_north", c.north),
                ("crs_lon0", c.lon0), ("crs_k0", c.k0), ("crs_fe", c.fe), ("crs_fn", c.fn), ("htype", self.htype),
                ("hinst", self.hinst), ("dem_download", self.dem.dl), ("radius", self.radius),
                ("rfine", self.rfine), ("rmed", self.rmed), ("adjust", self.adjust), ("curv", self.curv),
                ("sea", self.sea), ("auto_off", self.auto_off), ("density", self.density),
                ("bouguer", self.bouguer), ("atm", self.atm)]

    def _restore_settings(self):
        st = self.state.settings
        for key, w in self._persisted():
            v = st.value("gravred/" + key)
            if v is None:
                continue
            try:
                if isinstance(w, QComboBox):
                    i = w.findData(v) if w.itemData(0) is not None else int(v)
                    if 0 <= i < w.count():
                        w.setCurrentIndex(i)
                elif isinstance(w, QDoubleSpinBox):
                    w.setValue(float(v))
                elif isinstance(w, QSpinBox):
                    w.setValue(int(float(v)))
                elif isinstance(w, (QCheckBox, QRadioButton)):
                    checked = v in (True, "true", "1", 1)
                    w.setChecked(checked)
                    if isinstance(w, QRadioButton) and not checked and w is self.dem.dl:
                        self.dem.local.setChecked(True)
                elif isinstance(w, QLineEdit):
                    w.setText(str(v))
            except (TypeError, ValueError):
                continue

    def _store_settings(self):
        st = self.state.settings
        for key, w in self._persisted():
            if isinstance(w, QComboBox):
                v = w.currentData() if w.itemData(0) is not None else w.currentIndex()
            elif isinstance(w, (QDoubleSpinBox, QSpinBox)):
                v = w.value()
            elif isinstance(w, (QCheckBox, QRadioButton)):
                v = w.isChecked()
            else:
                v = w.text()
            st.setValue("gravred/" + key, v)

    def _bases_key(self):
        return "gravred/bases/" + hashlib.sha1(os.path.abspath(self.file.text()).encode()).hexdigest()

    def _restore_base_values(self):
        """Absolute values typed for this file before (never reused for another file: base names like
        BAZ-1 repeat between campaigns)."""
        try:
            saved = json.loads(self.state.settings.value(self._bases_key()) or "{}")
        except (TypeError, ValueError):
            return
        for i in range(self.bases.rowCount()):
            name = self.bases.item(i, 0).text()
            cur = self.bases.item(i, 2).text().strip() if self.bases.item(i, 2) else ""
            if not cur and saved.get(name) is not None:
                self.bases.setItem(i, 2, QTableWidgetItem(f"{float(saved[name]):.4f}"))

    def _store_base_values(self):
        vals = {k: v for k, v in self.base_values().items() if v is not None}
        self.state.settings.setValue(self._bases_key(), json.dumps(vals))
        self.state.settings.setValue(self._bases_key().replace("/bases/", "/reject/"), self.reject_edit.text())

    def _restore_rejections(self):
        """Readings rejected for this file before come back with it: a rejection forgotten on the next
        run silently spoils the day it belongs to."""
        saved = self.state.settings.value(self._bases_key().replace("/bases/", "/reject/"))
        if saved and not self.reject_edit.text().strip():
            self.reject_edit.setText(str(saved))

    def _crs_key(self):
        return "gravred/crs/" + hashlib.sha1(os.path.abspath(self.file.text()).encode()).hexdigest()

    def _store_file_crs(self):
        """Coordinate system and height type used for this readings file (Bursa and Eskişehir need
        different UTM zones, so the last zone used is not good enough)."""
        c = self.crsbox
        self.state.settings.setValue(self._crs_key(), json.dumps(dict(
            kind=c.kind.currentData(), zone=c.zone.value(), north=c.north.currentIndex(), lon0=c.lon0.value(),
            k0=c.k0.value(), fe=c.fe.value(), fn=c.fn.value(), htype=self.htype.currentData())))

    def _restore_file_crs(self) -> bool:
        try:
            d = json.loads(self.state.settings.value(self._crs_key()) or "null")
        except (TypeError, ValueError):
            return False
        if not d:
            return False
        c = self.crsbox
        c.set_kind(d["kind"]); c.zone.setValue(int(d["zone"])); c.north.setCurrentIndex(int(d["north"]))
        c.lon0.setValue(float(d["lon0"])); c.k0.setValue(float(d["k0"])); c.fe.setValue(float(d["fe"]))
        c.fn.setValue(float(d["fn"]))
        i = self.htype.findData(d.get("htype"))
        if i >= 0:
            self.htype.setCurrentIndex(i)
        return True

    def closeEvent(self, event):
        self._store_settings()
        super().closeEvent(event)

    @staticmethod
    def _scroll(w):
        s = QScrollArea(); s.setWidgetResizable(True); s.setWidget(w); s.setFrameShape(QScrollArea.NoFrame)
        s.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        return s

    # ------------------------------------------------------------------ step 1
    def _step_field(self):
        w = QWidget(); v = QVBoxLayout(w)
        g = QGroupBox("Field readings")
        f = QVBoxLayout(g)
        row = QHBoxLayout()
        self.file = QLineEdit(); self.file.setPlaceholderText("CG-5 dump, or a table (.xlsx, .csv, .txt, .dat)")
        b = QPushButton("Open..."); b.clicked.connect(self.browse_field)
        row.addWidget(self.file, 1); row.addWidget(b)
        f.addLayout(row)
        f.addWidget(muted("One row per reading or per occupation, in the order they were measured, base "
                          "occupations included (base, stations, base, ...). Occupation counters like BAZ-1-7 "
                          "and repeat suffixes like A21-2 are recognised."))
        self.file_info = muted("")
        f.addWidget(self.file_info)
        rj = QHBoxLayout()
        self.reject_edit = QLineEdit()
        self.reject_edit.setPlaceholderText("Readings to reject, e.g.  BAZ-2-9 2019-07-10; H7")
        self.reject_edit.setToolTip("Names as in the file, separated by ';'. Add a date (YYYY-MM-DD) when the same "
                               "name occurs on several days.")
        rb_flag = QPushButton("Reject flagged")
        rb_flag.setToolTip("Fill in the readings the quality check marks as unusable (see the report).")
        rb_flag.clicked.connect(self.reject_flagged)
        rj.addWidget(QLabel("Reject:")); rj.addWidget(self.reject_edit, 1); rj.addWidget(rb_flag)
        f.addLayout(rj)
        self.colbox = QGroupBox("Columns")
        cf = QFormLayout(self.colbox)
        self.sheet = QComboBox()
        self.sheet.currentIndexChanged.connect(self._sheet_changed)
        cf.addRow("Sheet:", self.sheet)
        self.header_row = QComboBox()
        self.header_row.setToolTip("The row holding the column names. Title rows above it are found and "
                                   "skipped automatically; change it here if the guess is wrong.")
        self.header_row.currentIndexChanged.connect(self._header_changed)
        cf.addRow("Header row:", self.header_row)
        cf.addRow(muted("Pick the column for each item. Names are matched automatically (also Turkish ones and "
                        "names with units); your choice is remembered for files with the same headers."))
        self.col = {}
        for k, lab in ROLES:
            c = QComboBox()
            self.col[k] = c
            cf.addRow(lab + ":", c)
        self.dayfirst = QCheckBox("Dates written day first (31.12.2024)")
        self.dayfirst.setChecked(True)
        cf.addRow("", self.dayfirst)
        rb = QPushButton("Read with these columns"); rb.clicked.connect(self.reread)
        cf.addRow("", rb)
        f.addWidget(self.colbox)
        v.addWidget(g)

        g2 = QGroupBox("Base stations")
        b2 = QVBoxLayout(g2)
        self.bases = QTableWidget(0, 3)
        self.bases.setHorizontalHeaderLabels(["Base", "Occupations", "Absolute gravity (mGal)"])
        self.bases.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.bases.setMaximumHeight(140)
        b2.addWidget(self.bases)
        b2.addWidget(muted("Enter the absolute gravity of at least one base. A base left empty is tied "
                           "automatically from loops that also visit a base with a value."))
        hb = QHBoxLayout()
        self.base_prefix = QLineEdit("BAZ, BASE")
        det = QPushButton("Detect"); det.clicked.connect(self.detect_bases)
        hb.addWidget(QLabel("Base names start with:")); hb.addWidget(self.base_prefix, 1); hb.addWidget(det)
        b2.addLayout(hb)
        v.addWidget(g2)

        g3 = QGroupBox("Tide, occupations and drift")
        f3 = QFormLayout(g3)
        self.tide = QComboBox()
        self.tide.addItem("As applied by the gravimeter (TIDE column)", "instrument")
        self.tide.addItem("Recompute (Longman 1959)", "longman")
        self.tide.addItem("Remove (no tide correction)", "none")
        self.utc = QDoubleSpinBox(); self.utc.setRange(-14, 14); self.utc.setDecimals(2); self.utc.setValue(0.0)
        self.utc.setSuffix(" h")
        self.utc.setToolTip("Instrument clock = UTC + this offset (Turkey since 2016: +3). Used only to recompute "
                            "the tide.")
        self.stat = QComboBox(); self.stat.addItem("Mean", "mean"); self.stat.addItem("Median", "median")
        self.lastn = QSpinBox(); self.lastn.setRange(0, 1000); self.lastn.setSpecialValueText("all")
        self.gap = QDoubleSpinBox(); self.gap.setRange(1, 600); self.gap.setValue(20); self.gap.setSuffix(" min")
        self.method = QComboBox()
        self.method.addItem("Least squares network adjustment, linear drift per day", "network")
        self.method.addItem("Base to base: linear drift between base occupations", "classic")
        f3.addRow("Tide:", self.tide)
        f3.addRow("Clock offset from UTC:", self.utc)
        f3.addRow("Several readings per occupation:", self.stat)
        f3.addRow("Use only the last N readings:", self.lastn)
        f3.addRow("New occupation after a gap of:", self.gap)
        f3.addRow("Drift and datum:", self.method)
        go = QPushButton("Reduce readings"); go.setObjectName("Primary"); go.clicked.connect(self.reduce)
        f3.addRow("", go)
        v.addWidget(g3)
        v.addStretch(1)
        self.colbox.setVisible(False)
        return w

    def browse_field(self):
        p, _ = QFileDialog.getOpenFileName(self, "Field readings", self.state.folder,
                                           "Field data (*.xlsx *.csv *.txt *.dat);;All files (*)")
        if p:
            self.load_field(p)

    def load_field(self, path):
        if os.path.abspath(path) != os.path.abspath(self.file.text() or "."):
            self.reject_edit.setText("")
        self.file.setText(path)
        try:
            if not path.lower().endswith((".xlsx", ".xlsm")) and looks_like_cg5(path):
                self.fd = read_cg5(path)
                self.rows = None
                self.colbox.setVisible(False)
                info = (f"Scintrex CG-5 dump: {len(self.fd)} readings, {len(self.fd.stations())} names; tide "
                        f"{'applied' if self.fd.meta.get('tide_applied') else 'not applied'} by the instrument.")
                if "gmt_diff" in self.fd.meta:
                    info += (f" Header GMT DIFF {self.fd.meta['gmt_diff']:g} h (needed only to recompute the tide; "
                             f"set the clock offset below yourself).")
            else:
                self.sheet.blockSignals(True)
                self.sheet.clear()
                names = sheet_names(path)
                self.sheet.addItems(names)
                if len(names) > 1:
                    self.sheet.setCurrentText(guess_sheet(path))
                self.sheet.blockSignals(False)
                self._form_row_visible(self.sheet, len(names) > 1)
                self.colbox.setVisible(True)
                self._load_layout()
                self._read_with_columns()
                return
        except Exception as exc:
            self.fd = None
            QMessageBox.critical(self, APP_NAME, f"Cannot read the field data:\n{exc}")
            return
        self._after_read(info)

    def _after_read(self, info):
        self.qc = quality_flags(self.fd)
        if self.qc:
            nrej = sum(1 for q in self.qc if q[2] == "reject")
            info += (f" Quality check: {len(self.qc)} unusual reading(s)"
                     + (f", {nrej} unusable" if nrej else "") + "; see the report.")
        self._info(info)
        self._report_qc()
        self.detect_bases()
        self._restore_base_values()
        self._restore_rejections()
        self._show_readings()

    def _report_qc(self):
        lines = ["QUALITY CHECK of the readings (instrument columns):"]
        lines += [f"  {'REJECT ' if sev == 'reject' else ''}{msg}" for _, msg, sev in self.qc] or ["  nothing unusual"]
        self._report["0"] = "\n".join(lines)
        self._refresh_report()

    def reject_flagged(self):
        if not getattr(self, "qc", None):
            return
        items = [f"{self.fd.station[i]} {str(self.fd.time[i])[:10]}" for i, _, sev in self.qc if sev == "reject"]
        old = [t.strip() for t in self.reject_edit.text().split(";") if t.strip()]
        self.reject_edit.setText("; ".join(dict.fromkeys(old + items)))

    def rejected_mask(self):
        mask = np.zeros(len(self.fd), bool)
        days = self.fd.time.astype("datetime64[D]").astype(str)
        unknown = []
        for item in (t.strip() for t in self.reject_edit.text().split(";")):
            if not item:
                continue
            parts = item.split()
            name, day = parts[0], (parts[1] if len(parts) > 1 else None)
            m = (self.fd.station == name) & ((days == day) if day else True)
            if not m.any():
                unknown.append(item)
            mask |= m
        return mask, unknown

    def _form_row_visible(self, w, show):
        w.setVisible(show)
        lab = self.colbox.layout().labelForField(w)
        if lab is not None:
            lab.setVisible(show)

    def _load_layout(self):
        """Read the sheet, find the header row and offer the columns."""
        self.raw = read_raw_rows(self.file.text(), self.sheet.currentText() or None)
        h = detect_header_row(self.raw)
        self.header_row.blockSignals(True)
        self.header_row.clear()
        for i, r in enumerate(self.raw[:25]):
            txt = "  ".join(_short(c) for c in r if c not in (None, ""))
            self.header_row.addItem(f"{i + 1}. {txt[:90]}", i)
        self.header_row.setCurrentIndex(min(h, self.header_row.count() - 1))
        self.header_row.blockSignals(False)
        self.rows = self.raw[h:]
        self._fill_column_combos()

    def _sheet_changed(self):
        if self.file.text() and self.sheet.count():
            try:
                self._load_layout()
            except Exception as exc:
                self._info(f"Cannot read this sheet: {exc}", error=True)

    def _header_changed(self):
        h = self.header_row.currentData()
        if h is None or not getattr(self, "raw", None):
            return
        self.rows = self.raw[h:]
        self._fill_column_combos()

    def _signature(self):
        return "|".join(header_key(h) for h in self.rows[0])

    def _fill_column_combos(self):
        header = self.rows[0]
        data = self.rows[1:]
        guess = guess_columns(header, data)
        saved = self._saved_mapping()
        if saved is not None:
            keys = [header_key(h) for h in header]
            guess = {k: keys.index(v) for k, v in saved.items() if v and v in keys}
        for k, c in self.col.items():
            c.blockSignals(True)
            c.clear()
            c.addItem("(none)", None)
            for i, h in enumerate(header):
                sample = next((r[i] for r in data if i < len(r) and r[i] not in (None, "")), "")
                name = str(h).strip() if h not in (None, "") else "(no name)"
                c.addItem(f"{_letter(i)}: {name}    e.g. {_short(sample)}", i)
            if k in guess:
                c.setCurrentIndex(guess[k] + 1)
            c.blockSignals(False)

    def _saved_mapping(self):
        try:
            raw = self.state.settings.value("gravred/columns/" + hashlib.sha1(self._signature().encode()).hexdigest())
            return json.loads(raw) if raw else None
        except (TypeError, ValueError):
            return None

    def _save_mapping(self):
        keys = [header_key(h) for h in self.rows[0]]
        m = {k: (keys[c.currentData()] if c.currentData() is not None else "") for k, c in self.col.items()}
        self.state.settings.setValue("gravred/columns/" + hashlib.sha1(self._signature().encode()).hexdigest(),
                                     json.dumps(m))

    def _columns(self):
        return {k: c.currentData() for k, c in self.col.items() if c.currentData() is not None}

    def _info(self, text, error=False):
        self.file_info.setStyleSheet("color: #DC2626;" if error else "")
        self.file_info.setText(text)

    def _read_with_columns(self) -> bool:
        cols = self._columns()
        if not cols:
            self._info("Choose the columns below, then press 'Read with these columns'.", error=True)
            self.fd = None
            return False
        try:
            self.fd = read_table(self.file.text(), cols, self.sheet.currentText() or None,
                                 day_first=self.dayfirst.isChecked(), header_row=self.header_row.currentData())
        except Exception as exc:
            self.fd = None
            self._info(f"Not read yet: {exc}. Fix the columns below and press 'Read with these columns'.",
                       error=True)
            return False
        self._save_mapping()
        info = f"Table: {len(self.fd)} rows, {len(self.fd.stations())} names."
        if self._restore_file_crs():
            info += f" Coordinate system as last used for this file: {self.crsbox.crs().describe()}."
        elif np.isfinite(self.fd.x).any() and np.nanmax(np.abs(self.fd.x)) > 360:
            if self.crsbox.kind.currentData() == "geographic":
                self.crsbox.set_kind("utm")
            info += (f" Coordinates look projected: {self.crsbox.crs().describe()} assumed. CHECK THE ZONE in "
                     f"step 2 (Bursa 35, Eskişehir 36).")
        self._after_read(info)
        return True

    def reread(self):
        if not self.file.text() or not getattr(self, "rows", None):
            return
        self._read_with_columns()

    def detect_bases(self):
        if self.fd is None:
            return
        prefixes = tuple(p.strip() for p in self.base_prefix.text().split(",") if p.strip())
        bases = detect_bases(self.fd.station, prefixes or ("BAZ",))
        flagged = sorted(set(str(s) for s, k in zip(self.fd.station, self.fd.kind) if k == "B"))
        for b in flagged:
            bb = strip_counter(b)
            if bb not in bases:
                bases.append(bb)
        old = self.base_values()
        self.bases.setRowCount(len(bases))
        site, kind, _ = assign_sites(self.fd, bases)
        for i, b in enumerate(bases):
            occ = int(np.sum((site == b) & (kind == "B")))
            it = QTableWidgetItem(b); it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            self.bases.setItem(i, 0, it)
            it = QTableWidgetItem(str(occ)); it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            self.bases.setItem(i, 1, it)
            val = old.get(b)
            self.bases.setItem(i, 2, QTableWidgetItem("" if val is None else f"{val:.4f}"))

    def base_values(self):
        out = {}
        for i in range(self.bases.rowCount()):
            name = self.bases.item(i, 0).text() if self.bases.item(i, 0) else ""
            txt = self.bases.item(i, 2).text().strip().replace(",", ".") if self.bases.item(i, 2) else ""
            if not name:
                continue
            try:
                out[name] = float(txt) if txt else None
            except ValueError:
                out[name] = None
        return out

    def set_base_value(self, name, value):
        for i in range(self.bases.rowCount()):
            if self.bases.item(i, 0).text() == name:
                self.bases.setItem(i, 2, QTableWidgetItem(f"{value:.4f}"))

    def _show_readings(self):
        fd = self.fd
        hdr = ["#", "station", "time", "reading", "tide", "x", "y", "z"]
        rows = [[i + 1, fd.station[i], str(fd.time[i]).replace("T", " "), fd.reading[i], fd.tide[i], fd.x[i],
                 fd.y[i], fd.z[i]] for i in range(len(fd))]
        fill_table(self.table, hdr, rows)
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        t = (fd.time - fd.time.min()).astype("timedelta64[s]").astype(float) / 86400.0
        ax.plot(t, fd.reading, ".", ms=3, color="#64748B")
        ax.set_xlabel("Days since the first reading")
        ax.set_ylabel("Reading (mGal)")
        ax.set_title("Readings in the order measured")
        self.canvas.draw_idle()

    def reduce(self):
        if self.fd is None:
            QMessageBox.information(self, APP_NAME, "Open the field readings first.")
            return
        values = {k: v for k, v in self.base_values().items()}
        if not any(v is not None for v in values.values()):
            QMessageBox.warning(self, APP_NAME, "Enter the absolute gravity of at least one base station.")
            return
        bases = list(values)
        self._store_base_values()
        self._store_settings()
        drop, unknown = self.rejected_mask()
        if unknown:
            QMessageBox.warning(self, APP_NAME, "Not found, check the names and dates:\n" + "\n".join(unknown))
            return
        fd = self.fd.subset(~drop)
        try:
            site, kind, notes = assign_sites(fd, bases)
            loc = None
            if self.tide.currentData() == "longman":
                loc = self._survey_location()
            occ = build_occupations(fd, site, kind, tide_mode=self.tide.currentData(),
                                    utc_offset_hours=self.utc.value(), location=loc, max_gap_min=self.gap.value(),
                                    statistic=self.stat.currentData(), last_n=self.lastn.value())
            res = (network_adjustment(occ, values) if self.method.currentData() == "network"
                   else classic_drift(occ, values))
        except Exception as exc:
            QMessageBox.critical(self, APP_NAME, f"Reduction failed:\n{exc}")
            return
        res.notes = notes + res.notes
        if drop.any():
            res.notes.insert(0, f"Rejected {int(drop.sum())} reading(s): {self.reject_edit.text()}")
        self.drift = res
        self._report_drift()
        self._plot_drift()
        hdr = ["site", "kind", "names", "n", "g", "spread_uGal", "sigma_uGal", "x", "y", "z"]
        rows = [[s["site"], s["kind"], s["names"], s["n"], s["g"], s["spread"] * 1000, s["sigma"] * 1000,
                 s["x"], s["y"], s["z"]] for s in res.sites]
        fill_table(self.table, hdr, rows, {"g": 4, "spread_uGal": 1, "sigma_uGal": 1, "z": 3})
        warn = sum(1 for l in res.loops if l.get("warning"))
        self.status.setText(f"{len(res.occ)} occupations, {len(res.sites)} sites; "
                            f"{warn} loop(s) with suspicious drift. Next: step 2.")
        self.steps.setCurrentIndex(1)
        self.right.setCurrentIndex(0)

    def _survey_location(self):
        if self.fd.has_coordinates:
            lon, lat = self.crsbox.crs().to_geographic(np.nanmean(self.fd.x), np.nanmean(self.fd.y))
            return float(lon), float(lat)
        if "lat" in self.fd.meta:
            return self.fd.meta["lon"], self.fd.meta["lat"]
        raise ValueError("The tide needs a location: give coordinates in the table or use the instrument tide")

    def _plot_drift(self):
        res = self.drift
        occ = res.occ
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot(211)
        days = np.unique(occ.day)
        for d in days:
            m = (occ.day == d) & (occ.kind == "B") & np.isfinite(res.offset)
            if not m.any():
                continue
            h = (occ.time[m] - d.astype("datetime64[s]")).astype("timedelta64[s]").astype(float) / 3600
            off = -(res.offset[m] - res.offset[m][0])             # change of the base reading since the morning
            bad = any(l.get("warning") for l in res.loops if l["day"] == str(d))
            ax.plot(h, off * 1000, "o-", ms=3, lw=1.2 if bad else 0.7, color="#DC2626" if bad else "#475569",
                    alpha=1.0 if bad else 0.6, label=str(d) if bad else None)
        ax.set_xlabel("Hour of day (instrument clock)")
        ax.set_ylabel("Base reading change (uGal)")
        ax.set_title("Drift within each day, from base occupations (red: suspicious)")
        if any(l.get("warning") for l in res.loops):
            ax.legend(fontsize=7)
        ax2 = fig.add_subplot(212)
        rates = np.array([l["rate"] for l in res.loops if l.get("stations", 0) > 0])
        labels = [l["day"][5:] for l in res.loops if l.get("stations", 0) > 0]
        colors = ["#DC2626" if l.get("warning") else "#0EA5E9" for l in res.loops if l.get("stations", 0) > 0]
        ax2.bar(range(len(rates)), rates * 1000, color=colors)
        ax2.set_xticks(range(len(rates)))
        ax2.set_xticklabels(labels, rotation=90, fontsize=6)
        ax2.set_ylabel("Drift rate (uGal/h)")
        ax2.axhline(0, color="#94A3B8", lw=0.6)
        self.canvas.draw_idle()

    def _report_drift(self):
        r = self.drift
        lines = [f"READINGS: {self.file.text()}", f"Method: {r.method}", ""]
        lines.append("Bases:")
        for b, v in r.base_values.items():
            how = "given" if b not in r.derived_bases else "tied"
            extra = ""
            if b in r.derived_bases:
                d = r.derived_bases[b]
                if d.get("sigma") is not None and np.isfinite(d.get("sigma", np.nan)):
                    extra = f" +/- {d['sigma'] * 1000:.1f} uGal"
                if d.get("checks"):
                    extra += "; checks: " + ", ".join(f"{n} {c * 1000:+.1f} uGal" for n, c in d["checks"])
            lines.append(f"  {b}: {v:.4f} mGal ({how}){extra}")
        lines.append("")
        lines.append("Loops (drift):")
        for l in r.loops:
            mark = "  !! " if l.get("warning") else "     "
            if l.get("no_drift"):
                drift = "one base occupation: no drift correction"
            else:
                drift = f"drift {l['drift_mgal'] * 1000:+.0f} uGal ({l['rate'] * 1000:+.1f} uGal/h)"
            lines.append(f"{mark}{l['day']} {l['start']} -> {l['end']}: {l['hours']:.1f} h, {l['stations']} stations, "
                         f"{drift}")
        flagged = [(r.occ.names[i], f) for i, f in enumerate(r.flags) if f]
        if flagged:
            lines.append("")
            lines.append(f"Flagged occupations ({len(flagged)}):")
            lines += [f"  {n}: {f}" for n, f in flagged[:40]]
            if len(flagged) > 40:
                lines.append(f"  ... and {len(flagged) - 40} more")
        reps = [s for s in r.sites if s["n"] > 1 and s["kind"] == "S"]
        lines.append("")
        lines.append("Repeated stations (spread of the occupations):")
        for s in reps:
            lines.append(f"  {s['site']} ({s['names']}): {s['spread'] * 1000:.1f} uGal")
        if not reps:
            lines.append("  none")
        lines.append("")
        lines.append("Notes:")
        lines += [f"  {n}" for n in r.notes] or ["  none"]
        self._report["1"] = "\n".join(lines)
        self._refresh_report()

    def _refresh_report(self):
        self.report.setPlainText("\n\n".join(self._report[k] for k in sorted(self._report) if self._report[k]))

    # ------------------------------------------------------------------ step 2
    def _step_coords(self):
        w = QWidget(); v = QVBoxLayout(w)
        g = QGroupBox("Station positions")
        f = QVBoxLayout(g)
        self.coord_from_field = QRadioButton("From the columns of the readings file")
        self.coord_file_rb = QRadioButton("From a separate file (station, x, y, z)")
        self.coord_from_field.setChecked(True)
        f.addWidget(self.coord_from_field)
        f.addWidget(self.coord_file_rb)
        row = QHBoxLayout()
        self.coord_file = QLineEdit()
        b = QPushButton("Open..."); b.clicked.connect(self._browse_coords)
        row.addWidget(self.coord_file, 1); row.addWidget(b)
        f.addLayout(row)
        self.crsbox = CRSBox()
        f.addWidget(self.crsbox)
        f.addWidget(muted("Bursa and the western Marmara are in UTM zone 35, Eskişehir and Ankara in zone 36. "
                          "ED50 coordinates must be converted to WGS84/ITRF first: the two differ by about "
                          "100 m in Turkey, enough to spoil terrain corrections."))
        v.addWidget(g)
        g2 = QGroupBox("Heights")
        f2 = QFormLayout(g2)
        self.htype = QComboBox()
        self.htype.addItem("Above sea level (orthometric): classical anomalies", "orthometric")
        self.htype.addItem("Ellipsoidal (raw GNSS): ellipsoidal anomalies, Hinze et al. 2005", "ellipsoidal")
        self.hinst = QDoubleSpinBox(); self.hinst.setRange(-5, 5); self.hinst.setDecimals(3); self.hinst.setSuffix(" m")
        self.hinst.setToolTip("Gravimeter sensor height above the surveyed point (added to the elevation).")
        f2.addRow("Elevation type:", self.htype)
        f2.addRow("Sensor above the point:", self.hinst)
        v.addWidget(g2)
        go = QPushButton("Locate stations"); go.setObjectName("Primary"); go.clicked.connect(self.locate)
        v.addWidget(go)
        v.addStretch(1)
        return w

    def _browse_coords(self):
        p, _ = QFileDialog.getOpenFileName(self, "Station coordinates", self.state.folder,
                                           "Tables (*.xlsx *.csv *.txt *.dat);;All files (*)")
        if p:
            self.coord_file.setText(p)
            self.coord_file_rb.setChecked(True)

    def locate(self):
        self._store_settings()
        if self.drift is None:
            QMessageBox.information(self, APP_NAME, "Reduce the readings first (step 1).")
            return
        sites = self.drift.sites
        names = np.array([s["site"] for s in sites], dtype=object)
        if self.coord_file_rb.isChecked():
            try:
                c = read_coordinates(self.coord_file.text())
            except Exception as exc:
                QMessageBox.critical(self, APP_NAME, str(exc))
                return
            look = c.lookup()
            x = np.array([c.x[look[n]] if n in look else np.nan for n in names])
            y = np.array([c.y[look[n]] if n in look else np.nan for n in names])
            z = np.array([c.z[look[n]] if n in look else np.nan for n in names])
        else:
            x = np.array([s["x"] for s in sites]); y = np.array([s["y"] for s in sites])
            z = np.array([s["z"] for s in sites])
        crs = self.crsbox.crs()
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        if crs.kind == "geographic" and np.nanmax(np.abs(np.r_[x[ok], 0])) > 360:
            QMessageBox.warning(self, APP_NAME, "The coordinates are not degrees: choose UTM or TM.")
            return
        lon, lat = crs.to_geographic(x, y)
        h = z + self.hinst.value()
        g = np.array([s["g"] for s in sites])
        self.st = dict(name=names, x=x, y=y, lon=lon, lat=lat, h=h, g=g, ok=ok,
                       sigma=np.array([s["sigma"] for s in sites]))
        missing = [n for n, o in zip(names, ok) if not o]
        lines = [f"POSITIONS: {crs.describe()}; heights {self.htype.currentData()}; sensor +{self.hinst.value():.3f} m",
                 f"  {int(ok.sum())} of {len(ok)} sites located; longitude {np.nanmin(lon):.4f} .. {np.nanmax(lon):.4f}, "
                 f"latitude {np.nanmin(lat):.4f} .. {np.nanmax(lat):.4f}; height {np.nanmin(h):.1f} .. {np.nanmax(h):.1f} m"]
        if missing:
            lines.append("  Without position: " + ", ".join(missing[:30]))
        self._report["2"] = "\n".join(lines)
        self._refresh_report()
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        sc = ax.scatter(lon[ok], lat[ok], c=g[ok], s=14, cmap="turbo")
        fig.colorbar(sc, ax=ax, shrink=0.8, label="Observed gravity (mGal)")
        bases = np.array([s["kind"] == "B" for s in sites])
        ax.plot(lon[bases & ok], lat[bases & ok], "k^", ms=8, label="bases")
        ax.set_aspect(1 / max(math.cos(math.radians(np.nanmean(lat))), 0.1))
        ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.legend(fontsize=7)
        ax.set_title("Stations")
        self.canvas.draw_idle()
        self.status.setText(f"{int(ok.sum())} stations located around {np.nanmean(lon[ok]):.2f}°E "
                            f"{np.nanmean(lat[ok]):.2f}°N: is that your survey area? Next: step 3 (terrain) or "
                            f"step 4 without terrain.")
        self._store_file_crs()
        self.steps.setCurrentIndex(2)

    # ------------------------------------------------------------------ step 3
    def _step_terrain(self):
        w = QWidget(); v = QVBoxLayout(w)
        self.dem = DEMBox()
        v.addWidget(self.dem)
        g = QGroupBox("Terrain correction")
        f = QFormLayout(g)
        self.radius = QDoubleSpinBox(); self.radius.setRange(0.5, 300); self.radius.setDecimals(3)
        self.radius.setValue(HAYFORD_RADIUS / 1000); self.radius.setSuffix(" km")
        self.rfine = QDoubleSpinBox(); self.rfine.setRange(0.2, 20); self.rfine.setValue(2.0); self.rfine.setSuffix(" km")
        self.rmed = QDoubleSpinBox(); self.rmed.setRange(1, 100); self.rmed.setValue(20.0); self.rmed.setSuffix(" km")
        self.adjust = QDoubleSpinBox(); self.adjust.setRange(0, 1000); self.adjust.setValue(100); self.adjust.setSuffix(" m")
        self.curv = QCheckBox("Spherical earth (Bullard B and C)"); self.curv.setChecked(True)
        self.sea = QCheckBox("Replace sea water by rock")
        self.sea.setToolTip("Below sea level the DEM (if it carries bathymetry) is filled with rock of the reduction "
                            "density minus the water density (1.03 g/cm3).")
        self.sea.setChecked(True)
        self.auto_off = QCheckBox("Automatic datum offset")
        self.auto_off.setToolTip("Median of station height minus DEM height: removes a constant datum difference "
                                 "(geoid undulation for GNSS heights).")
        self.auto_off.setChecked(True)
        self.offset = QDoubleSpinBox(); self.offset.setRange(-200, 200); self.offset.setDecimals(2); self.offset.setSuffix(" m")
        f.addRow("Outer radius:", self.radius)
        f.addRow("Native DEM cells up to:", self.rfine)
        f.addRow("250 m cells up to:", self.rmed)
        f.addRow("DEM tied to the station within:", self.adjust)
        f.addRow("", self.curv)
        f.addRow("", self.sea)
        f.addRow("", self.auto_off)
        f.addRow("Manual datum offset:", self.offset)
        v.addWidget(g)
        v.addWidget(muted("DEM heights are above sea level (geoid). With GNSS ellipsoidal station heights the "
                          "automatic offset is about the geoid undulation (some 35 m in western Anatolia). A large "
                          "spread between stations means wrong heights or a wrong coordinate system."))
        self.tc_btn = QPushButton("Compute terrain corrections"); self.tc_btn.setObjectName("Primary")
        self.tc_btn.clicked.connect(self.compute_terrain)
        v.addWidget(self.tc_btn)
        v.addStretch(1)
        return w

    def compute_terrain(self):
        self._store_settings()
        if self.st is None:
            QMessageBox.information(self, APP_NAME, "Locate the stations first (step 2).")
            return
        try:
            src = self.dem.source()
        except Exception as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))
            return
        ok = self.st["ok"]
        lon, lat, h = self.st["lon"][ok], self.st["lat"][ok], self.st["h"][ok]
        settings = TR.TerrainSettings(density=1.0, radius=self.radius.value() * 1000, curvature=self.curv.isChecked(),
                                      adjust_radius=self.adjust.value(), fill_ocean=self.sea.isChecked())
        auto = self.auto_off.isChecked()
        manual = self.offset.value()
        rf, rm = self.rfine.value() * 1000, self.rmed.value() * 1000
        rm = max(rm, rf)
        if not self.dem.confirm_download(self, *box_around(lon, lat, settings.radius)):
            return
        self.tc_btn.setEnabled(False)
        poll = Poller(self.status)

        def prepare():
            lev = DM.build_levels(src, lon, lat, rf, rm, settings.radius, progress=poll)
            off, spread, diffs = TR.estimate_datum_offset(lev.fine, lon, lat, h)
            return lev, off, spread, diffs

        def prepared(out):
            lev, off, spread, diffs = out
            problem = TR.check_heights(off, spread)
            if problem is not None:
                self._report["3"] = "TERRAIN: NOT COMPUTED\n  !! " + problem
                self._refresh_report()
                self._plot_height_check(diffs, off)
                if not self._continue_despite(problem):
                    poll.stop()
                    self.tc_btn.setEnabled(True)
                    self.terrain = None
                    for k in ("tc1", "fill1", "dem_h"):
                        self.st.pop(k, None)
                    self.status.setText("Terrain correction stopped: station heights do not match the DEM.")
                    return
            settings.datum_offset = off if auto and np.isfinite(off) else manual

            def work():
                zones = TR.default_zones(lev.fine, lev.medium, lev.coarse, settings, rf, rm)
                return lev, TR.terrain_correction(lon, lat, h, zones, settings, progress=poll), off, spread, \
                    diffs, settings.datum_offset, problem

            run_async(work, done, fail)

        def done(out):
            poll.stop()
            self.tc_btn.setEnabled(True)
            lev, res, off, spread, diffs, used, problem = out
            self.terrain = res
            if auto and np.isfinite(off):
                self.offset.setValue(used)
            n = len(self.st["name"])
            full = lambda a: self._scatter_back(a, ok, n)
            self.st["tc1"] = full(res.rock_unit)
            self.st["fill1"] = full(res.fill_unit)
            self.st["dem_h"] = full(res.dem_height)
            tc267 = res.for_density(2.67)
            lines = [f"TERRAIN: {src.describe()}",
                     f"  radius {settings.radius / 1000:.3f} km, zones {rf / 1000:g} / {rm / 1000:g} km, "
                     f"{'spherical' if settings.curvature else 'flat'}, DEM tied within {settings.adjust_radius:g} m",
                     f"  datum offset used {used:+.2f} m (median station minus DEM {off:+.2f} m, robust spread "
                     f"{spread:.2f} m)",
                     f"  TC at 2.67 g/cm3: {np.nanmin(tc267):.3f} .. {np.nanmax(tc267):.3f} mGal, "
                     f"mean {np.nanmean(tc267):.3f}"]
            if problem:
                lines.append("  !! COMPUTED DESPITE THE WARNING: " + problem)
            elif np.isfinite(spread) and spread > 5:
                lines.append("  !! Station heights and DEM disagree by more than 5 m (robust spread): check the "
                             "height type, the coordinate system (ED50?) or the DEM.")
            hint = TR.height_type_hint(off, spread, self.htype.currentData())
            if hint:
                lines.append("  !! " + hint)
            bad, dev = TR.height_outliers(diffs, off, spread)
            if len(bad):
                names = self.st["name"][ok]
                lines.append(f"  !! Check the heights of {len(bad)} station(s); each metre of height error moves the "
                             f"Bouguer anomaly by about 0.2 mGal:")
                lines += [f"       {names[i]}: {dev[i]:+.1f} m from the station minus DEM trend"
                          for i in bad[np.argsort(-np.abs(dev[bad]))]]
            warn_bits = [w for w in (("height type?" if hint else ""),
                                     (f"{len(bad)} suspicious height(s)" if len(bad) else "")) if w]
            lines += [f"  {nt}" for nt in res.notes]
            self._report["3"] = "\n".join(lines)
            self._refresh_report()
            fig = self.canvas.figure
            fig.clear()
            ax = fig.add_subplot(121)
            sc = ax.scatter(lon, lat, c=tc267, s=14, cmap="viridis")
            fig.colorbar(sc, ax=ax, orientation="horizontal", shrink=0.9, label="TC (mGal), 2.67 g/cm3")
            ax.set_aspect(1 / max(math.cos(math.radians(np.mean(lat))), 0.1))
            ax.set_title("Terrain correction")
            self._plot_height_check(diffs, used, fig.add_subplot(122))
            self.canvas.draw_idle()
            self.status.setText(f"Terrain corrections done ({len(lon)} stations); station minus DEM median "
                                f"{off:+.1f} m, spread {spread:.1f} m."
                                + (f" Check the report: {', '.join(warn_bits)}." if warn_bits else " Next: step 4."))
            self.steps.setCurrentIndex(3)

        def fail(e):
            poll.stop()
            self.tc_btn.setEnabled(True)
            self.status.setText("Terrain correction failed.")
            QMessageBox.critical(self, APP_NAME, f"Terrain correction failed:\n{e}")

        self.status.setText("Preparing elevation data and computing terrain corrections...")
        run_async(prepare, prepared, fail)

    def _plot_height_check(self, diffs, line, ax=None):
        if ax is None:
            self.canvas.figure.clear()
            ax = self.canvas.figure.add_subplot(111)
        if len(diffs):
            ax.hist(diffs, bins=40, color="#0EA5E9")
            if np.isfinite(line):
                ax.axvline(line, color="#DC2626")
        ax.set_xlabel("Station height minus DEM (m)")
        ax.set_title("Height check")
        self.canvas.draw_idle()

    def _continue_despite(self, problem) -> bool:
        box = QMessageBox(QMessageBox.Warning, APP_NAME, problem + "\n\nTerrain corrections computed for the wrong "
                          "place look plausible but are meaningless.", parent=self)
        stop = box.addButton("Stop and check", QMessageBox.RejectRole)
        box.addButton("Compute anyway", QMessageBox.DestructiveRole)
        box.setDefaultButton(stop)
        box.exec()
        return box.clickedButton() is not stop

    @staticmethod
    def _scatter_back(a, ok, n):
        out = np.full(n, np.nan)
        out[ok] = a
        return out

    # ------------------------------------------------------------------ step 4
    def _step_anomalies(self):
        w = QWidget(); v = QVBoxLayout(w)
        g = QGroupBox("Reduction density")
        f = QFormLayout(g)
        self.density = QDoubleSpinBox(); self.density.setRange(1.0, 3.5); self.density.setDecimals(3)
        self.density.setValue(2.67); self.density.setSuffix(" g/cm3")
        f.addRow("Density:", self.density)
        row = QHBoxLayout()
        for lab, key in (("Nettleton", "nettleton"), ("Parasnis", "parasnis"), ("Parasnis + plane", "parasnis_plane")):
            b = QPushButton(lab)
            b.clicked.connect(lambda _=False, k=key: self.estimate_density(k))
            row.addWidget(b)
        f.addRow("Estimate from the data:", row)
        self.dens_info = muted("Both methods assume the geology is not correlated with the topography. Where "
                               "mountains are dense horsts and lowlands light basins, they overestimate.")
        f.addRow(self.dens_info)
        v.addWidget(g)
        g2 = QGroupBox("Bouguer reduction")
        f2 = QFormLayout(g2)
        self.bouguer = QComboBox()
        self.bouguer.addItem("Spherical cap to 166.7 km (Hinze et al. 2005)", "cap")
        self.bouguer.addItem("Infinite flat plate", "plate")
        self.atm = QCheckBox("Atmospheric correction"); self.atm.setChecked(True)
        f2.addRow("Bouguer:", self.bouguer)
        f2.addRow("", self.atm)
        v.addWidget(g2)
        go = QPushButton("Compute anomalies"); go.setObjectName("Primary"); go.clicked.connect(self.compute)
        v.addWidget(go)
        g3 = QGroupBox("Export")
        h3 = QHBoxLayout(g3)
        b1 = QPushButton("Save table..."); b1.clicked.connect(self.export_table)
        b2 = QPushButton("Grid the anomaly..."); b2.clicked.connect(self.grid_anomaly)
        b3 = QPushButton("Save report..."); b3.clicked.connect(self.save_report)
        h3.addWidget(b1); h3.addWidget(b2); h3.addWidget(b3)
        v.addWidget(g3)
        v.addStretch(1)
        return w

    def _input(self):
        st = self.st
        ok = st["ok"]
        tc1 = st.get("tc1")
        return AN.AnomalyInput(st["name"][ok], st["lon"][ok], st["lat"][ok], st["h"][ok], st["g"][ok],
                               st["x"][ok], st["y"][ok],
                               tc_rock_unit=None if tc1 is None else tc1[ok],
                               tc_fill_unit=None if tc1 is None else st["fill1"][ok])

    def estimate_density(self, key):
        if self.st is None:
            QMessageBox.information(self, APP_NAME, "Locate the stations first (step 2).")
            return
        inp = self._input()
        try:
            if key == "nettleton":
                e = AN.nettleton(inp, self.bouguer.currentData(), self.atm.isChecked())
            else:
                e = AN.parasnis(inp, self.bouguer.currentData(), self.atm.isChecked(),
                                "plane" if key == "parasnis_plane" else "constant")
        except Exception as exc:
            QMessageBox.critical(self, APP_NAME, str(exc))
            return
        tc = "with" if inp.tc_rock_unit is not None else "WITHOUT"
        self.dens_info.setText(f"{e.method}{' + plane' if key == 'parasnis_plane' else ''}: {e.density:.3f} "
                               f"+/- {e.sigma:.3f} g/cm3 ({tc} terrain correction). Use with judgement.")
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        if e.method == "Nettleton":
            ax.plot(e.detail["densities"], e.detail["correlation"], color="#0EA5E9")
            ax.axhline(0, color="#94A3B8", lw=0.6)
            ax.axvline(e.density, color="#DC2626")
            ax.set_xlabel("Density (g/cm3)"); ax.set_ylabel("Correlation of anomaly with height")
        else:
            x, y = e.detail["x"], e.detail["y_local"]
            ax.plot(x, y, ".", ms=4, color="#475569")
            xx = np.linspace(np.min(x), np.max(x), 2)
            ax.plot(xx, e.density * xx + e.detail["intercept"], color="#DC2626")
            ax.set_xlabel("Bouguer effect minus terrain correction per g/cm3 (mGal)")
            ax.set_ylabel("Free air anomaly" + (" minus the fitted plane" if e.detail["regional"] == "plane" else "")
                          + " (mGal)")
            ax.text(0.02, 0.95, f"R2 = {e.detail['r2']:.3f}", transform=ax.transAxes, va="top")
        ax.set_title(f"{e.method}: {e.density:.3f} +/- {e.sigma:.3f} g/cm3")
        self.canvas.draw_idle()
        self._report["4d_" + key] = f"DENSITY {e.method}{' + plane' if key == 'parasnis_plane' else ''}: " \
                                   f"{e.density:.3f} +/- {e.sigma:.3f} g/cm3 ({tc} terrain correction, n = {e.detail['n']})"
        self._refresh_report()

    def compute(self):
        self._store_settings()
        if self.st is None:
            QMessageBox.information(self, APP_NAME, "Locate the stations first (step 2).")
            return
        inp = self._input()
        self.anom = AN.compute_anomalies(inp, self.density.value(), self.bouguer.currentData(), self.atm.isChecked())
        keys, rows = self.anom.table()
        fill_table(self.table, keys, rows, {k: 4 for k in keys})
        c = self.anom.columns
        key = "complete_bouguer_anomaly" if "complete_bouguer_anomaly" in c else (
            "spherical_bouguer_anomaly" if "spherical_bouguer_anomaly" in c else "simple_bouguer_anomaly")
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        sc = ax.scatter(c["longitude"], c["latitude"], c=c[key], s=16, cmap="turbo")
        fig.colorbar(sc, ax=ax, shrink=0.8, label=key.replace("_", " ") + " (mGal)")
        ax.set_aspect(1 / max(math.cos(math.radians(np.nanmean(c["latitude"]))), 0.1))
        ax.set_title(f"{key.replace('_', ' ').capitalize()}, {self.density.value():.3f} g/cm3")
        self.canvas.draw_idle()
        lines = [f"ANOMALIES: density {self.density.value():.3f} g/cm3, Bouguer {self.bouguer.currentData()}, "
                 f"atmospheric {'on' if self.atm.isChecked() else 'off'}"]
        for k in ("free_air_anomaly", "simple_bouguer_anomaly", "spherical_bouguer_anomaly", "terrain_corr",
                  "complete_bouguer_anomaly"):
            if k in c:
                lines.append(f"  {k}: {np.nanmin(c[k]):.3f} .. {np.nanmax(c[k]):.3f} mGal")
        lines += [f"  {n}" for n in self.anom.notes]
        self._report["4"] = "\n".join(lines)
        self._refresh_report()
        self.right.setCurrentIndex(0)
        self.status.setText("Anomalies computed. Save the table or grid the anomaly.")

    def export_table(self):
        if self.anom is None:
            QMessageBox.information(self, APP_NAME, "Compute the anomalies first.")
            return
        p, _ = QFileDialog.getSaveFileName(self, "Save table", os.path.join(self.state.folder, "bouguer.csv"),
                                           "CSV (*.csv);;Excel (*.xlsx)")
        if not p:
            return
        self.write_table(p)
        self.status.setText(f"Saved {p}")

    def write_table(self, path):
        keys, rows = self.anom.table()
        if path.lower().endswith(".xlsx"):
            import openpyxl
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Bouguer"
            ws.append(keys)
            for r in rows:
                ws.append([float(v) if isinstance(v, (float, np.floating)) else str(v) for v in r])
            wb.save(path)
        else:
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(keys)
                for r in rows:
                    w.writerow([f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in r])

    def grid_anomaly(self):
        if self.anom is None:
            QMessageBox.information(self, APP_NAME, "Compute the anomalies first.")
            return
        c = self.anom.columns
        key = "complete_bouguer_anomaly" if "complete_bouguer_anomaly" in c else "simple_bouguer_anomaly"
        x = c.get("x", c["longitude"]); y = c.get("y", c["latitude"])
        p = os.path.join(self.state.folder, key + ".xyz")
        with open(p, "w") as f:
            f.write(f"x y {key}\n")
            for a, b, v in zip(x, y, c[key]):
                if np.isfinite(a) and np.isfinite(b) and np.isfinite(v):
                    f.write(f"{a:.4f} {b:.4f} {v:.5f}\n")
        from .tools import GriddingDialog
        dlg = GriddingDialog(self.state, self.parent(), self.theme)
        if hasattr(self.parent(), "_open_results"):
            dlg.resultsReady.connect(self.parent()._open_results)
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        dlg.load(p)
        dlg.hull.setChecked(True)
        dlg.show()
        self._grid_dialog = dlg

    def save_report(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save report", os.path.join(self.state.folder, "reduction_report.txt"),
                                           "Text (*.txt)")
        if p:
            with open(p, "w", encoding="utf-8") as f:
                f.write(self.report.toPlainText())


# ======================================================================= GGM terrain
class GGMTerrainDialog(ToolDialog):
    resultsReady = Signal(list)

    def __init__(self, state, parent=None, theme="light"):
        super().__init__("Terrain Correction of a GGM Grid", state, parent, theme)
        self.resize(1200, 780)
        self.gdf = None
        self.res = None
        root = QHBoxLayout(self)
        left = QWidget(); lv = QVBoxLayout(left)
        t = QLabel("Terrain correction of an ICGEM grid"); t.setObjectName("Title"); lv.addWidget(t)
        lv.addWidget(muted("For gravity_anomaly_bg grids from the ICGEM calculation service (simple Bouguer "
                           "anomaly: plate only, band limited topography). The DEM is smoothed to the model's "
                           "resolution before the terrain correction, so no detail the model cannot have is "
                           "added. ICGEM now also computes complete spherical Bouguer anomalies itself (Uz and "
                           "Ince 2025, GJI 244, ggaf473): prefer those where available and use this tool as a "
                           "cross-check."))
        g = QGroupBox("Grid")
        f = QFormLayout(g)
        row = QHBoxLayout()
        self.file = QLineEdit()
        b = QPushButton("Open..."); b.clicked.connect(self.browse)
        row.addWidget(self.file, 1); row.addWidget(b)
        f.addRow("ICGEM .gdf:", row)
        self.info = muted("")
        f.addRow(self.info)
        self.nmax = QSpinBox(); self.nmax.setRange(0, 100000); self.nmax.setValue(2190)
        self.nmax.setSpecialValueText("0 (no smoothing)")
        self.density = QDoubleSpinBox(); self.density.setRange(1.0, 3.5); self.density.setDecimals(3)
        self.density.setValue(2.67); self.density.setSuffix(" g/cm3")
        self.radius = QDoubleSpinBox(); self.radius.setRange(5, 300); self.radius.setDecimals(3)
        self.radius.setValue(HAYFORD_RADIUS / 1000); self.radius.setSuffix(" km")
        f.addRow("Maximum degree of the model:", self.nmax)
        f.addRow("Density (as in the grid):", self.density)
        f.addRow("Outer radius:", self.radius)
        lv.addWidget(g)
        self.dem = DEMBox()
        lv.addWidget(self.dem)
        self.go = QPushButton("Compute and save grids"); self.go.setObjectName("Primary")
        self.go.clicked.connect(self.run)
        lv.addWidget(self.go)
        self.status = muted("")
        lv.addWidget(self.status)
        lv.addStretch(1)
        root.addWidget(left, 0)
        self.canvas = MplCanvas(self, figsize=(7, 6))
        root.addWidget(self.canvas, 1)

    def browse(self):
        p, _ = QFileDialog.getOpenFileName(self, "ICGEM grid", self.state.folder, "ICGEM grid (*.gdf);;All files (*)")
        if p:
            self.load(p)

    def load(self, path):
        from ...gravred.ggm import read_gdf
        try:
            self.gdf = read_gdf(path)
        except Exception as exc:
            QMessageBox.critical(self, APP_NAME, str(exc))
            return
        self.file.setText(path)
        g = self.gdf
        try:
            self.nmax.setValue(int(float(g.header.get("max_used_degree", "2190").split()[0])))
        except ValueError:
            pass
        self.info.setText(f"{g.header.get('modelname', '?')}: {g.functional} ({g.unit}), {g.value.shape[1]} x "
                          f"{g.value.shape[0]} nodes, lon {g.lon[0]:.3f} .. {g.lon[-1]:.3f}, lat {g.lat[0]:.3f} .. "
                          f"{g.lat[-1]:.3f}")
        if g.functional and g.functional != "gravity_anomaly_bg":
            self.info.setText(self.info.text() + f"\nThis is {g.functional}, not gravity_anomaly_bg: adding a "
                                                 f"terrain correction to it is only meaningful for a simple "
                                                 f"Bouguer anomaly.")

    def run(self):
        if self.gdf is None:
            QMessageBox.information(self, APP_NAME, "Open an ICGEM grid first.")
            return
        try:
            src = self.dem.source()
        except Exception as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))
            return
        from ...gravred.ggm import ggm_terrain_correction, smoothing_sigma_m
        gdf, nmax, rho, rad = self.gdf, self.nmax.value(), self.density.value(), self.radius.value() * 1000
        LO, LA = np.meshgrid(gdf.lon, gdf.lat)
        if not self.dem.confirm_download(self, *box_around(LO, LA, rad + 4 * smoothing_sigma_m(nmax))):
            return
        self.go.setEnabled(False)
        self.status.setText("Working... (downloads and terrain correction can take minutes)")
        self._poll = Poller(self.status)
        poll = self._poll
        run_async(lambda: ggm_terrain_correction(gdf, src, nmax, rho, rad, progress=poll), self._done, self._fail)

    def _fail(self, e):
        self._poll.stop()
        self.go.setEnabled(True)
        QMessageBox.critical(self, APP_NAME, f"Failed:\n{e}")

    def _done(self, res):
        self._poll.stop()
        self.go.setEnabled(True)
        self.res = res
        base = os.path.splitext(self.file.text())[0]
        paths = []
        for suffix, z, units in (("_tc", res.tc, "mGal"), ("_cba", res.complete, "mGal"), ("_H", res.height, "m")):
            g = res.gdf.to_grid(z, os.path.basename(base) + suffix)
            g.units = units
            p = base + suffix + ".grd"
            self.state.save_result(g, p, "surfer6", add=True)
            paths.append(p)
        self.resultsReady.emit(paths[:2])
        fig = self.canvas.figure
        fig.clear()
        for k, (z, title) in enumerate(((res.tc, "Terrain correction (mGal)"),
                                        (res.complete, "Complete Bouguer anomaly (mGal)"))):
            ax = fig.add_subplot(1, 2, k + 1)
            im = ax.imshow(z, origin="lower", cmap="turbo",
                           extent=[res.gdf.lon[0], res.gdf.lon[-1], res.gdf.lat[0], res.gdf.lat[-1]])
            fig.colorbar(im, ax=ax, shrink=0.6)
            ax.set_title(title, fontsize=9)
        self.canvas.draw_idle()
        self.status.setText("Saved: " + ", ".join(os.path.basename(p) for p in paths) + "\n" + "\n".join(res.notes))
