"""Local stress from geoid heights (Camelbeeck et al. 2013; Oruç and Balkan 2021)."""
from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QRadioButton,
                               QScrollArea, QSpinBox, QSplitter, QVBoxLayout, QWidget)

from ... import APP_NAME
from ...core import geoid_stress as GS
from ..widgets.common import GridSelector, muted, run_async
from ..widgets.mapview import MplCanvas
from ..widgets.stress_arrows import ARROW_STYLES, draw_stress_arrows
from .tools import _OutputRow

STRESS_MAPS = ("divergence", "max_shear", "s1", "s2")      # signed or stress valued maps
DEFAULT_SAVE = ("divergence", "max_shear", "regime", "az_sh", "nxx", "nyy", "nxy", "geoid")


def _dspin(value, lo, hi, dec=3, step=1.0, suffix=""):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(value)
    s.setKeyboardTracking(False)
    if suffix:
        s.setSuffix(suffix)
    return s


def map_style(key: str, z: np.ndarray):
    """(cmap, vmin, vmax) for an output map: stress maps diverge about zero (red = extension)."""
    v = z[np.isfinite(z)]
    if v.size == 0:
        return "turbo", 0.0, 1.0
    if key in ("divergence", "s1", "s2", "nxx", "nyy", "nxy"):
        a = float(np.percentile(np.abs(v), 99)) or float(np.abs(v).max()) or 1.0
        return "RdBu_r", -a, a
    if key == "regime":
        return "tectonic", 0.5, 3.5
    if key == "az_sh":
        return "twilight", 0.0, 180.0
    if key == "max_shear":
        return "magma_r", 0.0, float(np.percentile(v, 99)) or float(v.max()) or 1.0
    return "turbo", float(v.min()), float(v.max())


class GeoidStressDialog(QDialog):
    """Read X, Y and geoid heights (or a grid), compute the local stress and map it with arrows."""

    resultsReady = Signal(list)
    overlayReady = Signal(str, object)        # path of the main map, {"ov", "style", "scale", "key"}

    def __init__(self, state, parent=None, theme="light", grid_path=None):
        super().__init__(parent)
        self.state = state
        self.theme = theme
        self.points = None              # (x, y, n)
        self.labels = []
        self.res = None
        self.geoid = None
        self.setWindowTitle(f"Local Stress from Geoid Heights  ·  {APP_NAME}")
        self.resize(1320, 860)
        root = QHBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        root.addWidget(split)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left = QWidget()
        lv = QVBoxLayout(left)
        t = QLabel("Local Stress from Geoid Heights"); t.setObjectName("Title"); lv.addWidget(t)
        lv.addWidget(muted("Depth integrated stress generated in each lithospheric column by the second derivatives "
                           "of the geoid, used as a proxy of the gravitational potential energy (Camelbeeck et al. "
                           "2013; Oruç and Balkan 2021). Positive = extension. Maps: divergence (local "
                           "extension or compression), maximum shear, tectonic style and the principal axes."))

        # ---------------------------------------------------------------- input
        ib = QGroupBox("Geoid heights")
        iv = QVBoxLayout(ib)
        self.src_file = QRadioButton("X, Y, geoid height file (.xlsx, .dat, .txt, .csv, .xyz)")
        self.src_grid = QRadioButton("Grid in the project")
        self.src_file.setChecked(True)
        grp = QButtonGroup(self); grp.addButton(self.src_file); grp.addButton(self.src_grid)
        iv.addWidget(self.src_file)
        row = QHBoxLayout()
        self.file = QLineEdit()
        b = QPushButton("Open...")
        b.clicked.connect(self.browse)
        row.addWidget(self.file, 1); row.addWidget(b)
        iv.addLayout(row)
        cf = QFormLayout()
        self.cols = {}
        for k, lab in (("x", "X (easting):"), ("y", "Y (northing):"), ("n", "Geoid height (m):")):
            c = QComboBox()
            c.currentIndexChanged.connect(self._points_changed)
            self.cols[k] = c
            cf.addRow(lab, c)
        self.unit = QComboBox()
        self.unit.addItem("metres (UTM)", "m"); self.unit.addItem("kilometres", "km")
        self.unit.currentIndexChanged.connect(self._points_changed)
        cf.addRow("Coordinates in:", self.unit)
        iv.addLayout(cf)
        iv.addWidget(self.src_grid)
        self.selector = GridSelector(state, grid_path)
        iv.addWidget(self.selector)
        self.in_info = muted("")
        iv.addWidget(self.in_info)
        lv.addWidget(ib)

        gb = QGroupBox("Grid (scattered points only)")
        gf = QFormLayout(gb)
        self.spacing = _dspin(1000.0, 1e-6, 1e9, 3, 100.0)
        gf.addRow("Grid spacing:", self.spacing)
        self.gmethod = QComboBox()
        for k, (lab, _o) in GS.GRIDDING.items():
            self.gmethod.addItem(lab, k)
        gf.addRow("Interpolation:", self.gmethod)
        self.area = QComboBox()
        self.area.addItem("Largest rectangle inside the data (no extrapolation)", "inside")
        self.area.addItem("Bounding box, nodes outside the data blank", "box")
        gf.addRow("Area:", self.area)
        lv.addWidget(gb)

        # ---------------------------------------------------------------- method
        mb = QGroupBox("Method")
        mf = QFormLayout(mb)
        self.deriv = QComboBox()
        for k, lab in GS.DERIVATIVES.items():
            self.deriv.addItem(lab, k)
        mf.addRow("Second derivatives:", self.deriv)
        self.cutoff = _dspin(0.0, 0.0, 5000.0, 1, 10.0, " km")
        self.cutoff.setSpecialValueText("off")
        self.cutoff.setToolTip("Gaussian low pass of the geoid before the derivatives; the amplitude is halved at "
                               "this wavelength. Nodes near the edge, where the filter is unreliable, are blanked.")
        mf.addRow("Cutoff wavelength:", self.cutoff)
        mf.addRow(muted("Isostasy, which the method assumes, holds only above the flexural wavelength (100 to 200 "
                        "km for an elastic thickness of 10 km). Shorter wavelengths mostly show topography and "
                        "shallow density. Off reproduces the published method."))
        self.sigma = _dspin(0.0, 0.0, 50.0, 2, 0.1)
        self.sigma.setSpecialValueText("off")
        self.window = QSpinBox(); self.window.setRange(0, 101); self.window.setSingleStep(2); self.window.setValue(0)
        self.window.setSpecialValueText("automatic")
        sm = QHBoxLayout()
        sm.addWidget(QLabel("sigma")); sm.addWidget(self.sigma); sm.addWidget(QLabel("window")); sm.addWidget(self.window)
        smw = QWidget(); smw.setLayout(sm); sm.setContentsMargins(0, 0, 0, 0)
        mf.addRow("Extra smoothing (nodes):", smw)
        self.col_auto = QCheckBox("Column size = grid spacing (as Camelbeeck et al. 2013)")
        self.col_auto.setChecked(True)
        self.col_size = _dspin(5.0, 1e-3, 1e4, 3, 1.0, " km")
        self.col_size.setEnabled(False)
        self.col_auto.toggled.connect(lambda on: self.col_size.setEnabled(not on))
        mf.addRow("", self.col_auto)
        mf.addRow("Column size:", self.col_size)
        self.thick = _dspin(0.0, 0.0, 300.0, 2, 1.0, " km")
        self.thick.setSpecialValueText("off (N/m)")
        mf.addRow("Divide by thickness (MPa):", self.thick)
        self.conv = QComboBox()
        for k, lab in GS.CONVENTIONS.items():
            self.conv.addItem(lab, k)
        mf.addRow("Sign:", self.conv)
        mf.addRow(muted(f"K = g²/(2πG) = {GS.k_factor():.4g} N/m² (g = {GS.G_SURFACE}, "
                        f"G = {GS.G_NEWTON:.5g}). The stress in N/m grows with the square of the column size: "
                        "keep it fixed when comparing areas."))
        lv.addWidget(mb)

        # ---------------------------------------------------------------- display
        db = QGroupBox("Map and arrows")
        df = QFormLayout(db)
        self.show_key = QComboBox()
        for k, (lab, _u, _f) in GS.OUTPUTS.items():
            self.show_key.addItem(lab, k)
        self.show_key.currentIndexChanged.connect(self.redraw)
        df.addRow("Map:", self.show_key)
        self.arrows = QComboBox()
        for k, lab in ARROW_STYLES.items():
            self.arrows.addItem(lab, k)
        self.arrows.currentIndexChanged.connect(self.redraw)
        df.addRow("Arrows:", self.arrows)
        self.step = QSpinBox(); self.step.setRange(0, 1000); self.step.setSpecialValueText("automatic")
        self.step.valueChanged.connect(self.redraw)
        df.addRow("Arrow cell (nodes):", self.step)
        self.average = QCheckBox("Arrows from the stress averaged over each cell")
        self.average.setChecked(True)
        self.average.setToolTip("On: the principal axes of the mean tensor of the cell. Off: the single node in "
                                "the middle of the cell, which gives aliased arrows where the field changes "
                                "within less than the arrow spacing.")
        self.average.toggled.connect(self.redraw)
        df.addRow("", self.average)
        self.ascale = _dspin(1.0, 0.05, 20.0, 2, 0.1)
        self.ascale.valueChanged.connect(self.redraw)
        df.addRow("Arrow length factor:", self.ascale)
        lv.addWidget(db)

        bc = QPushButton("Compute")
        bc.setObjectName("Primary")
        bc.clicked.connect(self.compute)
        self.compute_btn = bc
        lv.addWidget(bc)

        ob = QGroupBox("Save")
        ov = QVBoxLayout(ob)
        self.out = _OutputRow(state, "geoid_stress")
        ov.addWidget(self.out)
        self.save_all = QCheckBox("Save every map")
        self.save_all.setToolTip("Otherwise: divergence, maximum shear, tectonic style, SH azimuth, the "
                                 "curvatures and the geoid grid used")
        ov.addWidget(self.save_all)
        self.save_table = QCheckBox("Save the node table and the arrows as CSV")
        self.save_table.setChecked(True)
        ov.addWidget(self.save_table)
        self.open_map = QCheckBox("Open the shown map with its arrows")
        self.open_map.setChecked(True)
        ov.addWidget(self.open_map)
        bs = QPushButton("Save results")
        bs.clicked.connect(self.save)
        self.save_btn = bs
        ov.addWidget(bs)
        lv.addWidget(ob)
        self.msg = muted("")
        self.msg.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lv.addWidget(self.msg)
        lv.addStretch(1)
        scroll.setWidget(left)
        split.addWidget(scroll)

        self.canvas = MplCanvas(self)
        split.addWidget(self.canvas)
        split.setSizes([540, 860])
        self.redraw()

    # ------------------------------------------------------------------ input
    def browse(self):
        p, _ = QFileDialog.getOpenFileName(self, "Geoid heights (X, Y, N)", self.state.folder,
                                           "Tables (*.xlsx *.xlsm *.dat *.txt *.csv *.xyz);;All files (*)")
        if p:
            self.load(p)

    def load(self, path):
        try:
            x, y, n, labels, cols = GS.read_points(path)
        except Exception as exc:
            QMessageBox.critical(self, APP_NAME, f"Cannot read the file:\n{exc}")
            return
        self._path = path
        self.res = None
        self.file.setText(path)
        self.src_file.setChecked(True)
        self.labels = labels
        for k, c in zip(("x", "y", "n"), cols):
            cb = self.cols[k]
            cb.blockSignals(True)
            cb.clear()
            for j, lab in enumerate(labels):
                cb.addItem(f"{chr(ord('A') + j) if j < 26 else j + 1}: {lab}", j)
            cb.setCurrentIndex(c)
            cb.blockSignals(False)
        span = max(np.ptp(x), np.ptp(y))
        self.unit.blockSignals(True)
        self.unit.setCurrentIndex(0 if span > 5000 else 1)
        self.unit.blockSignals(False)
        self.out.name.setText(os.path.splitext(os.path.basename(path))[0] + "_stress")
        self._points_changed()

    def _points_changed(self):
        path = getattr(self, "_path", None)
        if not path:
            return
        cols = tuple(self.cols[k].currentData() for k in ("x", "y", "n"))
        if None in cols:
            return
        try:
            x, y, n, _l, _c = GS.read_points(path, columns=cols)
        except Exception as exc:
            self.in_info.setText(f"Cannot use these columns: {exc}")
            self.points = None
            return
        self.points = (x, y, n)
        reg = GS.regular_grid_from_points(x, y, n)
        h = GS.suggest_spacing(x, y)
        nice = float(f"{h:.3g}")
        self.spacing.setValue(reg.dx if reg is not None else nice)
        u = self.unit.currentData()
        self.in_info.setText(f"{len(x)} points; x {x.min():.6g} .. {x.max():.6g}, y {y.min():.6g} .. {y.max():.6g} {u}; "
                             f"geoid {n.min():.3f} .. {n.max():.3f} m. " +
                             ("Regular grid." if reg is not None else f"Scattered; median spacing {h:.4g} {u}."))
        if np.ptp(n) > 200 or abs(np.mean(n)) > 200:
            self.in_info.setText(self.in_info.text() + "  Check the column: geoid heights are normally within "
                                                       "±110 m.")
        if GS.looks_geographic(x, y):
            self.in_info.setText(self.in_info.text() + "  These coordinates look like longitude and latitude in "
                                 "degrees: convert them to UTM metres first (Grid > Import Global Model Grid "
                                 "does that for a model grid); degrees would give wrong derivatives.")
        self.res = None
        self.redraw()

    # ------------------------------------------------------------------ compute
    def _params(self):
        col = None if self.col_auto.isChecked() else (self.col_size.value(), self.col_size.value())
        win = self.window.value()
        if win and win % 2 == 0:
            win += 1
        return dict(length_unit=self.unit.currentData(), column_km=col, method=self.deriv.currentData(),
                    convention=self.conv.currentData(), thickness_km=self.thick.value(),
                    smooth_sigma=self.sigma.value(), smooth_window=win, cutoff_km=self.cutoff.value())

    def compute(self):
        params = self._params()
        if self.src_file.isChecked():
            if self.points is None:
                QMessageBox.information(self, APP_NAME, "Open a file with X, Y and geoid heights first.")
                return
            x, y, n = self.points
            if GS.looks_geographic(x, y) and QMessageBox.question(
                    self, APP_NAME, "The coordinates look like degrees of longitude and latitude. The tool needs "
                                    "projected coordinates (UTM metres or km). Compute anyway?") != QMessageBox.Yes:
                return
            spacing, gm, area = self.spacing.value(), self.gmethod.currentData(), self.area.currentData()

            def make():
                return GS.grid_points(x, y, n, spacing, gm, area)
        else:
            gp = self.selector.path()
            if not gp:
                QMessageBox.information(self, APP_NAME, "Choose a geoid grid.")
                return
            grid = self.state.grid(gp)

            def make():
                return grid, f"Grid {os.path.basename(gp)}: {grid.nx} x {grid.ny} nodes, spacing {grid.dx:.6g} x {grid.dy:.6g}."

        def work():
            g, desc = make()
            return g, desc, GS.geoid_stress(g, **params)

        def done(out):
            self.compute_btn.setEnabled(True)
            self.compute_btn.setText("Compute")
            self.geoid, desc, self.res = out
            self.redraw()
            self.msg.setText(desc + "\n" + self.res.summary() + "\n" + self._arrows_line())

        def fail(err):
            self.compute_btn.setEnabled(True)
            self.compute_btn.setText("Compute")
            QMessageBox.critical(self, APP_NAME, err)

        self.compute_btn.setEnabled(False)
        self.compute_btn.setText("Working...")
        if self.points is not None and self.src_file.isChecked() and len(self.points[0]) > 20000:
            self.msg.setText(f"Gridding {len(self.points[0])} points; this can take a minute.")
        run_async(work, done, fail)

    def overlay(self):
        if self.res is None:
            return None
        return GS.axes_overlay(self.res, self.step.value(), average=self.average.isChecked())

    def _arrows_line(self):
        if self.res is None or self.arrows.currentData() == "none":
            return ""
        return GS.arrows_text(self.overlay(), self.res.meta.get("length_unit", "m"))

    # ------------------------------------------------------------------ preview
    def redraw(self):
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        from ..theme import mpl_style
        st = mpl_style(self.theme)
        fig.set_facecolor(st.get("figure.facecolor", "white"))
        txt = st.get("text.color", "black")
        if self.res is None:
            if self.points is not None:
                x, y, n = self.points
                sc = ax.scatter(x, y, c=n, s=6, cmap="turbo")
                fig.colorbar(sc, ax=ax, shrink=0.8, label="Geoid height (m)")
                ax.set_aspect("equal", adjustable="box")
                ax.set_title("Input points", color=txt)
            else:
                ax.text(0.5, 0.5, "Open a file or choose a grid, then Compute.", ha="center", va="center",
                        transform=ax.transAxes, color=txt)
                ax.set_axis_off()
            self.canvas.draw_idle()
            return
        key = self.show_key.currentData()
        og = GS.output_grid(self.res, key)
        cmap, lo, hi = map_style(key, og.z)
        import matplotlib
        cm = matplotlib.colormaps[cmap]
        g = self.res.grid
        im = ax.imshow(og.z, origin="lower", extent=(g.xmin - g.dx / 2, g.xmax + g.dx / 2,
                                                     g.ymin - g.dy / 2, g.ymax + g.dy / 2),
                       cmap=cm, vmin=lo, vmax=hi, interpolation="nearest", aspect="equal")
        cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
        if key == "regime":
            cb.set_ticks([1, 2, 3])
            cb.set_ticklabels(["normal", "strike-slip", "thrust"])
        else:
            cb.set_label(og.units)
        ov = self.overlay()
        info = draw_stress_arrows(ax, ov, self.arrows.currentData(), self.ascale.value(), text_color=txt)
        if info and ov.get("pairs", 0) >= 4 and np.isfinite(ov.get("sh_change", np.nan)):
            info += f"\nNeighbouring SH differ by {ov['sh_change']:.0f}° (45° if unrelated)"
        ax.set_title(GS.OUTPUTS[key][0], color=txt, fontsize=10)
        ax.set_xlabel(f"Easting ({self.res.meta.get('length_unit', 'm')})")
        ax.set_ylabel(f"Northing ({self.res.meta.get('length_unit', 'm')})")
        ax.ticklabel_format(useOffset=False, style="plain")
        if info:
            ax.text(0.01, 0.01, info, transform=ax.transAxes, fontsize=7, color=txt,
                    bbox=dict(boxstyle="round", fc=st.get("axes.facecolor", "white"), alpha=0.8, lw=0))
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ save
    def save(self):
        if self.res is None:
            QMessageBox.information(self, APP_NAME, "Compute first.")
            return
        folder = self.out.folder.text().strip() or self.state.folder
        if not os.path.isdir(folder):
            QMessageBox.warning(self, APP_NAME, f"Output folder does not exist:\n{folder}")
            return
        base_path, fmt = self.out.path()
        base, ext = os.path.splitext(base_path)
        shown = self.show_key.currentData()
        keys = list(GS.OUTPUTS) if self.save_all.isChecked() else list(DEFAULT_SAVE)
        if shown not in keys:
            keys.insert(0, shown)
        paths = {}
        for key in keys:
            p = f"{base}_{key}{ext}"
            g = GS.output_grid(self.res, key)
            g.name = os.path.basename(p)
            self.state.save_result(g, p, fmt, add=True)
            paths[key] = p
        tables = []
        if self.save_table.isChecked():
            tp = f"{base}_nodes.csv"
            np.savetxt(tp, GS.node_table(self.res), delimiter=",", header=",".join(GS.TABLE_HEADER), comments="",
                       fmt="%.10g")
            ov = self.overlay()
            ap = f"{base}_arrows.csv"
            np.savetxt(ap, GS.arrows_table(ov), delimiter=",", header=GS.ARROWS_HEADER, comments="", fmt="%.10g")
            tables = [tp, ap]
        arrows = self._arrows_line()
        self.msg.setText(self.res.summary() + ("\n" + arrows if arrows else "") + "\nSaved: " +
                         ", ".join(os.path.basename(p) for p in list(paths.values()) + tables))
        if self.open_map.isChecked():
            main = paths[shown]
            self.resultsReady.emit([main])
            self.overlayReady.emit(main, {"ov": self.overlay(), "style": self.arrows.currentData(),
                                          "scale": self.ascale.value(), "key": shown})
