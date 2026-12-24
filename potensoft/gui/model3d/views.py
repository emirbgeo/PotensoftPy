"""Views of the 3-D modelling window: 3-D model view, equivalent layer, Euler 3-D and the buffer."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QGroupBox,
                               QHBoxLayout, QHeaderView, QLabel, QPlainTextEdit, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from ... import APP_NAME
from ...model2d.model import DATA_UNIT, PROPERTY
from ...model3d import processing as PR
from ..model2d.dialogs import dspin, ispin
from ..widgets.common import muted, run_async
from ..widgets.mapview import MplCanvas


def cmap_for(kind):
    return "RdBu_r" if kind == "grav" else "magma"


def plan_scatter(ax, x, y, v, cmap="viridis", vmin=None, vmax=None, contour=True, size=14):
    """Data at scattered stations: filled contours of a triangulation (where it works) and the stations."""
    ok = np.isfinite(v)
    im = None
    if contour and ok.sum() >= 4 and np.ptp(x[ok]) > 0 and np.ptp(y[ok]) > 0:
        try:
            lv = np.linspace(np.nanmin(v[ok]) if vmin is None else vmin, np.nanmax(v[ok]) if vmax is None else vmax, 21)
            if lv[-1] > lv[0]:
                im = ax.tricontourf(x[ok], y[ok], v[ok], levels=lv, cmap=cmap, extend="both")
        except Exception:
            im = None
    if im is not None:
        ax.scatter(x[ok], y[ok], c="k", s=2, lw=0)
        return im
    return ax.scatter(x[ok], y[ok], c=v[ok], s=size, cmap=cmap, vmin=vmin, vmax=vmax, lw=0)


def symmetric(v, q=99):
    a = float(np.nanpercentile(np.abs(v), q)) if np.isfinite(v).any() else 1.0
    return -a if a > 0 else -1.0, a if a > 0 else 1.0


def value_limits(kind, values):
    if kind == "grav":
        return symmetric(values)
    lo = float(np.nanpercentile(values, 1)) if np.isfinite(values).any() else 0.0
    hi = float(np.nanpercentile(values, 99)) if np.isfinite(values).any() else 1e-3
    return min(lo, 0.0), hi if hi > min(lo, 0.0) else min(lo, 0.0) + 1e-3


# ============================================================================ 3-D view
class View3DWindow(QDialog):
    """Cross-planes (XY, XZ, YZ) through the model, or the cells beyond a threshold as boxes."""

    def __init__(self, survey, model, kind="grav", parent=None, indices=None):
        super().__init__(parent)
        self.survey, self.model, self.kind = survey, model, kind
        self.setWindowTitle(f"3-D model view  ·  {APP_NAME}")
        self.resize(1300, 880)
        m = model.mesh
        k, iy, ix = indices or (m.nl // 3, m.ny // 2, m.nx // 2)
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        g = QGroupBox("Display")
        f = QFormLayout(g)
        self.mode = QComboBox()
        self.mode.addItem("Cross-planes", "planes"); self.mode.addItem("Cells beyond a threshold", "cells")
        self.kindc = QComboBox()
        self.kindc.addItem("Density contrast", "grav"); self.kindc.addItem("Susceptibility", "mag")
        self.kindc.setCurrentIndex(0 if kind == "grav" else 1)
        self.k = ispin(k, 0, m.nl - 1); self.iy = ispin(iy, 0, m.ny - 1); self.ix = ispin(ix, 0, m.nx - 1)
        self.show_xy = QCheckBox("Plan (layer)"); self.show_xy.setChecked(True)
        self.show_xz = QCheckBox("Section along x (row)"); self.show_xz.setChecked(True)
        self.show_yz = QCheckBox("Section along y (column)"); self.show_yz.setChecked(True)
        self.thr = dspin(0.0, 0, 1e6, 5)
        self.thr.setSpecialValueText("auto (70 %)")
        self.vex = dspin(1.0, 0.1, 50, 2)
        self.core = QCheckBox("Core only (no padding)"); self.core.setChecked(True)
        self.stations = QCheckBox("Stations"); self.stations.setChecked(True)
        f.addRow("Mode:", self.mode); f.addRow("Property:", self.kindc)
        f.addRow("Layer:", self.k); f.addRow("Row:", self.iy); f.addRow("Column:", self.ix)
        f.addRow(self.show_xy); f.addRow(self.show_xz); f.addRow(self.show_yz)
        f.addRow("Threshold |value|:", self.thr); f.addRow("Vertical exaggeration:", self.vex)
        f.addRow(self.core); f.addRow(self.stations)
        left.addWidget(g)
        b = QPushButton("Save picture...")
        b.clicked.connect(self.save_png)
        left.addWidget(b)
        left.addWidget(muted("Potential field data do not fix depth: the vertical distribution comes from the "
                             "depth weighting, regularisation and limits of the inversion."))
        left.addStretch(1)
        lw = QWidget(); lw.setLayout(left); lw.setMaximumWidth(340)
        root.addWidget(lw)
        self.canvas = MplCanvas(self, (10, 8))
        root.addWidget(self.canvas, 1)
        for w in (self.mode, self.kindc):
            w.currentIndexChanged.connect(self.draw)
        for w in (self.k, self.iy, self.ix, self.thr, self.vex):
            w.valueChanged.connect(self.draw)
        for w in (self.show_xy, self.show_xz, self.show_yz, self.core, self.stations):
            w.toggled.connect(self.draw)
        self.draw()

    def _core_range(self):
        m = self.model.mesh
        p = int(m.settings.pad_cells) if self.core.isChecked() else 0
        return (p, m.nx - p), (p, m.ny - p)

    def draw(self):
        import matplotlib
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        kind = self.kindc.currentData()
        m = self.model.mesh
        V = self.model.props[kind].values.reshape(m.nl, m.ny, m.nx)
        (x0, x1), (y0, y1) = self._core_range()
        vmin, vmax = value_limits(kind, V[:, y0:y1, x0:x1])
        cm = matplotlib.colormaps[cmap_for(kind)]
        norm = matplotlib.colors.Normalize(vmin, vmax)
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot(111, projection="3d")
        polys, cols = [], []

        def quad(xa, ya, za):
            return list(zip(xa, ya, za))

        def to_map(xl, yl):
            e, n = m.to_map(np.asarray(xl, float), np.asarray(yl, float))
            return e, n
        if self.mode.currentData() == "planes":
            k, iy, ix = self.k.value(), self.iy.value(), self.ix.value()
            if self.show_xy.isChecked():
                for jy in range(y0, y1):
                    for jx in range(x0, x1):
                        xs = [m.xnode[jx], m.xnode[jx + 1], m.xnode[jx + 1], m.xnode[jx]]
                        ys = [m.ynode[jy], m.ynode[jy], m.ynode[jy + 1], m.ynode[jy + 1]]
                        z = -0.5 * (m.znode[k, jy, jx] + m.znode[k + 1, jy, jx])
                        e, n = to_map(xs, ys)
                        polys.append(quad(e, n, [z] * 4)); cols.append(cm(norm(V[k, jy, jx])))
            if self.show_xz.isChecked():
                yl = 0.5 * (m.ynode[iy] + m.ynode[iy + 1])
                for kk in range(m.nl):
                    for jx in range(x0, x1):
                        xs = [m.xnode[jx], m.xnode[jx + 1], m.xnode[jx + 1], m.xnode[jx]]
                        zt, zb = -m.znode[kk, iy, jx], -m.znode[kk + 1, iy, jx]
                        e, n = to_map(xs, [yl] * 4)
                        polys.append(quad(e, n, [zt, zt, zb, zb])); cols.append(cm(norm(V[kk, iy, jx])))
            if self.show_yz.isChecked():
                xl = 0.5 * (m.xnode[ix] + m.xnode[ix + 1])
                for kk in range(m.nl):
                    for jy in range(y0, y1):
                        ys = [m.ynode[jy], m.ynode[jy + 1], m.ynode[jy + 1], m.ynode[jy]]
                        zt, zb = -m.znode[kk, jy, ix], -m.znode[kk + 1, jy, ix]
                        e, n = to_map([xl] * 4, ys)
                        polys.append(quad(e, n, [zt, zt, zb, zb])); cols.append(cm(norm(V[kk, jy, ix])))
        else:
            sub = V[:, y0:y1, x0:x1]
            thr = self.thr.value() or 0.7 * float(np.nanmax(np.abs(sub)))
            sel = np.argwhere(np.abs(V) >= thr)
            sel = sel[(sel[:, 1] >= y0) & (sel[:, 1] < y1) & (sel[:, 2] >= x0) & (sel[:, 2] < x1)]
            if len(sel) > 4000:
                order = np.argsort(-np.abs(V[sel[:, 0], sel[:, 1], sel[:, 2]]))
                sel = sel[order[:4000]]
            for kk, jy, jx in sel:
                xa, xb = m.xnode[jx], m.xnode[jx + 1]
                ya, yb = m.ynode[jy], m.ynode[jy + 1]
                zt, zb = -m.znode[kk, jy, jx], -m.znode[kk + 1, jy, jx]
                c = cm(norm(V[kk, jy, jx]))
                for xs, ys, zs in (([xa, xb, xb, xa], [ya, ya, yb, yb], [zt] * 4),
                                   ([xa, xb, xb, xa], [ya, ya, yb, yb], [zb] * 4),
                                   ([xa, xb, xb, xa], [ya] * 4, [zt, zt, zb, zb]),
                                   ([xa, xb, xb, xa], [yb] * 4, [zt, zt, zb, zb]),
                                   ([xa] * 4, [ya, yb, yb, ya], [zt, zt, zb, zb]),
                                   ([xb] * 4, [ya, yb, yb, ya], [zt, zt, zb, zb])):
                    e, n = to_map(xs, ys)
                    polys.append(quad(e, n, zs)); cols.append(c)
            ax.set_title(f"{len(sel)} cells with |value| >= {thr:.3g} {PROPERTY[kind][1]}", loc="left", fontsize=9)
        if polys:
            pc = Poly3DCollection(polys, facecolors=cols, edgecolors=(0, 0, 0, 0.15), linewidths=0.2)
            ax.add_collection3d(pc)
            P = np.array([p for q in polys for p in q])
            ax.set_xlim(P[:, 0].min(), P[:, 0].max()); ax.set_ylim(P[:, 1].min(), P[:, 1].max())
            ztop = max(P[:, 2].max(), float(np.max(self.survey.z)))
            ax.set_zlim(P[:, 2].min(), ztop)
        if self.stations.isChecked():
            ax.scatter(self.survey.x, self.survey.y, self.survey.z, c="k", s=3, depthshade=False)
        try:
            ex = np.ptp(ax.get_xlim()); ey = np.ptp(ax.get_ylim()); ez = np.ptp(ax.get_zlim()) * self.vex.value()
            sc = max(ex, ey, ez)
            ax.set_box_aspect((ex / sc, ey / sc, max(ez / sc, 0.05)), zoom=1.2)
        except Exception:
            pass
        sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cm)
        fig.colorbar(sm, ax=ax, shrink=0.6, label=f"{PROPERTY[kind][0]} ({PROPERTY[kind][1]})")
        ax.set_xlabel("Easting (m)"); ax.set_ylabel("Northing (m)"); ax.set_zlabel("Elevation (m)")
        self.canvas.draw_idle()

    def save_png(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save picture", "model3d.png", "PNG (*.png)")
        if p:
            self.canvas.figure.savefig(p, dpi=200)


# ============================================================================ equivalent layer
class EquivalentLayerWindow(QDialog):
    """Equivalent layer: depth (or automatic), fit errors, products, replace data."""
    applied = Signal(str, object, str)          # kind, values, history label

    def __init__(self, survey, kind, parent=None):
        super().__init__(parent)
        self.survey, self.kind = survey, kind
        self.layer = None
        self.products = None
        self.setWindowTitle(f"Equivalent layer ({'gravity' if kind == 'grav' else 'magnetic'})  ·  {APP_NAME}")
        self.resize(1250, 800)
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        f = QFormLayout()
        self.depth = dspin(0.0, 0, 1e7, 1, " m")
        self.depth.setSpecialValueText("default (two block sizes)")
        self.auto = QCheckBox("Automatic depth (6 depths, smoothest that fits)")
        self.maxs = ispin(4000, 10, 20000)
        self.height = dspin(500.0, 0, 1e6, 1, " m")
        f.addRow("Layer depth:", self.depth); f.addRow(self.auto); f.addRow("Largest number of sources:", self.maxs)
        f.addRow("Upward continuation height:", self.height)
        left.addLayout(f)
        b = QPushButton("Calculate layer")
        b.clicked.connect(self.calculate)
        left.addWidget(b)
        self.show = QComboBox()
        for k, lab in (("field", "Layer field"), ("resid", "Observed minus layer"), ("dx", "dT/dx (east)"),
                       ("dy", "dT/dy (north)"), ("dz", "dT/dz (down)"), ("rtp", "Reduced to the pole"),
                       ("up", "Continued upward (regional)"), ("upres", "Observed minus upward (residual)")):
            self.show.addItem(lab, k)
        self.show.currentIndexChanged.connect(self.draw)
        left.addWidget(QLabel("Show:")); left.addWidget(self.show)
        b = QPushButton("Replace the observed data with the shown product")
        b.clicked.connect(self.apply)
        left.addWidget(b)
        self.text = QPlainTextEdit(); self.text.setReadOnly(True)
        left.addWidget(self.text, 1)
        lw = QWidget(); lw.setLayout(left); lw.setMaximumWidth(380)
        root.addWidget(lw)
        self.canvas = MplCanvas(self, (9, 7))
        root.addWidget(self.canvas, 1)
        self.text.setPlainText("Point sources one per block of stations at the chosen depth below the topography; "
                               "intensities fitted by CGLS. Press Calculate.")

    def calculate(self):
        sv, kind = self.survey, self.kind
        depth = self.depth.value() or None
        auto, maxs, h = self.auto.isChecked(), self.maxs.value(), self.height.value()
        self.text.setPlainText("Calculating...")

        def job():
            L = PR.equivalent_layer3d(sv, kind, depth, auto=auto, max_sources=maxs)
            pr = PR.layer_products(sv, L)
            pr["up"] = PR.upward_regional(sv, kind, h, L)
            return L, pr
        run_async(job, self._done, lambda m: self.text.setPlainText(f"Failed: {m}"))

    def _done(self, out):
        self.layer, self.products = out
        L = self.layer
        d = np.asarray(self.survey.values(self.kind), float)
        self.products["resid"] = d - self.products["field"]
        self.products["upres"] = d - self.products["up"]
        lines = [f"Depth {L.depth:.1f} m below the topography; block {L.block:.1f} m; {L.px.size} sources; "
                 f"{L.iterations} CGLS iterations",
                 f"rms error {L.rms_error:.3g} % of the rms data spread (strict)",
                 f"mean error {L.mean_error:.3g} % of the data range"]
        if L.holdout_error is not None:
            lines.append(f"hold-out error on every fifth station {L.holdout_error:.3g} %")
        for s in L.depth_scan:
            lines.append(f"  depth {s['depth']:.1f} m: rms error {s['rms_error']:.3g} %")
        lines.append("A too deep layer misses short anomalies; a too shallow one makes spots under the stations and "
                     "unstable derivatives.")
        self.text.setPlainText("\n".join(lines))
        self.draw()

    def draw(self):
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        if self.products is None:
            self.canvas.draw_idle()
            return
        key = self.show.currentData()
        v = self.products.get(key)
        if v is None:
            ax.text(0.5, 0.5, "Reduction to the pole applies to total field magnetic data", ha="center",
                    transform=ax.transAxes)
            self.canvas.draw_idle()
            return
        im = plan_scatter(ax, self.survey.x, self.survey.y, v, "RdBu_r" if key in ("resid", "upres") else "viridis",
                          *(symmetric(v) if key in ("resid", "upres") else (None, None)))
        fig.colorbar(im, ax=ax, label=self.show.currentText())
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Easting (m)"); ax.set_ylabel("Northing (m)")
        self.canvas.draw_idle()

    def apply(self):
        if self.products is None:
            return
        key = self.show.currentData()
        v = self.products.get(key)
        if v is None:
            return
        self.applied.emit(self.kind, np.asarray(v, float), f"replaced by the equivalent layer product '{self.show.currentText()}' "
                                                            f"(depth {self.layer.depth:.0f} m)")


# ============================================================================ Euler 3-D
class Euler3DWindow(QDialog):
    solutionsReady = Signal(object)

    def __init__(self, survey, kind, max_depth=None, parent=None):
        super().__init__(parent)
        self.survey, self.kind, self.max_depth = survey, kind, max_depth
        self.sol = None
        self.setWindowTitle(f"Euler deconvolution 3-D  ·  {APP_NAME}")
        self.resize(1300, 820)
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        f = QFormLayout()
        self.radius = dspin(3 * survey.spacing, 0.01, 1e7, 1, " m")
        self.auto = QCheckBox("Auto window (x 1.1 up to ten times, smallest error kept)")
        self.iters = ispin(3, 1, 50)
        self.maxerr = dspin(10.0, 0.1, 1000, 1, " %")
        self.idx = {}
        r = QHBoxLayout()
        for n in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
            c = QCheckBox(f"{n:g}")
            c.setChecked(n == 1.0)
            self.idx[n] = c
            r.addWidget(c)
        f.addRow("Window radius:", self.radius); f.addRow(self.auto); f.addRow("Structural index N:", r)
        f.addRow("Robust iterations:", self.iters); f.addRow("Show solutions with error below:", self.maxerr)
        left.addLayout(f)
        b = QPushButton("Calculate")
        b.clicked.connect(self.calculate)
        left.addWidget(b)
        b = QPushButton("Export solutions (CSV)...")
        b.clicked.connect(self.export)
        left.addWidget(b)
        b = QPushButton("Show on the model slices")
        b.clicked.connect(lambda: self.solutionsReady.emit(self._shown()) if self.sol is not None else None)
        left.addWidget(b)
        self.maxerr.valueChanged.connect(self.draw)
        self.text = QPlainTextEdit(); self.text.setReadOnly(True)
        left.addWidget(self.text, 1)
        left.addWidget(muted("The field and its derivatives come from the equivalent layer at the stations; N = 0.5 "
                             "inclined step (magnetics) or thin sheet (gravity), 1 contact or line mass, 2 point mass "
                             "or dipole line, 3 dipole."))
        lw = QWidget(); lw.setLayout(left); lw.setMaximumWidth(400)
        root.addWidget(lw)
        self.canvas = MplCanvas(self, (9, 7))
        root.addWidget(self.canvas, 1)

    def _shown(self):
        return self.sol.filtered(self.maxerr.value())

    def calculate(self):
        sv, kind = self.survey, self.kind
        idx = [n for n, c in self.idx.items() if c.isChecked()] or [1.0]
        R, auto, it, md = self.radius.value(), self.auto.isChecked(), self.iters.value(), self.max_depth
        self.text.setPlainText("Calculating the equivalent layer and the windows...")

        def job():
            L = PR.equivalent_layer3d(sv, kind)
            return L, PR.euler_3d(sv, kind, idx, R, auto, it, layer=L, max_depth=md)
        run_async(job, self._done, lambda m: self.text.setPlainText(f"Failed: {m}"))

    def _done(self, out):
        L, self.sol = out
        self.text.setPlainText(f"Equivalent layer at {L.depth:.0f} m (rms error {L.rms_error:.3g} %). "
                               f"{self.sol.x.size} solutions accepted.")
        self.draw()

    def draw(self):
        fig = self.canvas.figure
        fig.clear()
        if self.sol is None:
            self.canvas.draw_idle()
            return
        s = self._shown()
        ax = fig.add_subplot(111)
        ax.plot(self.survey.x, self.survey.y, ".", color="0.7", ms=2)
        if s.x.size:
            sc = ax.scatter(s.x, s.y, c=-s.depth, cmap="viridis_r", s=18, edgecolors="k", linewidths=0.3)
            fig.colorbar(sc, ax=ax, label="Source elevation (m)")
            self.text.appendPlainText(f"{s.x.size} solutions with error below {self.maxerr.value():g} %; median "
                                      f"elevation {np.median(-s.depth):.0f} m")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Easting (m)"); ax.set_ylabel("Northing (m)")
        self.canvas.draw_idle()

    def export(self):
        if self.sol is None:
            return
        p, _ = QFileDialog.getSaveFileName(self, "Euler solutions", "euler3d.csv", "CSV (*.csv)")
        if not p:
            return
        import csv
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["easting", "northing", "elevation", "background", "index", "error_percent", "radius"])
            for r in self._shown().table():
                w.writerow([r["x"], r["y"], r["elevation"], r["background"], r["index"], r["error"], r["radius"]])


# ============================================================================ buffer
class BufferWindow3D(QDialog):
    restored = Signal()

    def __init__(self, survey, model, parent=None):
        super().__init__(parent)
        self.survey, self.model = survey, model
        self.setWindowTitle(f"Model buffer  ·  {APP_NAME}")
        self.resize(560, 360)
        v = QVBoxLayout(self)
        v.addWidget(muted("Up to four models are kept for comparison."))
        self.t = QTableWidget(len(model.buffer), 4)
        self.t.setHorizontalHeaderLabels(["Name", "Property", "RMS", "Range"])
        self.t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.t.setSelectionBehavior(QAbstractItemView.SelectRows)
        from ...model3d.model import kernel
        for i, b in enumerate(model.buffer):
            kind = b["kind"]
            d = survey.values(kind)
            rms = float("nan")
            if d is not None:
                calc = kernel(survey, model.mesh, kind) @ b["values"]
                dc = survey.obs.dc_grav if kind == "grav" else survey.obs.dc_mag
                r = d - calc - dc
                rms = float(np.sqrt(np.nanmean(r * r)))
            for j, val in enumerate((b["name"], PROPERTY[kind][0], f"{rms:.4g} {DATA_UNIT[kind]}",
                                     f"{np.min(b['values']):.3g} to {np.max(b['values']):.3g}")):
                self.t.setItem(i, j, QTableWidgetItem(val))
        v.addWidget(self.t)
        b = QPushButton("Restore the selected model")
        b.clicked.connect(self.restore)
        v.addWidget(b)

    def restore(self):
        i = self.t.currentRow()
        if i < 0:
            return
        b = self.model.buffer[i]
        self.model.props[b["kind"]].values = np.asarray(b["values"], float).copy()
        self.restored.emit()
