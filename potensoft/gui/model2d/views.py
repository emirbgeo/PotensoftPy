"""Views of several lines: 3-D fence diagram, horizontal slices, graphics map; and per-line views:
2-D Euler deconvolution, downward continuation pseudo-section, buffer comparison."""
from __future__ import annotations

import os

import numpy as np
from matplotlib import cm, colors as mcolors
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
                               QLabel, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from ... import APP_NAME
from ...io.grids import write_grid
from ...model2d import processing as PR
from ...model2d import volume as VO
from ...model2d.model import DATA_UNIT, PROPERTY
from ..widgets.common import muted, run_async
from ..widgets.mapview import MplCanvas
from .dialogs import dspin, ispin

WARNING_3D = ("Pseudo-3-D: each line is an independent 2-D model (bodies are taken as infinitely long across "
              "the line); between lines the picture is interpolation. Potential field data do not resolve depth: "
              "the depth structure comes from the regularisation and the limits.")


def _cmap(kind):
    return "RdBu_r" if kind == "grav" else "magma"


class FenceWindow(QDialog):
    """3-D fence diagram of every line's section, with an optional horizontal plane."""

    def __init__(self, project, kind="grav", parent=None):
        super().__init__(parent)
        self.project, self.kind = project, kind
        self.setWindowTitle(f"3-D fence diagram  ·  {APP_NAME}")
        self.resize(1300, 860)
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        g = QGroupBox("Display")
        f = QFormLayout(g)
        self.kindc = QComboBox()
        for k in ("grav", "mag"):
            self.kindc.addItem("Density contrast" if k == "grav" else "Susceptibility", k)
        self.kindc.setCurrentIndex(0 if kind == "grav" else 1)
        self.vex = dspin(2.0, 0.1, 100, 2)
        self.auto = QCheckBox("Colour limits symmetric about zero, shared by all lines")
        self.auto.setChecked(True)
        self.vmax = dspin(0.2, 1e-6, 1e6, 4)
        self.alpha = dspin(0.95, 0.05, 1.0, 2)
        self.plane = QCheckBox("Horizontal plane at")
        self.level = dspin(0.0, -1e6, 1e6, 1, " m a.s.l.")
        self.core = QCheckBox("Only below the stations (no padding)")
        self.core.setChecked(True)
        f.addRow("Property:", self.kindc); f.addRow("Vertical exaggeration:", self.vex)
        f.addRow(self.auto); f.addRow("Colour limit (+-):", self.vmax); f.addRow("Opacity:", self.alpha)
        r = QHBoxLayout(); r.addWidget(self.plane); r.addWidget(self.level)
        f.addRow(r); f.addRow(self.core)
        left.addWidget(g)
        self.lines = QListWidget()
        for ln in project.survey.lines:
            it = QListWidgetItem(ln.name)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if ln.name in project.models else Qt.Unchecked)
            self.lines.addItem(it)
        left.addWidget(QLabel("Lines (checked are shown):"))
        left.addWidget(self.lines, 1)
        b = QPushButton("Redraw")
        b.clicked.connect(self.draw)
        left.addWidget(b)
        b2 = QPushButton("Save picture...")
        b2.clicked.connect(self.save_png)
        left.addWidget(b2)
        w = muted(WARNING_3D)
        w.setWordWrap(True)
        left.addWidget(w)
        lw = QWidget(); lw.setLayout(left); lw.setMaximumWidth(360)
        root.addWidget(lw)
        self.canvas = MplCanvas(self, (10, 8))
        root.addWidget(self.canvas, 1)
        top, bot = VO.level_range(project.survey, project.models)
        self.level.setValue(round(0.5 * (top + bot)))
        for w in (self.kindc,):
            w.currentIndexChanged.connect(self.draw)
        for w in (self.vex, self.vmax, self.alpha, self.level):
            w.valueChanged.connect(self.draw)
        for w in (self.auto, self.plane, self.core):
            w.toggled.connect(self.draw)
        self.lines.itemChanged.connect(lambda _: self.draw())
        self.draw()

    def _shown(self):
        names = []
        for i in range(self.lines.count()):
            it = self.lines.item(i)
            if it.checkState() == Qt.Checked and it.text() in self.project.models:
                names.append(it.text())
        return names

    def draw(self):
        kind = self.kindc.currentData()
        pj = self.project
        names = self._shown()
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot(111, projection="3d")
        models = {n: pj.models[n] for n in names}
        if not models:
            ax.text2D(0.3, 0.5, "No inverted line to show", transform=ax.transAxes)
            self.canvas.draw_idle()
            return
        if self.auto.isChecked():
            vmin, vmax = VO.symmetric_limits(models, kind)
            self.vmax.blockSignals(True); self.vmax.setValue(vmax); self.vmax.blockSignals(False)
        else:
            vmax = self.vmax.value(); vmin = -vmax
        if kind == "mag" and vmin < 0 <= min(m.props["mag"].values.min() for m in models.values()):
            vmin = 0.0
        norm = mcolors.Normalize(vmin, vmax)
        import matplotlib
        cmap = matplotlib.colormaps[_cmap(kind)]
        a = self.alpha.value()
        xs, ys, es = [], [], []
        for n in names:
            ln = pj.survey.line(n)
            geo = VO.section_geometry(ln, pj.models[n], kind, core_only=self.core.isChecked())
            X, Y, E, V = geo["x"], geo["y"], geo["elev"], geo["values"]
            fc = cmap(norm(V))
            fc[..., 3] = a
            fcp = np.zeros(X.shape + (4,))
            fcp[:-1, :-1] = fc
            ax.plot_surface(X, Y, E, facecolors=fcp, rstride=1, cstride=1, shade=False, linewidth=0,
                            antialiased=False)
            ax.plot(ln.x, ln.y, ln.z, "k.", ms=2)
            ax.text(X[0, 0], Y[0, 0], E[0, 0], f" {n}", fontsize=8)
            xs.append(X); ys.append(Y); es.append(E)
        if self.plane.isChecked():
            try:
                g = VO.horizontal_slice(pj.survey, models, kind, self.level.value())
                GX, GY = g.meshgrid() if hasattr(g, "meshgrid") else np.meshgrid(g.x, g.y)
                fc = cmap(norm(np.nan_to_num(g.z)))
                fc[..., 3] = np.where(np.isfinite(g.z), 0.85, 0.0)
                ax.plot_surface(GX, GY, np.full(GX.shape, self.level.value()), facecolors=fc, rstride=1, cstride=1,
                                shade=False, linewidth=0)
            except Exception as e:      # noqa: BLE001 - a plane outside the sections is only a hint
                ax.text2D(0.02, 0.02, f"plane: {e}", transform=ax.transAxes, fontsize=8)
        X = np.concatenate([x.ravel() for x in xs]); Y = np.concatenate([y.ravel() for y in ys])
        E = np.concatenate([e.ravel() for e in es])
        rx, ry, rz = np.ptp(X) or 1, np.ptp(Y) or 1, np.ptp(E) or 1
        try:
            ax.set_box_aspect((rx, ry, rz * self.vex.value()))
        except Exception:
            pass
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Elevation (m)")
        prop, unit = PROPERTY[kind]
        sm = cm.ScalarMappable(norm=norm, cmap=cmap)
        fig.colorbar(sm, ax=ax, shrink=0.6, label=f"{prop} ({unit})")
        ax.set_title(f"{prop}: {len(names)} line{'s' if len(names) != 1 else ''}", loc="left", fontsize=10)
        self.canvas.draw_idle()

    def save_png(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save picture", "fence.png", "PNG (*.png)")
        if p:
            self.canvas.figure.savefig(p, dpi=200)


class SlicesWindow(QDialog):
    """Horizontal slices of the line models, gridded between lines; can be sent to the main window as grids."""
    resultsReady = Signal(list)

    def __init__(self, project, kind="grav", parent=None):
        super().__init__(parent)
        self.project, self.kind = project, kind
        self.setWindowTitle(f"Horizontal slices  ·  {APP_NAME}")
        self.resize(1250, 820)
        self.grid = None
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        g = QGroupBox("Slice")
        f = QFormLayout(g)
        self.kindc = QComboBox()
        for k in ("grav", "mag"):
            self.kindc.addItem("Density contrast" if k == "grav" else "Susceptibility", k)
        self.kindc.setCurrentIndex(0 if kind == "grav" else 1)
        self.mode = QComboBox(); self.mode.addItem("Elevation (m a.s.l.)", "elevation"); self.mode.addItem("Depth below the surface (m)", "depth")
        top, bot = VO.level_range(project.survey, project.models)
        self.level = dspin(round(0.5 * (top + bot)), -1e6, 1e6, 1, " m")
        sp = float(np.median([ln.spacing for ln in project.survey.lines])) if project.survey.lines else 100.0
        self.spacing = dspin(sp, 0.01, 1e6, 2, " m")
        self.maxd = dspin(0.0, 0.0, 1e7, 1, " m")
        self.maxd.setSpecialValueText("automatic")
        self.method = QComboBox(); self.method.addItem("Linear", "linear"); self.method.addItem("Cubic", "cubic"); self.method.addItem("Nearest", "nearest")
        f.addRow("Property:", self.kindc); f.addRow("Level:", self.mode); f.addRow("Value:", self.level)
        f.addRow("Node spacing:", self.spacing); f.addRow("Blank beyond:", self.maxd); f.addRow("Interpolation:", self.method)
        left.addWidget(g)
        b = QPushButton("Compute slice"); b.clicked.connect(self.compute); left.addWidget(b)
        b = QPushButton("Open the slice as a grid in PotensoftPy..."); b.clicked.connect(self.send); left.addWidget(b)
        b = QPushButton("Save slices at several levels..."); b.clicked.connect(self.save_many); left.addWidget(b)
        g2 = QGroupBox("How alike are the slices?")
        v2 = QVBoxLayout(g2)
        self.corr = QTableWidget(0, 0)
        self.corr.setMaximumHeight(200)
        from PySide6.QtWidgets import QHeaderView
        self.corr.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        v2.addWidget(self.corr)
        b = QPushButton("Correlate 4 levels"); b.clicked.connect(self.correlate); v2.addWidget(b)
        left.addWidget(g2)
        w = muted(WARNING_3D + " Correlations close to 1 between levels mean the slices repeat one picture.")
        w.setWordWrap(True)
        left.addWidget(w)
        left.addStretch(1)
        lw = QWidget(); lw.setLayout(left); lw.setMaximumWidth(380)
        root.addWidget(lw)
        self.canvas = MplCanvas(self, (9, 8))
        root.addWidget(self.canvas, 1)
        self.compute()

    def compute(self):
        kind = self.kindc.currentData()
        try:
            self.grid = VO.horizontal_slice(self.project.survey, self.project.models, kind, self.level.value(),
                                            self.mode.currentData(), self.spacing.value(),
                                            self.maxd.value() or None, self.method.currentData())
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, str(e))
            return
        g = self.grid
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        models = self.project.models
        vmin, vmax = VO.symmetric_limits(models, kind)
        im = ax.imshow(g.z, origin="lower", extent=(g.xmin - g.dx / 2, g.xmax + g.dx / 2, g.ymin - g.dy / 2,
                                                    g.ymax + g.dy / 2), cmap=_cmap(kind),
                       vmin=vmin if kind == "grav" else max(vmin, 0), vmax=vmax)
        for ln in self.project.survey.lines:
            ax.plot(ln.x, ln.y, "k.", ms=2)
            ax.annotate(ln.name, (ln.x[0], ln.y[0]), fontsize=8)
        prop, unit = PROPERTY[kind]
        ax.set_aspect("equal")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label=f"{prop} ({unit})")
        ax.set_title(f"{prop} at {g.meta['label']}", loc="left", fontsize=10)
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
        self.canvas.draw_idle()

    def send(self):
        if self.grid is None:
            return
        p, _ = QFileDialog.getSaveFileName(self, "Save slice grid", f"{self.grid.name}.grd",
                                           "Surfer grid (*.grd);;XYZ (*.dat)")
        if not p:
            return
        write_grid(p, self.grid)
        self.resultsReady.emit([p])

    def save_many(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder for the slice grids")
        if not folder:
            return
        top, bot = (VO.level_range(self.project.survey, self.project.models, self.mode.currentData()))
        levels = np.linspace(top, bot, 8)[1:-1] if self.mode.currentData() == "elevation" else np.linspace(top, bot, 8)[1:-1]
        paths = []
        for lev in levels:
            g = VO.horizontal_slice(self.project.survey, self.project.models, self.kindc.currentData(), float(lev),
                                    self.mode.currentData(), self.spacing.value(), self.maxd.value() or None,
                                    self.method.currentData())
            p = os.path.join(folder, f"{g.name}.grd")
            write_grid(p, g)
            paths.append(p)
        QMessageBox.information(self, APP_NAME, f"{len(paths)} slice grids written to {folder}")
        self.resultsReady.emit(paths)

    def correlate(self):
        mode = self.mode.currentData()
        top, bot = VO.level_range(self.project.survey, self.project.models, mode)
        levels = list(np.round(np.linspace(top, bot, 6)[1:-1], 0))
        C = VO.slice_correlation(self.project.survey, self.project.models, self.kindc.currentData(), levels, mode)
        self.corr.setRowCount(len(levels)); self.corr.setColumnCount(len(levels))
        lab = [f"{l:g}" for l in levels]
        self.corr.setHorizontalHeaderLabels(lab); self.corr.setVerticalHeaderLabels(lab)
        for i in range(len(levels)):
            for j in range(len(levels)):
                self.corr.setItem(i, j, QTableWidgetItem("" if not np.isfinite(C[i, j]) else f"{C[i, j]:.2f}"))


class GraphicsMapWindow(QDialog):
    """Plan view of every line with its anomaly drawn across the line."""

    def __init__(self, project, kind="grav", parent=None):
        super().__init__(parent)
        self.project = project
        self.setWindowTitle(f"Graphics map  ·  {APP_NAME}")
        self.resize(1100, 820)
        v = QVBoxLayout(self)
        r = QHBoxLayout()
        self.kindc = QComboBox()
        self.kindc.addItem("Gravity", "grav"); self.kindc.addItem("Magnetic", "mag")
        self.kindc.setCurrentIndex(0 if kind == "grav" else 1)
        self.what = QComboBox()
        self.what.addItem("Observed", "obs"); self.what.addItem("Calculated", "calc"); self.what.addItem("Difference", "diff")
        self.scale = dspin(0.0, 0, 1e9, 4)
        self.scale.setSpecialValueText("automatic")
        r.addWidget(QLabel("Data:")); r.addWidget(self.kindc); r.addWidget(self.what)
        r.addWidget(QLabel("Metres per data unit:")); r.addWidget(self.scale); r.addStretch(1)
        v.addLayout(r)
        self.canvas = MplCanvas(self, (9, 8))
        v.addWidget(self.canvas, 1)
        for w in (self.kindc, self.what):
            w.currentIndexChanged.connect(self.draw)
        self.scale.valueChanged.connect(self.draw)
        self.draw()

    def draw(self):
        from ...model2d.model import forward
        kind, what = self.kindc.currentData(), self.what.currentData()
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        series = []
        for ln in self.project.survey.lines:
            d = ln.values(kind)
            if d is None:
                continue
            lm = self.project.models.get(ln.name)
            if what != "obs" and lm is None:
                continue
            calc = forward(ln, lm, kind) if lm is not None else None
            val = d if what == "obs" else (calc if what == "calc" else d - calc)
            series.append((ln, val - np.nanmedian(val)))
        if not series:
            self.canvas.draw_idle()
            return
        amp = max(np.nanmax(np.abs(v)) for _, v in series) or 1.0
        sp = np.median([np.hypot(*(l.path[-1] - l.path[0])) for l, _ in series]) / 10
        sc = self.scale.value() or sp / amp
        for ln, val in series:
            p = ln.path
            u = (p[-1] - p[0]) / max(np.hypot(*(p[-1] - p[0])), 1e-9)
            nrm = np.array([-u[1], u[0]])
            X, Y = ln.map_xy(ln.s)
            ax.plot(X, Y, color="0.6", lw=0.8)
            ax.plot(X + nrm[0] * val * sc, Y + nrm[1] * val * sc, lw=1.2)
            ax.annotate(ln.name, (X[0], Y[0]), fontsize=8)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f"{what} {kind} ({DATA_UNIT[kind]}), median of each line removed, "
                     f"{sc:.3g} m per {DATA_UNIT[kind]}", loc="left", fontsize=9)
        self.canvas.draw_idle()


class Euler2DWindow(QDialog):
    solutionsReady = Signal(object)

    def __init__(self, line, kind="grav", parent=None):
        super().__init__(parent)
        self.line, self.kind = line, kind
        self.setWindowTitle(f"2-D Euler deconvolution, line {line.name}  ·  {APP_NAME}")
        self.resize(1100, 760)
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        f = QFormLayout()
        self.win = dspin(10 * line.spacing, line.spacing, 1e7, 1, " m")
        self.auto_w = QCheckBox("Automatic window (grow by 10 %, keep the best)")
        self.si = QComboBox()
        for v in ("0", "0.5", "1", "1.5", "2", "3", "Auto"):
            self.si.addItem(v)
        self.si.setCurrentText("1")
        self.err = dspin(15.0, 0.1, 1000, 1, " %")
        f.addRow("Window:", self.win); f.addRow(self.auto_w); f.addRow("Structural index:", self.si)
        f.addRow("Show solutions with error below:", self.err)
        left.addLayout(f)
        left.addWidget(muted("Magnetic: 0 contact, 1 dyke or sill, 2 horizontal cylinder, 3 sphere. Gravity: "
                             "one less (0 sill or dyke edge, 1 horizontal cylinder, 2 sphere)."))
        b = QPushButton("Calculate"); b.clicked.connect(self.compute); left.addWidget(b)
        b = QPushButton("Show on the section"); b.clicked.connect(lambda: self.solutionsReady.emit(self.sol)); left.addWidget(b)
        self.info = muted("")
        left.addWidget(self.info)
        left.addStretch(1)
        lw = QWidget(); lw.setLayout(left); lw.setMaximumWidth(330)
        root.addWidget(lw)
        self.canvas = MplCanvas(self, (8, 7))
        root.addWidget(self.canvas, 1)
        self.sol = None
        self.compute()

    def compute(self):
        si = None if self.si.currentText() == "Auto" else float(self.si.currentText())
        try:
            self.sol = PR.euler_2d(self.line, self.kind, si, self.win.value(), self.auto_w.isChecked(), self.err.value())
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, str(e))
            return
        s = self.sol
        fig = self.canvas.figure
        fig.clear()
        a1 = fig.add_subplot(211)
        su, vu, tx, tz = PR.profile_derivatives(self.line, self.line.values(self.kind))
        a1.plot(self.line.s, self.line.values(self.kind), "k.-", ms=3, label="field")
        a1b = a1.twinx()
        a1b.plot(su, tx, color="tab:blue", lw=0.8, label="d/dx")
        a1b.plot(su, tz, color="tab:red", lw=0.8, label="d/dz")
        a1.set_ylabel(DATA_UNIT[self.kind])
        a1b.legend(loc="upper right", fontsize=8, frameon=False)
        a2 = fig.add_subplot(212, sharex=a1)
        a2.plot(self.line.s, self.line.z, "k-", lw=1)
        if s.x0.size:
            sc = a2.scatter(s.x0, -s.z0, c=s.index, cmap="viridis", s=14, vmin=0, vmax=3)
            fig.colorbar(sc, ax=a2, label="structural index")
        a2.set_ylabel("Elevation (m)"); a2.set_xlabel("Distance along the line (m)")
        self.info.setText(f"{s.x0.size} solutions")
        self.canvas.draw_idle()


class PseudoSectionWindow(QDialog):
    def __init__(self, line, kind="grav", parent=None):
        super().__init__(parent)
        self.line, self.kind = line, kind
        self.setWindowTitle(f"Downward continuation, line {line.name}  ·  {APP_NAME}")
        self.resize(1050, 700)
        v = QVBoxLayout(self)
        r = QHBoxLayout()
        self.dmax = dspin(0.25 * np.ptp(line.s), 1, 1e7, 1, " m")
        self.n = ispin(40, 5, 400)
        self.normed = QComboBox(); self.normed.addItem("Standard (field)", False); self.normed.addItem("Normed (vertical derivative, each depth scaled)", True)
        self.gain = dspin(100, 2, 1e6, 1)
        for lab, w in (("Deepest level:", self.dmax), ("Levels:", self.n), ("", self.normed), ("Largest gain:", self.gain)):
            if lab:
                r.addWidget(QLabel(lab))
            r.addWidget(w)
        b = QPushButton("Compute"); b.clicked.connect(self.compute); r.addWidget(b); r.addStretch(1)
        v.addLayout(r)
        v.addWidget(muted("Wavenumbers that the continuation would amplify more than the largest gain are rolled "
                          "off (a stability choice of PotensoftPy). A pseudo-section is a transformed field, not a "
                          "model: depths on it are not source depths."))
        self.canvas = MplCanvas(self, (9, 6))
        v.addWidget(self.canvas, 1)
        self.compute()

    def compute(self):
        depths = np.linspace(0, self.dmax.value(), self.n.value())
        su, d, S = PR.downward_pseudosection(self.line, self.kind, depths, self.normed.currentData(), self.gain.value())
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        a = np.nanpercentile(np.abs(S), 99) or 1
        im = ax.pcolormesh(su, d, S, cmap="RdBu_r", vmin=-a, vmax=a, shading="auto")
        ax.invert_yaxis()
        ax.set_xlabel("Distance along the line (m)"); ax.set_ylabel("Continuation depth (m)")
        fig.colorbar(im, ax=ax, label="relative" if self.normed.currentData() else DATA_UNIT[self.kind])
        self.canvas.draw_idle()


class BufferWindow(QDialog):
    """Buffered models of a line side by side with one colour scale."""

    def __init__(self, line, lm, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Buffer, line {line.name}  ·  {APP_NAME}")
        self.resize(1100, 260 + 180 * max(len(lm.buffer), 1))
        v = QVBoxLayout(self)
        canvas = MplCanvas(self, (10, 2.2 * max(len(lm.buffer), 1)))
        v.addWidget(canvas, 1)
        from ...model2d.mesh import Mesh2D
        fig = canvas.figure
        if not lm.buffer:
            fig.text(0.3, 0.5, "The buffer is empty: use Buffer, Save model to buffer.")
            canvas.draw_idle()
            return
        allv = np.concatenate([b["values"] for b in lm.buffer])
        a = float(np.percentile(np.abs(allv), 99)) or 1.0
        axes = fig.subplots(len(lm.buffer), 1, sharex=True, squeeze=False)[:, 0]
        for ax, b in zip(axes, lm.buffer):
            mesh = Mesh2D.from_dict(b["mesh"])
            X = np.broadcast_to(mesh.xnode, mesh.znode.shape)
            kind = b["kind"]
            im = ax.pcolormesh(X, -mesh.znode, np.asarray(b["values"]).reshape(mesh.nl, mesh.nc),
                               cmap=_cmap(kind), vmin=-a if kind == "grav" else 0, vmax=a, shading="flat")
            ax.set_xlim(line.s.min(), line.s.max())
            ax.set_title(b["name"], loc="left", fontsize=9)
            ax.set_ylabel("Elev. (m)")
        fig.colorbar(im, ax=list(axes), shrink=0.8)
        canvas.draw_idle()
