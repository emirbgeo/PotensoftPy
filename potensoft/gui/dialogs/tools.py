"""Dedicated dialogs: Grid Data, Math Expression, Extract, Convert, Grid2data, Grid Info,
power spectrum, Euler deconvolution, About and the command palette.
"""
from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMessageBox, QPushButton, QSpinBox, QSplitter,
                               QTableWidget, QTableWidgetItem, QTextBrowser, QVBoxLayout, QWidget)

from ... import APP_NAME, __version__
from ...core import gridding as GD
from ...core import gridops as GO
from ...core.euler import euler_deconvolution, save_solutions
from ...core.grid import Grid
from ...core.spectrum import depth_from_slope, radial_spectrum
from ...io import grids as GI
from ..icons import icon
from ..operations import OPERATIONS
from ..state import OUTPUT_FORMATS
from ..widgets.common import GridSelector, muted, run_async
from ..widgets.mapview import MplCanvas


def _fmt_combo():
    c = QComboBox()
    for key, label, ext in OUTPUT_FORMATS:
        c.addItem(label, key)
    return c


def _ext(fmt):
    return dict((k, e) for k, _, e in OUTPUT_FORMATS)[fmt]


class _OutputRow(QWidget):
    """Name + format + folder for a single output file."""

    def __init__(self, state, name="out", parent=None):
        super().__init__(parent)
        self.state = state
        f = QFormLayout(self)
        f.setContentsMargins(0, 0, 0, 0)
        self.name = QLineEdit(name)
        self.fmt = _fmt_combo()
        self.folder = QLineEdit(state.folder)
        b = QPushButton()
        b.setIcon(icon("folder", "#64748B"))
        b.setToolTip("Choose the output folder")
        b.setFixedWidth(40)
        b.clicked.connect(self._dir)
        row = QHBoxLayout()
        row.addWidget(self.folder, 1)
        row.addWidget(b)
        w = QWidget(); w.setLayout(row); row.setContentsMargins(0, 0, 0, 0)
        f.addRow("Output name:", self.name)
        f.addRow("Format:", self.fmt)
        f.addRow("Folder:", w)

    def _dir(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder", self.folder.text())
        if d:
            self.folder.setText(d)

    def path(self, suffix=""):
        fmt = self.fmt.currentData()
        return os.path.join(self.folder.text(), (self.name.text().strip() or "out") + suffix + _ext(fmt)), fmt


class ToolDialog(QDialog):
    resultsReady = Signal(list)

    def __init__(self, title, state, parent=None, theme="light"):
        super().__init__(parent)
        self.state = state
        self.theme = theme
        self.setWindowTitle(f"{title}  ·  {APP_NAME}")
        self.resize(1100, 720)

    def _save(self, grid: Grid, path: str, fmt: str):
        if os.path.exists(path) and QMessageBox.question(self, APP_NAME, f"{os.path.basename(path)} exists. Overwrite?") != QMessageBox.Yes:
            return None
        grid.name = os.path.basename(path)
        self.state.save_result(grid, path, fmt, add=True)
        return path


# ============================================================================ Grid Data
class GriddingDialog(ToolDialog):
    def __init__(self, state, parent=None, theme="light"):
        super().__init__("Grid Data", state, parent, theme)
        self.data = None
        root = QHBoxLayout(self)
        left = QWidget()
        lv = QVBoxLayout(left)
        t = QLabel("Grid Data"); t.setObjectName("Title"); lv.addWidget(t)
        lv.addWidget(muted("Interpolate scattered x, y, z data onto a regular grid (grid_data.m and gridfit.m)."))
        fb = QGroupBox("Data file")
        ff = QVBoxLayout(fb)
        row = QHBoxLayout()
        self.file = QLineEdit()
        b = QPushButton("Open...")
        b.clicked.connect(self.browse)
        row.addWidget(self.file, 1); row.addWidget(b)
        ff.addLayout(row)
        self.cols = {}
        cf = QFormLayout()
        for k, lab in (("x", "X column (easting):"), ("y", "Y column (northing):"), ("z", "Z column (data):")):
            c = QComboBox()
            c.currentIndexChanged.connect(self._data_changed)
            self.cols[k] = c
            cf.addRow(lab, c)
        ff.addLayout(cf)
        self.data_info = muted("")
        ff.addWidget(self.data_info)
        lv.addWidget(fb)
        gb = QGroupBox("Grid geometry and method")
        gf = QFormLayout(gb)
        self.lim = {}
        for k in ("xmin", "xmax", "ymin", "ymax"):
            s = QDoubleSpinBox(); s.setRange(-1e12, 1e12); s.setDecimals(4); s.setKeyboardTracking(False)
            self.lim[k] = s
        self.nx = QSpinBox(); self.nx.setRange(2, 20000); self.nx.setValue(100)
        self.ny = QSpinBox(); self.ny.setRange(2, 20000); self.ny.setValue(100)
        gf.addRow("x minimum:", self.lim["xmin"]); gf.addRow("x maximum:", self.lim["xmax"])
        gf.addRow("Number of x nodes:", self.nx)
        gf.addRow("y minimum:", self.lim["ymin"]); gf.addRow("y maximum:", self.lim["ymax"])
        gf.addRow("Number of y nodes:", self.ny)
        self.spacing = muted("")
        gf.addRow("", self.spacing)
        self.method = QComboBox()
        for k, v in GD.METHODS.items():
            self.method.addItem(v, k)
        self.hull = QCheckBox("Blank nodes outside the data hull")
        gf.addRow("Method:", self.method)
        gf.addRow("", self.hull)
        for w in list(self.lim.values()) + [self.nx, self.ny]:
            w.valueChanged.connect(self._spacing)
        lv.addWidget(gb)
        # options of the chosen method, built from GD.METHOD_OPTIONS
        self.opt_box = QGroupBox("Method options")
        self.opt_form = QFormLayout(self.opt_box)
        self.opt_widgets = {}
        self.opt_note = muted("")
        self.method.currentIndexChanged.connect(self._method_changed)
        lv.addWidget(self.opt_box)
        self._method_changed()
        self.out = _OutputRow(state, "gridded")
        lv.addWidget(self.out)
        lv.addStretch(1)
        bb = QHBoxLayout()
        self.prev_btn = QPushButton("Preview")
        self.prev_btn.clicked.connect(lambda: self.run(save=False))
        self.ok = QPushButton("Grid and save"); self.ok.setObjectName("Primary")
        self.ok.clicked.connect(lambda: self.run(save=True))
        close = QPushButton("Close"); close.clicked.connect(self.close)
        bb.addStretch(1); bb.addWidget(close); bb.addWidget(self.prev_btn); bb.addWidget(self.ok)
        lv.addLayout(bb)
        root.addWidget(left, 0)
        self.canvas = MplCanvas(self, figsize=(7, 6))
        root.addWidget(self.canvas, 1)

    def _method_changed(self):
        """Rebuild the option rows for the chosen gridding method."""
        while self.opt_form.rowCount():
            self.opt_form.removeRow(0)
        self.opt_widgets = {}
        method = self.method.currentData()
        opts = GD.METHOD_OPTIONS.get(method, [])
        for name, label, kind, default, lo, hi, choices in opts:
            if kind == "choice":
                w = QComboBox()
                for c in choices:
                    w.addItem(str(c).replace("_", " "), c)
                w.setCurrentIndex(list(choices).index(default))
            elif kind == "int":
                w = QSpinBox()
                w.setRange(int(lo), int(hi))
                w.setValue(int(default))
            elif default is None or hi is None:
                # optional or unbounded number: a text box, blank means automatic
                w = QLineEdit("" if default is None else f"{default:g}")
                w.setPlaceholderText("automatic" if default is None else "")
            else:
                w = QDoubleSpinBox()
                w.setRange(float(lo), float(hi))
                w.setDecimals(6 if hi <= 10 else 4)
                w.setSingleStep(0.05 if hi <= 1 else 0.1 if hi <= 10 else 1.0)
                w.setValue(float(default))
            self.opt_widgets[name] = (kind, w)
            self.opt_form.addRow(label + ":", w)
        notes = {
            "gridfit_triangle": "Smoothness weights the gradient regulariser of gridfit.m; larger is smoother.",
            "mincurv": "Briggs (1974) minimum curvature with Smith and Wessel (1990) tension; "
                       "0.25 suits potential field data, 0 may overshoot between data.",
            "kriging": "Experimental variogram fitted automatically unless nugget, sill or range are given.",
            "idw": "Shepard (1968) weights 1/d^p over the nearest neighbours.",
            "shepard": "Franke and Nielson (1980) modified quadratic Shepard method.",
            "rbf": "Hardy (1971) type radial basis functions; smoothing 0 honours every point.",
            "linear": "No options: linear interpolation on the Delaunay triangulation.",
            "cubic": "No options: C1 Clough-Tocher interpolant on the Delaunay triangulation.",
            "nearest": "No options: value of the nearest data point.",
            "moving_average": "Mean of the points inside the search radius around each node.",
            "local_poly": "Weighted least squares plane or quadratic through the nearest points.",
            "polynomial": "One polynomial surface for the whole area (a trend, not an interpolation).",
        }
        note = notes.get(method, notes["gridfit_triangle"] if str(method).startswith("gridfit") else "")
        self.opt_note = muted(note)
        self.opt_note.setWordWrap(True)
        self.opt_form.addRow(self.opt_note)

    def method_options(self):
        """Values of the option widgets, as keyword arguments of GD.grid_scattered."""
        out = {}
        for name, (kind, w) in self.opt_widgets.items():
            if kind == "choice":
                out[name] = w.currentData()
            elif isinstance(w, QLineEdit):
                t = w.text().strip().replace(",", ".")
                if t:
                    try:
                        out[name] = float(t)
                    except ValueError:
                        raise ValueError(f"'{t}' is not a number ({name}).") from None
                    if out[name] < 0:
                        raise ValueError(f"{name} must not be negative.")
                else:
                    out[name] = None
            else:
                out[name] = w.value()
        return out

    def browse(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select a data file", self.state.folder,
                                           "Data files (*.dat *.txt *.csv *.xyz);;All files (*)")
        if p:
            self.load(p)

    def load(self, path):
        try:
            self.data = GI.read_xyz_table(path)
        except Exception as exc:
            QMessageBox.critical(self, APP_NAME, f"Cannot read the data file:\n{exc}")
            return
        self.file.setText(path)
        n = self.data.shape[1]
        names = [chr(ord("A") + i) if i < 26 else f"C{i}" for i in range(n)]
        for i, k in enumerate(("x", "y", "z")):
            c = self.cols[k]
            c.blockSignals(True)
            c.clear()
            for j, nm in enumerate(names):
                c.addItem(f"Column {nm}", j)
            c.setCurrentIndex(min(i, n - 1))
            c.blockSignals(False)
        self.out.name.setText(os.path.splitext(os.path.basename(path))[0] + "_grid")
        self._data_changed()

    def _xyz(self):
        d = self.data
        return (d[:, self.cols["x"].currentData()], d[:, self.cols["y"].currentData()], d[:, self.cols["z"].currentData()])

    def _data_changed(self):
        if self.data is None:
            return
        x, y, z = self._xyz()
        self.data_info.setText(f"{len(x)} points;  x {x.min():.6g} .. {x.max():.6g};  y {y.min():.6g} .. {y.max():.6g};  "
                               f"z {np.nanmin(z):.6g} .. {np.nanmax(z):.6g}")
        for k, v in (("xmin", x.min()), ("xmax", x.max()), ("ymin", y.min()), ("ymax", y.max())):
            self.lim[k].setValue(float(v))
        sx = GD.detect_spacing(x)
        sy = GD.detect_spacing(y)
        nx = int(round((x.max() - x.min()) / sx)) + 1 if sx > 0 else 100
        ny = int(round((y.max() - y.min()) / sy)) + 1 if sy > 0 else 100
        if nx * ny > 4e6 or nx < 2 or ny < 2 or len(x) < nx * ny / 50:
            area = (x.max() - x.min()) * (y.max() - y.min())
            s = np.sqrt(area / max(len(x), 1))
            nx = max(2, int((x.max() - x.min()) / s) + 1)
            ny = max(2, int((y.max() - y.min()) / s) + 1)
        self.nx.setValue(min(nx, 2000)); self.ny.setValue(min(ny, 2000))
        self._spacing()
        self._plot(None)

    def _spacing(self):
        dx = (self.lim["xmax"].value() - self.lim["xmin"].value()) / max(self.nx.value() - 1, 1)
        dy = (self.lim["ymax"].value() - self.lim["ymin"].value()) / max(self.ny.value() - 1, 1)
        self.spacing.setText(f"Spacing: dx = {dx:.6g},  dy = {dy:.6g}")

    def _plot(self, grid):
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        if grid is not None:
            im = ax.imshow(grid.z, origin="lower", extent=grid.extent, cmap="turbo", aspect="equal")
            fig.colorbar(im, ax=ax, shrink=0.8)
        if self.data is not None:
            x, y, z = self._xyz()
            k = max(1, len(x) // 5000)
            if grid is None:
                sc = ax.scatter(x[::k], y[::k], c=z[::k], s=8, cmap="turbo")
                fig.colorbar(sc, ax=ax, shrink=0.8)
            else:
                ax.plot(x[::k], y[::k], "k.", ms=1.5, alpha=0.5)
            ax.set_aspect("equal")
        ax.set_title("Gridded result" if grid is not None else "Data points (post map)")
        self.canvas.draw_idle()

    def run(self, save=False):
        if self.data is None:
            QMessageBox.information(self, APP_NAME, "Open a data file first.")
            return
        x, y, z = self._xyz()
        try:
            opts = self.method_options()
        except ValueError as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))
            return
        smoothness = opts.pop("smoothness", 1.0)
        args = dict(nx=self.nx.value(), ny=self.ny.value(), xmin=self.lim["xmin"].value(), xmax=self.lim["xmax"].value(),
                    ymin=self.lim["ymin"].value(), ymax=self.lim["ymax"].value(), method=self.method.currentData(),
                    smoothness=smoothness, blank_outside_hull=self.hull.isChecked(), **opts)
        if args["xmax"] <= args["xmin"] or args["ymax"] <= args["ymin"]:
            QMessageBox.warning(self, APP_NAME, "Maximum must be larger than minimum.")
            return
        self.ok.setEnabled(False); self.prev_btn.setEnabled(False)

        def done(g):
            self.ok.setEnabled(True); self.prev_btn.setEnabled(True)
            self._plot(g)
            if save:
                path, fmt = self.out.path()
                p = self._save(g, path, fmt)
                if p:
                    self.resultsReady.emit([p])

        def fail(e):
            self.ok.setEnabled(True); self.prev_btn.setEnabled(True)
            QMessageBox.critical(self, APP_NAME, e)

        run_async(lambda: GD.grid_scattered(x, y, z, **args), done, fail)


# ============================================================================ Math
class MathDialog(ToolDialog):
    LETTERS = "ABCDEF"

    def __init__(self, state, grid_path=None, parent=None, theme="light"):
        super().__init__("Math Expression", state, parent, theme)
        self.resize(900, 640)
        root = QHBoxLayout(self)
        left = QWidget()
        lv = QVBoxLayout(left)
        t = QLabel("Math Expression"); t.setObjectName("Title"); lv.addWidget(t)
        lv.addWidget(muted("Create a new grid from one or more grids of the same size (math_grid.m).  "
                           "Use the letters A to F, X and Y (node coordinates), numbers, + - * / ^, comparisons "
                           "and functions such as sqrt, abs, exp, log, log10, sin, cos, atan2, hypot, where, mean, std.  "
                           "MATLAB style input such as 'C = A .* B;' is accepted."))
        gb = QGroupBox("Grids")
        gf = QFormLayout(gb)
        self.sel = {}
        for i, L in enumerate(self.LETTERS):
            s = GridSelector(state, grid_path if i == 0 else None)
            if i > 0:
                s.combo.insertItem(0, "(not used)", None)
                s.combo.setCurrentIndex(0)
            s.gridChanged.connect(self._sizes)
            self.sel[L] = s
            gf.addRow(f"{L}:", s)
        lv.addWidget(gb)
        self.expr = QLineEdit("C = A + B")
        self.expr.returnPressed.connect(self.preview)
        lv.addWidget(QLabel("Expression:"))
        lv.addWidget(self.expr)
        ex = QHBoxLayout()
        for e in ("C = A - B", "C = A * 1e5", "C = (A - mean(A)) / std(A)", "C = where(A > 0, A, 0)", "C = hypot(A, B)"):
            b = QPushButton(e.split("=", 1)[1].strip())
            b.setObjectName("Link")
            b.clicked.connect(lambda _=False, s=e: (self.expr.setText(s), self.preview()))
            ex.addWidget(b)
        ex.addStretch(1)
        lv.addLayout(ex)
        self.sizes = muted("")
        lv.addWidget(self.sizes)
        self.out = _OutputRow(state, "C")
        lv.addWidget(self.out)
        lv.addStretch(1)
        bb = QHBoxLayout()
        pv = QPushButton("Preview"); pv.clicked.connect(self.preview)
        ok = QPushButton("Apply"); ok.setObjectName("Primary"); ok.clicked.connect(self.apply)
        cl = QPushButton("Close"); cl.clicked.connect(self.close)
        bb.addStretch(1); bb.addWidget(cl); bb.addWidget(pv); bb.addWidget(ok)
        lv.addLayout(bb)
        root.addWidget(left, 0)
        self.canvas = MplCanvas(self, figsize=(5, 5))
        root.addWidget(self.canvas, 1)
        self._sizes()

    def _grids(self):
        out = {}
        for L, s in self.sel.items():
            p = s.path()
            if p:
                out[L] = self.state.grid(p)
        return out

    def _sizes(self, *a):
        try:
            gs = self._grids()
        except Exception as exc:
            self.sizes.setText(str(exc))
            return
        txt = ";  ".join(f"Size {L}: {g.nx} x {g.ny}" for L, g in gs.items())
        shapes = {g.shape for g in gs.values()}
        if len(shapes) > 1:
            txt += "   —  Error: All grids must be same size !!!"
        self.sizes.setText(txt)

    def _compute(self):
        gs = self._grids()
        if not gs:
            raise ValueError("choose at least grid A")
        return GO.grid_math(self.expr.text(), gs, name=self.out.name.text())

    def preview(self):
        try:
            g = self._compute()
        except Exception as exc:
            self.sizes.setText(f"Error: {exc}")
            return
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        im = ax.imshow(g.z, origin="lower", extent=g.extent, cmap="turbo", aspect="equal")
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(f"Size C: {g.nx} x {g.ny}")
        self.canvas.draw_idle()
        return g

    def apply(self):
        g = self.preview()
        if g is None:
            return
        path, fmt = self.out.path()
        p = self._save(g, path, fmt)
        if p:
            self.resultsReady.emit([p])


# ============================================================================ Extract
class ExtractDialog(ToolDialog):
    def __init__(self, state, grid_path=None, parent=None, theme="light"):
        super().__init__("Extract Grid", state, parent, theme)
        self.grid = None
        root = QHBoxLayout(self)
        left = QWidget()
        lv = QVBoxLayout(left)
        t = QLabel("Extract Grid"); t.setObjectName("Title"); lv.addWidget(t)
        lv.addWidget(muted("Drag a rectangle on the map or type the limits (extract_grid.m)."))
        self.sel = GridSelector(state, grid_path)
        self.sel.gridChanged.connect(self.load)
        lv.addWidget(self.sel)
        f = QFormLayout()
        self.lim = {}
        for k in ("xmin", "xmax", "ymin", "ymax"):
            s = QDoubleSpinBox(); s.setRange(-1e12, 1e12); s.setDecimals(4); s.setKeyboardTracking(False)
            s.valueChanged.connect(self._draw_rect)
            self.lim[k] = s
            f.addRow(k + ":", s)
        lv.addLayout(f)
        self.info = muted("")
        lv.addWidget(self.info)
        self.out = _OutputRow(state, "extract")
        lv.addWidget(self.out)
        lv.addStretch(1)
        bb = QHBoxLayout()
        ok = QPushButton("Extract"); ok.setObjectName("Primary"); ok.clicked.connect(self.apply)
        cl = QPushButton("Close"); cl.clicked.connect(self.close)
        bb.addStretch(1); bb.addWidget(cl); bb.addWidget(ok)
        lv.addLayout(bb)
        root.addWidget(left, 0)
        self.canvas = MplCanvas(self, figsize=(6, 6))
        root.addWidget(self.canvas, 1)
        if grid_path:
            self.load(grid_path)

    def load(self, path):
        from matplotlib.widgets import RectangleSelector
        self.grid = self.state.grid(path)
        g = self.grid
        for k, v in zip(("xmin", "xmax", "ymin", "ymax"), g.extent):
            self.lim[k].blockSignals(True)
            self.lim[k].setValue(v)
            self.lim[k].blockSignals(False)
        self.out.name.setText(g.name.rsplit(".", 1)[0] + "_extract")
        fig = self.canvas.figure
        fig.clear()
        self.ax = fig.add_subplot(111)
        im = self.ax.imshow(g.z, origin="lower", extent=g.extent, cmap="turbo", aspect="equal")
        fig.colorbar(im, ax=self.ax, shrink=0.8)
        self.rect = None
        self.selector = RectangleSelector(self.ax, self._selected, useblit=False, button=[1], interactive=True)
        self.canvas.draw_idle()

    def _selected(self, e1, e2):
        x0, x1 = sorted((e1.xdata, e2.xdata))
        y0, y1 = sorted((e1.ydata, e2.ydata))
        for k, v in zip(("xmin", "xmax", "ymin", "ymax"), (x0, x1, y0, y1)):
            self.lim[k].blockSignals(True)
            self.lim[k].setValue(v)
            self.lim[k].blockSignals(False)
        self._info()

    def _draw_rect(self, *a):
        if self.grid is None:
            return
        try:
            self.selector.extents = (self.lim["xmin"].value(), self.lim["xmax"].value(),
                                     self.lim["ymin"].value(), self.lim["ymax"].value())
        except Exception:
            pass
        self.canvas.draw_idle()
        self._info()

    def _info(self):
        try:
            e = GO.extract_grid(self.grid, self.lim["xmin"].value(), self.lim["xmax"].value(),
                                self.lim["ymin"].value(), self.lim["ymax"].value())
            self.info.setText(f"Subset: {e.nx} x {e.ny} nodes,  x {e.xmin:.6g}..{e.xmax:.6g},  y {e.ymin:.6g}..{e.ymax:.6g}")
        except ValueError as exc:
            self.info.setText(str(exc))

    def apply(self):
        if self.grid is None:
            return
        try:
            e = GO.extract_grid(self.grid, self.lim["xmin"].value(), self.lim["xmax"].value(),
                                self.lim["ymin"].value(), self.lim["ymax"].value())
        except ValueError as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))
            return
        path, fmt = self.out.path()
        p = self._save(e, path, fmt)
        if p:
            self.resultsReady.emit([p])


# ============================================================================ Convert / Grid2data
class ConvertDialog(ToolDialog):
    def __init__(self, state, grid_path=None, parent=None, theme="light", xyz=False):
        super().__init__("Grid2data" if xyz else "Convert", state, parent, theme)
        self.xyz = xyz
        self.resize(640, 360)
        lv = QVBoxLayout(self)
        t = QLabel("Grid to XYZ data file" if xyz else "Convert grid format"); t.setObjectName("Title"); lv.addWidget(t)
        lv.addWidget(muted("Write x y z columns (grid2dat.m)." if xyz else
                           "Convert between Surfer ASCII / binary, Geosoft, NumPy and XYZ grids (convert_grid.m)."))
        self.sel = GridSelector(state, grid_path)
        lv.addWidget(self.sel)
        f = QFormLayout()
        if xyz:
            self.delim = QComboBox()
            for d, l in ((" ", "Space"), (",", "Comma (as Potensoft dlmwrite)"), ("\t", "Tab"), (";", "Semicolon")):
                self.delim.addItem(l, d)
            self.skip = QCheckBox("Skip blanked nodes")
            f.addRow("Delimiter:", self.delim)
            f.addRow("", self.skip)
            lv.addLayout(f)
        else:
            self.out = _OutputRow(state, "converted")
            lv.addWidget(self.out)
        lv.addStretch(1)
        bb = QHBoxLayout()
        ok = QPushButton("Save..." if xyz else "Convert"); ok.setObjectName("Primary"); ok.clicked.connect(self.apply)
        cl = QPushButton("Close"); cl.clicked.connect(self.close)
        bb.addStretch(1); bb.addWidget(cl); bb.addWidget(ok)
        lv.addLayout(bb)
        if not xyz and grid_path:
            self.out.name.setText(os.path.basename(grid_path).rsplit(".", 1)[0] + "_converted")

    def apply(self):
        p = self.sel.path()
        if not p:
            return
        g = self.state.grid(p)
        if self.xyz:
            path, _ = QFileDialog.getSaveFileName(self, "Save ASCII data file", os.path.join(self.state.folder, g.name.rsplit(".", 1)[0] + ".dat"),
                                                  "ASCII Data File (*.dat);;Text (*.txt);;CSV (*.csv)")
            if path:
                GI.write_xyz(path, g, self.delim.currentData(), self.skip.isChecked())
                QMessageBox.information(self, APP_NAME, f"Saved {os.path.basename(path)} ({g.nx * g.ny} points).")
            return
        path, fmt = self.out.path()
        res = self._save(g.copy(), path, fmt)
        if res:
            self.resultsReady.emit([res])


# ============================================================================ Grid info
class InfoDialog(ToolDialog):
    def __init__(self, state, grid_path=None, parent=None, theme="light"):
        super().__init__("Grid Info", state, parent, theme)
        self.resize(880, 520)
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        self.sel = GridSelector(state, grid_path)
        self.sel.gridChanged.connect(self.load)
        left.addWidget(self.sel)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Property", "Value"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        left.addWidget(self.table, 1)
        w = QWidget(); w.setLayout(left)
        root.addWidget(w, 0)
        self.canvas = MplCanvas(self, figsize=(5, 4))
        root.addWidget(self.canvas, 1)
        if grid_path:
            self.load(grid_path)

    def load(self, path):
        g = self.state.grid(path)
        s = g.stats()
        rows = [("Name", s["name"]), ("File", g.meta.get("path", "")), ("Format", g.meta.get("format", "")),
                ("Size", f"{s['nx']} x {s['ny']}"), ("xmin", s["xmin"]), ("xmax", s["xmax"]), ("ymin", s["ymin"]),
                ("ymax", s["ymax"]), ("dx", s["dx"]), ("dy", s["dy"]), ("zmin", s["zmin"]), ("zmax", s["zmax"]),
                ("Mean", s["mean"]), ("Median", s["median"]), ("Std", s["std"]), ("Blanked nodes", s["blanked"])]
        self.table.setRowCount(len(rows))
        for i, (k, v) in enumerate(rows):
            self.table.setItem(i, 0, QTableWidgetItem(k))
            self.table.setItem(i, 1, QTableWidgetItem(f"{v:.10g}" if isinstance(v, float) else str(v)))
        fig = self.canvas.figure
        fig.clear()
        ax1 = fig.add_subplot(211)
        im = ax1.imshow(g.z, origin="lower", extent=g.extent, cmap="turbo", aspect="equal")
        fig.colorbar(im, ax=ax1, shrink=0.85)
        ax2 = fig.add_subplot(212)
        v = g.z[np.isfinite(g.z)]
        ax2.hist(v, bins=80, color="#0E7490")
        ax2.set_title("Histogram")
        self.canvas.draw_idle()


# ============================================================================ Spectrum
class SpectrumDialog(ToolDialog):
    def __init__(self, state, grid_path=None, parent=None, theme="light"):
        super().__init__("Radially Averaged Power Spectrum", state, parent, theme)
        root = QHBoxLayout(self)
        left = QWidget()
        lv = QVBoxLayout(left)
        t = QLabel("Power spectrum and depth estimates"); t.setObjectName("Title"); lv.addWidget(t)
        lv.addWidget(muted("Drag across a straight segment of ln(P) to estimate the mean depth of the "
                           "corresponding source ensemble (Spector and Grant, 1970):  h = -slope / (4 pi) "
                           "with the slope of ln P against frequency in cycles per unit."))
        self.sel = GridSelector(state, grid_path)
        self.sel.gridChanged.connect(self.load)
        lv.addWidget(self.sel)
        f = QFormLayout()
        self.bins = QSpinBox(); self.bins.setRange(8, 2000); self.bins.setValue(64)
        self.bins.valueChanged.connect(lambda *_: self.load(self.sel.path()))
        f.addRow("Number of bins:", self.bins)
        lv.addLayout(f)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["f from", "f to", "slope", "depth"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        lv.addWidget(self.table, 1)
        bb = QHBoxLayout()
        clr = QPushButton("Clear segments"); clr.clicked.connect(self._clear)
        exp = QPushButton("Export spectrum (CSV)"); exp.clicked.connect(self._export)
        cl = QPushButton("Close"); cl.clicked.connect(self.close)
        bb.addWidget(clr); bb.addWidget(exp); bb.addStretch(1); bb.addWidget(cl)
        lv.addLayout(bb)
        root.addWidget(left, 0)
        self.canvas = MplCanvas(self, figsize=(7, 5))
        root.addWidget(self.canvas, 1)
        self.segments = []
        if grid_path:
            self.load(grid_path)

    def load(self, path):
        if not path:
            return
        from matplotlib.widgets import SpanSelector
        self.grid = self.state.grid(path)
        self.f, self.P = radial_spectrum(self.grid, nbins=self.bins.value())
        self.logP = np.log(np.maximum(self.P, 1e-300))
        fig = self.canvas.figure
        fig.clear()
        self.ax = fig.add_subplot(111)
        self._redraw()
        self.span = SpanSelector(self.ax, self._span, "horizontal", useblit=False,
                                 props=dict(alpha=0.2, facecolor="#0E7490"), interactive=False)

    def _redraw(self):
        ax = self.ax
        ax.clear()
        ax.plot(self.f, self.logP, "o-", color="#334155", ms=3, lw=1)
        for (f0, f1, slope, inter, h) in self.segments:
            ff = np.linspace(f0, f1, 20)
            ax.plot(ff, slope * ff + inter, color="#DC2626", lw=2)
            ax.text(ff.mean(), slope * ff.mean() + inter, f"  h = {h:.4g}", color="#DC2626", fontsize=8)
        ax.set_xlabel("Radial frequency (cycles / unit)")
        ax.set_ylabel("ln(power)")
        ax.set_title(f"{self.grid.name}: radially averaged power spectrum")
        ax.grid(True, alpha=0.4)
        self.canvas.draw_idle()

    def _span(self, f0, f1):
        sel = (self.f >= f0) & (self.f <= f1)
        if sel.sum() < 2:
            return
        h, slope, inter = depth_from_slope(self.f[sel], self.logP[sel])
        self.segments.append((f0, f1, slope, inter, h))
        r = self.table.rowCount()
        self.table.insertRow(r)
        for j, v in enumerate((f0, f1, slope, h)):
            self.table.setItem(r, j, QTableWidgetItem(f"{v:.5g}"))
        self._redraw()

    def _clear(self):
        self.segments = []
        self.table.setRowCount(0)
        self._redraw()

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export spectrum", os.path.join(self.state.folder, "spectrum.csv"), "CSV (*.csv)")
        if path:
            np.savetxt(path, np.column_stack([self.f, self.P, self.logP]), delimiter=",",
                       header="frequency,power,ln_power", comments="")


# ============================================================================ Euler
class EulerDialog(ToolDialog):
    solutionsReady = Signal(str, object)     # grid path, solutions

    def __init__(self, state, grid_path=None, parent=None, theme="light"):
        super().__init__("3D Euler Deconvolution", state, parent, theme)
        self.sol = None
        root = QHBoxLayout(self)
        left = QWidget()
        lv = QVBoxLayout(left)
        t = QLabel("3D Euler Deconvolution"); t.setObjectName("Title"); lv.addWidget(t)
        lv.addWidget(muted("Reid et al. (1990) with background estimation in moving windows (euler_decon.m).  "
                           "Typical structural indices: gravity 0 contact, 1 sill/dyke, 2 sphere; "
                           "magnetics 0 contact, 1 dyke, 2 pipe, 3 sphere."))
        self.sel = GridSelector(state, grid_path)
        lv.addWidget(self.sel)
        f = QFormLayout()
        self.si = QDoubleSpinBox(); self.si.setRange(0, 4); self.si.setSingleStep(0.5); self.si.setValue(1.0)
        self.win = QSpinBox(); self.win.setRange(3, 200); self.win.setValue(10)
        self.step = QSpinBox(); self.step.setRange(1, 50); self.step.setValue(1)
        self.maxd = QDoubleSpinBox(); self.maxd.setRange(0, 1e9); self.maxd.setDecimals(3); self.maxd.setValue(0)
        self.unc = QDoubleSpinBox(); self.unc.setRange(0, 1000); self.unc.setValue(15)
        self.vd = QCheckBox("Use the first vertical derivative as base data (structural index + 1)")
        self.height = QDoubleSpinBox(); self.height.setRange(-1e6, 1e6); self.height.setValue(0)
        f.addRow("Structural index:", self.si)
        f.addRow("Euler window length (nodes):", self.win)
        f.addRow("Window step (nodes):", self.step)
        f.addRow("Maximum depth (0 = none):", self.maxd)
        f.addRow("Max. depth uncertainty (%, 0 = keep all):", self.unc)
        f.addRow("Observation height:", self.height)
        f.addRow("", self.vd)
        lv.addLayout(f)
        self.info = muted("")
        lv.addWidget(self.info)
        lv.addStretch(1)
        bb = QHBoxLayout()
        self.run_btn = QPushButton("Run"); self.run_btn.setObjectName("Primary"); self.run_btn.clicked.connect(self.run)
        sv = QPushButton("Save solutions..."); sv.clicked.connect(self.save)
        cl = QPushButton("Close"); cl.clicked.connect(self.close)
        bb.addStretch(1); bb.addWidget(cl); bb.addWidget(sv); bb.addWidget(self.run_btn)
        lv.addLayout(bb)
        left.setMaximumWidth(470)
        root.addWidget(left, 0)
        self.canvas = MplCanvas(self, figsize=(8, 6))
        root.addWidget(self.canvas, 1)

    def run(self):
        p = self.sel.path()
        if not p:
            return
        g = self.state.grid(p)
        kw = dict(structural_index=self.si.value(), window=self.win.value(), step=self.step.value(),
                  max_depth=self.maxd.value() or np.inf, use_vertical_derivative=self.vd.isChecked(),
                  max_depth_uncertainty=self.unc.value() or np.inf, observation_height=self.height.value())
        self.run_btn.setEnabled(False)
        self.info.setText("Running...")

        def done(sol):
            self.run_btn.setEnabled(True)
            self.sol = sol
            self._plot(g, sol)
            self.info.setText(f"{len(sol)} solutions accepted (structural index used: {sol.structural_index:g}).")
            self.solutionsReady.emit(p, sol)

        def fail(e):
            self.run_btn.setEnabled(True)
            QMessageBox.critical(self, APP_NAME, e)

        run_async(lambda: euler_deconvolution(g, **kw), done, fail)

    def _plot(self, g, sol):
        fig = self.canvas.figure
        fig.clear()
        gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1])
        ax = fig.add_subplot(gs[0])
        ax.imshow(g.z, origin="lower", extent=g.extent, cmap="gray", aspect="equal")
        if len(sol):
            sc = ax.scatter(sol.x, sol.y, c=sol.depth, s=14, cmap="viridis_r", edgecolors="k", linewidths=0.3)
            fig.colorbar(sc, ax=ax, shrink=0.7, label="depth")
        ax.set_title("Euler solutions")
        ax2 = fig.add_subplot(gs[1])
        if len(sol):
            ax2.hist(sol.depth, bins=30, color="#0E7490")
        ax2.set_xlabel("Depth")
        ax2.set_title("Depth histogram")
        self.canvas.draw_idle()

    def save(self):
        if self.sol is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save Euler solutions", os.path.join(self.state.folder, "euler_solutions.dat"),
                                              "Text (*.dat *.txt *.csv)")
        if path:
            save_solutions(path, self.sol)


# ============================================================================ About
class AboutDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"About {APP_NAME}")
        self.resize(640, 520)
        lv = QVBoxLayout(self)
        h = QLabel(APP_NAME); h.setObjectName("Hero"); lv.addWidget(h)
        lv.addWidget(QLabel(f"Version {__version__}   ·   Gravity and Magnetic Data Mapping, Processing, Modeling and Filtering"))
        tb = QTextBrowser()
        tb.setOpenExternalLinks(True)
        from ... import AUTHOR_LINE, CREDIT
        tb.setHtml(
            f"<p><b>{CREDIT}</b></p><p>{AUTHOR_LINE}</p>"
            "<p>PotensoftPy is the Python successor of <b>Potensoft 1.0</b> by M. Özgü Arısoy and Ünal Dikmen "
            "(Ankara University), described in <i>Potensoft: MATLAB-based software for potential field data "
            "processing, modeling and mapping</i>, Computers &amp; Geosciences 37 (2011) 935 to 942, "
            "doi:10.1016/j.cageo.2011.02.008. The original MATLAB code is © 2009 its authors, who gave permission "
            "for this port.</p>"
            "<ol>"
            "<li>Every routine of Potensoft was ported from MATLAB to Python.</li>"
            "<li>The interface was rebuilt, with live previews, a tool search and dark theme.</li>"
            "<li>33 defects found during the port were corrected (Help &gt; Corrections against Potensoft 1.0).</li>"
            "<li>2-D modelling and inversion was added.</li>"
            "<li>3-D modelling and inversion was added.</li>"
            "<li>Gravity reduction, global model grids, density interface, local stress and further separation, edge, "
            "spectrum, profile and gridding tools were added (methods and references: Help &gt; Added tools).</li>"
            "</ol>"
            "<p><b>Licence.</b> Copyright © 2026 Emir Balkan. PotensoftPy is free software under the <b>GNU General "
            "Public License, version 3</b>: you may share and change it under the same licence, with its source code. "
            "It comes with ABSOLUTELY NO WARRANTY. The text is in the file LICENSE and at "
            "<a href='https://www.gnu.org/licenses/gpl-3.0.html'>gnu.org/licenses/gpl-3.0.html</a>.</p>"
            "<p>Algorithms after: Mendonça and Meguid (prism modelling, as used by Potensoft), Reid et al. (1990, "
            "Euler), Miller and Singh (1994, tilt), Wijns et al. (2005, theta), Cooper (2009, hyperbolic tilt), "
            "Spector and Grant (1970, spectral depth), J. D'Errico (gridfit, BSD licence); the others are named in "
            "the tools and the method documents.</p>"
            "<p>Built with NumPy, SciPy, matplotlib, PyWavelets and Qt for Python (PySide6, LGPL).</p>")
        lv.addWidget(tb, 1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok)
        bb.accepted.connect(self.accept)
        lv.addWidget(bb)


# ============================================================================ Command palette
class CommandPalette(QDialog):
    chosen = Signal(str)

    def __init__(self, extra_actions=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Search all tools")
        self.resize(640, 480)
        self.extra = extra_actions or []
        lv = QVBoxLayout(self)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Type to search every tool, filter and command...  (Enter to open)")
        self.search.textChanged.connect(self.refresh)
        self.search.returnPressed.connect(self._accept)
        lv.addWidget(self.search)
        self.list = QListWidget()
        self.list.itemActivated.connect(lambda it: self._accept())
        lv.addWidget(self.list, 1)
        self.refresh()

    def refresh(self):
        q = self.search.text().lower().split()
        self.list.clear()
        entries = [(op.id, op.title, " › ".join(op.menu[:-1]), f"{op.title} {' '.join(op.menu)} {op.keywords} {op.legacy}")
                   for op in OPERATIONS.values()]
        entries += [(f"cmd:{k}", t, "Command", t + " " + kw) for k, t, kw in self.extra]
        for key, title, where, hay in entries:
            hay = hay.lower()
            if all(w in hay for w in q):
                it = QListWidgetItem(f"{title}    —    {where}")
                it.setData(Qt.UserRole, key)
                self.list.addItem(it)
        if self.list.count():
            self.list.setCurrentRow(0)

    def _accept(self):
        it = self.list.currentItem()
        if it:
            self.chosen.emit(it.data(Qt.UserRole))
            self.accept()

    def keyPressEvent(self, ev):
        if ev.key() in (Qt.Key_Down, Qt.Key_Up):
            self.list.keyPressEvent(ev)
        else:
            super().keyPressEvent(ev)
