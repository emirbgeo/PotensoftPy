"""Dialogs of added tools: map digitising and matrix text import and export."""
from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
                               QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton,
                               QRadioButton, QScrollArea, QSplitter, QTabWidget, QVBoxLayout, QWidget)

from ... import APP_NAME
from ...core.digitize import AffineCalibration, write_points
from ...io import grids as GI
from ..widgets.common import GridSelector, muted
from ..widgets.mapview import MplCanvas


def _spin(value=0.0, lo=-1e12, hi=1e12, dec=4):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setValue(value)
    s.setKeyboardTracking(False)
    return s


# ============================================================================ digitise a map image
class DigitizeDialog(QDialog):
    """Click points on a scanned map and save them as x, y, value."""

    resultsReady = Signal(list)
    gridRequested = Signal(str)

    def __init__(self, state, parent=None, theme="light"):
        super().__init__(parent)
        self.state = state
        self.theme = theme
        self.img = None
        self.cal = None
        self.mode = "digitize"
        self.ctrl_pending = None
        self.setWindowTitle(f"Digitize Map Image  ·  {APP_NAME}")
        self.resize(1280, 820)
        root = QHBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        root.addWidget(split)
        left = QWidget()
        lv = QVBoxLayout(left)
        t = QLabel("Digitize Map Image"); t.setObjectName("Title"); lv.addWidget(t)
        lv.addWidget(muted("1. Open a scanned map.  2. Tie it to map coordinates: by the coordinates of the image edges "
                           ", or better by three or more control points with known coordinates (this "
                           "corrects margins, rotation and unequal scales).  3. Set the value and click points, for "
                           "example along a contour line.  4. Save them and grid them with Grid Data."))
        b = QPushButton("Open image...")
        b.clicked.connect(self.open_image)
        lv.addWidget(b)
        self.img_info = muted("")
        lv.addWidget(self.img_info)
        cb = QGroupBox("Tie to map coordinates")
        cl = QVBoxLayout(cb)
        self.by_ext = QRadioButton("Image edges are the map limits")
        self.by_pts = QRadioButton("Control points (three or more)")
        self.by_pts.setChecked(True)
        grp = QButtonGroup(self)
        grp.addButton(self.by_ext); grp.addButton(self.by_pts)
        cl.addWidget(self.by_ext)
        ef = QFormLayout()
        self.ext = {k: _spin() for k in ("xmin", "xmax", "ymin", "ymax")}
        self.ext["xmax"].setValue(1.0); self.ext["ymax"].setValue(1.0)
        for k, lab in (("xmin", "x at the left edge"), ("xmax", "x at the right edge"),
                       ("ymin", "y at the bottom edge"), ("ymax", "y at the top edge")):
            ef.addRow(lab + ":", self.ext[k])
        cl.addLayout(ef)
        cl.addWidget(self.by_pts)
        rowc = QHBoxLayout()
        self.add_ctrl = QPushButton("Add control point (then click the image)")
        self.add_ctrl.clicked.connect(lambda: self._set_mode("control"))
        rowc.addWidget(self.add_ctrl)
        cl.addLayout(rowc)
        self.ctrl = QPlainTextEdit()
        self.ctrl.setPlaceholderText("column row x y   (one control point per line)")
        self.ctrl.setMaximumHeight(110)
        cl.addWidget(self.ctrl)
        cal = QPushButton("Apply the tie")
        cal.clicked.connect(self.calibrate)
        cl.addWidget(cal)
        self.cal_info = muted("Not tied yet.")
        cl.addWidget(self.cal_info)
        lv.addWidget(cb)
        db = QGroupBox("Digitise")
        dl = QVBoxLayout(db)
        vf = QFormLayout()
        self.value = _spin(0.0, dec=6)
        vf.addRow("Value of the next points:", self.value)
        dl.addLayout(vf)
        rowd = QHBoxLayout()
        dig = QPushButton("Click points")
        dig.clicked.connect(lambda: self._set_mode("digitize"))
        undo = QPushButton("Undo last")
        undo.clicked.connect(self.undo)
        clr = QPushButton("Clear")
        clr.clicked.connect(self.clear_points)
        rowd.addWidget(dig); rowd.addWidget(undo); rowd.addWidget(clr)
        dl.addLayout(rowd)
        self.pts = QPlainTextEdit()
        self.pts.setReadOnly(True)
        self.pts.setPlaceholderText("x y value")
        dl.addWidget(self.pts)
        lv.addWidget(db)
        sb = QHBoxLayout()
        save = QPushButton("Save points..."); save.setObjectName("Primary")
        save.clicked.connect(self.save)
        close = QPushButton("Close"); close.clicked.connect(self.close)
        sb.addStretch(1); sb.addWidget(close); sb.addWidget(save)
        lv.addLayout(sb)
        self.mode_info = muted("")
        lv.addWidget(self.mode_info)
        lv.addStretch(1)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(left)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(440)
        split.addWidget(scroll)
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        self.canvas = MplCanvas(self, figsize=(8, 7))
        from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
        self.nav = NavigationToolbar2QT(self.canvas, right)
        rv.addWidget(self.nav)
        rv.addWidget(self.canvas, 1)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        self.canvas.mpl_connect("button_press_event", self._click)
        self.points = []       # (col, row, value)
        self._set_mode("digitize")

    def _set_mode(self, mode):
        self.mode = mode
        self.mode_info.setText("Click the image at a control point; you will be asked for its map coordinates."
                               if mode == "control" else "Click the image to add points with the current value. "
                                                         "Use the magnifier and hand of the toolbar to zoom and "
                                                         "pan (switch them off again to click points).")

    def open_image(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open a map image", self.state.folder,
                                           "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;All files (*)")
        if p:
            self.load_image(p)

    def load_image(self, path):
        from PIL import Image
        try:
            with Image.open(path) as im:
                self.img = np.asarray(im.convert("RGB"))
        except Exception as exc:
            QMessageBox.critical(self, APP_NAME, f"Cannot read the image:\n{exc}")
            return
        h, w = self.img.shape[:2]
        self.img_info.setText(f"{os.path.basename(path)}: {w} x {h} pixels")
        self.image_path = path
        self.canvas.figure.clear()
        self._draw()

    def calibrate(self):
        if self.img is None:
            QMessageBox.information(self, APP_NAME, "Open an image first.")
            return
        h, w = self.img.shape[:2]
        try:
            if self.by_ext.isChecked():
                e = {k: s.value() for k, s in self.ext.items()}
                self.cal = AffineCalibration.from_extent(w, h, e["xmin"], e["xmax"], e["ymin"], e["ymax"])
                self.cal_info.setText("Tied by the image edges.")
            else:
                rows = [ln.split() for ln in self.ctrl.toPlainText().splitlines() if ln.strip()]
                arr = np.array([[float(v) for v in r[:4]] for r in rows], dtype=float)
                if arr.ndim != 2 or arr.shape[1] != 4:
                    raise ValueError("each control point line needs: column row x y")
                self.cal = AffineCalibration.from_points(arr[:, :2], arr[:, 2:])
                self.cal_info.setText(f"Tied by {len(arr)} control points; misfit (RMS) {self.cal.rms:.4g} map units"
                                      + ("" if len(arr) > 3 else " (three points fit exactly: add a fourth to check)"))
        except Exception as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))
            return
        self._list()
        self._draw()

    def _click(self, ev):
        if self.img is None or ev.inaxes is None or ev.xdata is None or ev.button != 1:
            return
        if getattr(self.nav, "mode", ""):       # zooming or panning
            return
        if self.mode == "control":
            txt, ok = QInputDialog.getText(self, APP_NAME, f"Map coordinates of pixel ({ev.xdata:.1f}, {ev.ydata:.1f}) "
                                                          "as 'x y':")
            if ok and txt.strip():
                try:
                    x, y = (float(v) for v in txt.replace(",", " ").split()[:2])
                except ValueError:
                    QMessageBox.warning(self, APP_NAME, "Give two numbers: x y")
                    return
                self.ctrl.appendPlainText(f"{ev.xdata:.2f} {ev.ydata:.2f} {x:.10g} {y:.10g}")
            self._set_mode("digitize")
            self._draw()
            return
        self.points.append((ev.xdata, ev.ydata, self.value.value()))
        self._list()
        self._draw()

    def undo(self):
        if self.points:
            self.points.pop()
            self._list()
            self._draw()

    def clear_points(self):
        self.points = []
        self._list()
        self._draw()

    def _map_points(self):
        if not self.points or self.cal is None:
            return None
        p = np.array(self.points, dtype=float)
        x, y = self.cal.to_map(p[:, 0], p[:, 1])
        return x, y, p[:, 2]

    def _list(self):
        mp = self._map_points()
        if mp is None:
            self.pts.setPlainText("\n".join(f"pixel {c:.1f} {r:.1f}  value {v:.6g}" for c, r, v in self.points))
            return
        self.pts.setPlainText("\n".join(f"{x:.6f} {y:.6f} {v:.6g}" for x, y, v in zip(*mp)))

    def _draw(self):
        fig = self.canvas.figure
        old = fig.axes[0] if fig.axes else None
        lims = (old.get_xlim(), old.get_ylim()) if old is not None and self.img is not None else None
        fig.clear()
        ax = fig.add_subplot(111)
        if self.img is not None:
            ax.imshow(self.img)
        for ln in self.ctrl.toPlainText().splitlines():
            parts = ln.split()
            if len(parts) >= 2:
                try:
                    ax.plot(float(parts[0]), float(parts[1]), "s", ms=8, mfc="none", mec="#2563eb", mew=2)
                except ValueError:
                    pass
        if self.points:
            p = np.array(self.points)
            ax.scatter(p[:, 0], p[:, 1], c=p[:, 2], cmap="turbo", s=14, edgecolors="black", linewidths=0.4)
        ax.set_axis_off()
        if lims is not None and getattr(self, "_keep_view", True):
            ax.set_xlim(lims[0]); ax.set_ylim(lims[1])
        self.canvas.draw_idle()

    def save(self):
        mp = self._map_points()
        if mp is None:
            QMessageBox.information(self, APP_NAME, "Tie the image to map coordinates and click some points first.")
            return
        p, _ = QFileDialog.getSaveFileName(self, "Save points", os.path.join(self.state.folder, "digitized.csv"),
                                           "CSV (*.csv)")
        if not p:
            return
        write_points(p, *mp)
        if QMessageBox.question(self, APP_NAME, f"Saved {len(mp[0])} points.\nGrid them now with Grid Data?") \
                == QMessageBox.Yes:
            self.gridRequested.emit(p)


# ============================================================================ matrix text
class MatrixDialog(QDialog):
    resultsReady = Signal(list)

    def __init__(self, state, grid_path=None, parent=None, theme="light"):
        super().__init__(parent)
        self.state = state
        self.setWindowTitle(f"Matrix Text Import and Export  ·  {APP_NAME}")
        self.resize(760, 560)
        lay = QVBoxLayout(self)
        t = QLabel("Matrix Text Import and Export"); t.setObjectName("Title"); lay.addWidget(t)
        lay.addWidget(muted("A matrix text file holds only the node values, one grid row per line, without "
                            "coordinates . Give the coordinates of the lower left node and "
                            "the spacing when importing."))
        tabs = QTabWidget()
        lay.addWidget(tabs)
        imp = QWidget()
        f = QFormLayout(imp)
        row = QHBoxLayout()
        self.file = QLineEdit()
        b = QPushButton("Open...")
        b.clicked.connect(self._browse)
        row.addWidget(self.file, 1); row.addWidget(b)
        f.addRow("Matrix file:", row)
        self.x0 = _spin(0.0); self.y0 = _spin(0.0)
        self.dx = _spin(1.0, 1e-12); self.dy = _spin(1.0, 1e-12)
        f.addRow("x of the lower left node:", self.x0)
        f.addRow("y of the lower left node:", self.y0)
        f.addRow("Spacing dx:", self.dx)
        f.addRow("Spacing dy:", self.dy)
        self.first = QComboBox()
        self.first.addItem("The first line is the southern row (MATLAB y ascending)", "south")
        self.first.addItem("The first line is the northern row (as an image)", "north")
        f.addRow("Row order:", self.first)
        self.blank = QLineEdit("")
        self.blank.setPlaceholderText("optional value meaning 'no data' (values beyond 1e20 are always blank)")
        f.addRow("Blank value:", self.blank)
        self.imp_info = muted("")
        f.addRow("", self.imp_info)
        ib = QPushButton("Import and save as grid..."); ib.setObjectName("Primary")
        ib.clicked.connect(self.do_import)
        f.addRow("", ib)
        tabs.addTab(imp, "Import")
        exp = QWidget()
        g = QFormLayout(exp)
        self.sel = GridSelector(state, grid_path)
        g.addRow("Grid:", self.sel)
        self.first_out = QComboBox()
        self.first_out.addItem("First line = southern row", "south")
        self.first_out.addItem("First line = northern row", "north")
        g.addRow("Row order:", self.first_out)
        eb = QPushButton("Export as matrix text..."); eb.setObjectName("Primary")
        eb.clicked.connect(self.do_export)
        g.addRow("", eb)
        tabs.addTab(exp, "Export")
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        lay.addWidget(close, 0, Qt.AlignRight)

    def _browse(self):
        p, _ = QFileDialog.getOpenFileName(self, "Matrix text file", self.state.folder,
                                           "Text (*.txt *.dat *.asc *.csv);;All files (*)")
        if p:
            self.file.setText(p)

    def do_import(self):
        path = self.file.text().strip()
        if not path:
            QMessageBox.information(self, APP_NAME, "Choose a matrix file first.")
            return
        try:
            blank = float(self.blank.text()) if self.blank.text().strip() else None
            grid = GI.read_matrix_text(path, self.x0.value(), self.y0.value(), self.dx.value(), self.dy.value(),
                                       self.first.currentData(), blank)
        except Exception as exc:
            QMessageBox.critical(self, APP_NAME, f"Cannot read the matrix:\n{exc}")
            return
        out, _ = QFileDialog.getSaveFileName(self, "Save the grid",
                                             os.path.splitext(path)[0] + ".grd", "Surfer ASCII grid (*.grd)")
        if not out:
            return
        self.state.save_result(grid, out, "surfer_ascii", add=True)
        self.imp_info.setText(f"{grid.ny} rows x {grid.nx} columns saved to {os.path.basename(out)}")
        self.resultsReady.emit([out])

    def do_export(self):
        gp = self.sel.path()
        if not gp:
            QMessageBox.information(self, APP_NAME, "Choose a grid first.")
            return
        grid = self.state.grid(gp)
        out, _ = QFileDialog.getSaveFileName(self, "Matrix text file", os.path.splitext(gp)[0] + "_matrix.txt",
                                             "Text (*.txt)")
        if out:
            GI.write_matrix_text(out, grid, self.first_out.currentData())
            QMessageBox.information(self, APP_NAME, f"Saved {grid.ny} rows x {grid.nx} columns.")
