"""Grid Profile and Multi Grid Profile (grid_profile.m, multi_grid_profile.m).

Left-click on the map to add vertices, right-click (or 'Finish profile') to
complete one profile; several profiles can be drawn.  Any number of grids can
be sampled along the same line (Potensoft allowed up to six).
"""
from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
                               QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit,
                               QPushButton, QVBoxLayout, QWidget, QComboBox)

from ... import APP_NAME
from ...core.profiles import sample_profile
from ..widgets.common import muted
from ..widgets.mapview import MplCanvas


class ProfileDialog(QDialog):
    resultsReady = Signal(list)

    def __init__(self, state, grid_path=None, multi=False, parent=None, theme="light"):
        super().__init__(parent)
        self.state = state
        self.multi = multi
        self.lines = []        # finished vertex lists
        self.current = []      # vertices of the profile being drawn
        self.setWindowTitle(("Multi Grid Profile" if multi else "Grid Profile") + f"  ·  {APP_NAME}")
        self.resize(1200, 760)
        root = QHBoxLayout(self)
        left = QWidget()
        lv = QVBoxLayout(left)
        t = QLabel("Multi Grid Profile" if multi else "Grid Profile"); t.setObjectName("Title"); lv.addWidget(t)
        lv.addWidget(muted("Left-click on the map to add points, right-click to finish a profile.  "
                           "Or type vertices below as 'x y' pairs, one per line."))
        gb = QGroupBox("Grids to sample" + (" (tick any number)" if multi else ""))
        gl = QVBoxLayout(gb)
        self.glist = QListWidget()
        self.glist.setSelectionMode(QAbstractItemView.NoSelection)
        for p in state.grid_paths():
            it = QListWidgetItem(os.path.basename(p))
            it.setData(Qt.UserRole, p)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if (grid_path and os.path.abspath(p) == os.path.abspath(grid_path)) else Qt.Unchecked)
            self.glist.addItem(it)
        if grid_path and not any(os.path.abspath(self.glist.item(i).data(Qt.UserRole)) == os.path.abspath(grid_path)
                                 for i in range(self.glist.count())):
            it = QListWidgetItem(os.path.basename(grid_path)); it.setData(Qt.UserRole, grid_path)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable); it.setCheckState(Qt.Checked)
            self.glist.addItem(it)
        if self.glist.count() and not any(self.glist.item(i).checkState() == Qt.Checked for i in range(self.glist.count())):
            self.glist.item(0).setCheckState(Qt.Checked)
        self.glist.itemChanged.connect(self._grids_changed)
        gl.addWidget(self.glist)
        lv.addWidget(gb)
        f = QFormLayout()
        self.spacing = QDoubleSpinBox(); self.spacing.setRange(0, 1e9); self.spacing.setDecimals(4); self.spacing.setValue(0)
        self.spacing.setToolTip("0 = the grid spacing")
        f.addRow("Sample spacing (0 = grid spacing):", self.spacing)
        self.backdrop = QComboBox()
        f.addRow("Map shown:", self.backdrop)
        self.backdrop.currentIndexChanged.connect(self._draw_map)
        lv.addLayout(f)
        self.coords = QPlainTextEdit()
        self.coords.setPlaceholderText("x1 y1\nx2 y2\n...")
        self.coords.setMaximumHeight(110)
        lv.addWidget(self.coords)
        row = QHBoxLayout()
        for txt, fn in (("Use typed vertices", self._typed), ("Finish profile", self._finish), ("Clear", self._clear)):
            b = QPushButton(txt); b.clicked.connect(fn); row.addWidget(b)
        lv.addLayout(row)
        self.info = muted("")
        lv.addWidget(self.info)
        lv.addStretch(1)
        bb = QHBoxLayout()
        sv = QPushButton("Save profiles..."); sv.setObjectName("Primary"); sv.clicked.connect(self.save)
        cl = QPushButton("Close"); cl.clicked.connect(self.close)
        bb.addStretch(1); bb.addWidget(cl); bb.addWidget(sv)
        lv.addLayout(bb)
        root.addWidget(left, 0)
        self.canvas = MplCanvas(self, figsize=(8, 7))
        root.addWidget(self.canvas, 1)
        self.canvas.mpl_connect("button_press_event", self._click)
        self._grids_changed()

    # ---------------------------------------------------------------- grids
    def checked(self):
        out = []
        for i in range(self.glist.count()):
            it = self.glist.item(i)
            if it.checkState() == Qt.Checked:
                out.append(it.data(Qt.UserRole))
        if not self.multi and len(out) > 1:
            out = out[:1]
        return out

    def _grids_changed(self, *a):
        self.backdrop.blockSignals(True)
        self.backdrop.clear()
        for p in self.checked():
            self.backdrop.addItem(os.path.basename(p), p)
        self.backdrop.blockSignals(False)
        self._draw_map()

    # ---------------------------------------------------------------- drawing
    def _draw_map(self):
        fig = self.canvas.figure
        fig.clear()
        gs = fig.add_gridspec(2, 1, height_ratios=[1.4, 1])
        self.ax_map = fig.add_subplot(gs[0])
        self.ax_prof = fig.add_subplot(gs[1])
        p = self.backdrop.currentData()
        if p:
            g = self.state.grid(p)
            im = self.ax_map.imshow(g.z, origin="lower", extent=g.extent, cmap="turbo", aspect="equal")
            fig.colorbar(im, ax=self.ax_map, shrink=0.8)
            self.ax_map.set_title(f"{g.name}: click to draw profiles")
        colors = ["#DC2626", "#2563EB", "#16A34A", "#CA8A04", "#9333EA", "#0891B2"]
        for k, v in enumerate(self.lines):
            v = np.array(v)
            self.ax_map.plot(v[:, 0], v[:, 1], "o-", color=colors[k % 6], lw=1.8, ms=4)
            self.ax_map.annotate(f"P{k + 1}", v[0], color=colors[k % 6], fontsize=9, fontweight="bold")
        if self.current:
            v = np.array(self.current)
            self.ax_map.plot(v[:, 0], v[:, 1], "o--", color="#334155", lw=1.4, ms=4)
        self._plot_profiles()
        self.canvas.draw_idle()

    def _profiles(self):
        grids = [self.state.grid(p) for p in self.checked()]
        if not grids:
            return []
        sp = self.spacing.value() or None
        return [sample_profile(grids, v, spacing=sp, name=f"profile {k + 1}") for k, v in enumerate(self.lines) if len(v) >= 2]

    def _plot_profiles(self):
        ax = self.ax_prof
        ax.clear()
        try:
            profs = self._profiles()
        except Exception as exc:
            self.info.setText(str(exc))
            return
        for k, pr in enumerate(profs):
            for name, v in pr.values.items():
                ax.plot(pr.distance, v, lw=1.4, label=f"P{k + 1}: {name}")
        if profs:
            ax.legend(fontsize=7)
        ax.set_xlabel("Distance along profile")
        ax.set_ylabel("Value")
        ax.grid(True, alpha=0.4)
        self.info.setText(f"{len(profs)} profile(s), {len(self.checked())} grid(s)")

    def _click(self, ev):
        if ev.inaxes is not self.ax_map or ev.xdata is None:
            return
        if ev.button == 1:
            self.current.append((ev.xdata, ev.ydata))
        elif ev.button == 3:
            self._finish()
            return
        self._draw_map()

    def _finish(self):
        if len(self.current) >= 2:
            self.lines.append(list(self.current))
        self.current = []
        self._draw_map()

    def _typed(self):
        pts = []
        for line in self.coords.toPlainText().splitlines():
            parts = line.replace(",", " ").split()
            if len(parts) >= 2:
                try:
                    pts.append((float(parts[0]), float(parts[1])))
                except ValueError:
                    continue
        if len(pts) < 2:
            QMessageBox.information(self, APP_NAME, "Type at least two 'x y' vertices.")
            return
        self.lines.append(pts)
        self._draw_map()

    def _clear(self):
        self.lines, self.current = [], []
        self._draw_map()

    # ---------------------------------------------------------------- save
    def save(self):
        profs = self._profiles()
        if not profs:
            QMessageBox.information(self, APP_NAME, "Draw at least one profile first.")
            return
        path, flt = QFileDialog.getSaveFileName(self, "Save profiles", os.path.join(self.state.folder, "out.xy"),
                                                "Potensoft profile file (*.xy);;CSV table, first profile (*.csv)")
        if not path:
            return
        self.state.add_profile(path, profs)
        self.resultsReady.emit([path])
