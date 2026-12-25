"""Generic processing dialog with live preview (replaces ~150 MATLAB GUI files).

Layout follows Potensoft's filter windows: input grid, parameters, output
grid, and a preview of input / filter / output in the frequency or spatial
domain.  Frequency filters also show the interactive radially averaged power
spectrum with draggable cut-off lines, like the MATLAB "green bar".
"""
from __future__ import annotations

import os
import re
from typing import List, Optional

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QRadioButton,
                               QScrollArea, QSpinBox, QSplitter, QVBoxLayout, QWidget)

from ...core.fft import PAD_LABELS, PAD_METHODS, Padding, filter_response_grid, impulse_response, wavenumbers
from ...core.gridops import blank_edge_band
from ...core.inpaint import FILL_LABELS, FILL_METHODS
from ...core.grid import Grid
from ...core.spectrum import radial_spectrum
from ..operations import ADDED_TOOLS, Operation
from ..state import OUTPUT_FORMATS
from ..widgets.common import Collapsible, GridSelector, ParamForm, debounce, muted, run_async
from ..icons import icon
from ..widgets.mapview import MplCanvas

PREVIEW_MAX_NODES = 400_000


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()


def preview_grid(g: Grid) -> Grid:
    n = g.nx * g.ny
    if n <= PREVIEW_MAX_NODES:
        return g
    step = int(np.ceil(np.sqrt(n / PREVIEW_MAX_NODES)))
    z = g.z[::step, ::step]
    ny, nx = z.shape
    return Grid(z, g.xmin, g.xmin + (nx - 1) * step * g.dx, g.ymin, g.ymin + (ny - 1) * step * g.dy,
                name=g.name, units=g.units)



def _few_ticks(ax, n: int = 4):
    """Small preview maps: few tick labels, so neighbouring numbers do not run into each other."""
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(n))
    ax.yaxis.set_major_locator(MaxNLocator(n))


def _trim_outputs(res, grid, cells: int):
    """Blank the edge band of every output that lies on the input grid."""
    if cells <= 0:
        return res
    outs = []
    for g, role in res.outputs:
        if g.shape == grid.shape:
            t = blank_edge_band(g, cells)
            t.name = g.name
            outs.append((t, role))
        else:
            outs.append((g, role))
    res.outputs = outs
    msg = f"Result blanked within {cells} cells of the data edges."
    res.message = (res.message + "\n" + msg) if res.message else msg
    return res


def _azimuthal_mean_gain(shape, dx, dy, resp, fmax, nbins=60):
    """Mean |H| over all azimuths in radial frequency rings (cycles per unit).

    Directional filters have no single radial profile; this ring average is what
    the radially averaged power spectrum actually experiences.
    """
    ny, nx = shape
    ny2, nx2 = max(ny, 64) * 2, max(nx, 64) * 2
    fx = np.fft.fftfreq(nx2, dx)
    fy = np.fft.fftfreq(ny2, dy)
    FX, FY = np.meshgrid(fx, fy)
    KX, KY = 2 * np.pi * FX, 2 * np.pi * FY
    with np.errstate(all="ignore"):
        h = np.asarray(resp(KX, KY, np.hypot(KX, KY)))
    h = np.abs(h) if np.iscomplexobj(h) else np.asarray(h, dtype=float)
    fr = np.hypot(FX, FY).ravel()
    hv = h.ravel()
    ok = np.isfinite(hv) & (fr <= fmax)
    edges = np.linspace(0, fmax, nbins + 1)
    idx = np.clip(np.digitize(fr[ok], edges) - 1, 0, nbins - 1)
    cnt = np.bincount(idx, minlength=nbins)
    tot = np.bincount(idx, weights=hv[ok], minlength=nbins)
    with np.errstate(all="ignore"):
        mean = np.where(cnt > 0, tot / cnt, np.nan)
    return 0.5 * (edges[:-1] + edges[1:]), mean

class OperationDialog(QDialog):
    """Dialog for one registered :class:`Operation`."""

    resultsReady = Signal(list)       # list of saved paths
    pointsReady = Signal(str, object)  # input grid path, (x, y, value) of points found (e.g. Maxspot)

    def __init__(self, op: Operation, state, grid_path: Optional[str] = None, parent=None, theme="light"):
        super().__init__(parent)
        self.op = op
        self.state = state
        self.theme = theme
        self.grid: Optional[Grid] = None
        self.pgrid: Optional[Grid] = None
        self._spectrum = None
        self._busy = False
        self._drag = None
        self._gen = 0
        self.setWindowTitle(f"{op.title}  ·  PotensoftPy")
        self.resize(1280, 800)
        self._build(grid_path)
        self.timer = debounce(self, 280, self.update_preview)
        if grid_path:
            self.load_grid(grid_path)

    # ------------------------------------------------------------------ layout
    def _build(self, grid_path):
        root = QHBoxLayout(self)
        split = QSplitter(Qt.Horizontal, self)
        root.addWidget(split)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(4, 4, 8, 4)
        title = QLabel(self.op.title)
        title.setObjectName("Title")
        lv.addWidget(title)
        legacy = self.op.legacy
        if legacy:
            origin = f"   ·   MATLAB: {legacy}"
        elif self.op.id in ADDED_TOOLS:
            origin = "   ·   added to Potensoft 1.0"
        else:
            origin = ""
        crumbs = QLabel("  ›  ".join(self.op.menu[:-1]) + origin)
        crumbs.setObjectName("Muted")
        crumbs.setWordWrap(True)
        lv.addWidget(crumbs)
        if self.op.help:
            lv.addWidget(muted(self.op.help))

        box_in = QGroupBox("Input grid")
        fl = QVBoxLayout(box_in)
        self.selector = GridSelector(self.state, grid_path)
        self.selector.gridChanged.connect(self.load_grid)
        fl.addWidget(self.selector)
        self.grid_info = muted("")
        fl.addWidget(self.grid_info)
        lv.addWidget(box_in)

        self.box_par = QGroupBox("Parameters")
        self.par_layout = QVBoxLayout(self.box_par)
        self.form = None
        lv.addWidget(self.box_par)

        if self.op.uses_padding:
            pad_w = QWidget()
            pf = QFormLayout(pad_w)
            self.pad_method = QComboBox()
            for m in PAD_METHODS:
                self.pad_method.addItem(PAD_LABELS[m], m)
            self.pad_frac = QDoubleSpinBox()
            self.pad_frac.setRange(0.0, 2.0)
            self.pad_frac.setSingleStep(0.05)
            self.pad_frac.setValue(self.op.padding.fraction)
            self.pad_method.setCurrentIndex(self.pad_method.findData(self.op.padding.method))
            self.pad_slopes = QDoubleSpinBox()
            self.pad_slopes.setRange(0.0, 50.0)
            self.pad_slopes.setSingleStep(1.0)
            self.pad_slopes.setDecimals(1)
            self.pad_slopes.setValue(self.op.padding.slope_smoothing)
            self.pad_slopes.setSuffix(" cells")
            self.pad_slopes.setToolTip("Smooth cubic padding only: the slopes at the edges are smoothed along the edge\n"
                                       "with this standard deviation before the padding continues them. 0 = off.\n"
                                       "Operators that divide by the field direction need it on noisy grids.")
            self.blank_fill = QComboBox()
            for m in FILL_METHODS:
                self.blank_fill.addItem(FILL_LABELS[m], m)
            self.blank_fill.setToolTip("How blank nodes (outside an irregular survey) are filled before the FFT.\n"
                                       "The smooth surface keeps slope and curvature continuous at the data\n"
                                       "boundary; nearest value fill creates false edges that derivatives amplify.")
            self.trim_cells = QSpinBox()
            self.trim_cells.setRange(0, 100)
            self.trim_cells.setValue(0)
            self.trim_cells.setSuffix(" cells")
            self.trim_cells.setToolTip("Blank the result within this many grid cells of the grid border and of\n"
                                       "blank areas, where the field outside the data had to be extrapolated.\n"
                                       "2 to 3 cells for first derivatives, more for higher orders.")
            pf.addRow("Edge padding:", self.pad_method)
            pf.addRow("Padding fraction per side:", self.pad_frac)
            pf.addRow("Smooth the edge slopes:", self.pad_slopes)
            pf.addRow("Blank filling:", self.blank_fill)
            pf.addRow("Blank result near data edges:", self.trim_cells)
            self.pad_method.currentIndexChanged.connect(self._changed)
            self.pad_frac.valueChanged.connect(self._changed)
            self.pad_slopes.valueChanged.connect(self._changed)
            self.blank_fill.currentIndexChanged.connect(self._changed)
            self.trim_cells.valueChanged.connect(self._changed)
            lv.addWidget(Collapsible("Edge treatment: padding, blanks, edge band", pad_w))

        box_out = QGroupBox("Output grid")
        of = QFormLayout(box_out)
        self.out_name = QLineEdit("out")
        self.out_fmt = QComboBox()
        for key, label, ext in OUTPUT_FORMATS:
            self.out_fmt.addItem(label, key)
        self.out_dir = QLineEdit(self.state.folder)
        bdir = QPushButton()
        bdir.setIcon(icon("folder", "#64748B"))
        bdir.setToolTip("Choose the output folder")
        bdir.setFixedWidth(40)
        bdir.clicked.connect(self._choose_dir)
        dir_row = QHBoxLayout()
        dir_row.addWidget(self.out_dir, 1)
        dir_row.addWidget(bdir)
        dw = QWidget(); dw.setLayout(dir_row); dir_row.setContentsMargins(0, 0, 0, 0)
        self.add_to_project = QCheckBox("Add results to the project")
        self.add_to_project.setChecked(True)
        self.open_maps = QCheckBox("Open result maps")
        self.open_maps.setChecked(True)
        of.addRow("Name:", self.out_name)
        of.addRow("Format:", self.out_fmt)
        of.addRow("Folder:", dw)
        of.addRow("", self.add_to_project)
        of.addRow("", self.open_maps)
        lv.addWidget(box_out)

        self.msg = QLabel("")
        self.msg.setWordWrap(True)
        self.msg.setObjectName("Formula")
        lv.addWidget(self.msg)
        lv.addStretch(1)
        btns = QHBoxLayout()
        btns.setContentsMargins(4, 6, 8, 2)
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.setObjectName("Primary")
        self.apply_btn.clicked.connect(self.apply)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        btns.addStretch(1)
        btns.addWidget(close)
        btns.addWidget(self.apply_btn)

        for cb in left.findChildren(QComboBox):     # long labels must not force a horizontal scroll bar
            cb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(12)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # the action buttons stay visible below the scrolling parameter column
        left_col = QWidget()
        lcv = QVBoxLayout(left_col)
        lcv.setContentsMargins(0, 0, 0, 0)
        lcv.setSpacing(0)
        lcv.addWidget(scroll, 1)
        lcv.addLayout(btns)
        left_col.setMinimumWidth(480)
        split.addWidget(left_col)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(4, 4, 4, 4)
        head = QHBoxLayout()
        lab = QLabel("Preview")
        lab.setObjectName("Subtitle")
        head.addWidget(lab)
        head.addStretch(1)
        self.dom_group = QButtonGroup(self)
        if self.op.preview in ("freq", "kernel"):
            self.rb_freq = QRadioButton("Frequency domain")
            self.rb_spat = QRadioButton("Spatial domain")
            self.rb_freq.setChecked(True)
            for rb in (self.rb_freq, self.rb_spat):
                self.dom_group.addButton(rb)
                head.addWidget(rb)
                rb.toggled.connect(self._changed)
        self.preview_note = QLabel("")
        self.preview_note.setObjectName("Muted")
        head.addWidget(self.preview_note)
        rv.addLayout(head)
        self.canvas = MplCanvas(self, figsize=(9, 7))
        from ..theme import style_figure
        style_figure(self.canvas.figure, self.theme)
        rv.addWidget(self.canvas, 1)
        split.addWidget(right)
        split.setStretchFactor(1, 3)
        self.canvas.mpl_connect("button_press_event", self._press)
        self.canvas.mpl_connect("motion_notify_event", self._motion)
        self.canvas.mpl_connect("button_release_event", self._release)

    def _choose_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder", self.out_dir.text())
        if d:
            self.out_dir.setText(d)

    # ------------------------------------------------------------------ data
    def load_grid(self, path: str):
        if not path:
            return
        try:
            self.grid = self.state.grid(path)
        except Exception as exc:
            QMessageBox.critical(self, "PotensoftPy", f"Cannot read the grid:\n{exc}")
            return
        g = self.grid
        self.pgrid = preview_grid(g)
        self._spectrum = None
        nyq = 1.0 / (2.0 * g.dx)
        self.grid_info.setWordWrap(True)
        self.grid_info.setText(f"{g.nx} x {g.ny} nodes,  dx = {g.dx:.6g},  dy = {g.dy:.6g},  "
                               f"z = [{g.zmin:.6g}, {g.zmax:.6g}],  Nyquist = {nyq:.4g} cycles/unit")
        values = self.op.default_params(g)
        if self.form is not None:
            try:
                old = self.form.values()
                for p in self.op.params:      # keep user values that do not depend on the grid
                    if p.kind not in ("freq", "length") and old.get(p.name) is not None:
                        values[p.name] = old[p.name]
            except ValueError:
                pass
            self.form.setParent(None)
            self.form.deleteLater()
        self.form = ParamForm(self.op.params, values, nyquist=nyq)
        self.form.changed.connect(self._changed)
        self.par_layout.addWidget(self.form)
        self.box_par.setVisible(bool(self.op.params))
        base = (g.name or "grid").rsplit(".", 1)[0]
        self.out_name.setText(f"{base}_{self.op.out_name or _slug(self.op.title)[:28]}")
        if self.state.project and self.state.project.path:
            self.out_dir.setText(self.state.project.path)
        else:
            self.out_dir.setText(os.path.dirname(os.path.abspath(path)))
        self._changed()

    def padding(self) -> Padding:
        if not self.op.uses_padding:
            return Padding()
        return Padding(self.pad_method.currentData(), float(self.pad_frac.value()),
                       blank_fill=self.blank_fill.currentData(), slope_smoothing=float(self.pad_slopes.value()))

    def trim(self) -> int:
        return int(self.trim_cells.value()) if self.op.uses_padding else 0

    def params(self) -> dict:
        return self.form.values() if self.form else {}

    def _changed(self, *args):
        self.timer.start()

    # ------------------------------------------------------------------ preview
    def update_preview(self):
        if self.pgrid is None or self.form is None:
            return
        try:
            params = self.params()
        except ValueError as exc:
            self.msg.setText(f"Invalid parameter: {exc}")
            return
        g = self.pgrid
        self.preview_note.setText("" if g is self.grid else "(preview on a decimated grid)")
        pad = self.padding()
        op = self.op
        self._gen += 1
        gen = self._gen

        trim = self.trim()
        if trim and g is not self.grid:     # the preview grid is decimated: keep the band width in length units
            trim = max(1, int(round(trim * self.grid.dx / g.dx)))

        def work():
            kw = dict(params)
            if op.uses_padding:
                kw["padding"] = pad
            res = _trim_outputs(op.run(g, **kw), g, trim)
            spec = None
            if op.preview == "freq":
                if self._spectrum is None:
                    self._spectrum = radial_spectrum(g)
                spec = self._spectrum
            return res, spec

        def done(out):
            if gen != self._gen:        # a newer preview is on its way
                return
            res, spec = out
            self._last_res = res
            self._draw_preview(res, spec, params, pad)
            self.msg.setText(res.message or "")

        def fail(err):
            self.msg.setText("Error: " + err.split("\n")[0])

        run_async(work, done, fail)

    def _response(self, params):
        if self.op.preview == "freq" and self.op.response is not None:
            return self.op.response(self.pgrid, params)
        if self.op.preview == "kernel":
            from ...core.filters_spatial import imfilter
            k = np.asarray(params.get("kernel"), dtype=float)
            if params.get("normalize") and abs(k.sum()) > 1e-12:
                k = k / k.sum()
            g = self.pgrid

            def H(KX, KY, K):
                # frequency response of the kernel (correlation with flipped kernel for conv)
                kk = k[::-1, ::-1] if params.get("operation", "conv") == "conv" else k
                ny, nx = kk.shape
                cy, cx = (ny - 1) // 2, (nx - 1) // 2
                out = np.zeros_like(KX, dtype=complex)
                for i in range(ny):
                    for j in range(nx):
                        out += kk[i, j] * np.exp(1j * (KX * (j - cx) * g.dx + KY * (i - cy) * g.dy))
                return out
            return H
        return None

    def _draw_preview(self, res, spec, params, pad):
        import matplotlib as mpl
        from ..theme import PALETTES, mpl_style, style_figure
        g = self.pgrid
        out = res.outputs[0][0] if res.outputs else None
        fig = self.canvas.figure
        pal = PALETTES.get(self.theme, PALETTES["light"])
        with mpl.rc_context(mpl_style(self.theme)):
            fig.clear()
            style_figure(fig, self.theme)
            resp = self._response(params)
            has_spec = self.op.preview == "freq" and spec is not None
            has_filter = resp is not None
            ax_diff = None
            if has_spec:
                gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.25])
                ax_s = fig.add_subplot(gs[0, :])
                axes = [fig.add_subplot(gs[1, k]) for k in range(3)]
            elif has_filter:
                gs = fig.add_gridspec(2, 2)
                a_in, a_out = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
                a_f, ax_diff = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
                axes = [a_in, a_f, a_out]
            else:
                gs = fig.add_gridspec(1, 2)
                axes = [fig.add_subplot(gs[0, k]) for k in range(2)]
            self._ax_input = axes[0]
            zoom = None                         # spectrum_zoom: axes end at this times the highest cut-off
            if self.op.spectrum_zoom:
                marks = [params[p.name] for p in self.op.params if p.kind == "freq" and params.get(p.name)]
                if marks:
                    zoom = self.op.spectrum_zoom * max(marks)
            self._imshow(axes[0], g, "Input")
            if has_filter:
                ax_f = axes[1]
                if self.dom_group.checkedButton() is None or self.dom_group.checkedButton().text().startswith("Freq"):
                    fx, fy, H = filter_response_grid(g.shape, g.dx, g.dy, resp, pad)
                    hv = np.abs(H) if np.iscomplexobj(H) else H
                    im = ax_f.imshow(hv, origin="lower", extent=(fx[0], fx[-1], fy[0], fy[-1]), cmap="magma",
                                     aspect="equal", interpolation="nearest")
                    ax_f.set_title("Filter |H|")
                    ax_f.set_xlabel("fx east (cycles/unit)", fontsize=7)
                    ax_f.set_ylabel("fy north (cycles/unit)", fontsize=7)
                    ax_f.tick_params(labelsize=7)
                    if zoom is not None and zoom / 2 < min(abs(fx[0]), abs(fy[0])):
                        ax_f.set_xlim(-zoom / 2, zoom / 2)          # the map: half the spectrum's range
                        ax_f.set_ylim(-zoom / 2, zoom / 2)
                    _few_ticks(ax_f, 3)
                    ax_f.ticklabel_format(style="sci", scilimits=(0, 0))     # -5, 0, 5 and "1e-3"
                    ax_f.xaxis.get_offset_text().set_fontsize(7)
                    ax_f.yaxis.get_offset_text().set_fontsize(7)
                    self._colorbar(im, ax_f)
                else:
                    k = impulse_response(g.shape, g.dx, g.dy, resp)
                    im = ax_f.imshow(k, origin="lower", extent=g.extent, cmap="RdBu_r", aspect="equal",
                                     norm=mpl.colors.CenteredNorm())
                    ax_f.set_title("Filter (spatial)")
                    ax_f.tick_params(labelsize=7)
                    _few_ticks(ax_f)
                    self._colorbar(im, ax_f)
            self._draw_extras(axes[0], axes[-1] if out is not None else None, res, pal)
            if out is not None:
                ax_o = axes[-1]
                self._imshow(ax_o, out, res.outputs[0][1].capitalize() if res.outputs[0][1] != "result" else "Output")
                self._draw_extras(None, ax_o, res, pal)
                if ax_diff is not None and out.shape == g.shape:
                    self._imshow(ax_diff, g.copy(z=g.z - out.z), "Input minus output", cmap="RdBu_r")
            if has_spec:
                f, P = spec
                logP = np.log(np.maximum(P, 1e-300))
                ax_s.plot(f, logP, color=pal["plot_line"], lw=1.4, label="input ln(power)")
                if out is not None and out.shape == g.shape and self.op.spectrum_of_output:
                    fo, Po = radial_spectrum(out)
                    ax_s.plot(fo, np.log(np.maximum(Po, 1e-300)), color=pal["plot_line2"], lw=1.2, label="filtered ln(power)")
                fmax = f.max() if zoom is None else min(f.max(), zoom)
                ax_s.set_xlim(0, fmax)
                ax_s.set_xlabel("Radial frequency (cycles / unit)")
                ax_s.set_ylabel("ln(power)")
                has_lines = any(p.kind == "freq" and params.get(p.name) is not None for p in self.op.params)
                ax_s.set_title("Radially averaged power spectrum: drag the green lines to set cut-offs" if has_lines
                               else "Radially averaged power spectrum")
                ax_r = ax_s.twinx()
                fr = np.linspace(0, fmax, 400)
                k = 2 * np.pi * fr
                curves = []
                with np.errstate(all="ignore"):
                    for az in (0.0, 90.0, 22.5, 45.0, 67.5, 112.5, 135.0, 157.5):
                        KX, KY = k * np.sin(np.radians(az)), k * np.cos(np.radians(az))
                        h = np.asarray(resp(KX, KY, np.hypot(KX, KY)))
                        h = np.abs(h) if np.iscomplexobj(h) else h
                        curves.append(np.where(np.isfinite(h), h, np.nan))
                    isotropic = all(np.allclose(curves[0], c, rtol=1e-3, atol=1e-6, equal_nan=True)
                                    for c in curves[1:])
                    if isotropic:
                        ax_r.plot(fr, curves[0], color=pal["plot_gain"], lw=1.6, label="filter gain")
                    else:
                        fm, hm = _azimuthal_mean_gain(g.shape, g.dx, g.dy, resp, f.max())
                        ax_r.plot(fm, hm, color=pal["plot_gain"], lw=1.8, label="filter gain (azimuthal mean)")
                        ax_r.plot(fr, curves[0], color=pal["plot_gain"], lw=0.9, ls="--", alpha=0.7, label="gain along north")
                        ax_r.plot(fr, curves[1], color=pal["plot_gain"], lw=0.9, ls=":", alpha=0.7, label="gain along east")
                ax_r.set_ylabel("Filter gain", color=pal["plot_gain"])
                lines = []
                self._freq_params = [p for p in self.op.params if p.kind == "freq" and params.get(p.name) is not None]
                for p in self._freq_params:
                    ln = ax_s.axvline(params[p.name], color=pal["plot_mark"], lw=6, alpha=0.55)
                    ln.param_name = p.name
                    lines.append(ln)
                self._lines = lines
                self._ax_spec = ax_s
                h1, l1 = ax_s.get_legend_handles_labels()
                h2, l2 = ax_r.get_legend_handles_labels()
                ax_s.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right")
        self.canvas.draw_idle()

    def _draw_extras(self, ax_in, ax_out, res, pal):
        """Element nodes (FEM) on the input map; points found (Maxspot) on the output map."""
        ex = getattr(res, "extra", None) or {}
        nodes = ex.get("nodes")
        if ax_in is not None and nodes is not None:
            nodes = np.asarray(nodes, dtype=float)
            n = len(nodes)
            order = list(range(n)) + [0]
            ax_in.plot(nodes[order, 0], nodes[order, 1], "-", color="white", lw=2.2, zorder=4)
            ax_in.plot(nodes[order, 0], nodes[order, 1], "-", color="black", lw=1.0, zorder=5)
            ax_in.plot(nodes[:, 0], nodes[:, 1], "o", ms=7, mfc=pal.get("plot_mark", "#16a34a"), mec="black",
                       zorder=6)
            cx, cy = nodes[:, 0].mean(), nodes[:, 1].mean()
            for k, (x, y) in enumerate(nodes):
                # label on the inner side of the node, so labels on the frame stay inside the map
                ox = 9 if x < cx - 1e-9 * abs(cx) else -9 if x > cx + 1e-9 * abs(cx) else 6
                oy = 9 if y < cy - 1e-9 * abs(cy) else -9 if y > cy + 1e-9 * abs(cy) else 6
                ax_in.annotate(str(k + 1), (x, y), xytext=(ox, oy), textcoords="offset points", fontsize=7,
                               color="black", zorder=7, ha="center", va="center",
                               bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
        pts = ex.get("points")
        if ax_out is not None and pts is not None and len(pts[0]):
            ax_out.plot(pts[0], pts[1], "k+", ms=4, mew=0.8, zorder=6)

    def _imshow(self, ax, g: Grid, title, cmap="turbo"):
        z = g.z
        v = z[np.isfinite(z)]
        lo, hi = (np.percentile(v, 1), np.percentile(v, 99)) if v.size else (0, 1)
        if cmap == "RdBu_r":
            m = max(abs(lo), abs(hi)) or 1.0
            lo, hi = -m, m
        im = ax.imshow(z, origin="lower", extent=g.extent, cmap=cmap, vmin=lo, vmax=hi, aspect="equal",
                       interpolation="nearest")
        ax.set_title(title)
        ax.tick_params(labelsize=7)
        _few_ticks(ax)
        self._colorbar(im, ax)

    def _colorbar(self, im, ax):
        """Colour bar exactly as tall as the (aspect corrected) map it belongs to."""
        cax = ax.inset_axes([1.04, 0.0, 0.05, 1.0])
        cb = self.canvas.figure.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=7)
        return cb

    # ------------------------------------------------------------------ dragging the green lines
    def _press(self, ev):
        if getattr(self, "_ax_spec", None) is not None and ev.inaxes is not None and ev.xdata is not None:
            # twin axes may receive the event; compare in display coordinates
            xpix = ev.x
            best = None
            for ln in getattr(self, "_lines", []):
                lx = self._ax_spec.transData.transform((ln.get_xdata()[0], 0))[0]
                if abs(lx - xpix) < 12 and (best is None or abs(lx - xpix) < best[0]):
                    best = (abs(lx - xpix), ln)
            if best is not None:
                self._drag = best[1]
                return
        if self.op.dialog == "pick_point" and ev.inaxes is getattr(self, "_ax_input", None) and ev.xdata is not None:
            self.form.set_value("light_x", ev.xdata)
            self.form.set_value("light_y", ev.ydata)
            self._changed()
        if self.op.dialog == "pick_nodes" and ev.inaxes is getattr(self, "_ax_input", None) and ev.xdata is not None:
            res = getattr(self, "_last_res", None)
            nodes = (getattr(res, "extra", None) or {}).get("nodes")
            if nodes is None:
                return
            from ...core.separation import format_nodes
            nodes = np.array(nodes, dtype=float)
            ax = self._ax_input
            disp = ax.transData.transform(nodes)
            k = int(np.argmin(np.hypot(disp[:, 0] - ev.x, disp[:, 1] - ev.y)))
            nodes[k] = (ev.xdata, ev.ydata)
            self.form.set_value("nodes", format_nodes(nodes))
            self._changed()

    def _motion(self, ev):
        if self._drag is None or ev.x is None:
            return
        x = self._ax_spec.transData.inverted().transform((ev.x, ev.y))[0]
        x = max(0.0, x)
        self._drag.set_xdata([x, x])
        self.form.set_value(self._drag.param_name, x)
        self.canvas.draw_idle()

    def _release(self, ev):
        if self._drag is not None:
            self._drag = None
            self._changed()

    # ------------------------------------------------------------------ apply
    def apply(self):
        if self.grid is None:
            QMessageBox.information(self, "PotensoftPy", "Select an input grid first.")
            return
        try:
            params = self.params()
        except ValueError as exc:
            QMessageBox.warning(self, "PotensoftPy", f"Invalid parameter: {exc}")
            return
        folder = self.out_dir.text().strip() or self.state.folder
        if not os.path.isdir(folder):
            QMessageBox.warning(self, "PotensoftPy", f"Output folder does not exist:\n{folder}")
            return
        fmt = self.out_fmt.currentData()
        ext = dict((k, e) for k, _, e in OUTPUT_FORMATS)[fmt]
        base = self.out_name.text().strip() or "out"
        g = self.grid
        op = self.op
        pad = self.padding()
        trim = self.trim()
        self.apply_btn.setEnabled(False)
        self.apply_btn.setText("Working...")

        def work():
            kw = dict(params)
            if op.uses_padding:
                kw["padding"] = pad
            return _trim_outputs(op.run(g, **kw), g, trim)

        def done(res):
            self.apply_btn.setEnabled(True)
            self.apply_btn.setText("Apply")
            paths = []
            for i, (grid, role) in enumerate(res.outputs):
                name = base if i == 0 else f"{base}_{_slug(role)}"
                path = os.path.join(folder, name + ext)
                if os.path.exists(path) and i == 0:
                    if QMessageBox.question(self, "PotensoftPy", f"{os.path.basename(path)} exists. Overwrite?") != QMessageBox.Yes:
                        return
                grid.name = os.path.basename(path)
                self.state.save_result(grid, path, fmt, add=self.add_to_project.isChecked())
                paths.append(path)
            ex = getattr(res, "extra", None) or {}
            tables = []
            for suffix, header, arr in ex.get("tables", []):
                tp = os.path.join(folder, f"{base}_{_slug(suffix)}.csv")
                np.savetxt(tp, np.asarray(arr, dtype=float), delimiter=",", header=",".join(header), comments="",
                           fmt="%.10g")
                tables.append(tp)
            self.msg.setText((res.message + "\n" if res.message else "") + "Saved: " +
                             ", ".join(os.path.basename(p) for p in paths + tables))
            if self.open_maps.isChecked():
                self.resultsReady.emit(paths)
                gp = self.selector.path()
                if ex.get("points") is not None and gp:
                    self.pointsReady.emit(gp, ex["points"])

        def fail(err):
            self.apply_btn.setEnabled(True)
            self.apply_btn.setText("Apply")
            QMessageBox.critical(self, "PotensoftPy", err)

        run_async(work, done, fail)
