"""Profile Processing Tools: every tool that works on one profile at a time.

Pick a profile (from the project, or a file: PotensoftPy .csv, Potensoft .xy,
or a two column 'distance value' text file), pick a tool, see
the input and the result, and save the result as a profile (CSV) or, for the
NFG section, as a grid.
"""
from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
                               QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSplitter,
                               QVBoxLayout, QWidget)

from ... import APP_NAME
from ...core import profile_tools as PT
from ...core.grid import Grid
from ...core.profiles import Profile
from ...io import projects as PJ
from ..profile_ops import GROUPS, PROFILE_TOOLS
from ..widgets.common import ParamForm, debounce, muted
from ..widgets.mapview import MplCanvas


def read_profile_file(path: str):
    """Profiles from a PotensoftPy CSV, a Potensoft .xy file or a two column 'distance value' text file."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        arr = np.genfromtxt(path, delimiter=",", names=True)
        names = arr.dtype.names
        if names and len(names) >= 4 and names[0] == "distance":
            return [Profile(arr[names[1]], arr[names[2]], {n: arr[n] for n in names[3:]},
                            os.path.basename(path))]
    if ext == ".xy":
        try:
            return PJ.read_profiles(path)
        except ValueError:
            pass
    from ...io.grids import read_xyz_table
    t = read_xyz_table(path)
    if t.shape[1] < 2:
        raise ValueError("a profile file needs at least two columns (distance, value)")
    s = t[:, 0]
    out = []
    for j in range(1, t.shape[1]):
        out.append(Profile(s.copy(), np.zeros_like(s), {f"column {j + 1}": t[:, j]}, os.path.basename(path)))
    return out


class ProfileToolsDialog(QDialog):
    resultsReady = Signal(list)

    def __init__(self, state, parent=None, theme="light"):
        super().__init__(parent)
        self.state = state
        self.theme = theme
        self.sources = []          # (label, Profile, series name)
        self.res = None
        self.setWindowTitle(f"Profile Processing Tools  ·  {APP_NAME}")
        self.resize(1280, 820)
        root = QHBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        root.addWidget(split)
        left = QWidget()
        lv = QVBoxLayout(left)
        t = QLabel("Profile Processing Tools"); t.setObjectName("Title"); lv.addWidget(t)
        lv.addWidget(muted("Process one profile: transformations, derivatives, regional and residual, smoothing, "
                           "spectrum and the normalised full gradient section. Frequency domain tools need equal "
                           "spacing: an unevenly spaced profile is resampled to its median spacing first."))
        gb = QGroupBox("Input profile")
        gl = QVBoxLayout(gb)
        row = QHBoxLayout()
        self.src = QComboBox()
        self.src.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.src.setMinimumContentsLength(18)
        self.src.currentIndexChanged.connect(self._source_changed)
        b = QPushButton("Open file...")
        b.clicked.connect(self.open_file)
        row.addWidget(self.src, 1); row.addWidget(b)
        gl.addLayout(row)
        self.src_info = muted("")
        gl.addWidget(self.src_info)
        lv.addWidget(gb)
        tb = QGroupBox("Tool")
        tl = QVBoxLayout(tb)
        self.tool = QComboBox()
        self.tool.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.tool.setMinimumContentsLength(22)
        for g in GROUPS:
            for tid, tool in PROFILE_TOOLS.items():
                if tool.group == g:
                    self.tool.addItem(f"{g}: {tool.title}", tid)
        self.tool.currentIndexChanged.connect(self._tool_changed)
        tl.addWidget(self.tool)
        self.tool_help = muted("")
        tl.addWidget(self.tool_help)
        self.form_box = QVBoxLayout()
        tl.addLayout(self.form_box)
        self.form = None
        pf = QFormLayout()
        self.padding = QComboBox()
        self.padding.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.padding.setMinimumContentsLength(18)
        for k, v in PT.PAD1D_LABELS.items():
            self.padding.addItem(v, k)
        self.padding.currentIndexChanged.connect(lambda *_: self.timer.start())
        pf.addRow("FFT padding:", self.padding)
        tl.addLayout(pf)
        lv.addWidget(tb)
        ob = QGroupBox("Output")
        of = QFormLayout(ob)
        self.out_name = QLineEdit("profile_out")
        self.out_dir = QLineEdit(state.folder)
        from ..icons import icon
        bd = QPushButton()
        bd.setIcon(icon("open"))
        bd.setToolTip("Choose the output folder")
        bd.setMaximumWidth(40)
        bd.clicked.connect(self._choose_dir)
        r2 = QHBoxLayout(); r2.addWidget(self.out_dir, 1); r2.addWidget(bd)
        of.addRow("Name:", self.out_name)
        of.addRow("Folder:", r2)
        self.open_out = QCheckBox("Add to the project and open")
        self.open_out.setChecked(True)
        of.addRow("", self.open_out)
        lv.addWidget(ob)
        self.msg = QPlainTextEdit()
        self.msg.setReadOnly(True)
        self.msg.setMaximumHeight(140)
        lv.addWidget(self.msg)
        bb = QHBoxLayout()
        self.apply_btn = QPushButton("Apply and save"); self.apply_btn.setObjectName("Primary")
        self.apply_btn.clicked.connect(self.apply)
        close = QPushButton("Close"); close.clicked.connect(self.close)
        bb.addStretch(1); bb.addWidget(close); bb.addWidget(self.apply_btn)
        lv.addLayout(bb)
        lv.addStretch(1)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(left)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(460)
        split.addWidget(scroll)
        self.canvas = MplCanvas(self, figsize=(7, 6))
        split.addWidget(self.canvas)
        split.setStretchFactor(1, 1)
        split.setSizes([500, 780])
        self.timer = debounce(self, 300, self.preview)
        self._fill_sources()
        self._tool_changed()

    # ------------------------------------------------------------------ sources
    def _fill_sources(self, select=None):
        self.src.blockSignals(True)
        self.src.clear()
        self.sources = []
        for path in list(getattr(self.state, "profiles", {}).keys()):
            try:
                profs = self.state.profile_set(path)
            except Exception:
                continue
            for p in profs:
                for name in p.values:
                    label = f"{os.path.basename(path)}: {name}"
                    self.sources.append((label, p, name))
        for label, _, _ in self.sources:
            self.src.addItem(label)
        self.src.blockSignals(False)
        if select is not None:
            self.src.setCurrentIndex(select)
        self._source_changed()

    def open_file(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open a profile", self.state.folder,
                                           "Profiles (*.csv *.xy *.dat *.txt);;All files (*)")
        if not p:
            return
        try:
            profs = read_profile_file(p)
        except Exception as exc:
            QMessageBox.critical(self, APP_NAME, f"Cannot read the profile:\n{exc}")
            return
        n0 = len(self.sources)
        for prof in profs:
            for name in prof.values:
                label = f"{os.path.basename(p)}: {name}"
                self.sources.append((label, prof, name))
                self.src.addItem(label)
        self.src.setCurrentIndex(n0)

    def current(self):
        i = self.src.currentIndex()
        if i < 0 or i >= len(self.sources):
            return None
        _, prof, name = self.sources[i]
        return prof, name

    def _profile_arrays(self):
        cur = self.current()
        if cur is None:
            return None
        prof, name = cur
        x, y = np.asarray(prof.x, float), np.asarray(prof.y, float)
        if np.allclose(y, 0) and np.all(np.diff(x) > 0):
            s = x.copy()             # two column files: the first column is the distance (keeps its origin)
        else:
            s = prof.distance
        v = np.asarray(prof.values[name], float)
        return s, v, x, y

    def _source_changed(self, *a):
        arr = self._profile_arrays()
        if arr is None:
            self.src_info.setText("No profile yet: open a file, or sample one with Profile > Grid Profile.")
            return
        s, v, x, y = arr
        uniform = PT.is_uniform(s)
        ds = PT.median_spacing(s)
        az = float(np.degrees(np.arctan2(x[-1] - x[0], y[-1] - y[0])) % 360.0) if not np.allclose(y, 0) else 0.0
        self._azimuth = az
        if self.form is not None and "azimuth" in self.form.widgets:
            self.form.set_value("azimuth", az)
        self.src_info.setText(f"{len(s)} samples, distance {s[0]:.6g} to {s[-1]:.6g}, spacing {ds:.6g}"
                              + ("" if uniform else " (uneven: resampled for the tools)")
                              + (f", azimuth {az:.1f} deg" if az else ""))
        cur = self.current()
        if cur is not None:
            self.out_name.setText(f"{_slug(cur[1])}_{self.tool.currentData()}")
        self.timer.start()

    # ------------------------------------------------------------------ tools
    def _tool_changed(self, *a):
        tool = PROFILE_TOOLS[self.tool.currentData()]
        if self.form is not None:
            self.form.setParent(None)
            self.form.deleteLater()
        vals = tool.defaults()
        if "azimuth" in vals:
            vals["azimuth"] = getattr(self, "_azimuth", 0.0)
        self.form = ParamForm(tool.params, vals)
        self.form.changed.connect(self.timer.start)
        self.form_box.addWidget(self.form)
        self.tool_help.setText(tool.help)
        self.padding.setEnabled(tool.fft)
        cur = self.current()
        if cur is not None:
            self.out_name.setText(f"{_slug(cur[1])}_{tool.id}")
        self.timer.start()

    def _compute(self):
        arr = self._profile_arrays()
        if arr is None:
            raise ValueError("no input profile")
        s, v, x, y = arr
        if not PT.is_uniform(s) or not np.all(np.isfinite(v)):
            s2, v2 = PT.to_uniform(s, v)
        else:
            s2, v2 = s, v
        ds = PT.median_spacing(s2)
        tool = PROFILE_TOOLS[self.tool.currentData()]
        params = self.form.values()
        res = tool.run(s2, v2, ds, self.padding.currentData(), **params)
        return (s2, v2, x, y, s), res

    def preview(self):
        if self.current() is None:
            return
        try:
            out = self._compute()
        except Exception as exc:
            self.msg.setPlainText(f"Error: {exc}")
            self._draw(None, None)
            return
        (s, v, x, y, s0), res = out
        self.res = (out[0], res)
        self.msg.setPlainText(res.message or "")
        self._draw((s, v), res)

    def _draw(self, inp, res):
        import matplotlib as mpl
        from ..theme import PALETTES, mpl_style, style_figure
        pal = PALETTES.get(self.theme, PALETTES["light"])
        fig = self.canvas.figure
        with mpl.rc_context(mpl_style(self.theme)):
            fig.clear()
            style_figure(fig, self.theme)
            if inp is None:
                self.canvas.draw_idle()
                return
            s, v = inp
            ax1 = fig.add_subplot(211)
            ax1.plot(s, v, color=pal["plot_line"], lw=1.3, label="input")
            for role, so, vo in (res.series if res is not None else []):
                if role in ("regional", "smoothed"):
                    ax1.plot(so, vo, color=pal["plot_line2"], lw=1.3, label=role)
            ax1.set_xlabel("Distance")
            ax1.legend(fontsize=8)
            ax2 = fig.add_subplot(212)
            if res is not None and res.section is not None:
                r = res.section
                im = ax2.imshow(r.nfg, origin="upper", aspect="auto", cmap="turbo",
                                extent=(r.distance[0], r.distance[-1], r.depth[-1], r.depth[0]))
                ax2.plot([r.max_x], [r.max_depth], "w+", ms=12, mew=2)
                ax2.set_ylabel("Depth")
                ax2.set_xlabel("Distance")
                ax2.set_title(f"NFG, N = {r.harmonics}")
                fig.colorbar(im, ax=ax2, shrink=0.9)
            elif res is not None and res.spectrum is not None:
                k, P, fit = res.spectrum
                ax2.plot(k, np.log(np.maximum(P, 1e-300)), color=pal["plot_line"], lw=1.2)
                if fit is not None:
                    ax2.plot(fit[0], fit[1], color=pal["plot_mark"], lw=2.0)
                ax2.set_xlabel("Angular wavenumber k (rad / unit)")
                ax2.set_ylabel("ln(power)")
            elif res is not None:
                shown = [r for r in res.series if r[0] not in ("regional", "smoothed")] or res.series
                for role, so, vo in shown:
                    ax2.plot(so, vo, color=pal["plot_line2"], lw=1.3, label=role)
                if shown:
                    ax2.legend(fontsize=8)
                ax2.set_xlabel("Distance")
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ saving
    def _choose_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder", self.out_dir.text() or self.state.folder)
        if d:
            self.out_dir.setText(d)

    def apply(self):
        try:
            (s, v, x, y, s0), res = self._compute()
        except Exception as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))
            return
        folder = self.out_dir.text().strip() or self.state.folder
        if not os.path.isdir(folder):
            QMessageBox.warning(self, APP_NAME, f"Output folder does not exist:\n{folder}")
            return
        base = self.out_name.text().strip() or "profile_out"
        saved, grids, profiles = [], [], []
        xs0 = np.asarray(s0, float)
        for i, (role, so, vo) in enumerate(res.series):
            name = base if i == 0 else f"{base}_{_slug(role)}"
            path = os.path.join(folder, name + ".csv")
            # map coordinates along the new distances (constant beyond the ends)
            px = np.interp(so, xs0, x) if len(xs0) == len(x) else so
            py = np.interp(so, xs0, y) if len(xs0) == len(y) else np.zeros_like(so)
            prof = Profile(px, py, {role.replace(" ", "_"): np.asarray(vo, float)}, name)
            if np.allclose(py, 0) and np.allclose(px, so):
                prof = Profile(np.asarray(so, float), np.zeros_like(so), prof.values, name)
            PJ.write_profiles_csv(path, prof)
            saved.append(path)
            profiles.append((path, prof))
        if res.section is not None:
            r = res.section
            g = Grid(r.nfg[::-1], r.distance[0], r.distance[-1], -r.depth[-1], -r.depth[0], name=base + "_nfg")
            path = os.path.join(folder, base + "_nfg.grd")
            self.state.save_result(g, path, "surfer_ascii", add=self.open_out.isChecked())
            saved.append(path)
            grids.append(path)
        if res.table is not None:
            header, arr = res.table
            path = os.path.join(folder, base + "_table.csv")
            np.savetxt(path, np.asarray(arr, float), delimiter=",", header=",".join(header), comments="", fmt="%.10g")
            saved.append(path)
        if not saved:
            self.msg.setPlainText((res.message or "") + "\nNothing to save for this tool.")
            return
        if self.open_out.isChecked():
            for path, prof in profiles:
                self.state.add_profile(path, [prof])
            self.resultsReady.emit([p for p, _ in profiles] + grids)
        self.msg.setPlainText((res.message + "\n" if res.message else "") + "Saved: " +
                              ", ".join(os.path.basename(p) for p in saved))


def _slug(text: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_").lower() or "profile"
