"""Reusable widgets: parameter forms, grid selectors, kernel editor, collapsible box."""
from __future__ import annotations

import math
import os
from typing import Dict, List, Optional

import numpy as np
import shiboken6
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGridLayout,
                               QHBoxLayout, QLabel, QLineEdit, QPushButton, QSpinBox, QToolButton, QVBoxLayout, QWidget)

from ..operations import Param


# ============================================================================ threads
class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str)


class _Job(QRunnable):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.signals = _Signals()

    def run(self):
        try:
            res = self.fn()
        except Exception as exc:   # report any failure to the GUI thread
            import traceback
            self.signals.failed.emit(f"{exc}\n\n{traceback.format_exc(limit=4)}")
        else:
            self.signals.done.emit(res)


_JOBS = []


def _owner(callback):
    """The window a callback belongs to: the object of a bound method, or ``self`` in a nested function."""
    o = getattr(callback, "__self__", None)
    if o is None and getattr(callback, "__closure__", None):
        cell = dict(zip(callback.__code__.co_freevars, callback.__closure__)).get("self")
        try:
            o = cell.cell_contents if cell is not None else None
        except ValueError:              # the cell is empty
            o = None
    return o if isinstance(o, QObject) else None


def _while_alive(callback):
    """``callback``, skipped when its window was closed and deleted before the job ended."""
    owner = _owner(callback)

    def call(value):
        if owner is None or shiboken6.isValid(owner):
            callback(value)
    return call


def run_async(fn, on_done, on_error):
    """Run ``fn`` in the global thread pool; callbacks run in the GUI thread, unless their window is gone."""
    job = _Job(fn)
    job.signals.done.connect(_while_alive(on_done))
    job.signals.failed.connect(_while_alive(on_error))
    _JOBS.append(job)
    job.signals.done.connect(lambda *_: _JOBS.remove(job) if job in _JOBS else None)
    job.signals.failed.connect(lambda *_: _JOBS.remove(job) if job in _JOBS else None)
    QThreadPool.globalInstance().start(job)
    return job


# ============================================================================ small helpers
def hline():
    f = QFrame()
    f.setFrameShape(QFrame.HLine)
    f.setObjectName("Muted")
    return f


def muted(text):
    l = QLabel(text)
    l.setObjectName("Muted")
    l.setWordWrap(True)
    return l


class Collapsible(QWidget):
    def __init__(self, title: str, content: QWidget, expanded=False, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.btn = QToolButton(self)
        self.btn.setText(title)
        self.btn.setCheckable(True)
        self.btn.setChecked(expanded)
        self.btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.btn.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.btn.setStyleSheet("QToolButton { border: none; font-weight: 600; }")
        self.content = content
        content.setVisible(expanded)
        self.btn.toggled.connect(self._toggle)
        lay.addWidget(self.btn)
        lay.addWidget(content)

    def _toggle(self, on):
        self.btn.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self.content.setVisible(on)


# ============================================================================ number box
class NumberBox(QLineEdit):
    """Float entry that accepts blank (None) when optional; emits valueChanged(float|None)."""

    valueChanged = Signal(object)

    def __init__(self, value=None, optional=False, minimum=None, maximum=None, parent=None):
        super().__init__(parent)
        self.optional = optional
        self.minimum = minimum
        self.maximum = maximum
        self.setValue(value)
        self.editingFinished.connect(self._emit)
        self.setMinimumWidth(110)

    def setValue(self, v):
        if v is None:
            self.setText("")
        else:
            self.setText(f"{float(v):.8g}")

    def value(self):
        t = self.text().strip().replace(",", ".")
        if t == "":
            if self.optional:
                return None
            raise ValueError("a value is required")
        v = float(t)
        if not math.isfinite(v):
            raise ValueError("value must be finite")
        if self.minimum is not None and v < self.minimum:
            raise ValueError(f"value must be >= {self.minimum:g}")
        if self.maximum is not None and v > self.maximum:
            raise ValueError(f"value must be <= {self.maximum:g}")
        return v

    def _emit(self):
        try:
            self.valueChanged.emit(self.value())
            self.setStyleSheet("")
        except ValueError:
            self.setStyleSheet("border-color: #DC2626;")


# ============================================================================ kernel editor
class KernelEditor(QWidget):
    changed = Signal()

    def __init__(self, kernel, max_size=11, resizable=False, parent=None):
        super().__init__(parent)
        self.max_size = max_size
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        if resizable:
            row = QHBoxLayout()
            self.rows = QSpinBox(); self.rows.setRange(1, max_size)
            self.cols = QSpinBox(); self.cols.setRange(1, max_size)
            k = np.asarray(kernel)
            self.rows.setValue(k.shape[0]); self.cols.setValue(k.shape[1])
            row.addWidget(QLabel("Rows:")); row.addWidget(self.rows)
            row.addWidget(QLabel("Cols:")); row.addWidget(self.cols)
            row.addStretch(1)
            self.rows.valueChanged.connect(self._resize)
            self.cols.valueChanged.connect(self._resize)
            self.lay.addLayout(row)
        self.gridw = QWidget()
        self.grid = QGridLayout(self.gridw)
        self.grid.setSpacing(3)
        self.lay.addWidget(self.gridw)
        self.edits: List[List[QLineEdit]] = []
        self.set_kernel(kernel)

    def set_kernel(self, kernel):
        k = np.atleast_2d(np.asarray(kernel, dtype=float))
        for row in self.edits:
            for e in row:
                e.deleteLater()
        self.edits = []
        for i in range(k.shape[0]):
            row = []
            for j in range(k.shape[1]):
                e = QLineEdit(f"{k[i, j]:g}")
                e.setAlignment(Qt.AlignCenter)
                e.setFixedWidth(52)
                e.editingFinished.connect(lambda *_: self.changed.emit())
                self.grid.addWidget(e, i, j)
                row.append(e)
            self.edits.append(row)

    def _resize(self):
        old = self.kernel()
        r, c = self.rows.value(), self.cols.value()
        new = np.zeros((r, c))
        rr, cc = min(r, old.shape[0]), min(c, old.shape[1])
        new[:rr, :cc] = old[:rr, :cc]
        self.set_kernel(new)
        self.changed.emit()

    def kernel(self) -> np.ndarray:
        vals = []
        for row in self.edits:
            r = []
            for e in row:
                try:
                    r.append(float(e.text().replace(",", ".")))
                except ValueError:
                    r.append(0.0)
            vals.append(r)
        return np.array(vals, dtype=float)


# ============================================================================ parameter form
class ParamForm(QWidget):
    """Builds input widgets for a list of :class:`Param`; emits ``changed`` on edits."""

    changed = Signal()

    def __init__(self, params: List[Param], values: dict, parent=None, nyquist: Optional[float] = None,
                 grid_choices: Optional[List[str]] = None):
        super().__init__(parent)
        self.params = params
        self.widgets: Dict[str, QWidget] = {}
        form = QFormLayout(self)
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        for p in params:
            v = values.get(p.name, p.default)
            w = self._make(p, v, nyquist, grid_choices)
            self.widgets[p.name] = w
            if p.kind == "bool":
                form.addRow("", w)
            elif p.kind == "kernel":
                form.addRow(QLabel(p.label + ":"))
                form.addRow(w)
            else:
                lab = QLabel(p.label + ":")
                lab.setWordWrap(True)
                if p.help:
                    lab.setToolTip(p.help)
                    w.setToolTip(p.help)
                form.addRow(lab, w)

    def _make(self, p: Param, v, nyquist, grid_choices):
        if p.kind == "bool":
            w = QCheckBox(p.label)
            w.setChecked(bool(v))
            w.toggled.connect(lambda *_: self.changed.emit())
            return w
        if p.kind == "choice":
            w = QComboBox()
            w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            w.setMinimumContentsLength(12)
            for c in p.choices or []:
                val, lab = (c if isinstance(c, tuple) else (c, str(c)))
                w.addItem(str(lab), val)
            idx = max(0, w.findData(v))
            w.setCurrentIndex(idx)
            w.currentIndexChanged.connect(lambda *_: self.changed.emit())
            return w
        if p.kind == "int" and not p.optional:
            w = QSpinBox()
            w.setRange(int(p.minimum if p.minimum is not None else -10 ** 9),
                       int(p.maximum if p.maximum is not None else 10 ** 9))
            w.setValue(int(v if v is not None else 0))
            w.valueChanged.connect(lambda *_: self.changed.emit())
            return w
        if p.kind == "kernel":
            w = KernelEditor(v, max_size=int(p.maximum or 3), resizable=bool(p.maximum and p.maximum > 3))
            w.changed.connect(lambda *_: self.changed.emit())
            return w
        if p.kind == "text":
            w = QLineEdit("" if v is None else str(v))
            w.editingFinished.connect(lambda *_: self.changed.emit())
            return w
        # float-like
        box = NumberBox(v, p.optional, p.minimum, p.maximum)
        box.valueChanged.connect(lambda _v: self.changed.emit())
        if p.kind == "freq" and nyquist:
            wrap = QWidget()
            h = QHBoxLayout(wrap)
            h.setContentsMargins(0, 0, 0, 0)
            h.addWidget(box, 1)
            unit = QLabel(f"c/unit  (Nyq. {nyquist:.3g})")
            unit.setObjectName("Muted")
            h.addWidget(unit)
            wrap.box = box
            return wrap
        return box

    def values(self) -> dict:
        out = {}
        for p in self.params:
            w = self.widgets[p.name]
            if p.kind == "bool":
                out[p.name] = w.isChecked()
            elif p.kind == "choice":
                out[p.name] = w.currentData()
            elif p.kind == "int" and not p.optional:
                out[p.name] = w.value()
            elif p.kind == "kernel":
                out[p.name] = w.kernel().tolist()
            elif p.kind == "text":
                out[p.name] = w.text()
            else:
                box = getattr(w, "box", w)
                val = box.value()
                if p.kind == "int" and val is not None:
                    val = int(round(val))
                out[p.name] = val
        return out

    def set_value(self, name, value):
        w = self.widgets.get(name)
        if w is None:
            return
        box = getattr(w, "box", w)
        if isinstance(box, NumberBox):
            box.setValue(value)
        elif isinstance(box, QSpinBox):
            box.setValue(int(value))
        elif isinstance(box, QCheckBox):
            box.setChecked(bool(value))
        elif isinstance(box, QComboBox):
            i = box.findData(value)
            if i >= 0:
                box.setCurrentIndex(i)
        elif isinstance(box, QLineEdit):
            box.setText("" if value is None else str(value))


# ============================================================================ grid selector
class GridSelector(QWidget):
    """Combo of project grids plus a browse button for any grid file."""

    gridChanged = Signal(str)

    def __init__(self, state, current: Optional[str] = None, parent=None):
        super().__init__(parent)
        self.state = state
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        self.combo = QComboBox()
        self.combo.setMinimumWidth(220)
        h.addWidget(self.combo, 1)
        b = QPushButton("Browse...")
        b.clicked.connect(self.browse)
        h.addWidget(b)
        self.refresh(current)
        self.combo.currentIndexChanged.connect(lambda _i: self.gridChanged.emit(self.path() or ""))

    def refresh(self, current=None):
        self.combo.blockSignals(True)
        self.combo.clear()
        for p in self.state.grid_paths():
            self.combo.addItem(os.path.basename(p), p)
        if current:
            i = self.combo.findData(os.path.abspath(current))
            if i < 0:
                self.combo.addItem(os.path.basename(current), os.path.abspath(current))
                i = self.combo.count() - 1
            self.combo.setCurrentIndex(i)
        self.combo.blockSignals(False)

    def browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select a Grid File", self.state.folder,
                                              "Grid files (*.grd *.npz *.dat *.xyz *.txt);;All files (*)")
        if path:
            self.refresh(path)
            self.gridChanged.emit(os.path.abspath(path))

    def path(self) -> Optional[str]:
        return self.combo.currentData()


def debounce(parent, ms, fn):
    t = QTimer(parent)
    t.setSingleShot(True)
    t.setInterval(ms)
    t.timeout.connect(fn)
    return t
