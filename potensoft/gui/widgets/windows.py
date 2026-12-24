"""Window behaviour shared by every PotensoftPy window.

* Dialog windows get minimise and maximise buttons and a size grip, so any tool window can be
  maximised (Qt dialogs have only a close button by default on Windows).
* A window larger than the screen it opens on is shrunk to fit the available area (taskbar
  excluded) and centred on it, so nothing opens partly off screen on a small or scaled display.
* Its contents are made to fit (:mod:`potensoft.gui.widgets.fit`): long drop-down lists shrink with
  their panel, long check box labels wrap, the settings side of a settings and preview window gets
  the width its contents need, and a scroll area gets a horizontal scroll bar rather than a cut.

Both are applied once per window by an application wide event filter, to windows whose class
belongs to PotensoftPy; message boxes and file dialogs keep their usual look.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QApplication, QDialog, QMainWindow, QWidget

_FLAGS_DONE = "_pspy_window_buttons"
_SIZE_DONE = "_pspy_window_fitted"


def _ours(w: QWidget) -> bool:
    return type(w).__module__.startswith("potensoft")


def add_window_buttons(w: QDialog):
    """Minimise, maximise and close buttons on a dialog window (call before it is first shown)."""
    w.setWindowFlags(w.windowFlags() | Qt.WindowMinMaxButtonsHint | Qt.WindowCloseButtonHint)
    w.setSizeGripEnabled(True)


def fit_to_screen(w: QWidget, width_share: float = 0.96, height_share: float = 0.92):
    """Shrink a window that is larger than its screen's available area and centre it there."""
    scr = w.screen() or QApplication.primaryScreen()
    if scr is None:
        return False
    avail = scr.availableGeometry()
    max_w, max_h = int(avail.width() * width_share), int(avail.height() * height_share)
    # QWidget's own methods: some dialogs keep widgets in attributes called width or height
    width, height = QWidget.width(w), QWidget.height(w)
    if width <= max_w and height <= max_h:
        return False
    mw, mh = w.minimumWidth(), w.minimumHeight()
    if mw > max_w or mh > max_h:
        w.setMinimumSize(min(mw, max_w), min(mh, max_h))
    QWidget.resize(w, min(width, max_w), min(height, max_h))
    geo = QWidget.frameGeometry(w)
    geo.moveCenter(avail.center())
    QWidget.move(w, geo.topLeft())
    return True


class WindowFitter(QObject):
    """Application event filter applying :func:`add_window_buttons` and :func:`fit_to_screen`."""

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t == QEvent.Polish and isinstance(obj, QDialog) and obj.isWindow() and _ours(obj) \
                and not obj.property(_FLAGS_DONE):
            obj.setProperty(_FLAGS_DONE, True)
            add_window_buttons(obj)
        elif t == QEvent.Show and isinstance(obj, (QDialog, QMainWindow)) and obj.isWindow() and _ours(obj) \
                and not obj.property(_SIZE_DONE):
            obj.setProperty(_SIZE_DONE, True)
            try:
                from .fit import fit_contents
                fit_contents(obj)          # long lists shrink, long labels wrap, no cut panels
            except Exception:              # never break a window over its layout
                pass
            fit_to_screen(obj)
            try:                           # after the final size: earlier sizes are rescaled by Qt
                from .fit import fit_splitters
                fit_splitters(obj)
            except Exception:
                pass
        return False


_FITTER = None


def install_window_fitter(app=None):
    """Install the filter once on the application."""
    global _FITTER
    app = app or QApplication.instance()
    if app is None or _FITTER is not None:
        return _FITTER
    _FITTER = WindowFitter(app)
    app.installEventFilter(_FITTER)
    return _FITTER
