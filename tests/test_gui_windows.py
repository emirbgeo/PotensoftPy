"""Every PotensoftPy dialog window gets minimise and maximise buttons and fits the screen."""
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

import traceback  # noqa: E402

from PySide6.QtCore import QEvent, QObject, Qt, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from potensoft.gui.widgets.windows import fit_to_screen, install_window_fitter  # noqa: E402


@pytest.fixture
def fitter(qtbot):
    return install_window_fitter(QApplication.instance())


class _ResizeLog(QObject):
    """Records every resize of a window with the Python call stack that caused it."""

    def __init__(self):
        super().__init__()
        self.log = []

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Resize:
            stack = "".join(traceback.format_stack(limit=12)[:-1])
            self.log.append(f"{ev.oldSize().width()}x{ev.oldSize().height()} -> "
                            f"{ev.size().width()}x{ev.size().height()}\n{stack}")
        return False


def test_modal_dialog_keeps_working_and_gets_buttons(fitter, qtbot):
    from potensoft.gui.model2d.dialogs import CellDialog
    d = CellDialog(0.1, -1.0, 1.0, False)
    spy = _ResizeLog()
    d.installEventFilter(spy)
    # at least the dialog's own minimum (fonts and the theme decide it: 484 px with the theme on
    # the Windows build machine), so that Qt keeps the size and only the fitter could change it
    hint = d.minimumSizeHint()
    want = (max(480, hint.width() + 20), max(260, hint.height() + 20))
    d.resize(*want)
    QTimer.singleShot(150, d.accept)
    assert d.exec() == 1
    assert d.windowFlags() & Qt.WindowMaximizeButtonHint
    assert d.windowFlags() & Qt.WindowMinimizeButtonHint
    info = (f"minimumSizeHint {d.minimumSizeHint().width()}x{d.minimumSizeHint().height()}, "
            f"minimumSize {d.minimumWidth()}x{d.minimumHeight()}, screen "
            f"{d.screen().availableGeometry().width()}x{d.screen().availableGeometry().height()}, "
            f"style {d.style().name()}\n" + "\n".join(spy.log))
    assert (d.width(), d.height()) == want, info


def test_tool_windows_get_buttons_and_fit(fitter, qtbot):
    from potensoft.gui.model3d.window import Model3DWindow
    from potensoft.gui.model2d.dialogs import IterationsDialog
    it = IterationsDialog([dict(iteration=1, rms=1.0, chi=1.0, lam=1.0, dc=0.0)], "mGal")
    it.show()
    qtbot.wait(20)
    assert it.windowFlags() & Qt.WindowMaximizeButtonHint
    w = Model3DWindow()
    w.resize(5000, 4000)
    w.show()
    qtbot.wait(20)
    avail = w.screen().availableGeometry()
    assert w.width() <= avail.width() and w.height() <= avail.height()
    w.close()
    it.close()


def test_message_boxes_are_left_alone(fitter, qtbot):
    m = QMessageBox()
    m.setText("x")
    m.show()
    qtbot.wait(20)
    assert not (m.windowFlags() & Qt.WindowMaximizeButtonHint)
    m.close()


def test_fit_to_screen_small_window_unchanged(qtbot):
    from PySide6.QtWidgets import QDialog
    d = QDialog()
    d.resize(300, 200)
    assert fit_to_screen(d) is False and d.width() == 300
