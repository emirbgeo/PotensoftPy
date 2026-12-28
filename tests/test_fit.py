"""Menus that wrap instead of hiding, and windows whose contents are never cut."""
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel,
                               QScrollArea, QSplitter, QToolButton, QVBoxLayout, QWidget)

from potensoft.gui.widgets import fit as F

LONG = "Thin plate spline (recommended: smallest error of the second derivatives)"


@pytest.fixture
def win(qtbot):
    from potensoft.gui.main_window import MainWindow
    w = MainWindow()
    qtbot.addWidget(w)
    w.resize(1500, 900)
    w.show()
    qtbot.waitExposed(w)
    yield w
    w.state.dirty = False


def _settle(qtbot, ms=50):
    qtbot.wait(ms)


def test_every_menu_is_on_the_bar_at_any_width(win, qtbot):
    bar = win._wrap_menubar
    titles = [a.text() for a in win.menuBar().actions() if a.menu()]
    assert [b.text() for b in bar.buttons()] == titles and len(titles) >= 15
    # the layout itself, independent of the fonts and the screen of the machine
    lay = bar._layout
    one_row = lay.sizeHint().width()
    assert lay.rows(one_row + 10) == 1, one_row
    assert lay.rows(one_row // 2) >= 2 and lay.rows(one_row // 4) > lay.rows(one_row // 2)
    assert lay.heightForWidth(one_row // 4) > lay.heightForWidth(one_row + 10)
    # the real window: whatever width the screen allows, every title is inside the bar
    for width in (one_row + 40, 1000, 700):
        win.resize(width, 700)
        _settle(qtbot)
        assert bar.height() >= lay.heightForWidth(bar.width()) - 1, (width, bar.width())
        for b in bar.buttons():
            g = b.geometry()
            assert b.isVisible() and g.right() <= bar.width() and g.bottom() <= bar.height(), (width, b.text())
    assert win.menuBar().isHidden()                               # the model is not shown


def test_menu_shortcuts_still_work_from_the_window(win):
    keys = {a.shortcut().toString() for a in win.actions()}
    for k in ("Ctrl+N", "Ctrl+S", "Ctrl+K", "F1"):
        assert k in keys


def test_menu_bar_follows_a_rebuild(win, qtbot):
    n = len(win._wrap_menubar.buttons())
    win.set_theme("dark")
    win.set_theme("light")
    _settle(qtbot)
    assert len([b for b in win._wrap_menubar.buttons() if b.isVisible()]) == n


def test_hover_and_arrow_keys_switch_menus(win, qtbot):
    bar = win._wrap_menubar
    b = bar.buttons()
    seen = []

    def step1():
        seen.append(bar._open[0].text() if bar._open else None)
        menu = bar._open[1]
        target = b[3]
        gp = target.mapToGlobal(target.rect().center())
        ev = QMouseEvent(QEvent.MouseMove, QPointF(menu.mapFromGlobal(gp)), QPointF(gp), Qt.NoButton,
                         Qt.NoButton, Qt.NoModifier)
        QApplication.sendEvent(menu, ev)
        QTimer.singleShot(150, step2)

    def step2():
        seen.append(bar._open[0].text() if bar._open else None)
        qtbot.keyClick(bar._open[1], Qt.Key_Right)
        QTimer.singleShot(150, step3)

    def step3():
        seen.append(bar._open[0].text() if bar._open else None)
        bar._open[1].hide()

    QTimer.singleShot(150, step1)
    b[0].showMenu()
    qtbot.waitUntil(lambda: len(seen) == 3 and bar._open is None, timeout=5000)
    assert seen == [b[0].text(), b[3].text(), b[4].text()]


def test_an_open_menu_covers_the_titles_below_it(win, qtbot, monkeypatch):
    """In a narrow window the titles stand on several rows and an open menu lies over the lower ones: moving
    down in the menu must choose its items, not open the menu whose title is underneath."""
    bar = win._wrap_menubar
    jumps = []
    monkeypatch.setattr(bar, "_switch_to", lambda b: jumps.append(b.text()))

    def move(menu, gp):
        p = QPointF(menu.mapFromGlobal(gp))
        QApplication.sendEvent(menu, QMouseEvent(QEvent.MouseMove, p, QPointF(gp), Qt.NoButton, Qt.NoButton,
                                                 Qt.NoModifier))

    covered = free = 0
    for width in (420, 700, 1000):
        win.resize(width, 700)
        _settle(qtbot)
        for b in bar.buttons():
            menu = b.menu()
            menu.popup(b.mapToGlobal(QPoint(0, b.height())))
            for t in bar.buttons():
                gp = t.mapToGlobal(t.rect().center())
                over = menu.rect().contains(menu.mapFromGlobal(gp))
                jumps.clear()
                move(menu, gp)
                if over:
                    covered += 1
                    assert jumps == [], (width, b.text(), t.text())
                elif t is not b:
                    free += 1
                    assert jumps == [t.text()], (width, b.text(), t.text())
            menu.hide()
    assert covered and free, (covered, free)


def test_long_combo_shrinks_but_lists_the_full_text(qtbot):
    w = QWidget()
    qtbot.addWidget(w)
    cb = QComboBox(w)
    cb.addItems([LONG, "Linear"])
    before = cb.minimumSizeHint().width()
    F.fit_combo(cb)
    assert cb.minimumSizeHint().width() < before / 2
    cap = int(0.9 * cb.screen().availableGeometry().width())          # never wider than the screen
    assert cb.view().minimumWidth() >= min(cb.fontMetrics().horizontalAdvance(LONG), cap)
    assert cb.toolTip() == LONG
    short = QComboBox(w)
    short.addItems(["m", "km"])
    F.fit_combo(short)
    assert short.sizeAdjustPolicy() == QComboBox.AdjustToContentsOnFirstShow     # left alone


def test_long_check_box_label_wraps():
    app = QApplication.instance()
    cb = QCheckBox("Line names from station names when there is no line column (L3-P12 is line L3)")
    F.wrap_button_text(cb, 250)
    assert "\n" in cb.text() and cb.toolTip().startswith("Line names")
    assert cb.sizeHint().width() < 300
    assert app is not None


class _Wide(QDialog):
    """A settings panel with long lists and labels beside a preview, as most tools have."""

    def __init__(self):
        super().__init__()
        self.resize(5000, 3000)                       # larger than any screen
        root = QHBoxLayout(self)
        sp = QSplitter(Qt.Horizontal)
        root.addWidget(sp)
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        v = QVBoxLayout(inner)
        f = QFormLayout()
        for k in range(4):
            c = QComboBox()
            c.addItems([LONG + f" {k}", "short"])
            f.addRow(f"Choice {k}:", c)
        v.addLayout(f)
        v.addWidget(QCheckBox("Save every map (otherwise divergence, max shear, style, SH azimuth, curvatures)"))
        sa.setWidget(inner)
        sp.addWidget(sa)
        sp.addWidget(QLabel("preview"))
        sp.setSizes([200, 4800])
        self.sa, self.sp = sa, sp


def test_dialog_fits_the_screen_and_its_panel_is_never_cut(qtbot, monkeypatch):
    from potensoft.gui.widgets.windows import fit_to_screen
    d = _Wide()
    qtbot.addWidget(d)
    F.fit_contents(d)          # what the window fitter does for PotensoftPy windows on first show
    F.fit_splitters(d)
    fit_to_screen(d)
    d.show()
    qtbot.waitExposed(d)
    qtbot.wait(100)
    avail = d.screen().availableGeometry()
    g = d.frameGeometry()
    assert g.width() <= avail.width() and g.height() <= avail.height()
    assert avail.contains(g.topLeft()) and avail.contains(g.bottomRight())
    content = d.sa.widget()
    assert content.minimumSizeHint().width() <= d.sa.viewport().width() or \
        d.sa.horizontalScrollBarPolicy() != Qt.ScrollBarAlwaysOff
    assert d.sp.sizes()[0] > 200                      # the settings side was widened
    # the redraw that new sizes cause may finish and delete the fitter while it is still at work
    import shiboken6
    fitter = F._SplitterFitter(d.sp)
    monkeypatch.setattr(F, "_fit_splitter", lambda sp: shiboken6.delete(fitter))
    assert fitter._try() and not fitter._try()


def test_flow_layout_rows():
    w = QWidget()
    lay = F.FlowLayout(w, margin=0, hspacing=0)
    for k in range(10):
        b = QToolButton()
        b.setFixedSize(100, 20)
        lay.addWidget(b)
    assert lay.rows(1000) == 1 and lay.rows(500) == 2 and lay.rows(250) == 5
    assert lay.heightForWidth(500) == 40


def test_fitting_only_narrows_never_widens(qtbot):
    """A dialog without long lists or labels is not touched at all."""
    d = QDialog()
    qtbot.addWidget(d)
    form = QFormLayout(d)
    box = QCheckBox("Fixed")
    form.addRow(box, QLabel("value"))
    d.resize(480, 260)
    before = d.minimumSizeHint()
    F.fit_contents(d)
    assert d.minimumSizeHint().width() <= before.width()
    assert box.text() == "Fixed"
    assert not [n for n in box.dynamicPropertyNames() if bytes(n).startswith(b"pspy")]
    empty = QComboBox(d)
    hint = empty.minimumSizeHint().width()
    F.fit_combo(empty)
    assert empty.minimumSizeHint().width() == hint                   # empty lists are left alone


def test_geoid_stress_panel_fits(win, qtbot):
    d = win.run_op("geoid_stress")
    qtbot.waitExposed(d)
    qtbot.wait(100)
    assert d.property("_pspy_window_fitted")                         # the window fitter ran
    sa = d.findChild(QScrollArea)
    assert sa.widget().minimumSizeHint().width() <= sa.viewport().width() + 1 or \
        sa.horizontalScrollBarPolicy() != Qt.ScrollBarAlwaysOff
    d.close()


def test_modelling_windows_wrap_their_menus(win, qtbot):
    from PySide6.QtWidgets import QMainWindow
    before = set(QApplication.topLevelWidgets())
    win.run_op("model2d")
    qtbot.wait(50)
    new = [t for t in QApplication.topLevelWidgets() if t not in before and isinstance(t, QMainWindow)]
    assert new and hasattr(new[0], "_wrap_menubar") and new[0]._wrap_menubar.buttons()
    for t in new:
        t.close()
