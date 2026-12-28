"""Keep every window usable at any size.

* :class:`WrapMenuBar` shows the menus of a window on as many rows as the width needs. Qt's own
  menu bar cannot wrap: menus that do not fit hide behind a small "»" button at its right end.
* :func:`fit_contents` and :func:`fit_splitters`, applied by the window fitter of
  :mod:`potensoft.gui.widgets.windows` to every PotensoftPy window on its first show:
  - long drop-down lists shrink (the full text stays in the open list and the tool tip), so a
    settings panel is never wider than its window; long check box labels wrap;
  - a scroll area without a horizontal scroll bar gets one, as a last resort;
  - a settings panel next to a preview gets the width its contents need.
  They only ever make contents narrower, never a window wider.
"""
from __future__ import annotations

import re

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QSize, Qt, QTimer
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QLayout, QMainWindow, QMenu, QMenuBar,
                               QRadioButton, QScrollArea, QSizePolicy, QSplitter, QStyle, QToolButton, QWidget)

COMBO_PROPERTY = "pspyFitCombo"
_WATCHED = set()            # ids of list models watched for long entries
MIN_COMBO_CHARS = 14


# ============================================================================ flow layout
class FlowLayout(QLayout):
    """Items left to right, wrapping to a new row when the width runs out (height follows width)."""

    def __init__(self, parent=None, margin=0, hspacing=2, vspacing=0):
        super().__init__(parent)
        self._items = []
        self._h, self._v = hspacing, vspacing
        self.setContentsMargins(margin, margin, margin, margin)

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientations(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._do_layout(QRect(0, 0, width, 0), True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._do_layout(rect, False)

    def sizeHint(self):
        """One row with every item."""
        w = sum(it.sizeHint().width() + self._h for it in self._items if not it.isEmpty())
        h = max((it.sizeHint().height() for it in self._items if not it.isEmpty()), default=0)
        m = self.contentsMargins()
        return QSize(w + m.left() + m.right(), h + m.top() + m.bottom())

    def minimumSize(self):
        size = QSize()
        for it in self._items:
            if not it.isEmpty():
                size = size.expandedTo(it.minimumSize())
        m = self.contentsMargins()
        return size + QSize(m.left() + m.right(), m.top() + m.bottom())

    def rows(self, width):
        """Number of rows at ``width`` (for tests)."""
        return len(self._row_tops(QRect(0, 0, width, 0)))

    def _row_tops(self, rect):
        tops = set()
        self._do_layout(rect, True, tops)
        return tops

    def _do_layout(self, rect, test, tops=None):
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, line = r.x(), r.y(), 0
        for it in self._items:
            if it.isEmpty():
                continue
            sh = it.sizeHint()
            nx = x + sh.width()
            if nx > r.right() + 1 and line > 0:
                x = r.x()
                y += line + self._v
                nx = x + sh.width()
                line = 0
            if tops is not None:
                tops.add(y)
            if not test:
                it.setGeometry(QRect(QPoint(x, y), sh))
            x = nx + self._h
            line = max(line, sh.height())
        return y + line - rect.y() + m.bottom()


# ============================================================================ wrapping menu bar
class _MenuButton(QToolButton):
    """A menu title: as wide as its text plus the padding of a menu bar item (QToolButton itself
    reserves room for a drop-down arrow that a menu title does not have)."""

    PAD = 8

    def sizeHint(self):
        sh = super().sizeHint()
        text = re.sub(r"&(.)", r"\1", self.text())
        return QSize(self.fontMetrics().horizontalAdvance(text) + 2 * self.PAD + 2, sh.height())

    def minimumSizeHint(self):
        return self.sizeHint()


class WrapMenuBar(QWidget):
    """The top level menus of ``menubar`` as buttons that wrap onto further rows.

    The QMenuBar stays the model (code and tests add menus to it as before) but is not shown.
    Hovering another title while a menu is open switches to it (unless the open menu covers that
    title), and Left / Right move between menus, as in a menu bar; Alt + the underlined letter opens a menu.
    """

    def __init__(self, window: QMainWindow, menubar: QMenuBar):
        super().__init__(window)
        self.setObjectName("WrapMenuBar")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        self._window = window
        self._menubar = menubar
        self._buttons = []
        self._open = None            # (button, menu) while a menu is shown
        self._switching = False
        self._layout = FlowLayout(self, margin=2, hspacing=0, vspacing=0)
        self.rebuild()

    # The main window layout does not ask a menu widget for its height for a width, so the
    # bar sets its own height whenever its width changes.
    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._fit_height(ev.size().width())

    def _fit_height(self, width=None):
        width = self.width() if width is None else width
        if width <= 0:
            return
        h = self._layout.heightForWidth(width)
        if h > 0 and h != self.height():
            self.setFixedHeight(h)

    def sizeHint(self):
        return self._layout.sizeHint()

    def minimumSizeHint(self):
        return QSize(self._layout.minimumSize().width(), self._layout.sizeHint().height())

    # ----------------------------------------------------------------- building
    def rebuild(self):
        for b in self._buttons:
            self._layout.removeWidget(b)
            b.hide()                      # deleteLater runs later; it must not be drawn meanwhile
            b.setMenu(None)
            b.deleteLater()
        self._buttons = []
        for act in self._menubar.actions():
            menu = act.menu()
            if menu is None:
                continue
            b = _MenuButton(self)
            b.setObjectName("MenuBarButton")
            b.setText(act.text())
            b.setMenu(menu)
            b.setPopupMode(QToolButton.InstantPopup)
            b.setToolButtonStyle(Qt.ToolButtonTextOnly)
            b.setFocusPolicy(Qt.NoFocus)
            b.setVisible(act.isVisible())
            b.setEnabled(act.isEnabled())
            act.changed.connect(lambda a=act, btn=b: self._sync(a, btn))
            menu.aboutToShow.connect(lambda btn=b, m=menu: self._shown(btn, m))
            menu.aboutToHide.connect(lambda m=menu: self._hidden(m))
            menu.installEventFilter(self)
            self._layout.addWidget(b)
            self._buttons.append(b)
        self._register_shortcuts()
        self.updateGeometry()
        self._fit_height()

    def _sync(self, act, btn):
        try:
            btn.setText(act.text())
            btn.setVisible(act.isVisible())
            btn.setEnabled(act.isEnabled())
        except RuntimeError:          # button already deleted by a rebuild
            pass

    def _register_shortcuts(self):
        """Menu shortcuts (Ctrl+S, F1, ...) need their actions on a visible widget of the window."""
        have = set(self._window.actions())

        def walk(menu):
            for a in menu.actions():
                if a.menu() is not None:
                    walk(a.menu())
                elif not a.shortcut().isEmpty() and a not in have:
                    self._window.addAction(a)
                    have.add(a)
        for act in self._menubar.actions():
            if act.menu() is not None:
                walk(act.menu())

    def buttons(self):
        return list(self._buttons)

    # ----------------------------------------------------------------- menu switching
    def _shown(self, btn, menu):
        self._open = (btn, menu)
        btn.setProperty("open", True)
        btn.style().unpolish(btn)
        btn.style().polish(btn)

    def _hidden(self, menu):
        if self._open and self._open[1] is menu:
            btn = self._open[0]
            self._open = None
            try:
                btn.setProperty("open", False)
                btn.style().unpolish(btn)
                btn.style().polish(btn)
            except RuntimeError:
                pass

    def _visible_buttons(self):
        return [b for b in self._buttons if b.isVisible() and b.isEnabled()]

    def _switch_to(self, btn):
        if self._open is None or btn is self._open[0]:
            return
        menu = self._open[1]
        menu.hide()
        QTimer.singleShot(0, btn.showMenu)

    @staticmethod
    def _over_menu(menu, global_pos):
        """Is the pointer on this open menu, or on a submenu open from it?"""
        while menu is not None and menu.isVisible():
            if menu.rect().contains(menu.mapFromGlobal(global_pos)):
                return True
            act = menu.activeAction()
            menu = act.menu() if act is not None else None
        return False

    def button_at(self, global_pos):
        for b in self._visible_buttons():
            if b.rect().contains(b.mapFromGlobal(global_pos)):
                return b
        return None

    def eventFilter(self, obj, ev):
        if self._open is None or obj is not self._open[1]:
            return False
        t = ev.type()
        if t == QEvent.MouseMove:
            pos = ev.globalPosition().toPoint()
            # With the titles on several rows an open menu lies over the titles below it: there the
            # pointer is choosing an item, not another menu.
            b = None if self._over_menu(obj, pos) else self.button_at(pos)
            if b is not None and b is not self._open[0]:
                self._switch_to(b)
                return True
        elif t == QEvent.KeyPress and ev.key() in (Qt.Key_Left, Qt.Key_Right):
            act = obj.activeAction()
            if ev.key() == Qt.Key_Right and act is not None and act.menu() is not None:
                return False                       # opens the submenu as usual
            vis = self._visible_buttons()
            if self._open[0] in vis and len(vis) > 1:
                i = vis.index(self._open[0])
                j = (i + (1 if ev.key() == Qt.Key_Right else -1)) % len(vis)
                self._switch_to(vis[j])
                return True
        return False


class WrappingMenus:
    """Mixin for QMainWindow subclasses: menus are built on a hidden QMenuBar (``menuBar()``)
    and shown by a :class:`WrapMenuBar`. Call :meth:`_refresh_menu_bar` after (re)building menus."""

    def menuBar(self):                     # noqa: N802 (Qt name)
        mb = getattr(self, "_model_menubar", None)
        if mb is None:
            mb = QMenuBar(self)
            mb.hide()
            self._model_menubar = mb
        return mb

    def _refresh_menu_bar(self):
        bar = getattr(self, "_wrap_menubar", None)
        if bar is None:
            bar = WrapMenuBar(self, self.menuBar())
            self._wrap_menubar = bar
            self.setMenuWidget(bar)
        else:
            bar.rebuild()
        return bar


# ============================================================================ windows that fit
def _popup_width(cb: QComboBox):
    fm = cb.fontMetrics()
    w = max((fm.horizontalAdvance(cb.itemText(i)) for i in range(cb.count())), default=0)
    if w:
        scr = cb.screen().availableGeometry().width() if cb.screen() else 1600
        cb.view().setMinimumWidth(min(w + 56, int(0.9 * scr)))


def fit_combo(cb: QComboBox, min_chars: int = MIN_COMBO_CHARS):
    """Let a drop-down list with long entries shrink with its panel; its list still opens wide
    enough for the full text, and the tool tip shows the current entry.

    Short or still empty lists keep their size (fitting them could only widen them); they are
    watched, and shrunk once long entries arrive (lists filled after a file is opened)."""
    if cb.property(COMBO_PROPERTY):
        return
    longest = max((len(cb.itemText(i)) for i in range(cb.count())), default=0)
    if longest <= min_chars + 6:
        # watched without touching the widget itself: one connection per list model
        model = cb.model()
        if id(model) not in _WATCHED:
            _WATCHED.add(id(model))
            model.rowsInserted.connect(lambda *a, c=cb, n=min_chars: _late_fit(c, n))
            model.destroyed.connect(lambda *a, k=id(model): _WATCHED.discard(k))
        return
    cb.setProperty(COMBO_PROPERTY, True)
    if cb.sizeAdjustPolicy() in (QComboBox.AdjustToContents, QComboBox.AdjustToContentsOnFirstShow):
        cb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    if cb.minimumContentsLength() == 0 or cb.minimumContentsLength() > min_chars:
        cb.setMinimumContentsLength(min_chars)
    sp = cb.sizePolicy()
    if sp.horizontalPolicy() in (QSizePolicy.Preferred, QSizePolicy.Minimum):
        sp.setHorizontalPolicy(QSizePolicy.Expanding)
        cb.setSizePolicy(sp)
    # QComboBox caches its minimum size hint and changing the policy does not clear it;
    # a style change event does.
    QApplication.sendEvent(cb, QEvent(QEvent.StyleChange))
    cb.updateGeometry()
    _popup_width(cb)
    model = cb.model()
    model.rowsInserted.connect(lambda *a, c=cb: _popup_width(c))
    model.modelReset.connect(lambda c=cb: _popup_width(c))
    if not cb.toolTip():
        def tip(text, c=cb):
            c.setToolTip(text if len(text) > min_chars else "")
        cb.currentTextChanged.connect(tip)
        tip(cb.currentText())


def _late_fit(cb: QComboBox, min_chars: int):
    try:
        if not cb.property(COMBO_PROPERTY):
            fit_combo(cb, min_chars)
    except RuntimeError:          # the list was deleted
        pass

def _fit_splitter(sp: QSplitter):
    """A settings panel (scroll area) beside a preview gets the width its contents need."""
    if sp.orientation() != Qt.Horizontal or sp.count() != 2:
        return
    first = sp.widget(0)
    if not isinstance(first, QScrollArea) or first.widget() is None:
        return
    sizes = sp.sizes()
    total = sum(sizes)
    if total <= 0:
        return
    content = first.widget()
    sb = first.style().pixelMetric(QStyle.PM_ScrollBarExtent) + 6
    need = max(content.minimumSizeHint().width(), min(content.sizeHint().width(), 560)) + sb
    need = min(need, int(0.5 * total))
    if sizes[0] < need:
        sp.setSizes([need, total - need])


def wrap_button_text(btn, max_px: int = 380):
    """Break the label of a check box or radio button that is wider than ``max_px`` onto more
    lines (their labels cannot wrap by themselves and would hold the whole panel wide).
    A label that fits is not touched at all (no property, no new text)."""
    text = btn.text()
    fm = btn.fontMetrics()
    if "\n" in text or fm.horizontalAdvance(text.replace("&&", "&")) <= max_px:
        return
    lines, cur = [], ""
    for word in text.split(" "):
        trial = (cur + " " + word).strip()
        if cur and fm.horizontalAdvance(trial.replace("&&", "&")) > max_px:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    lines.append(cur)
    if not btn.toolTip():
        btn.setToolTip(text.replace("&&", "&"))
    btn.setText("\n".join(lines))


def fit_contents(w: QWidget):
    """Shrinkable drop-down lists, wrapped long check box labels and a horizontal scroll bar as a
    last resort, for ``w`` and below."""
    for cb in w.findChildren(QComboBox):
        fit_combo(cb)
    for btn in w.findChildren(QCheckBox) + w.findChildren(QRadioButton):
        if not isinstance(btn.parentWidget(), (QMenu,)):
            wrap_button_text(btn)
    for sa in w.findChildren(QScrollArea):
        if sa.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff and sa.widgetResizable():
            sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)


def fit_splitters(w: QWidget):
    """Widen the settings side of every settings and preview splitter of ``w`` once laid out."""
    for sp in w.findChildren(QSplitter):
        if sp.orientation() == Qt.Horizontal and sp.count() == 2 and isinstance(sp.widget(0), QScrollArea):
            _SplitterFitter(sp)


def _alive(obj):
    try:
        obj.objectName()
        return True
    except RuntimeError:
        return False


class _SplitterFitter(QObject):
    """Widens the settings side of a splitter once the splitter has its real size (sizes set
    before that are rescaled by Qt afterwards, which would undo the change)."""

    def __init__(self, splitter: QSplitter):
        super().__init__(splitter)
        self._sp = splitter
        splitter.installEventFilter(self)
        QTimer.singleShot(0, self._try)

    def _try(self):
        sp = self._sp
        if not _alive(self) or not _alive(sp) or not sp.isVisible():
            return False
        sizes = sp.sizes()
        laid_out = sp.width() > 0 and abs(sum(sizes) + sp.handleWidth() - sp.width()) <= 4
        if not laid_out:
            return False
        _fit_splitter(sp)
        if _alive(self) and _alive(sp):       # the new sizes redraw at once, and a second call in there may be done first
            sp.removeEventFilter(self)
            self.deleteLater()
        return True

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Resize:
            QTimer.singleShot(0, self._try)
        return False


__all__ = ["FlowLayout", "WrapMenuBar", "WrappingMenus", "fit_combo", "fit_contents", "fit_splitters",
           "wrap_button_text"]
