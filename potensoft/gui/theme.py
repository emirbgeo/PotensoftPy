"""Visual theme: Qt style sheets (light and dark) and matching matplotlib styling."""
from __future__ import annotations

import sys

PALETTES = {
    "light": dict(bg="#F3F5F8", panel="#FFFFFF", panel2="#F8FAFC", border="#DCE2EA", text="#1E293B",
                  muted="#64748B", accent="#0E7490", accent_hover="#0891B2", accent_soft="#E0F2F7",
                  danger="#B91C1C", plot_bg="#FFFFFF", plot_fg="#1E293B", grid="#E2E8F0",
                  plot_line="#334155", plot_line2="#0E7490", plot_gain="#DC2626", plot_mark="#16A34A"),
    "dark": dict(bg="#0F172A", panel="#1E293B", panel2="#172033", border="#334155", text="#E2E8F0",
                 muted="#94A3B8", accent="#22D3EE", accent_hover="#67E8F9", accent_soft="#164E63",
                 danger="#F87171", plot_bg="#1E293B", plot_fg="#E2E8F0", grid="#334155",
                 plot_line="#CBD5E1", plot_line2="#22D3EE", plot_gain="#F87171", plot_mark="#4ADE80"),
}

FONT_FAMILY = "Segoe UI" if sys.platform.startswith("win") else "Inter, Segoe UI, Helvetica Neue, Arial"


def _arrow_images(color: str):
    """Render small chevron PNGs for spin boxes and combo boxes (QSS needs image files)."""
    import os
    import tempfile
    from PySide6.QtCore import QByteArray, Qt
    from PySide6.QtGui import QPainter, QPixmap
    from PySide6.QtSvg import QSvgRenderer
    folder = os.path.join(tempfile.gettempdir(), "potensoftpy_theme")
    os.makedirs(folder, exist_ok=True)
    out = {}
    for name, path, col in (("up", "M4 10l4-4 4 4", color), ("down", "M4 6l4 4 4-4", color),
                            ("check", "M3.5 8.5l3 3 6-7", "#FFFFFF")):
        fn = os.path.join(folder, f"{name}_{col.strip('#')}.png")
        if not os.path.exists(fn):
            svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><path d="{path}" fill="none" '
                   f'stroke="{col}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/></svg>')
            pm = QPixmap(32, 32)
            pm.fill(Qt.transparent)
            painter = QPainter(pm)
            QSvgRenderer(QByteArray(svg.encode())).render(painter)
            painter.end()
            pm.save(fn, "PNG")
        out[name] = fn.replace("\\", "/")
    return out


def stylesheet(name: str = "light") -> str:
    p = PALETTES[name]
    try:
        arrows = _arrow_images(p["muted"])
    except Exception:       # no QApplication (e.g. headless import): plain arrows
        arrows = None
    extra = ""
    if arrows:
        extra = f"""
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ subcontrol-origin: border; width: 18px; border: none; background: transparent; }}
QAbstractSpinBox::up-button {{ subcontrol-position: top right; }}
QAbstractSpinBox::down-button {{ subcontrol-position: bottom right; }}
QAbstractSpinBox::up-arrow {{ image: url({arrows['up']}); width: 10px; height: 10px; }}
QAbstractSpinBox::down-arrow {{ image: url({arrows['down']}); width: 10px; height: 10px; }}
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{ background: {p['accent_soft']}; border-radius: 3px; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: top right; width: 22px; border: none; }}
QComboBox::down-arrow {{ image: url({arrows['down']}); width: 11px; height: 11px; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border: 1px solid {p['muted']}; border-radius: 4px; background: {p['panel']}; }}
QCheckBox::indicator:hover {{ border-color: {p['accent']}; }}
QCheckBox::indicator:checked {{ background: {p['accent']}; border-color: {p['accent']}; image: url({arrows['check']}); }}
QRadioButton::indicator {{ width: 14px; height: 14px; border: 1px solid {p['muted']}; border-radius: 8px; background: {p['panel']}; }}
QRadioButton::indicator:checked {{ border: 4px solid {p['accent']}; background: {p['panel']}; width: 8px; height: 8px; }}
QListWidget::indicator {{ width: 14px; height: 14px; border: 1px solid {p['muted']}; border-radius: 4px; background: {p['panel']}; }}
QListWidget::indicator:checked {{ background: {p['accent']}; border-color: {p['accent']}; image: url({arrows['check']}); }}
"""
    return extra + f"""
* {{ font-family: {FONT_FAMILY}; font-size: 10pt; color: {p['text']}; }}
QMainWindow, QDialog {{ background: {p['bg']}; }}
QWidget#Panel, QFrame#Panel {{ background: {p['panel']}; border: 1px solid {p['border']}; border-radius: 8px; }}
QLabel {{ color: {p['text']}; background: transparent; }}
QLabel#Muted {{ color: {p['muted']}; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QTabWidget > QWidget {{ background: {p['panel']}; }}
QCheckBox, QRadioButton {{ color: {p['text']}; background: transparent; }}
QLabel#Title {{ font-size: 15pt; font-weight: 600; }}
QLabel#Subtitle {{ font-size: 11pt; font-weight: 600; color: {p['muted']}; }}
QLabel#Hero {{ font-size: 22pt; font-weight: 700; color: {p['accent']}; }}
QLabel#Formula {{ font-family: Consolas, Menlo, monospace; color: {p['muted']}; }}
QMenuBar {{ background: {p['panel']}; border-bottom: 1px solid {p['border']}; padding: 2px; }}
QMenuBar::item {{ padding: 5px 10px; border-radius: 6px; background: transparent; }}
QMenuBar::item:selected {{ background: {p['accent_soft']}; }}
QWidget#WrapMenuBar {{ background: {p['panel']}; border-bottom: 1px solid {p['border']}; }}
QToolButton#MenuBarButton {{ padding: 5px 7px; border: 1px solid transparent; border-radius: 6px; background: transparent; }}
QToolButton#MenuBarButton:hover, QToolButton#MenuBarButton:pressed, QToolButton#MenuBarButton[open="true"] {{ background: {p['accent_soft']}; border-color: transparent; }}
QToolButton#MenuBarButton::menu-indicator {{ image: none; width: 0px; }}
QMenu {{ background: {p['panel']}; border: 1px solid {p['border']}; border-radius: 8px; padding: 6px; }}
QMenu::item {{ padding: 6px 26px 6px 22px; border-radius: 5px; }}
QMenu::item:selected {{ background: {p['accent_soft']}; color: {p['text']}; }}
QMenu::separator {{ height: 1px; background: {p['border']}; margin: 5px 8px; }}
QToolBar {{ background: {p['panel']}; border: none; border-bottom: 1px solid {p['border']}; spacing: 3px; padding: 3px 6px; }}
QToolButton {{ border: 1px solid transparent; border-radius: 6px; padding: 4px; background: transparent; }}
QToolButton:hover {{ background: {p['accent_soft']}; border-color: {p['border']}; }}
QToolButton:checked {{ background: {p['accent_soft']}; border-color: {p['accent']}; }}
QDockWidget {{ titlebar-close-icon: none; }}
QDockWidget::title {{ background: {p['panel']}; padding: 7px 10px; border-bottom: 1px solid {p['border']}; font-weight: 600; }}
QTreeWidget, QListWidget, QTableWidget, QTableView, QTextBrowser, QPlainTextEdit {{
    background: {p['panel']}; border: 1px solid {p['border']}; border-radius: 6px;
    selection-background-color: {p['accent_soft']}; selection-color: {p['text']}; alternate-background-color: {p['panel2']}; }}
QTreeWidget::item, QListWidget::item {{ padding: 4px 2px; border-radius: 4px; }}
QTreeWidget::item:hover, QListWidget::item:hover {{ background: {p['panel2']}; }}
QTreeWidget::item:selected, QListWidget::item:selected {{ background: {p['accent_soft']}; }}
QHeaderView::section {{ background: {p['panel2']}; border: none; border-bottom: 1px solid {p['border']}; padding: 5px; font-weight: 600; }}
QTabWidget::pane {{ border: 1px solid {p['border']}; border-radius: 8px; background: {p['panel']}; top: -1px; }}
QTabBar::tab {{ background: transparent; padding: 7px 14px; margin-right: 2px; border-top-left-radius: 7px; border-top-right-radius: 7px; color: {p['muted']}; }}
QTabBar::tab:selected {{ background: {p['panel']}; color: {p['text']}; border: 1px solid {p['border']}; border-bottom-color: {p['panel']}; font-weight: 600; }}
QTabBar::tab:hover:!selected {{ color: {p['text']}; background: {p['accent_soft']}; }}
QPushButton {{ background: {p['panel']}; border: 1px solid {p['border']}; border-radius: 7px; padding: 6px 14px; }}
QPushButton:hover {{ border-color: {p['accent']}; background: {p['accent_soft']}; }}
QPushButton:disabled {{ color: {p['muted']}; background: {p['panel2']}; }}
QPushButton#Primary {{ background: {p['accent']}; color: white; border: 1px solid {p['accent']}; font-weight: 600; }}
QPushButton#Primary:hover {{ background: {p['accent_hover']}; }}
QPushButton#Link {{ border: none; background: transparent; color: {p['accent']}; text-align: left; padding: 3px; }}
QPushButton#Link:hover {{ text-decoration: underline; }}
QPushButton#Card {{ background: {p['panel']}; border: 1px solid {p['border']}; border-radius: 10px; padding: 14px; text-align: left; }}
QPushButton#Card:hover {{ border-color: {p['accent']}; background: {p['accent_soft']}; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ background: {p['panel']}; border: 1px solid {p['border']}; border-radius: 6px; padding: 4px 6px; min-height: 18px; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {p['accent']}; }}
QComboBox QAbstractItemView {{ background: {p['panel']}; border: 1px solid {p['border']}; selection-background-color: {p['accent_soft']}; }}
QGroupBox {{ background: {p['panel']}; border: 1px solid {p['border']}; border-radius: 8px; margin-top: 14px; padding: 10px 8px 8px 8px; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {p['muted']}; }}
QCheckBox {{ spacing: 6px; }}
QStatusBar {{ background: {p['panel']}; border-top: 1px solid {p['border']}; color: {p['muted']}; }}
QStatusBar QLabel {{ color: {p['muted']}; padding: 0 8px; }}
QScrollBar:vertical {{ width: 10px; background: transparent; }}
QScrollBar::handle:vertical {{ background: {p['border']}; border-radius: 5px; min-height: 24px; }}
QScrollBar:horizontal {{ height: 10px; background: transparent; }}
QScrollBar::handle:horizontal {{ background: {p['border']}; border-radius: 5px; min-width: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QSplitter::handle {{ background: {p['bg']}; }}
QToolTip {{ background: {p['panel']}; color: {p['text']}; border: 1px solid {p['border']}; padding: 5px; border-radius: 5px; }}
QProgressBar {{ border: 1px solid {p['border']}; border-radius: 5px; background: {p['panel2']}; text-align: center; height: 12px; }}
QProgressBar::chunk {{ background: {p['accent']}; border-radius: 4px; }}
QSlider::groove:horizontal {{ height: 4px; background: {p['border']}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {p['accent']}; width: 14px; margin: -6px 0; border-radius: 7px; }}
"""


def mpl_style(name: str = "light") -> dict:
    p = PALETTES[name]
    return {
        "figure.facecolor": p["plot_bg"], "axes.facecolor": p["plot_bg"], "savefig.facecolor": "white",
        "axes.edgecolor": p["muted"], "axes.labelcolor": p["plot_fg"], "text.color": p["plot_fg"],
        "xtick.color": p["plot_fg"], "ytick.color": p["plot_fg"], "grid.color": p["grid"],
        "axes.titleweight": "bold", "axes.titlesize": 11, "font.size": 9,
        "axes.spines.top": True, "axes.spines.right": True,
    }


def style_figure(fig, name: str = "light") -> dict:
    """Give a figure the theme's background. Text colours come from ``mpl_style`` (use it as an
    ``rc_context`` while drawing), so text and background always change together."""
    style = mpl_style(name if name in PALETTES else "light")
    fig.set_facecolor(style["figure.facecolor"])
    return style


def accent(name: str = "light") -> str:
    return PALETTES[name]["accent"]
