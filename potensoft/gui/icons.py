"""Built-in line icons (SVG), tinted at run time so they follow the theme."""
from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

_P = {
    "new": '<path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/><path d="M14 3v6h6"/><path d="M12 12v6M9 15h6"/>',
    "open": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v1H3z"/><path d="M3 10h18l-2 9H5z"/>',
    "save": '<path d="M5 3h11l5 5v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/><path d="M7 3v6h8V3"/><rect x="7" y="13" width="10" height="6" rx="1"/>',
    "grid": '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18M3 15h18M9 3v18M15 3v18"/>',
    "addgrid": '<rect x="3" y="3" width="13" height="13" rx="2"/><path d="M3 9.5h13M9.5 3v13"/><path d="M19 14v7M15.5 17.5h7"/>',
    "model": '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/>',
    "profile": '<path d="M3 20h18"/><path d="M3 16l4-6 4 3 4-7 6 9"/>',
    "image": '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 15l5-5 4 4 3-3 6 6"/><circle cx="16" cy="8" r="1.6"/>',
    "pcolor": '<rect x="3" y="3" width="8" height="8" rx="1"/><rect x="13" y="3" width="8" height="8" rx="1"/><rect x="3" y="13" width="8" height="8" rx="1"/><rect x="13" y="13" width="8" height="8" rx="1"/>',
    "contour": '<ellipse cx="12" cy="12" rx="9" ry="7"/><ellipse cx="12" cy="12" rx="5.5" ry="4"/><ellipse cx="12" cy="12" rx="2" ry="1.4"/>',
    "filled": '<ellipse cx="12" cy="12" rx="9" ry="7"/><ellipse cx="12" cy="12" rx="5.5" ry="4" fill="currentColor" fill-opacity="0.25"/><ellipse cx="12" cy="12" rx="2" ry="1.4" fill="currentColor"/>',
    "shaded": '<path d="M3 18l6-9 4 5 3-3 5 7z" fill="currentColor" fill-opacity="0.25"/><circle cx="17" cy="6" r="2.2"/>',
    "surface": '<path d="M3 15l5-4 4 3 4-5 5 3"/><path d="M3 19l5-4 4 3 4-5 5 3"/><path d="M3 15v4M8 11v4M12 14v4M16 9v4M21 12v4"/>',
    "surfc": '<path d="M3 11l5-4 4 3 4-5 5 3"/><path d="M3 11v3M21 8v3"/><ellipse cx="12" cy="18" rx="8" ry="2.5"/>',
    "mesh": '<path d="M3 8l9-4 9 4-9 4z"/><path d="M3 8v8l9 4 9-4V8"/><path d="M7.5 6v8l9 4M16.5 6v8l-9 4"/>',
    "vector": '<path d="M5 19L13 11"/><path d="M9 11h4v4"/><path d="M11 21l8-8"/><path d="M15 13h4v4"/><path d="M3 11l6-6"/><path d="M5 5h4v4"/>',
    "post": '<circle cx="6" cy="7" r="1.6"/><circle cx="12" cy="5" r="1.6"/><circle cx="18" cy="8" r="1.6"/><circle cx="8" cy="13" r="1.6"/><circle cx="15" cy="14" r="1.6"/><circle cx="6" cy="19" r="1.6"/><circle cx="18" cy="19" r="1.6"/>',
    "plan": '<rect x="3" y="3" width="18" height="18" rx="2"/><rect x="6" y="7" width="7" height="5"/><rect x="12" y="13" width="6" height="5"/>',
    "projection": '<path d="M3 5h18"/><rect x="6" y="8" width="5" height="6"/><rect x="13" y="11" width="6" height="8"/>',
    "voxel": '<path d="M8 4l8 0 4 4v10l-8 2-8-2V8z"/><path d="M4 8l8 2 8-2M12 10v10"/>',
    "zoom": '<circle cx="11" cy="11" r="7"/><path d="M21 21l-5-5M8 11h6M11 8v6"/>',
    "pan": '<path d="M12 3v18M3 12h18"/><path d="M9 6l3-3 3 3M9 18l3 3 3-3M6 9l-3 3 3 3M18 9l3 3-3 3"/>',
    "home": '<path d="M3 11l9-8 9 8"/><path d="M5 10v10h14V10"/>',
    "ruler": '<path d="M3 17L17 3l4 4L7 21z"/><path d="M7 13l2 2M10 10l2 2M13 7l2 2"/>',
    "export": '<path d="M12 3v12"/><path d="M7 10l5 5 5-5"/><path d="M5 21h14"/>',
    "print": '<path d="M6 9V3h12v6"/><rect x="3" y="9" width="18" height="8" rx="2"/><path d="M6 14h12v7H6z"/>',
    "copy": '<rect x="8" y="8" width="13" height="13" rx="2"/><path d="M16 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h3"/>',
    "palette": '<path d="M12 3a9 9 0 1 0 0 18c1.5 0 2-1 2-2s-1-1.5-1-2.5S14 15 15 15h2a4 4 0 0 0 4-4c0-4.4-4-8-9-8z"/><circle cx="7.5" cy="11" r="1.2"/><circle cx="10" cy="7" r="1.2"/><circle cx="15" cy="7.5" r="1.2"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.01"/>',
    "download": '<path d="M12 3v11"/><path d="M7 9l5 5 5-5"/><path d="M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/><path d="M17 4a7 7 0 0 1 3 4"/>',
    "run": '<path d="M7 4l12 8-12 8z"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="M21 21l-5-5"/>',
    "close": '<path d="M6 6l12 12M18 6L6 18"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M4.9 4.9l2.1 2.1M17 17l2.1 2.1M4.9 19.1L7 17M17 7l2.1-2.1"/>',
    "spectrum": '<path d="M3 4v16h18"/><path d="M6 7c3 0 4 6 7 8s5 2 7 2"/>',
    "moon": '<path d="M20 15A8 8 0 1 1 9 4a6 6 0 0 0 11 11z"/>',
    "filter": '<path d="M3 5h18l-7 8v6l-4 2v-8z"/>',
    "wave": '<path d="M2 12c2-5 4-5 6 0s4 5 6 0 4-5 6 0"/>',
    "magnet": '<path d="M6 3v8a6 6 0 0 0 12 0V3"/><path d="M6 7h4M14 7h4"/>',
    "edge": '<path d="M4 20L20 4"/><path d="M4 14l6-6M14 20l6-6"/>',
    "derivative": '<path d="M4 18c4 0 5-12 9-12s4 6 7 6"/><path d="M15 3l3 3"/>',
    "sigma": '<path d="M18 4H6l7 8-7 8h12"/>',
    "help": '<circle cx="12" cy="12" r="9"/><path d="M9.5 9a2.5 2.5 0 1 1 3.5 2.3c-.8.4-1 1-1 1.7M12 17v.01"/>',
    "trash": '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/>',
    "folder": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "demo": '<path d="M12 3l2.5 5 5.5.8-4 3.9.9 5.5L12 15.6 7.1 18.2 8 12.7 4 8.8 9.5 8z"/>',
    "check": '<path d="M5 12l5 5 9-10"/>',
}


@lru_cache(maxsize=512)
def _pixmap(name: str, color: str, size: int) -> QPixmap:
    body = _P.get(name, _P["grid"])
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
           f'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" color="{color}">{body}</svg>')
    renderer = QSvgRenderer(QByteArray(svg.encode()))
    pm = QPixmap(QSize(size, size))
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    renderer.render(p)
    p.end()
    return pm


def icon(name: str, color: str = "#334155", size: int = 48) -> QIcon:
    ic = QIcon()
    ic.addPixmap(_pixmap(name, color, size))
    return ic


def names():
    return sorted(_P)
