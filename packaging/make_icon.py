"""Render the application icon (packaging/potensoftpy.ico and .png). Run once; the result is committed."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtCore import QByteArray, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath  # noqa: E402
from PySide6.QtSvg import QSvgRenderer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF"
 stroke-width="1.5" stroke-linecap="round"><ellipse cx="12" cy="12" rx="8.2" ry="6.4"/>
 <ellipse cx="12.6" cy="11.4" rx="5" ry="3.7"/><ellipse cx="13.2" cy="10.9" rx="1.9" ry="1.3" fill="#FFFFFF"/></svg>"""


def render(size):
    img = QImage(size, size, QImage.Format_ARGB32)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    path = QPainterPath()
    r = size * 0.22
    path.addRoundedRect(QRectF(0, 0, size, size), r, r)
    p.fillPath(path, QColor("#0E7490"))
    m = size * 0.1
    QSvgRenderer(QByteArray(SVG.encode())).render(p, QRectF(m, m, size - 2 * m, size - 2 * m))
    p.end()
    return img


if __name__ == "__main__":
    app = QApplication(sys.argv)
    here = os.path.dirname(os.path.abspath(__file__))
    big = render(256)
    big.save(os.path.join(here, "potensoftpy.png"))
    from PIL import Image
    im = Image.open(os.path.join(here, "potensoftpy.png"))
    im.save(os.path.join(here, "potensoftpy.ico"), sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("icon written")
