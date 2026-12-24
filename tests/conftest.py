import os
import sys
import warnings

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")
# a Windows message box of the updater would wait for a click that never comes
os.environ["POTENSOFTPY_NO_DIALOGS"] = "1"
import tempfile as _tf  # noqa: E402
os.environ["POTENSOFTPY_SETTINGS"] = os.path.join(_tf.mkdtemp(prefix="pspy_settings_"), "settings.ini")
# the elevation tile cache too: the user's own downloaded 1" tiles must not enter tests built on synthetic tiles
os.environ["POTENSOFTPY_DEM_CACHE"] = os.path.join(_tf.mkdtemp(prefix="pspy_dem_"), "dem")
warnings.filterwarnings("ignore", category=SyntaxWarning)

from potensoft.core.grid import Grid  # noqa: E402

N = 100
DX = 100.0
C = (N - 1) * DX / 2


@pytest.fixture(autouse=True)
def _restore_app_stylesheet():
    """A test that switches the theme (set_theme sets the application stylesheet) must not change
    the look, and so the sizes, of the windows of every later test."""
    qtw = sys.modules.get("PySide6.QtWidgets")
    app = qtw.QApplication.instance() if qtw else None
    before = app.styleSheet() if app is not None else None
    yield
    qtw = sys.modules.get("PySide6.QtWidgets")
    app = qtw.QApplication.instance() if qtw else None
    if app is not None and app.styleSheet() != (before or ""):
        app.setStyleSheet(before or "")


@pytest.fixture
def xy():
    x = np.arange(N) * DX - C
    return np.meshgrid(x, x)


@pytest.fixture
def make_grid():
    def mk(z, name="test.grd"):
        return Grid(z, -C, C, -C, C, name=name)
    return mk


def rel_rms(a, b):
    a = np.asarray(a) - np.nanmean(a)
    b = np.asarray(b) - np.nanmean(b)
    return 100.0 * np.sqrt(np.nanmean((a - b) ** 2) / np.nanmean(b ** 2))
