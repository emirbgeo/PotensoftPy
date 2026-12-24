"""Every text drawn in a plot can be read against what is behind it, in the light and the dark theme.

A test version drew the processing previews with light text (dark theme) on a white figure. The check
here walks every matplotlib text of a figure and compares its colour with its background: the legend
frame for legend entries, the box for boxed labels, the axes for text placed in an empty axes, and the
figure for titles, axis labels, tick labels and colour bars.
"""
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

import matplotlib  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from PySide6.QtCore import QThreadPool  # noqa: E402

from potensoft.core.synthetic import demo_gravity_grid  # noqa: E402

THEMES = ("light", "dark")
MIN_RATIO = 3.0          # WCAG minimum for large text; the plots use small text in strong colours


def _luminance(c):
    def ch(v):
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (ch(v) for v in to_rgb(c))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b):
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def unreadable(fig, min_ratio=MIN_RATIO):
    """(text, colour, background, ratio) for every visible text below the contrast limit."""
    from matplotlib.image import AxesImage
    from matplotlib.collections import QuadMesh
    from matplotlib.text import Text
    fig.canvas.draw()
    back = {}
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is not None:
            face = leg.get_frame().get_facecolor() if leg.get_frame_on() else ax.get_facecolor()
            for t in list(leg.get_texts()) + [leg.get_title()]:
                back[id(t)] = face
        on_data = any(isinstance(a, (AxesImage, QuadMesh)) for a in ax.get_children())
        for t in ax.texts:
            back[id(t)] = None if on_data else ax.get_facecolor()      # labels on a map are judged by eye
    bad = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip() or t.get_alpha() == 0:
            continue
        bg = back.get(id(t), fig.get_facecolor())
        patch = t.get_bbox_patch()
        if patch is not None and patch.get_visible():
            bg = patch.get_facecolor()
        if bg is None:
            continue
        r = contrast(t.get_color(), bg)
        if r < min_ratio:
            bad.append((t.get_text()[:40], matplotlib.colors.to_hex(t.get_color()), matplotlib.colors.to_hex(bg),
                        round(r, 2)))
    return bad


def _settle(qtbot, until, timeout=15.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        QThreadPool.globalInstance().waitForDone(30)
        qtbot.wait(30)
        if until():
            return True
    return False


@pytest.fixture
def state(tmp_path):
    from potensoft.gui.state import AppState
    from potensoft.io.grids import write_grid
    st = AppState()
    st.new_project(str(tmp_path / "t.pspy"))
    p = str(tmp_path / "g.grd")
    write_grid(p, demo_gravity_grid(65, 100.0))
    st.add_grid_file(p)
    return st, p


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("op_id", ["ff_butter_lp", "der_dz", "gm_cont", "sf_lp_gaussian", "gm_trend", "gm_sun",
                                   "edge_tilt"])
def test_processing_preview_is_readable(qtbot, state, theme, op_id):
    from potensoft.gui.dialogs.operation_dialog import OperationDialog
    from potensoft.gui.operations import OPERATIONS
    from potensoft.gui.theme import PALETTES
    st, path = state
    dlg = OperationDialog(OPERATIONS[op_id], st, path, None, theme)
    qtbot.addWidget(dlg)
    dlg.show()
    assert _settle(qtbot, lambda: len(dlg.canvas.figure.axes) >= 2)
    fig = dlg.canvas.figure
    assert matplotlib.colors.to_hex(fig.get_facecolor()) == PALETTES[theme]["plot_bg"].lower()
    assert unreadable(fig) == []
    if getattr(dlg, "rb_spat", None) is not None:            # the spatial domain view of the filter
        n = len(fig.axes)
        dlg.rb_spat.setChecked(True)
        _settle(qtbot, lambda: len(fig.axes) == n and fig.axes[0].get_title() == "Input", 3.0)
        _settle(qtbot, lambda: False, 1.0)
        assert unreadable(fig) == []
    dlg.close()


@pytest.mark.parametrize("theme", THEMES)
def test_every_map_type_is_readable(qtbot, theme):
    from potensoft.core.prism import Prism, PrismModel
    from potensoft.core.profiles import Profile
    from potensoft.gui.widgets.mapview import GRID_MAP_TYPES, MODEL_MAP_TYPES, MapView
    g = demo_gravity_grid(41, 100.0)
    v = MapView(g, "grid", "demo", theme=theme)
    qtbot.addWidget(v)
    for key, _, _ in GRID_MAP_TYPES:
        v.set_map_type(key)
        assert unreadable(v.canvas.figure) == [], key
    m = PrismModel(prisms=[Prism(5.0, 5.0, 2.0, 3.0, 0.5, 2.0, density=0.3, name="P1")],
                   xmin=0, xmax=10, ymin=0, ymax=10, nx=21, ny=21)
    mv = MapView(m, "model", "model", theme=theme)
    qtbot.addWidget(mv)
    for key, _, _ in MODEL_MAP_TYPES:
        mv.set_map_type(key)
        assert unreadable(mv.canvas.figure) == [], key
    x = np.linspace(0, 1000, 50)
    pr = Profile(x=x, y=np.zeros_like(x), values={"g": np.sin(x / 200)}, name="p1")
    pv = MapView([pr], "profile", "profiles", theme=theme)
    qtbot.addWidget(pv)
    assert unreadable(pv.canvas.figure) == []


@pytest.mark.parametrize("theme", THEMES)
def test_histogram_of_the_properties_panel_is_readable(qtbot, theme):
    from potensoft.gui.widgets.mapview import MapView
    from potensoft.gui.widgets.panels import PropertiesPanel
    v = MapView(demo_gravity_grid(41, 100.0), "grid", "demo", theme=theme)
    p = PropertiesPanel()
    qtbot.addWidget(v)
    qtbot.addWidget(p)
    p.bind(v)
    assert unreadable(p.hist.figure) == []


def test_tool_windows_are_readable_in_the_dark_theme(qtbot, state):
    """Windows that draw on a white figure keep dark text whatever the theme."""
    from potensoft.gui.dialogs.modeling import ModelingDialog
    from potensoft.gui.dialogs.tools import InfoDialog, SpectrumDialog
    from potensoft.gui.widgets.mapview import MplCanvas
    st, path = state
    for dlg in (InfoDialog(st, path, None, "dark"), SpectrumDialog(st, path, None, "dark"),
                ModelingDialog(st, magnetic=False, parent=None, theme="dark")):
        qtbot.addWidget(dlg)
        dlg.show()
        _settle(qtbot, lambda: False, 1.0)
        figs = [c.figure for c in dlg.findChildren(MplCanvas)]
        assert figs
        for f in figs:
            assert unreadable(f) == [], type(dlg).__name__
        dlg.close()


def test_the_checker_finds_unreadable_text():
    """Light text on a white figure is reported."""
    from matplotlib.figure import Figure
    from potensoft.gui.theme import mpl_style
    with matplotlib.rc_context(mpl_style("dark")):
        fig = Figure()
        fig.set_facecolor("white")
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        ax.set_title("Input")
        ax.plot([0, 1], [0, 1])
    assert any(t[0] == "Input" for t in unreadable(fig))


@pytest.mark.parametrize("how", ["export", "clipboard"])
def test_saved_and_copied_maps_are_readable_in_the_dark_theme(qtbot, tmp_path, how):
    """Pictures get a white background, so the map is drawn in the light theme while it is saved."""
    from potensoft.gui.widgets.mapview import MapView
    from potensoft.gui.theme import PALETTES
    v = MapView(demo_gravity_grid(41, 100.0), "grid", "demo", theme="dark")
    qtbot.addWidget(v)
    v.set_map_type("filled")
    fig = v.canvas.figure
    seen = []
    real = fig.savefig

    def check(target, **kw):
        fig.set_facecolor(kw.get("facecolor", fig.get_facecolor()))
        seen.append(unreadable(fig))
        return real(target, **kw)
    fig.savefig = check
    if how == "export":
        v.export(str(tmp_path / "map.png"))
        assert (tmp_path / "map.png").exists()
    else:
        v.copy_to_clipboard()
    assert seen == [[]]
    assert v.theme == "dark"                                   # the window itself is back in the dark theme
    assert matplotlib.colors.to_hex(fig.get_facecolor()) == PALETTES["dark"]["plot_bg"].lower()
