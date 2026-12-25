"""GUI tests (offscreen Qt): every menu entry opens, every generic tool applies and
writes a grid, every map type renders, special dialogs work end to end."""
import os
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

from PySide6.QtCore import QThreadPool  # noqa: E402

from potensoft.core.synthetic import demo_gravity_grid  # noqa: E402
from potensoft.gui.operations import OPERATIONS  # noqa: E402

GENERIC = [k for k, op in OPERATIONS.items() if op.dialog in ("generic", "pick_point", "pick_nodes")]


def wait(qtbot, ms=300):
    t = time.time()
    while time.time() - t < ms / 1000.0:
        QThreadPool.globalInstance().waitForDone(30)
        qtbot.wait(20)


@pytest.fixture
def win(qtbot, tmp_path):
    import matplotlib
    matplotlib.use("QtAgg")
    from potensoft.gui.main_window import MainWindow
    w = MainWindow(theme="light")
    w.show()
    w.state.new_project(str(tmp_path / "t.pspy"))
    w.load_demo()
    wait(qtbot, 200)
    yield w
    QThreadPool.globalInstance().waitForDone(20000)
    for d in list(w._dialogs):
        d.close()
    w.state.dirty = False
    w.close()
    w.deleteLater()


def test_menus_cover_all_operations(win):
    titles = []

    def walk(menu):
        for a in menu.actions():
            if a.menu():
                walk(a.menu())
            elif a.text():
                titles.append(a.text().replace("&&", "&"))
    for a in win.menuBar().actions():
        if a.menu():
            walk(a.menu())
    for op in OPERATIONS.values():
        assert op.menu[-1] in titles, op.menu


@pytest.mark.parametrize("op_id", GENERIC)
def test_generic_dialog_applies(win, qtbot, op_id, tmp_path):
    dlg = win.run_op(op_id)
    assert dlg is not None
    wait(qtbot, 400)
    dlg.out_dir.setText(str(tmp_path))
    dlg.out_name.setText("res_" + op_id)
    got = []
    dlg.resultsReady.connect(got.extend)
    dlg.apply()
    qtbot.waitUntil(lambda: bool(got), timeout=20000)
    assert os.path.exists(got[0])
    from potensoft.io.grids import read_grid
    g = read_grid(got[0])
    assert np.isfinite(g.z).any()
    dlg.close()


@pytest.mark.parametrize("kind,types", [("grid", ["image", "pcolor", "contour", "filled", "shaded", "vector", "post",
                                                  "surface", "surfc", "mesh"])])
def test_all_grid_map_types_render(win, qtbot, kind, types, tmp_path):
    v = win.current_view()
    for t in types:
        v.set_map_type(t)
        wait(qtbot, 50)
        assert v.canvas.figure.axes, t
        texts = [tx.get_text() for ax in v.canvas.figure.axes for tx in ax.texts]
        assert not any("Cannot draw" in tx for tx in texts), t
    for ext in ("png", "pdf", "svg", "bmp"):
        p = tmp_path / f"map.{ext}"
        v.export(str(p), dpi=60)
        assert p.exists() and p.stat().st_size > 0


def test_properties_panel_edits_map(win, qtbot):
    v = win.current_view()
    win.props.bind(v)
    win.props.w["cmap"].setCurrentIndex(win.props.w["cmap"].findData("viridis"))
    win.props.w["title"].setText("My title")
    win.props.w["title"].editingFinished.emit()
    assert v.settings.cmap == "viridis" and v.settings.title == "My title"
    win.props.w["auto_limits"].setChecked(False)
    win.props.w["vmin"].setValue(-5)
    assert v.settings.vmin == -5


def test_theme_switch(win, qtbot):
    win.set_theme("dark")
    wait(qtbot, 100)
    assert win.current_view().theme == "dark"
    win.set_theme("light")


def test_model_dialog_and_views(win, qtbot, tmp_path, monkeypatch):
    dlg = win.run_op("mod_mag")
    wait(qtbot, 800)
    assert "tt" in dlg.result
    dlg.add_prism()
    wait(qtbot, 800)
    assert len(dlg.model.prisms) == 2
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    got = []
    dlg.resultsReady.connect(got.extend)
    dlg.save_grids()
    assert got and all(os.path.exists(p) for p in got)
    mpaths = win.state.model_paths()
    assert mpaths
    v = win.open_item("model", mpaths[-1])
    for t in ("plan", "projection", "voxel"):
        v.set_map_type(t)
        assert v.canvas.figure.axes
    dlg.close()


def test_profile_dialog(win, qtbot, tmp_path, monkeypatch):
    dlg = win.run_op("prof_multi")
    for i in range(dlg.glist.count()):
        from PySide6.QtCore import Qt
        dlg.glist.item(i).setCheckState(Qt.Checked)
    dlg.lines = [[(-3000, -3000), (3000, 3000)]]
    dlg._draw_map()
    from PySide6.QtWidgets import QFileDialog
    path = str(tmp_path / "p.xy")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (path, ""))
    dlg.save()
    assert os.path.exists(path)
    profs = win.state.profile_set(path)
    assert len(profs) == 1 and len(profs[0].values) == 2      # one line sampled on both grids
    from potensoft.io.projects import read_profiles
    assert len(read_profiles(path)) == 2                      # the .xy file holds one block per grid
    v = win.open_item("profile", path)
    assert v.canvas.figure.axes
    dlg.close()


def test_math_extract_convert_info_spectrum(win, qtbot, tmp_path):
    m = win.run_op("grid_math")
    m.out.folder.setText(str(tmp_path))
    m.expr.setText("C = A * 2 - 1")
    got = []
    m.resultsReady.connect(got.extend)
    m.apply()
    assert got and os.path.exists(got[0])
    m.close()
    e = win.run_op("grid_extract")
    e.lim["xmin"].setValue(-2000); e.lim["xmax"].setValue(2000)
    e.out.folder.setText(str(tmp_path))
    got = []
    e.resultsReady.connect(got.extend)
    e.apply()
    assert got
    e.close()
    c = win.run_op("grid_convert")
    c.out.folder.setText(str(tmp_path))
    c.out.fmt.setCurrentIndex(c.out.fmt.findData("geosoft4"))
    got = []
    c.resultsReady.connect(got.extend)
    c.apply()
    assert got
    c.close()
    i = win.run_op("grid_info")
    assert i.table.rowCount() > 10
    i.close()
    s = win.run_op("an_spectrum")
    s._span(0.0002, 0.001)
    assert s.table.rowCount() == 1
    s.close()


def test_gridding_dialog(win, qtbot, tmp_path):
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1000, 300); y = rng.uniform(0, 800, 300); z = x * 0.01 + y * 0.02
    p = tmp_path / "pts.dat"
    np.savetxt(p, np.column_stack([x, y, z]))
    d = win.run_op("grid_data")
    d.load(str(p))
    d.nx.setValue(21); d.ny.setValue(17)
    d.out.folder.setText(str(tmp_path))
    got = []
    d.resultsReady.connect(got.extend)
    d.run(save=True)
    qtbot.waitUntil(lambda: bool(got), timeout=20000)
    from potensoft.io.grids import read_grid
    g = read_grid(got[0])
    X, Y = g.meshgrid()
    assert np.allclose(g.z, X * 0.01 + Y * 0.02, atol=1e-6)
    d.close()


def test_euler_dialog(win, qtbot):
    d = win.run_op("euler")
    d.sel.refresh(win.state.grid_paths()[0])       # demo gravity grid
    d.si.setValue(2.0)
    d.win.setValue(12)
    d.run()
    qtbot.waitUntil(lambda: d.sol is not None, timeout=30000)
    assert len(d.sol) > 0
    d.close()


def test_command_palette_finds_tools(win, qtbot):
    from potensoft.gui.dialogs.tools import CommandPalette
    p = CommandPalette([], win)
    p.search.setText("pole")
    assert any("Reduction to the Pole" in p.list.item(i).text() for i in range(p.list.count()))
    p.search.setText("butterworth low")
    assert p.list.count() >= 1


def test_open_legacy_project(win, qtbot, tmp_path):
    from potensoft.io.grids import write_grid
    from potensoft.io.projects import Project, write_legacy_project
    g = demo_gravity_grid(41, 100.0)
    write_grid(str(tmp_path / "a.grd"), g)
    write_legacy_project(str(tmp_path / "old.prj"), Project("old", str(tmp_path), grids=["a.grd"]))
    win.state.dirty = False
    win.open_project(str(tmp_path / "old.prj"))
    assert win.state.grid_paths() and win.current_view() is not None


def test_param_form_emits_changed_for_every_widget_kind(qtbot):
    from potensoft.gui.operations import Param
    from potensoft.gui.widgets.common import ParamForm
    params = [Param("n", "Order", "choice", 1, choices=[1, 2, 3]),
              Param("flag", "Flag", "bool", False),
              Param("v", "Value", "float", 1.0)]
    f = ParamForm(params, {})
    qtbot.addWidget(f)
    hits = []
    f.changed.connect(lambda: hits.append(1))
    f.set_value("n", 2)
    f.set_value("flag", True)
    box = f.widgets["v"]
    box.setText("2.5")
    box.editingFinished.emit()      # typed values emit on editing finished only
    assert len(hits) >= 3 and f.values()["v"] == 2.5
    assert f.values()["n"] == 2 and f.values()["flag"] is True


def test_azimuthal_mean_gain_of_wedge_equals_wedge_fraction():
    from potensoft.core.filters_freq import directional_pass_response
    from potensoft.gui.dialogs.operation_dialog import _azimuthal_mean_gain
    resp = directional_pass_response(110.0, 145.0, 0.0)
    f, h = _azimuthal_mean_gain((101, 101), 100.0, 100.0, resp, 0.005)
    mid = h[len(h) // 4:]
    assert abs(np.nanmean(mid) - 35.0 / 180.0) < 0.02


@pytest.mark.parametrize("blend", ["soft", "overlay", "hsv"])
def test_shaded_relief_blend_modes_render(qtbot, blend):
    import matplotlib
    matplotlib.use("QtAgg")
    from potensoft.gui.widgets.mapview import MapView
    v = MapView(demo_gravity_grid(41, 100.0), "grid", "demo")
    qtbot.addWidget(v)
    v.settings.relief_blend = blend
    v.set_map_type("shaded")
    assert v.canvas.figure.axes


def test_dialog_edge_treatment_trims_result(win, qtbot, tmp_path):
    dlg = win.run_op("der_dz")
    wait(qtbot, 300)
    assert dlg.blank_fill.currentData() == "polyharmonic"
    dlg.trim_cells.setValue(3)
    dlg.out_dir.setText(str(tmp_path))
    dlg.out_name.setText("dz_trim")
    got = []
    dlg.resultsReady.connect(got.extend)
    dlg.apply()
    qtbot.waitUntil(lambda: bool(got), timeout=20000)
    from potensoft.io.grids import read_grid
    out = read_grid(got[0])
    src = dlg.grid
    assert np.isfinite(out.z).sum() < np.isfinite(src.z).sum()
    assert not np.isfinite(out.z[:3, :]).any() and np.isfinite(out.z[3:-3, 3:-3]).all()
    dlg.close()


def test_preview_spectrum_is_that_of_the_filtered_grid(win, qtbot):
    """Potensoft drew log(power) times the filter (issue 11)."""
    from potensoft.core.spectrum import radial_spectrum
    dlg = win.run_op("ff_gauss_lp")
    qtbot.waitUntil(lambda: any(a.get_title().startswith("Radially averaged") for a in dlg.canvas.figure.axes),
                    timeout=20000)
    ax = [a for a in dlg.canvas.figure.axes if a.get_title().startswith("Radially averaged")][0]
    drawn = [ln for ln in ax.lines if ln.get_label() == "filtered ln(power)"][0]
    f, power = radial_spectrum(dlg._last_res.outputs[0][0])
    np.testing.assert_allclose(drawn.get_xdata(), f)
    np.testing.assert_allclose(drawn.get_ydata(), np.log(np.maximum(power, 1e-300)))
    dlg.close()


def test_preview_and_saved_grid_use_the_same_kernel(win, qtbot, tmp_path):
    """Potensoft previewed one high pass kernel and saved the grid filtered with another (issue 16)."""
    from potensoft.core.filters_spatial import PRESETS, imfilter
    from potensoft.io.grids import read_grid
    op_id = [k for k, op in OPERATIONS.items() if "spatial_hp_hp1.m" in op.legacy][0]
    dlg = win.run_op(op_id)
    qtbot.waitUntil(lambda: getattr(dlg, "_last_res", None) is not None, timeout=20000)
    np.testing.assert_allclose(dlg.params()["kernel"], PRESETS["hp_1"].kernel)
    preview, small = dlg._last_res.outputs[0][0], dlg.pgrid is not dlg.grid
    dlg.out_dir.setText(str(tmp_path))
    dlg.out_name.setText("hp1")
    got = []
    dlg.resultsReady.connect(got.extend)
    dlg.apply()
    qtbot.waitUntil(lambda: bool(got), timeout=20000)
    saved = read_grid(got[0]).z
    want = imfilter(dlg.grid.z, np.asarray(PRESETS["hp_1"].kernel, float), dlg.params()["boundary"])
    np.testing.assert_allclose(saved, want, rtol=1e-5, atol=1e-4 * np.nanmax(np.abs(want)))
    if not small:
        np.testing.assert_allclose(saved, preview.z, rtol=1e-5, atol=1e-4 * np.nanmax(np.abs(want)))
    dlg.close()


def test_result_of_a_closed_window_is_dropped(qtbot):
    """A job that ends after its window was deleted must not call back into it."""
    import shiboken6
    from PySide6.QtWidgets import QLabel, QWidget
    from potensoft.gui.widgets.common import run_async

    class Window(QWidget):
        def __init__(self):
            super().__init__()
            self.label = QLabel("", self)
            self.calls = []

        def start(self, seconds):
            def done(value):
                self.calls.append(value)
                self.label.setText(value)
            run_async(lambda: time.sleep(seconds) or "ready", done, done)
    w = Window()
    w.start(0.0)
    qtbot.waitUntil(lambda: w.calls == ["ready"], timeout=5000)
    w.start(0.2)
    shiboken6.delete(w)
    wait(qtbot, 500)
    assert w.calls == ["ready"]


def test_direction_dialogs_start_with_their_padding_and_warn_near_the_equator(win, qtbot):
    from potensoft.core.fft import DEFAULT_PADDING, DIRECTION_PADDING
    dlg = win.run_op("gm_rtp")
    wait(qtbot, 300)
    assert dlg.padding() == DIRECTION_PADDING
    dlg.form.set_value("inc", 10.0)
    dlg.form.changed.emit()
    qtbot.waitUntil(lambda: "low inclination" in dlg.msg.text(), timeout=20000)
    dlg.form.set_value("inc", 0.0)
    dlg.form.changed.emit()
    qtbot.waitUntil(lambda: "magnetic equator" in dlg.msg.text(), timeout=20000)
    dlg.close()
    dlg = win.run_op("der_dz")
    wait(qtbot, 300)
    assert dlg.padding() == DEFAULT_PADDING
    dlg.close()


def test_interface_dialog_zooms_to_the_band_and_names_its_output(win, qtbot):
    """The inversion's band lies far below Nyquist: the spectrum ends at 4 times the cut-off and the |H| map at 2
    times, and the default output name is short."""
    grav = [p for p in win.state.grids if "demo_gravity" in os.path.basename(p)][0]
    dlg = win.run_op("iface_inv", grid_path=grav)
    qtbot.waitUntil(lambda: any(a.get_title() == "Filter |H|" for a in dlg.canvas.figure.axes), timeout=20000)
    wait(qtbot, 300)
    f_cut = dlg.form.values()["f_cut"]
    axes = {a.get_title(): a for a in dlg.canvas.figure.axes}
    assert axes["Filter |H|"].get_xlim() == pytest.approx((-2 * f_cut, 2 * f_cut))
    assert axes["Filter |H|"].get_ylim() == pytest.approx((-2 * f_cut, 2 * f_cut))
    spec = [a for a in dlg.canvas.figure.axes if a.get_title().startswith("Radially averaged")][0]
    assert spec.get_xlim()[1] == pytest.approx(4 * f_cut)
    assert dlg.out_name.text() == "demo_gravity_iface_depth"
    dlg.close()
