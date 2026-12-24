"""GUI of the added tools (offscreen): FEM node picking, Maxspot overlay, profile tools, digitising,
matrix files, forward model import and the update dialog (no network)."""
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

from PySide6.QtCore import QThreadPool  # noqa: E402
from PySide6.QtWidgets import QFileDialog, QMessageBox  # noqa: E402


def wait(qtbot, ms=300):
    t = time.time()
    while time.time() - t < ms / 1000.0:
        QThreadPool.globalInstance().waitForDone(30)
        qtbot.wait(20)


@pytest.fixture
def win(qtbot, tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("QtAgg")
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.No)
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


def test_fem_click_moves_the_nearest_node(win, qtbot, tmp_path):
    dlg = win.run_op("sep_fem")
    qtbot.waitUntil(lambda: getattr(dlg, "_last_res", None) is not None, timeout=20000)
    nodes = np.array(dlg._last_res.extra["nodes"])
    ax = dlg._ax_input
    target = nodes[1] + np.array([0.1 * (nodes[2, 0] - nodes[0, 0]), 0.1 * (nodes[6, 1] - nodes[0, 1])])
    px, py = ax.transData.transform(target)
    dlg._press(SimpleNamespace(inaxes=ax, xdata=target[0], ydata=target[1], x=px, y=py))
    from potensoft.core.separation import parse_nodes
    moved = parse_nodes(dlg.form.values()["nodes"], 8)
    assert np.allclose(moved[1], target) and np.allclose(moved[[0, 2, 3, 4, 5, 6, 7]], nodes[[0, 2, 3, 4, 5, 6, 7]])
    wait(qtbot, 600)
    dlg.out_dir.setText(str(tmp_path))
    dlg.out_name.setText("fem")
    got = []
    dlg.resultsReady.connect(got.extend)
    dlg.apply()
    qtbot.waitUntil(lambda: bool(got), timeout=20000)
    assert os.path.exists(tmp_path / "fem.grd") and os.path.exists(tmp_path / "fem_residual.grd")
    assert os.path.exists(tmp_path / "fem_nodes.csv")
    dlg.close()


def test_maxspot_points_reach_the_map(win, qtbot, tmp_path):
    dlg = win.run_op("edge_maxspot")
    wait(qtbot, 600)
    dlg.out_dir.setText(str(tmp_path))
    dlg.out_name.setText("ms")
    pts = []
    dlg.pointsReady.connect(lambda p, v: pts.append(v))
    dlg.apply()
    qtbot.waitUntil(lambda: bool(pts), timeout=20000)
    tab = np.loadtxt(tmp_path / "ms_maxspot.csv", delimiter=",", skiprows=1)
    assert tab.shape[1] == 4 and len(tab) == len(pts[0][0])
    wait(qtbot, 300)
    v = win.current_view()
    assert v.overlay_points is not None and v.overlay_label == "Maxspot significance"
    dlg.close()


def test_profile_tools_dialog(win, qtbot, tmp_path):
    s = np.arange(0, 2000.0, 20.0)
    v = 200.0 / ((s - 1000.0) ** 2 + 200.0 ** 2) * 1e4 + 0.01 * s
    src = tmp_path / "line.dat"
    np.savetxt(src, np.column_stack([s, v]))
    from potensoft.gui.dialogs.profile_tools import ProfileToolsDialog
    dlg = ProfileToolsDialog(win.state, win)
    from PySide6.QtWidgets import QFileDialog as QFD
    import potensoft.gui.dialogs.profile_tools as PTD
    PTD.QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (str(src), ""))
    try:
        dlg.open_file()
    finally:
        PTD.QFileDialog.getOpenFileName = QFD.getOpenFileName
    dlg.out_dir.setText(str(tmp_path))
    for tid in ("dz1", "poly", "nfg"):
        i = dlg.tool.findData(tid)
        dlg.tool.setCurrentIndex(i)
        wait(qtbot, 500)
        dlg.preview()
        assert dlg.res is not None, tid
        got = []
        dlg.resultsReady.connect(got.extend)
        dlg.out_name.setText("p_" + tid)
        dlg.apply()
        if tid == "nfg":
            assert os.path.exists(tmp_path / "p_nfg_nfg.grd")
        else:
            assert os.path.exists(tmp_path / f"p_{tid}.csv")
    from potensoft.io.grids import read_grid
    g = read_grid(str(tmp_path / "p_nfg_nfg.grd"))
    j = np.nanargmax(np.nanmax(g.z, axis=0))
    assert abs(g.xmin + j * g.dx - 1000.0) < 60
    dlg.close()


def test_digitize_dialog(win, qtbot, tmp_path, monkeypatch):
    from PIL import Image
    img = np.full((100, 200, 3), 255, np.uint8)
    p = tmp_path / "map.png"
    Image.fromarray(img).save(p)
    from potensoft.gui.dialogs.added_tools import DigitizeDialog
    dlg = DigitizeDialog(win.state, win)
    dlg.load_image(str(p))
    dlg.by_pts.setChecked(True)
    # map x = 1000 + 2 col, y = 5000 - 3 row
    dlg.ctrl.setPlainText("0 0 1000 5000\n199 0 1398 5000\n0 99 1000 4703\n199 99 1398 4703")
    dlg.calibrate()
    assert dlg.cal is not None and dlg.cal.rms < 1e-6
    dlg.value.setValue(12.5)
    for c, r in ((10, 10), (50, 40)):
        dlg._click(SimpleNamespace(inaxes=True, xdata=c, ydata=r, button=1))
    out = tmp_path / "pts.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    dlg.save()
    t = np.loadtxt(out, delimiter=",", skiprows=1)
    assert np.allclose(t, [[1020, 4970, 12.5], [1100, 4880, 12.5]])
    dlg.close()


def test_matrix_dialog_round_trip(win, qtbot, tmp_path, monkeypatch):
    from potensoft.gui.dialogs.added_tools import MatrixDialog
    gp = win.state.grid_paths()[0]
    g = win.state.grid(gp)
    dlg = MatrixDialog(win.state, gp, win)
    out = tmp_path / "m.txt"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    dlg.do_export()
    dlg.file.setText(str(out))
    dlg.x0.setValue(g.xmin); dlg.y0.setValue(g.ymin); dlg.dx.setValue(g.dx); dlg.dy.setValue(g.dy)
    grd = tmp_path / "back.grd"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(grd), ""))
    dlg.do_import()
    from potensoft.io.grids import read_grid
    back = read_grid(str(grd))
    assert np.allclose(back.z, g.z, rtol=1e-6, equal_nan=True)
    dlg.close()


def test_import_forward_models(win, qtbot, tmp_path, monkeypatch):
    f2 = tmp_path / "2dMan.txt"
    idx = np.ones((3, 6), dtype=int)
    idx[1, 2:4] = 2
    f2.write_text("6 3 1 1\n1\n" + "\n".join(" ".join(map(str, r)) for r in idx) + "\n0 300\n")
    f3 = tmp_path / "g3dfor.txt"
    f3.write_text("10 10 1 1 1\n4 6 4 6 0.5 2 300\n")
    for f in (f2, f3):
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, _f=f, **k: (str(_f), ""))
        win.import_forward_model()
        wait(qtbot, 200)
    assert os.path.exists(tmp_path / "2dMan_section.grd") and os.path.exists(tmp_path / "2dMan_gravity.csv")
    assert os.path.exists(tmp_path / "g3dfor.pmod")


def test_update_dialog_without_network(win, qtbot):
    from potensoft import update as UP
    from potensoft.gui.dialogs.update_dialog import UpdateDialog
    info = UP.ReleaseInfo("v99.0.0", "99.0.0", "PotensoftPy 99.0.0", "**Big** release", "https://example.invalid",
                          asset_name="PotensoftPy_99.0.0_Windows_x64.zip")
    dlg = UpdateDialog(win.state, win, info)
    assert "99.0.0 is available" in dlg.status.text()
    assert not dlg.install_btn.isEnabled()            # running from source: no self installation
    assert dlg.skip_btn.isEnabled()
    dlg.skip()
    assert win.state.settings.value("update/skip") == "99.0.0"
    dlg.on_start.setChecked(False)
    from potensoft.gui.dialogs.update_dialog import KEY_CHECK, settings_bool
    assert settings_bool(win.state.settings, KEY_CHECK) is False
    dlg.close()


def test_gridding_dialog_method_options(win, qtbot, tmp_path):
    """Every gridding method gets its option rows, and their values run through grid_scattered."""
    import numpy as np
    from potensoft.core import gridding as GD
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 1000, 120); y = rng.uniform(0, 800, 120); z = np.sin(x / 300) + y / 800
    p = tmp_path / "pts.dat"
    np.savetxt(p, np.column_stack([x, y, z]))
    d = win.run_op("grid_data")
    d.load(str(p))
    d.nx.setValue(15); d.ny.setValue(12)
    for i in range(d.method.count()):
        d.method.setCurrentIndex(i)
        m = d.method.currentData()
        assert set(d.opt_widgets) == {o[0] for o in GD.METHOD_OPTIONS[m]}, m
        opts = d.method_options()
        smooth = opts.pop("smoothness", 1.0)
        g = GD.grid_scattered(x, y, z, 15, 12, method=m, smoothness=smooth, **opts)
        assert g.z.shape == (12, 15), m
        assert np.isfinite(g.z).mean() > 0.5, m
    # a typed optional value reaches the method, a bad one is refused
    d.method.setCurrentIndex(d.method.findData("idw"))
    d.opt_widgets["radius"][1].setText("250")
    assert d.method_options()["radius"] == 250.0
    d.opt_widgets["radius"][1].setText("abc")
    import pytest
    with pytest.raises(ValueError):
        d.method_options()
    d.opt_widgets["radius"][1].setText("")
    # the kriging choice and the tension reach grid_scattered from the dialog
    d.method.setCurrentIndex(d.method.findData("mincurv"))
    d.opt_widgets["tension"][1].setValue(0.5)
    assert d.method_options() == {"tension": 0.5}
    d.out.folder.setText(str(tmp_path))
    got = []
    d.resultsReady.connect(got.extend)
    d.run(save=True)
    qtbot.waitUntil(lambda: bool(got), timeout=30000)
    d.close()
