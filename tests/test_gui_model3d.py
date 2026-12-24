"""GUI of the 3-D modelling window (offscreen): data in, inversion, slices and editing, operations,
equivalent layer, Euler, 3-D view, buffer, exports and project round trip."""
import os

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

from PySide6.QtWidgets import QMessageBox  # noqa: E402

from test_gui import wait, win  # noqa: E402,F401  (fixture)

from potensoft.model3d.data import synthetic_survey  # noqa: E402
from potensoft.model3d.forward import prism_gz, prism_mag  # noqa: E402

BOX = [np.array([v]) for v in (900.0, 1300.0, 800.0, 1200.0)]


def areal_survey():
    sv = synthetic_survey(0, 2000, 0, 2000, 15, 15, elevation=850.0)
    sv.z = 850 + 20 * np.sin(sv.x / 700)
    top, bot = -(850 - 150), -(850 - 600)
    sv.grav = prism_gz(sv.x, sv.y, -sv.z, *BOX, np.array([top]), np.array([bot]), 0.25)[:, 0] - 12.0
    sv.mag = prism_mag(sv.x, sv.y, -sv.z, *BOX, np.array([top]), np.array([bot]), 0.03, 50000, 60, 5)[:, 0]
    sv.obs.inclination, sv.obs.declination = 60, 5
    sv.original = {"grav": sv.grav.copy(), "mag": sv.mag.copy()}
    return sv


class _Ev:
    def __init__(self, x, y, button=1, key=None, inaxes=None, dblclick=False):
        self.xdata, self.ydata, self.button, self.key, self.inaxes, self.dblclick = x, y, button, key, inaxes, dblclick


@pytest.fixture
def w3(win, qtbot, monkeypatch):  # noqa: F811
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    w = win.run_op("model3d")
    assert w is not None
    w._new_project(areal_survey())
    wait(qtbot, 100)
    return w


def run_and_wait(w, qtbot, fn, limit=2400):
    fn()
    for _ in range(limit):
        wait(qtbot, 50)
        if not w.busy:
            break
    assert not w.busy


def test_open_and_slices(w3):
    assert w3.model.mesh.n > 500
    assert "stations" in w3.result_box.toPlainText()
    for o in ("XY", "XZ", "YZ"):
        w3.orient_box.setCurrentIndex(w3.orient_box.findData(o))
        assert len(w3._cells) > 0
    w3.display.setCurrentIndex(1)
    w3.orient_box.setCurrentIndex(0)


def test_invert_gravity_and_edit(w3, qtbot):
    st = w3.settings
    st.uncertainty, st.lower, st.upper = 0.05, -0.1, 0.4
    w3._load_settings()
    run_and_wait(w3, qtbot, w3.run_inversion)
    r = w3.last_result["grav"]
    assert abs(r.stats["chi"] - 1.0) < 0.05
    assert "Misfit" in w3.result_box.toPlainText()
    # paint a cell on the plan slice and undo
    w3.mode_box.setCurrentIndex(w3.mode_box.findData("paint"))
    c = w3._centres()[len(w3._cells) // 2]
    i = w3._cell_at(*c)
    w3.value_box.setValue(0.33)
    w3._press(_Ev(c[0], c[1], 1, inaxes=w3.sec_ax))
    assert abs(w3.model.props["grav"].values[i] - 0.33) < 1e-9
    w3.undo()
    assert w3.model.props["grav"].values[i] != 0.33
    # rectangle selection, fix, free
    w3._rect_done(_Ev(c[0] - 300, c[1] - 300), _Ev(c[0] + 300, c[1] + 300))
    assert w3.selection.sum() > 0
    w3.sel_fix(True)
    assert w3.model.props["grav"].fixed.sum() > 0
    w3.free_all()
    assert not w3.model.props["grav"].fixed.any()
    # double click jumps to a section through the cell
    w3.mode_box.setCurrentIndex(w3.mode_box.findData("inspect"))
    w3._press(_Ev(c[0], c[1], 1, inaxes=w3.sec_ax, dblclick=True))
    assert w3.orient == "XZ"
    w3.buffer_save = lambda: w3.model.push_buffer("a", "grav")
    w3.buffer_save()
    assert len(w3.model.buffer) == 1
    w3.view_iterations()
    w3.show_methods()


def test_operations_layer_euler_and_views(w3, qtbot):
    from potensoft.gui.model3d.views import EquivalentLayerWindow, Euler3DWindow, View3DWindow
    w3.kind_box.setCurrentIndex(1)
    assert w3.kind == "mag"
    v0 = w3.survey.mag.copy()
    w3._apply_values(w3._d() - 5.0, "test shift")
    assert np.allclose(w3.survey.mag, v0 - 5.0)
    w3.op_original()
    assert np.allclose(w3.survey.mag, v0)
    el = EquivalentLayerWindow(w3.survey, "mag", w3)
    el.auto.setChecked(True)
    el.calculate()
    for _ in range(600):
        wait(qtbot, 50)
        if el.products is not None:
            break
    assert el.layer is not None and el.layer.rms_error < 5
    el.show.setCurrentIndex(el.show.findData("rtp"))
    el.draw()
    eu = Euler3DWindow(w3.survey, "mag", parent=w3)
    eu.idx[3.0].setChecked(True)
    eu.calculate()
    for _ in range(600):
        wait(qtbot, 50)
        if eu.sol is not None:
            break
    assert eu.sol is not None and eu.sol.x.size > 0
    v = View3DWindow(w3.survey, w3.model, "mag", w3)
    v.mode.setCurrentIndex(1)
    v.draw()
    for d in (el, eu, v):
        d.close()


def test_project_round_trip_and_exports(w3, tmp_path):
    from potensoft.model3d import project as PJ
    w3.model.props["grav"].values[:] = 0.01
    p = str(tmp_path / "a.p3d")
    w3.project.save(p)
    q = PJ.Project3D.load(p)
    assert q.model.mesh.n == w3.model.mesh.n
    assert np.allclose(q.model.props["grav"].values, 0.01)
    PJ.write_vtk(str(tmp_path / "m.vtk"), w3.model, core_only=True)
    paths = PJ.write_surfer_slices(str(tmp_path), w3.model, "grav", [700.0, 500.0])
    assert all(os.path.exists(x) for x in paths)
