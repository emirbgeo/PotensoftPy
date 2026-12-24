"""GUI of the 2-D modelling window (offscreen): data in, inversion of a line and of all lines, editing,
polygons, operations, dialogs, fence diagram and slices."""
import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

from PySide6.QtWidgets import QMessageBox  # noqa: E402

from test_gui import wait, win  # noqa: E402,F401  (fixture)

from potensoft.model2d.data import Survey, SurveyLine, finish_line  # noqa: E402
from potensoft.model2d.forward import polygon_gz  # noqa: E402


def three_lines():
    sv = Survey()
    for j, y0 in enumerate((0.0, 800.0, 1600.0)):
        s = np.linspace(0, 6000, 41)
        z = 900 + 20 * np.sin(s / 900)
        ln = finish_line(SurveyLine(f"L{j + 1}", x=1000 + s, y=np.full(s.size, 4000 + y0), z=z, s=None, grav=0 * s,
                                    station=[f"L{j + 1}-P{i}" for i in range(s.size)]))
        ln.grav = polygon_gz(ln.s, -ln.z, [2500, 3500, 3500, 2500], [-700 + 100 * j, -700 + 100 * j, 0, 0], 0.25) - 30
        ln.original = {}
        ln.keep_original()
        sv.lines.append(ln)
    return sv


class _Ev:
    def __init__(self, x, y, button=1, key=None, inaxes=None):
        self.xdata, self.ydata, self.button, self.key, self.inaxes = x, y, button, key, inaxes


@pytest.fixture
def w2(win, qtbot, monkeypatch):  # noqa: F811
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    w = win.run_op("model2d")
    assert w is not None
    w._take_survey(three_lines(), False)
    wait(qtbot, 100)
    return w


def run_and_wait(w, qtbot, fn):
    fn()
    for _ in range(600):
        wait(qtbot, 50)
        if not w.busy:
            break
    assert not w.busy


def test_menu_entry_and_import(w2):
    assert w2.line_box.count() == 3 and w2.current == "L1"
    assert w2.lm.mesh.n > 100
    assert "L1" in w2.result_box.toPlainText()


def test_invert_line_all_lines_and_views(w2, qtbot):
    st = w2.settings
    st.uncertainty = 0.05
    st.lower, st.upper = -0.1, 0.4
    w2._load_settings()
    run_and_wait(w2, qtbot, w2.run_line)
    txt = w2.result_box.toPlainText()
    assert "RMS" in txt and "Cells at a limit" in txt
    assert (w2.current, "grav") in w2.last_result
    run_and_wait(w2, qtbot, w2.run_all)
    assert len(w2.project.models) == 3
    assert "3 lines inverted" in w2.result_box.toPlainText()
    from potensoft.gui.model2d.views import FenceWindow, GraphicsMapWindow, SlicesWindow
    f = FenceWindow(w2.project, "grav", w2)
    f.plane.setChecked(True)
    f.draw()
    s = SlicesWindow(w2.project, "grav", w2)
    assert s.grid is not None and np.isfinite(s.grid.z).any()
    s.correlate()
    assert s.corr.rowCount() == 4
    GraphicsMapWindow(w2.project, "grav", w2).draw()
    w2.show_methods()
    for d in (f, s):
        d.close()


def test_selection_editing_and_undo(w2):
    lm = w2.lm
    w2._rect_done(_Ev(2000, 700), _Ev(4000, 300))
    assert w2.selection is not None and w2.selection.sum() > 0
    w2.value_box.setValue(0.123)
    w2.sel_set()
    assert np.allclose(lm.props["grav"].values[w2.selection], 0.123)
    w2.sel_fix(True)
    assert lm.props["grav"].fixed[w2.selection].all()
    w2.undo()
    w2.undo()
    assert np.allclose(w2.lm.props["grav"].values, 0.0)
    w2.mode_box.setCurrentIndex([k for k, _ in __import__("potensoft.gui.model2d.window", fromlist=["x"]).EDIT_MODES].index("paint"))
    w2._press(_Ev(3000, 500, 1, inaxes=w2.sec_ax))
    assert np.isclose(w2.lm.props["grav"].values.max(), 0.123)


def test_polygon_mode_and_inversion(w2, qtbot):
    from potensoft.gui.model2d.window import EDIT_MODES
    keys = [k for k, _ in EDIT_MODES]
    w2.mode_box.setCurrentIndex(keys.index("poly_add"))
    assert w2.lm.mode == "polygons"
    w2.value_box.setValue(0.1)
    for x, y in ((2400, 900), (3600, 900), (3600, 300), (2400, 300)):
        w2._press(_Ev(x, y, 1, inaxes=w2.sec_ax))
    w2._press(_Ev(2400, 300, 3, inaxes=w2.sec_ax))
    assert len(w2.lm.polygons.polygons) == 1
    w2.poly_mode.setCurrentIndex(0)                      # properties
    w2.settings.uncertainty = 0.05
    run_and_wait(w2, qtbot, w2.run_line)
    assert "Polygon inversion" in w2.result_box.toPlainText()
    assert 0.1 < w2.lm.polygons.polygons[0].density < 0.6


def test_operations_and_dialogs(w2, qtbot):
    ln = w2.line
    g0 = ln.grav.copy()
    w2.op_median()
    assert abs(np.median(ln.grav)) < 1e-9
    w2.op_despike()
    w2.op_original()
    assert np.allclose(ln.grav, g0)
    w2.op_calc_to_obs()
    assert np.allclose(ln.grav, 0.0)
    w2.op_original()
    from potensoft.gui.model2d import dialogs as DG
    from potensoft.gui.model2d import views as VW
    m = DG.MeshDialog(ln, w2.lm.mesh.settings, w2)
    ms = m.settings()
    assert ms.n_layers == w2.lm.mesh.nl
    assert "cells" in m.desc.text()
    o = DG.ObservationDialog(ln, w2)
    o.gh.setValue(1.5)
    o.apply_to(ln)
    assert ln.obs.grav_sensor_height == 1.5
    d = DG.DataEditorDialog(ln, w2)
    d.accept()
    sl = DG.SurveyLinesDialog(w2.project.survey, w2)
    sl.path = [(2000.0, 3900.0), (2000.0, 5700.0)]
    sl.band.setValue(200)
    sl.create()
    assert w2.project.survey.lines[-1].name.startswith("N")
    cs = DG.CellSummaryDialog(w2.lm.mesh, np.linspace(0, 1, w2.lm.mesh.n), w2)
    mode, lab, vals = cs.result()
    assert mode == "blocks" and lab.max() > 0
    VW.Euler2DWindow(ln, "grav", w2).close()
    VW.PseudoSectionWindow(ln, "grav", w2).close()
    w2.lm.push_buffer("zero", "grav")
    VW.BufferWindow(ln, w2.lm, w2).close()


def test_import_dialog_and_project_save(w2, tmp_path):
    p = tmp_path / "t.csv"
    rows = ["hat,nokta,x,y,kot,cba"]
    for L in (1, 2):
        for i in range(8):
            rows.append(f"{L},P{i},{500 + 100 * i},{1000 * L},{850 + i},{-40 + i}")
    p.write_text("\n".join(rows))
    from potensoft.gui.model2d.dialogs import ImportTableDialog
    dlg = ImportTableDialog(w2, str(p))
    roles = dlg.roles()
    assert roles["line"] == 0 and roles["grav"] == 5 and roles["z"] == 4
    dlg.accept()
    assert dlg.survey is not None and dlg.survey.names() == ["1", "2"]
    w2.project.save(str(tmp_path / "a.p2d"))
    from potensoft.model2d.project import Project2D
    assert Project2D.load(str(tmp_path / "a.p2d")).survey.names()[:3] == ["L1", "L2", "L3"]
