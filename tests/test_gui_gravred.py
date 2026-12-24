"""GUI test of the gravity reduction tools: readings in the Bursa spreadsheet layout, bases, drift,
UTM positions, terrain correction from local SRTM tiles, anomalies, export and gridding."""
import os
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytest.importorskip("openpyxl")

from PySide6.QtCore import QThreadPool  # noqa: E402

from test_gravred import _make_tiles, _synthetic_survey, _write_turkish_xlsx, _write_xlsx  # noqa: E402
from test_gui import win  # noqa: E402,F401  (fixture)


def wait_for(qtbot, cond, timeout=60.0):
    t = time.time()
    while not cond():
        QThreadPool.globalInstance().waitForDone(50)
        qtbot.wait(30)
        assert time.time() - t < timeout, "timed out"


def test_raw_to_complete_bouguer_dialog(win, qtbot, tmp_path):  # noqa: F811
    rows, true = _synthetic_survey(drift_per_hour=0.01)
    xlsx = tmp_path / "survey.xlsx"
    _write_xlsx(xlsx, rows)
    paths, _ = _make_tiles(str(tmp_path / "dem"), lats=(40,), lons=(28, 29))

    win.state.settings.remove("gravred")
    dlg = win.run_op("gravred")
    assert dlg is not None
    dlg.load_field(str(xlsx))
    assert dlg.fd is not None and len(dlg.fd) == len(rows)
    assert dlg.crsbox.kind.currentData() == "utm"          # projected coordinates recognised
    names = [dlg.bases.item(i, 0).text() for i in range(dlg.bases.rowCount())]
    assert names == ["BAZ-1", "BAZ-2"]
    dlg.set_base_value("BAZ-1", true["BAZ-1"])
    for method in ("classic", "network"):
        dlg.method.setCurrentIndex(dlg.method.findData(method))
        dlg.reduce()
        assert dlg.drift.method == method
        assert dlg.drift.base_values["BAZ-2"] == pytest.approx(true["BAZ-2"], abs=1e-6)
    assert "BAZ-2" in dlg.report.toPlainText()
    assert dlg.qc == [] and "nothing unusual" in dlg.report.toPlainText()
    dlg.reject_edit.setText("A3 2024-05-10")
    dlg.reduce()
    assert "A3" not in [s["site"] for s in dlg.drift.sites]
    assert any(n.startswith("Rejected 1 reading") for n in dlg.drift.notes)
    dlg.reject_edit.setText("")
    dlg.reduce()

    dlg.crsbox.zone.setValue(35)
    dlg.htype.setCurrentIndex(dlg.htype.findData("orthometric"))
    dlg.locate()
    st = dlg.st
    assert st["ok"].all()
    assert np.all((st["lon"] > 28.7) & (st["lon"] < 28.9)) and np.all((st["lat"] > 40.1) & (st["lat"] < 40.3))

    # anomalies without terrain first
    dlg.compute()
    assert "complete_bouguer_anomaly" not in dlg.anom.columns
    assert "spherical_bouguer_anomaly" in dlg.anom.columns

    dlg.dem.local.setChecked(True)
    for p in paths:
        dlg.dem.files.addItem(p)
    dlg.radius.setValue(5.0)
    dlg.rfine.setValue(1.0)
    dlg.rmed.setValue(3.0)
    # the synthetic stations do not sit on the synthetic DEM (spread of about 40 m): the guard stops
    asked = []
    dlg._continue_despite = lambda problem: asked.append(problem) or False
    dlg.compute_terrain()
    wait_for(qtbot, lambda: asked and dlg.tc_btn.isEnabled())
    assert dlg.terrain is None and "tc1" not in dlg.st
    assert "NOT COMPUTED" in dlg.report.toPlainText() and "UTM zone" in asked[0]
    # ... and goes on when told to, saying so in the report
    dlg._continue_despite = lambda problem: True
    dlg.compute_terrain()
    wait_for(qtbot, lambda: dlg.terrain is not None and dlg.tc_btn.isEnabled())
    assert "COMPUTED DESPITE THE WARNING" in dlg.report.toPlainText()
    assert np.all(np.isfinite(dlg.st["tc1"])) and np.all(dlg.st["tc1"] >= -1e-6)
    assert "TERRAIN" in dlg.report.toPlainText()

    dlg.estimate_density("nettleton")
    dlg.estimate_density("parasnis")
    dlg.estimate_density("parasnis_plane")
    assert "DENSITY Parasnis + plane" in dlg.report.toPlainText()
    dlg.density.setValue(2.40)
    dlg.compute()
    c = dlg.anom.columns
    assert "complete_bouguer_anomaly" in c and np.all(np.isfinite(c["complete_bouguer_anomaly"]))
    assert np.allclose(c["terrain_corr"], 2.40 * dlg.st["tc1"] + (2.40 - 1.03) * dlg.st["fill1"])

    out = tmp_path / "cba.xlsx"
    dlg.write_table(str(out))
    import openpyxl
    ws = openpyxl.load_workbook(out).active
    assert ws.cell(1, 1).value == "station" and ws.max_row == len(c["station"]) + 1
    dlg.write_table(str(tmp_path / "cba.csv"))
    assert (tmp_path / "cba.csv").read_text().startswith("station,")

    dlg.grid_anomaly()
    xyz = os.path.join(win.state.folder, "complete_bouguer_anomaly.xyz")
    assert os.path.exists(xyz)
    assert dlg._grid_dialog.data is not None
    dlg._grid_dialog.close()
    QThreadPool.globalInstance().waitForDone(20000)


def test_ggm_terrain_dialog(win, qtbot, tmp_path):  # noqa: F811
    paths, _ = _make_tiles(str(tmp_path / "dem"), lats=(40,), lons=(29, 30))
    lon = np.linspace(29.50, 29.70, 5)
    lat = np.linspace(40.45, 40.60, 5)
    gdf = tmp_path / "eigen.gdf"
    with open(gdf, "w") as f:
        f.write("generating_institute gfz\nmodelname EIGEN-6C4\nfunctional gravity_anomaly_bg\n"
                "unit mgal\nmax_used_degree 2190\nend_of_head ====\n")
        for la in lat[::-1]:
            for lo in lon:
                f.write(f"{lo:.4f} {la:.4f} {50 + lo - la:.4f}\n")
    dlg = win.run_op("ggm_tc")
    dlg.load(str(gdf))
    assert dlg.nmax.value() == 2190
    dlg.radius.setValue(25.0)
    dlg.dem.local.setChecked(True)
    for p in paths:
        dlg.dem.files.addItem(p)
    dlg.run()
    wait_for(qtbot, lambda: dlg.res is not None and dlg.go.isEnabled(), timeout=120)
    for suffix in ("_tc", "_cba", "_H"):
        assert os.path.exists(str(tmp_path / f"eigen{suffix}.grd"))
    assert np.nanmax(dlg.res.tc) > 0


def test_column_choice_header_row_and_memory(win, qtbot, tmp_path):  # noqa: F811
    win.state.settings.remove("gravred")
    rows, true = _synthetic_survey(drift_per_hour=0.0)
    p = tmp_path / "olcum.xlsx"
    _write_turkish_xlsx(p, rows)
    dlg = win.run_op("gravred")
    dlg.load_field(str(p))
    assert dlg.sheet.currentText() == "Olcumler" and dlg.sheet.isVisible()
    assert dlg.header_row.currentData() == 2
    assert dlg.fd is not None and dlg.fd.meta["columns"]["station"] == "Nokta No"
    assert dlg.col["reading"].currentText().startswith("G: Okuma (mGal)")
    # a wrong header row: no exception, a message, nothing read
    dlg.header_row.setCurrentIndex(1)
    dlg.reread()
    assert dlg.fd is None and "Read with these columns" in dlg.file_info.text()
    dlg.header_row.setCurrentIndex(2)
    # swap x and y by hand: remembered for files with the same headers
    dlg.col["x"].setCurrentIndex(dlg.col["x"].findData(4))
    dlg.col["y"].setCurrentIndex(dlg.col["y"].findData(3))
    dlg.reread()
    north = np.array([r[4] for r in rows], float)
    assert np.allclose(dlg.fd.x, north)
    dlg.close()
    dlg2 = win.run_op("gravred")
    dlg2.load_field(str(p))
    assert dlg2.col["x"].currentData() == 4 and np.allclose(dlg2.fd.x, north)
    # settings and the base value typed for this file come back
    dlg2.set_base_value("BAZ-1", true["BAZ-1"])
    dlg2.crsbox.zone.setValue(35)
    dlg2.reduce()
    dlg2.close()
    dlg3 = win.run_op("gravred")
    assert dlg3.crsbox.zone.value() == 35
    dlg3.load_field(str(p))
    assert dlg3.base_values()["BAZ-1"] == pytest.approx(true["BAZ-1"], abs=1e-4)
    # rejections typed for this file come back with it
    dlg3.reject_edit.setText("A3 2024-05-10")
    dlg3.reduce()
    dlg3.close()
    dlg4 = win.run_op("gravred")
    dlg4.load_field(str(p))
    assert dlg4.reject_edit.text() == "A3 2024-05-10"
    dlg4.close()


def test_wrong_utm_zone_is_caught_before_terrain_correction(win, qtbot, tmp_path):  # noqa: F811
    """Coordinates read in the wrong UTM zone put the survey 500 km away: the station heights no
    longer match the DEM and the terrain correction must not be computed silently."""
    win.state.settings.remove("gravred")
    rows, true = _synthetic_survey(drift_per_hour=0.0)
    paths, surf = _make_tiles(str(tmp_path / "dem"), lats=(40,), lons=(28, 29))
    paths36, _ = _make_tiles(str(tmp_path / "dem36"), lats=(40,), lons=(34, 35),
                             surf=lambda lo, la: 900 + 150 * np.sin(8 * lo) * np.cos(8 * la))
    from potensoft.gravred.geodesy import CRS
    lon35, lat35 = CRS.utm(35, True).to_geographic(np.array([r[3] for r in rows]), np.array([r[4] for r in rows]))
    rows = [[nm, r, t, x, y, float(surf(lo, la))] for (nm, r, t, x, y, z), lo, la in zip(rows, lon35, lat35)]
    xlsx = tmp_path / "survey.xlsx"
    _write_xlsx(xlsx, rows)
    dlg = win.run_op("gravred")
    dlg.load_field(str(xlsx))
    dlg.set_base_value("BAZ-1", true["BAZ-1"])
    dlg.reduce()
    dlg.radius.setValue(5.0); dlg.rfine.setValue(1.0); dlg.rmed.setValue(3.0)
    dlg.dem.local.setChecked(True)
    # right zone: heights match the DEM, no question asked
    dlg.crsbox.zone.setValue(35)
    dlg.locate()
    assert "28.8" in dlg.status.text() or "28.9" in dlg.status.text()
    for p in paths:
        dlg.dem.files.addItem(p)
    asked = []
    dlg._continue_despite = lambda problem: asked.append(problem) or False
    dlg.compute_terrain()
    wait_for(qtbot, lambda: dlg.terrain is not None and dlg.tc_btn.isEnabled())
    assert not asked and abs(dlg.offset.value()) < 1.0
    # wrong zone (36): stopped
    dlg.crsbox.zone.setValue(36)
    dlg.locate()
    dlg.dem.files.clear()
    for p in paths36:
        dlg.dem.files.addItem(p)
    dlg.compute_terrain()
    wait_for(qtbot, lambda: asked and dlg.tc_btn.isEnabled())
    assert "tc1" not in dlg.st and "NOT COMPUTED" in dlg.report.toPlainText()
    # the zone used for this file comes back with the file
    dlg.crsbox.zone.setValue(35)
    dlg.locate()
    dlg.close()
    dlg2 = win.run_op("gravred")
    dlg2.crsbox.zone.setValue(36)
    dlg2.load_field(str(xlsx))
    assert dlg2.crsbox.zone.value() == 35 and "last used for this file" in dlg2.file_info.text()
    dlg2.close()
