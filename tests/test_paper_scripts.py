"""The scripts in paper/ still run and still give the numbers quoted in the paper's supplement."""
import importlib.util
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "paper", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_supplement_workbook(tmp_path):
    pytest.importorskip("openpyxl")
    from openpyxl import load_workbook
    subprocess.run([sys.executable, os.path.join(ROOT, "paper", "make_supplement_tables.py"), "--out", str(tmp_path)],
                   check=True, capture_output=True)
    wb = load_workbook(tmp_path / "Online_Resource_2_PotensoftPy_file_map.xlsx")
    assert wb["File map"].max_row == 210 and wb["Issues"].max_row == 34
    assert [c.value for c in wb["Issues"]["B"][1:]].count("A") == 8


def test_eskisehir_data_give_the_numbers_of_the_field_example():
    pd = pytest.importorskip("pandas")
    pytest.importorskip("openpyxl")
    import numpy as np
    from potensoft.model2d.project import Project2D
    from potensoft.model3d.project import Project3D
    d = os.path.join(ROOT, "paper", "data", "eskisehir")
    xl = os.path.join(d, "Eskisehir_gravity_reduced.xlsx")
    st = pd.read_excel(xl, "Anomalies")
    stations = st.loc[st["Type (B/S)"] == "S", "Point"].tolist()
    cba = st.loc[st["Type (B/S)"] == "S", "Complete Bouguer anomaly (mGal)"]
    assert len(stations) == 445 and (st["Type (B/S)"] == "B").sum() == 12
    assert len(pd.read_excel(xl, "Readings")) == 580
    assert round(cba.min(), 1) == -70.0 and round(cba.max(), 1) == -30.8
    p2 = Project2D.load(os.path.join(d, "Eskisehir_L1-L5_2D.p2d"))
    assert p2.model("L2").mesh.n == 1547 and p2.inversion["grav"].norm == "L2"
    assert sorted(q for ln in p2.survey.lines for q in ln.station) == sorted(stations)      # no base among the data
    p3 = Project3D.load(os.path.join(d, "Eskisehir_L1-L5_3D.p3d"))
    assert p3.model.mesh.n == 12636 and sorted(p3.survey.station) == sorted(stations)
    # the shipped 2D project is what the workbook gives
    make = _load("make_eskisehir_projects")
    again = make.project_2d(make.stations(d))
    for name, lm in p2.models.items():
        assert np.allclose(again.models[name].props["grav"].values, lm.props["grav"].values, atol=1e-6)


def test_program_reduces_the_survey_from_its_raw_readings(capsys):
    """Readings to complete Bouguer anomaly in the program itself, against the workbook; and every sensor of the 3D
    project at its surveyed height."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("openpyxl")
    import numpy as np
    from potensoft.model3d.model import station_coords
    from potensoft.model3d.project import Project3D
    d = os.path.join(ROOT, "paper", "data", "eskisehir")
    xl = os.path.join(d, "Eskisehir_gravity_reduced.xlsx")
    mod = _load("reproduce_figures")
    mod.reduce_from_readings(pd.read_excel(xl, "Anomalies"), pd.read_excel(xl, "Readings"))
    lines = {what: value for _, what, value in mod.NUMBERS}
    adjusted = [v for k, v in lines.items() if k.startswith("readings adjusted")][0]
    assert "505 unknowns, a posteriori sigma 12.0 uGal" in adjusted and "26.7 microGal" in adjusted
    against = [v for k, v in lines.items() if k.startswith("the program against the workbook")][0]
    assert against.startswith("0.03 and 7.3")
    p3 = Project3D.load(os.path.join(d, "Eskisehir_L1-L5_3D.p3d"))
    up = -station_coords(p3.survey, "grav", p3.model.mesh)[2] - p3.survey.sensor_elevation("grav")
    assert np.abs(up).max() < 2e-3
