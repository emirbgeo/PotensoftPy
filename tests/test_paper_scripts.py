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
    from potensoft.model2d.project import Project2D
    from potensoft.model3d.project import Project3D
    d = os.path.join(ROOT, "paper", "data", "eskisehir")
    xl = os.path.join(d, "Eskisehir_gravity_reduced.xlsx")
    st = pd.read_excel(xl, "Anomalies")
    cba = st["Complete Bouguer anomaly (mGal)"]
    assert (st["Type (B/S)"] == "S").sum() == 445 and (st["Type (B/S)"] == "B").sum() == 12
    assert len(pd.read_excel(xl, "Readings")) == 580
    assert round(cba.min(), 1) == -70.0 and round(cba.max(), 1) == -30.8
    p2 = Project2D.load(os.path.join(d, "Eskisehir_L1-L5_2D.p2d"))
    assert p2.model("L2").mesh.n == 1586 and p2.inversion["grav"].norm == "L2"
    p3 = Project3D.load(os.path.join(d, "Eskisehir_L1-L5_3D.p3d"))
    assert p3.model.mesh.n == 12636 and len(p3.survey) == 457
