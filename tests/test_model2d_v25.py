"""2-D modelling additions of v2.5: per-point sensor heights and borehole lines from tables, PotensoftPy
data files, magnetics inside cells, the flat mesh, polygon remanence and joint gravity and magnetic
polygon fitting."""
import numpy as np

from potensoft.io.datafile import load_survey2d, write_lines
from potensoft.model2d.data import SurveyLine, finish_line, survey_from_rows
from potensoft.model2d.forward import polygon_gz, polygon_mag
from potensoft.model2d.mesh import MeshSettings, build_mesh, default_settings
from potensoft.model2d.model import LineModel, forward, station_coords
from potensoft.model2d.polygons import PolygonModel, invert_polygons


def table_with_borehole():
    header = ["line", "distance", "z", "grav", "mag", "gheight", "mheight"]
    rows = [["0", 5 * i, i % 3, 1 + 0.1 * i, 2 + i, 0, 2] for i in range(12)]
    rows += [["4", 7.7, 0, 1 + 0.01 * k, 2, -k, 2] for k in range(1, 21)]
    roles = {"line": 0, "prpos": 1, "z": 2, "grav": 3, "mag": 4, "gheight": 5, "mheight": 6}
    return survey_from_rows(header, rows, roles)


def test_table_heights_and_borehole_lines():
    sv = table_with_borehole()
    assert [ln.name for ln in sv.lines] == ["0", "4"]
    surf, bh = sv.lines
    assert not surf.borehole and bh.borehole
    assert np.allclose(surf.sensor_elevation("mag") - surf.z, 2.0)
    assert len(bh) == 20 and np.allclose(np.sort(bh.sensor_elevation("grav")), -np.arange(20, 0, -1))
    assert any("borehole" in n for n in sv.notes) and "borehole line 4" in bh.describe()


def test_data_file_keeps_borehole_lines(tmp_path):
    sv = table_with_borehole()
    p = tmp_path / "bh.pspyd"
    write_lines(str(p), sv)
    text = p.read_text()
    assert text.startswith("# PotensoftPy data file") and "potensoftpy-data" in text
    sv2 = load_survey2d(str(p))
    bh = sv2.lines[1]
    assert bh.borehole and len(bh) == 20
    assert np.allclose(np.sort(bh.sensor_elevation("grav")), np.sort(sv.lines[1].sensor_elevation("grav")))


def test_borehole_inside_wide_slab_measures_b():
    """Inside an infinite horizontal slab the 2-D B field is mu0 times the horizontal magnetisation, so
    T = chi F cos^2 I whatever the profile azimuth; outside it is zero."""
    n = 60
    ln = SurveyLine("bh", x=np.zeros(n), y=np.zeros(n), z=np.zeros(n), s=np.zeros(n), mag=np.zeros(n))
    ln.obs.inclination, ln.obs.declination, ln.obs.azimuth, ln.obs.field_nT = 65.0, 5.0, -35.0, 48967.0
    ln.obs_elev["mag"] = -np.arange(1.0, n + 1)
    ln.borehole = True
    finish_line(ln, np.array([[0.0, 0.0], [1.0, 0.0]]))
    mesh = build_mesh(ln, default_settings(ln))
    lm = LineModel.new(mesh)
    xc, zc = mesh.centers
    top, bot = mesh.depths[4], mesh.depths[8]
    lm.props["mag"].values[(zc > top) & (zc < bot)] = 0.05
    T = forward(ln, lm, "mag")
    e = ln.sensor_elevation("mag")
    inside = (-e > top + 1) & (-e < bot - 1)
    outside = (-e < top - 1) | (-e > bot + 1)
    assert np.allclose(T[inside], 0.05 * 48967 * np.cos(np.radians(65)) ** 2, rtol=2e-3)
    assert np.max(np.abs(T[outside])) < 1.0


def test_flat_mesh_keeps_sensor_height():
    s = np.linspace(0, 1000, 11)
    ln = finish_line(SurveyLine("f", x=s, y=0 * s, z=800 + 20 * np.sin(s / 200), s=None, grav=0 * s))
    ln.obs.grav_sensor_height = 1.5
    mesh = build_mesh(ln, MeshSettings(use_topography=False, start_h=20, n_layers=5))
    assert np.ptp(mesh.znode[0]) == 0 and ln.z.min() <= -mesh.znode[0, 0] <= ln.z.max()
    _, zs = station_coords(ln, "grav", mesh)
    assert np.allclose(-zs, -mesh.znode[0, 0] + 1.5)


def two_kind_line():
    s = np.linspace(0, 2000, 41)
    ln = finish_line(SurveyLine("j", x=s, y=0 * s, z=0 * s, s=None, grav=0 * s, mag=0 * s))
    ln.obs.inclination, ln.obs.declination, ln.obs.field_nT, ln.obs.azimuth = 60, 0, 50000, 0
    px, pz = [800, 1200, 1200, 800], [100, 100, 400, 400]
    ln.grav = polygon_gz(ln.s, np.zeros(s.size), px, pz, 0.25)
    ln.mag = polygon_mag(ln.s, np.zeros(s.size), px, pz, 0.03, 50000, 60, 0, 0)
    return ln, px, pz


def test_polygon_remanence_adds_and_round_trips():
    ln, px, pz = two_kind_line()
    pm = PolygonModel(np.zeros((0, 2)))
    pm.add_polygon(list(zip(px, pz)), susceptibility=0.03)
    p = pm.polygons[0]
    p.remanent_Am, p.rem_inclination, p.rem_declination = 2.0, -30.0, 40.0
    expected = polygon_mag(ln.s, np.zeros(len(ln)), px, pz, 0.03, 50000, 60, 0, 0, -30.0, 40.0, 2.0)
    assert np.allclose(pm.forward(ln, "mag"), expected, atol=1e-9)
    q = PolygonModel.from_dict(pm.to_dict())
    assert q.polygons[0].remanent_Am == 2.0 and np.allclose(q.forward(ln, "mag"), expected)


def test_joint_polygon_fit_recovers_both_properties():
    ln, px, pz = two_kind_line()
    pm = PolygonModel(np.zeros((0, 2)))
    pm.add_polygon(list(zip(px, pz)), density=0.1, susceptibility=0.01)
    res = invert_polygons(ln, pm, "joint", "P", iterations=20, uncertainty={"grav": 0.01, "mag": 1.0}, fit_dc=False)
    assert res["joint"] and res["rms"]["grav"] < 0.01 and res["rms"]["mag"] < 1.0
    assert abs(pm.polygons[0].density - 0.25) < 1e-3 and abs(pm.polygons[0].susceptibility - 0.03) < 1e-4
    # the single-kind call keeps its old result shape
    r1 = invert_polygons(ln, pm, "grav", "P", iterations=2, uncertainty=0.01, fit_dc=False)
    assert isinstance(r1["rms"], float) and r1["unit"] == "mGal"
