"""2-D modelling and inversion: forward kernels, solver, inversion, processing, volume, io."""
import json
import os

import numpy as np
import pytest

from potensoft.core.prism import Prism, prism_fields
from potensoft.model2d import processing as PR
from potensoft.model2d.data import SurveyLine, finish_line, line_from_points, read_survey_table, Survey
from potensoft.model2d.forward import mesh_kernels, polygon_gz, polygon_mag, rectangle_gz
from potensoft.model2d.inversion import InversionSettings, invert, smallest_bound
from potensoft.model2d.mesh import MeshSettings, build_mesh
from potensoft.model2d.model import LineModel, forward, kernel
from potensoft.model2d.polygons import PolygonModel, invert_polygons, layered_model
from potensoft.model2d.project import Project2D, export_line, section_grid, write_dxf
from potensoft.model2d.solver import BoxQP, smallest_feasible_bound
from potensoft.model2d.volume import horizontal_slice, section_geometry, slice_correlation

# Line 42 of the project's reference notes (observed anomaly, mGal) and the expected results quoted there
OBS42 = np.array([
    39.13, 39.64, 40.12, 38.95, 35.78, 30.45, 23.04, 14.00, 4.03, -5.91, -14.82, -21.79, -26.16, -27.65, -26.36, -22.72,
    -17.50, -11.59, -5.95, -1.48, 1.05, 1.10, -1.54, -6.67, -13.67, -21.45, -28.58, -33.49, -34.76, -31.49, -23.59,
    -12.01, 1.31, 13.64, 22.03, 23.84, 17.44, 2.65, -19.05, -44.68, -70.37, -92.04, -106.33, -111.33, -106.92, -94.89,
    -78.43, -61.39, -47.44, -39.19, -37.67, -42.22, -50.68, -60.09, -67.41, -70.33, -67.70, -59.87, -48.39, -35.69,
    -24.33, -16.49, -13.41, -15.33, -21.35, -29.96, -39.26, -47.51, -53.46, -56.48, -56.57, -54.29, -50.39, -45.77,
    -41.18, -37.14, -34.00, -31.92, -30.91, -30.97, -31.95, -33.71, -35.98, -38.38, -40.51, -41.94, -42.34, -41.57,
    -39.69, -37.01, -33.94, -30.96, -28.42, -26.49, -25.04, -23.71, -22.01, -19.44, -15.64, -10.56])
DX42 = 176500.0 / 99.0


def line42():
    s = np.arange(100) * DX42
    ln = SurveyLine("42", x=322500 + s, y=np.full(100, 4095000.0), z=np.zeros(100), s=None, grav=OBS42.copy())
    return finish_line(ln)


def mesh42(pad=12, factor=1.12, ext=300e3):
    return build_mesh(line42(), MeshSettings(pad_cells=pad, start_h=891.41, factor=factor, n_layers=13,
                                             infinite_borders=ext > 0, edge_extension=ext))


# ============================================================================ forward
def test_polygon_gravity_against_closed_forms():
    xs = np.linspace(-20000, 20000, 41)
    zs = np.full(xs.size, -50.0)
    g = polygon_gz(xs, zs, [-8000, 8000, 8000, -8000], [0, 0, 12300, 12300])
    assert np.allclose(g, rectangle_gz(xs, zs, -8000, 8000, 0, 12300), atol=1e-9)
    slab = polygon_gz([0], [0], [-5e7, 5e7, 5e7, -5e7], [0, 0, 1000, 1000])[0]
    assert abs(slab - 41.934) < 0.01                    # 2 pi G rho t, 1 km, 1 g/cm3
    block = rectangle_gz(np.array([0.0]), np.array([0.0]), -8000, 8000, 0, 12300)[0]
    assert abs(block - 318.9) < 0.1                     # value quoted in the notes
    # vertex order does not matter
    g2 = polygon_gz(xs, zs, [-8000, -8000, 8000, 8000], [0, 12300, 12300, 0])
    assert np.allclose(g, g2)


@pytest.mark.parametrize("azimuth", [90.0, 0.0])
def test_polygon_fields_against_long_3d_prism(azimuth):
    """A 4000 km long prism of the independent 3-D code equals the 2-D body."""
    xe = np.linspace(-6, 6, 25)
    I, D, F, chi = 55.0, 20.0, 48000.0, 0.01
    M = chi * F * 1e-9 / (4e-7 * np.pi)
    if azimuth == 90:
        p = Prism(0, 0, 2.0, 4000.0, 0.5, 3.0, density=0.3, magnetization=M, mag_inc=I, mag_dec=D)
        e, n = xe, 0 * xe
    else:
        p = Prism(0, 0, 4000.0, 2.0, 0.5, 3.0, density=0.3, magnetization=M, mag_inc=I, mag_dec=D)
        e, n = 0 * xe, xe
    r = prism_fields(e, n, 0.0, [p], I, D, ("gz", "tt"), "km")
    P = ([-1000, 1000, 1000, -1000], [500, 500, 3000, 3000])
    g2 = polygon_gz(xe * 1000, 0 * xe, *P, 0.3)
    t2 = polygon_mag(xe * 1000, 0 * xe, *P, chi, F, I, D, azimuth)
    assert np.max(np.abs(r["gz"] - g2)) < 1e-4
    assert np.max(np.abs(r["tt"] - t2)) < 1e-3
    assert np.ptp(t2) > 50


def test_mesh_kernels_equal_sum_of_polygons_with_topography():
    s = np.linspace(0, 2000, 11)
    ln = finish_line(SurveyLine("t", x=s, y=0 * s, z=50 + 30 * np.sin(s / 400), s=None, grav=0 * s, mag=0 * s))
    ln.obs.mag_sensor_height = 1.0
    mesh = build_mesh(ln, MeshSettings(start_h=40, factor=1.3, n_layers=5, pad_cells=2, topo_coefficient=0.5,
                                       infinite_borders=False))
    Kg = kernel(ln, mesh, "grav")
    Km = kernel(ln, mesh, "mag")
    from potensoft.model2d.model import station_coords
    for kind, K in (("grav", Kg), ("mag", Km)):
        xs, zs = station_coords(ln, kind, mesh)
        for i in (0, 7, mesh.n // 2, mesh.n - 1):
            px, pz = mesh.cell_polygon(i)
            ref = polygon_gz(xs, zs, px, pz) if kind == "grav" else \
                polygon_mag(xs, zs, px, pz, 1.0, ln.obs.field_nT, ln.obs.inclination, ln.obs.declination, ln.azimuth)
            assert np.allclose(K[:, i], ref, atol=1e-9)
    # cells follow the relief at the top and flatten towards the base (coefficient 0.5)
    assert np.ptp(mesh.znode[0]) > np.ptp(mesh.znode[-1])


def test_gradient_data_type():
    s = np.linspace(-1000, 1000, 21)
    ln = finish_line(SurveyLine("g", x=s, y=0 * s, z=0 * s, s=None, grav=0 * s))
    mesh = build_mesh(ln, MeshSettings(start_h=50, factor=1.2, n_layers=6, pad_cells=2))
    K = kernel(ln, mesh, "grav")
    ln.obs.grav_type, ln.obs.grav_gradient_base = "dz", 0.5
    Kd = kernel(ln, mesh, "grav")
    from potensoft.model2d.model import station_coords
    xs, zs = station_coords(ln, "grav", mesh)
    i = mesh.index(2, 10)
    px, pz = mesh.cell_polygon(i)
    gradiometer = (polygon_gz(xs, zs, px, pz) - polygon_gz(xs, zs - 0.5, px, pz)) / 0.5   # lower minus upper sensor
    point = (polygon_gz(xs, zs + 0.5e-3, px, pz) - polygon_gz(xs, zs - 0.5e-3, px, pz)) / 1e-3
    assert np.allclose(Kd[:, i], gradiometer, atol=1e-12)
    assert np.max(np.abs(Kd[:, i] - point)) < 1e-2 * np.max(np.abs(point))
    assert not np.allclose(K, Kd)


# ============================================================================ solver and notes test vectors
def test_notes_line42_fixed_tradeoff_and_bounds():
    ln = line42()
    mesh = mesh42()
    lm = LineModel.new(mesh)
    for bound, exp_rms, exp_miss in ((0.25, 0.821, -4.14), (0.30, 0.471, -2.21), (0.35, 0.397, -1.59)):
        st = InversionSettings(kind="grav", tradeoff="fixed", absolute=True, smoothing=348.0, smallness=0.0,
                               lower=-bound, upper=bound, dc="fixed", uncertainty=1.0)
        r = invert(ln, LineModel.new(mesh), st)
        miss = (OBS42 - r.calc)[OBS42.argmin()]
        assert abs(r.stats["rms"] - exp_rms) < 0.01 and abs(miss - exp_miss) < 0.05
    st = InversionSettings(kind="grav", tradeoff="target", uncertainty=1.5, smallness=0.0, lower=-0.3, upper=0.3,
                           dc="fixed")
    r = invert(ln, lm, st)
    assert abs(r.stats["rms"] - 1.5) < 0.01
    assert abs(r.model.min() + 0.3) < 1e-6 and abs(r.model.max() - 0.3) < 1e-6
    assert abs(r.stats["max_abs"] - 5.5) < 0.2
    assert r.stats["saturation"]["n_at_limit"] > 0


def test_notes_smallest_bound():
    ln = line42()
    A = kernel(ln, mesh42(), "grav")
    assert abs(smallest_feasible_bound(A, OBS42, 3.0) - 0.177) < 0.003
    assert abs(smallest_feasible_bound(A, OBS42, 3.0, pointwise=True) - 0.212) < 0.003
    Ao = kernel(ln, build_mesh(ln, MeshSettings(pad_cells=1, start_h=891.41, factor=1.01, n_layers=13,
                                                infinite_borders=False)), "grav")
    assert abs(smallest_feasible_bound(Ao, OBS42, 3.0) - 0.243) < 0.003


def test_box_qp_against_lbfgsb():
    from scipy.optimize import minimize
    import scipy.sparse as sp
    rng = np.random.default_rng(1)
    A = rng.normal(size=(15, 40))
    y = rng.normal(size=15) * 3
    D = sp.diags([-np.ones(39), np.ones(39)], [0, 1], shape=(39, 40))
    Q = (D.T @ D + 1e-3 * sp.identity(40)).tocsr()
    qp = BoxQP(A, y, Q, -0.2, 0.3)
    x = qp.solve(0.5)

    def f(v):
        r = A @ v - y
        return r @ r + 0.5 * v @ (Q @ v), 2 * A.T @ r + 2 * 0.5 * (Q @ v)
    ref = minimize(f, np.zeros(40), jac=True, method="L-BFGS-B", bounds=[(-0.2, 0.3)] * 40,
                   options=dict(ftol=1e-15, gtol=1e-12, maxiter=50000))
    assert qp.objective(x, 0.5, np.zeros(40)) <= ref.fun + 1e-7
    assert np.all(x >= -0.2 - 1e-12) and np.all(x <= 0.3 + 1e-12)


# ============================================================================ inversion behaviour
def synthetic_line(kind="grav", noise=0.0, dc=0.0, seed=0):
    s = np.linspace(0, 10000, 51)
    ln = finish_line(SurveyLine("syn", x=s, y=0 * s, z=0 * s, s=None, grav=0 * s, mag=0 * s))
    ln.obs.mag_sensor_height = 1.0
    body = ([4000, 6000, 6000, 4000], [500, 500, 1500, 1500])
    xs, zs = s, np.zeros_like(s) - (1.0 if kind == "mag" else 0.0)
    if kind == "grav":
        d = polygon_gz(xs, zs, *body, 0.3)
    else:
        d = polygon_mag(xs, zs, *body, 0.05, ln.obs.field_nT, ln.obs.inclination, ln.obs.declination, ln.azimuth)
    d = d + dc + np.random.default_rng(seed).normal(0, noise, d.size)
    ln.set_values(kind, d)
    ln.original = {}
    ln.keep_original()
    return ln


def test_occam_recovers_buried_body_and_dc():
    ln = synthetic_line(noise=0.05, dc=7.0)
    mesh = build_mesh(ln, MeshSettings(start_h=100, factor=1.15, n_layers=14, pad_cells=6))
    lm = LineModel.new(mesh)
    # A fitted DC shift and a uniform background contrast trade off strongly (a wide deep layer acts
    # nearly as a constant).  With negative contrasts allowed part of the shift goes into a background;
    # with non-negative contrasts it cannot, and the shift is recovered.
    st = InversionSettings(kind="grav", uncertainty=0.05, lower=-0.1, upper=0.5, dc="invert", depth_beta=1.0)
    r = invert(ln, lm, st)
    assert abs(r.stats["chi"] - 1.0) < 0.05
    assert any("background" in m for m in r.messages)
    # with the shift known and fixed the background stays at zero
    ln.obs.dc_grav = 7.0
    lm0 = LineModel.new(mesh)
    st0 = InversionSettings(kind="grav", uncertainty=0.05, lower=-0.1, upper=0.5, dc="fixed", depth_beta=1.0)
    invert(ln, lm0, st0)
    assert abs(np.median(lm0.props["grav"].values)) < 2e-3
    xc, _ = mesh.centers
    v = lm.props["grav"].values
    peak = xc[np.argmax(v)]
    assert 4000 <= peak <= 6000
    assert v.min() >= -0.1 - 1e-9 and v.max() <= 0.5 + 1e-9


def test_fixed_cells_and_cell_limits_are_honoured():
    ln = synthetic_line()
    mesh = build_mesh(ln, MeshSettings(start_h=100, factor=1.15, n_layers=10, pad_cells=4))
    lm = LineModel.new(mesh)
    p = lm.props["grav"]
    p.fixed[:mesh.nc] = True
    p.values[:mesh.nc] = 0.05
    p.upper[mesh.nc:2 * mesh.nc] = 0.02
    st = InversionSettings(kind="grav", uncertainty=0.1, lower=-0.5, upper=0.5, apply_limits=False, dc="fixed")
    invert(ln, lm, st)
    assert np.allclose(lm.props["grav"].values[:mesh.nc], 0.05)
    assert np.all(lm.props["grav"].values[mesh.nc:2 * mesh.nc] <= 0.02 + 1e-9)


@pytest.mark.parametrize("method,norm", [("smooth", "L2"), ("marquardt", "L2"), ("focused", "L2"),
                                         ("occam", "L1"), ("occam", "L0")])
def test_every_method_runs_and_fits(method, norm):
    ln = synthetic_line(noise=0.05)
    mesh = build_mesh(ln, MeshSettings(start_h=100, factor=1.15, n_layers=10, pad_cells=4))
    lm = LineModel.new(mesh)
    st = InversionSettings(kind="grav", method=method, norm=norm, uncertainty=0.05, lower=-0.2, upper=0.5,
                           iterations=6, tradeoff="target" if method in ("occam", "focused") else "fixed",
                           smoothing=0.05, threshold=0.05)
    r = invert(ln, lm, st)
    assert r.stats["rms"] < 0.3
    assert len(r.history) >= 1


def test_blocks_after_focused_and_robust_weights():
    ln = synthetic_line(noise=0.05)
    ln.grav[10] += 5.0                                   # a spike
    mesh = build_mesh(ln, MeshSettings(start_h=100, factor=1.15, n_layers=10, pad_cells=4))
    plain = invert(ln, LineModel.new(mesh), InversionSettings(kind="grav", method="focused", uncertainty=0.05,
                                                               lower=-0.2, upper=0.5, iterations=6))
    lm = LineModel.new(mesh)
    r = invert(ln, lm, InversionSettings(kind="grav", method="focused", uncertainty=0.05, robust=True,
                                         lower=-0.2, upper=0.5, iterations=6))
    # robust weighting fits the spike far less than the plain run does
    assert abs((ln.grav - r.calc)[10]) > 1.5 * abs((ln.grav - plain.calc)[10])
    from potensoft.model2d.cellsum import blocks
    lm.labels = blocks(mesh, lm.props["grav"].values, 0.03)
    r2 = invert(ln, lm, InversionSettings(kind="grav", method="blocks", uncertainty=0.05, lower=-0.2, upper=0.5,
                                          tradeoff="fixed", smoothing=1e-3, iterations=4))
    assert len(np.unique(np.round(lm.props["grav"].values, 9))) <= lm.labels.max() + 1


def test_magnetic_inversion_and_boundaries():
    ln = synthetic_line("mag", noise=1.0)
    mesh = build_mesh(ln, MeshSettings(start_h=100, factor=1.15, n_layers=10, pad_cells=4))
    lm = LineModel.new(mesh)
    st = InversionSettings(kind="mag", uncertainty=1.0, lower=0.0, upper=0.2, depth_beta=2.0,
                           boundaries=[[(-1000, 800), (12000, 800)]])
    r = invert(ln, lm, st)
    assert abs(r.stats["chi"] - 1) < 0.1
    xc, _ = mesh.centers
    assert 3500 <= xc[np.argmax(lm.props["mag"].values)] <= 6500


def test_smallest_bound_with_dc_is_below_exact_contrast():
    ln = synthetic_line(dc=3.0)
    mesh = build_mesh(ln, MeshSettings(start_h=100, factor=1.15, n_layers=12, pad_cells=4))
    lm = LineModel.new(mesh)
    b = smallest_bound(ln, lm, "grav", 0.05)
    assert 0.0 < b <= 0.3 + 1e-3


# ============================================================================ polygons
def test_polygon_inversion_recovers_density_and_depth():
    ln = synthetic_line()
    pm = PolygonModel(np.zeros((0, 2)))
    pm.add_polygon([(4000, 500), (6000, 500), (6000, 1500), (4000, 1500)], density=0.1)
    res = invert_polygons(ln, pm, "grav", "P", iterations=5, uncertainty=0.01)
    assert abs(pm.polygons[0].density - 0.3) < 1e-3
    pm.polygons[0].density = 0.3
    pm.V[[0, 1], 1] = 300.0                            # top too shallow
    pm.polygons[0].fixed = True
    pm.fixed_vertex[[2, 3]] = True
    res = invert_polygons(ln, pm, "grav", "Z", iterations=15, uncertainty=0.01)
    assert np.allclose(pm.V[[0, 1], 1], 500.0, atol=5.0)
    assert res["rms"] < 0.01


def test_layered_model_is_a_slab():
    s = np.linspace(0, 10000, 21)
    ln = finish_line(SurveyLine("l", x=s, y=0 * s, z=0 * s, s=None, grav=0 * s))
    pm = layered_model(ln, [1000.0], [0.2, 0.0], subnodes=5, follow_topography=False, extension=5e7)
    g = pm.forward(ln, "grav")
    assert np.allclose(g, 2 * np.pi * 6.674e-11 * 200 * 1000 * 1e5, rtol=1e-3)


# ============================================================================ processing
def test_equivalent_layer_continuation_and_derivatives():
    s = np.linspace(-5000, 5000, 101)
    ln = finish_line(SurveyLine("e", x=s, y=0 * s, z=0 * s, s=None, grav=0 * s))
    zsrc = 1000.0

    def line_mass(x, z):
        return 1e4 * (zsrc - z) / ((x) ** 2 + (zsrc - z) ** 2)
    ln.grav = line_mass(s, 0.0)
    up, el = PR.reduce_to_level(ln, "grav", 200.0, depth=600.0)
    assert np.max(np.abs(up - line_mass(s, -200.0))) < 0.01 * np.max(np.abs(up))
    dz, _ = PR.vertical_derivative(ln, "grav", depth=600.0)
    num = (line_mass(s, 1.0) - line_mass(s, -1.0)) / 2.0
    assert np.max(np.abs(dz - num)) < 0.02 * np.max(np.abs(num))


def test_euler_2d_finds_a_line_mass():
    s = np.linspace(-6000, 6000, 241)
    ln = finish_line(SurveyLine("e", x=s, y=0 * s, z=0 * s, s=None, grav=0 * s))
    ln.grav = 1e4 * 800.0 / ((ln.s - 6500.0) ** 2 + 800.0 ** 2)      # line mass 800 m below s = 6500 m
    su, vu, tx, tz = PR.profile_derivatives(ln, ln.grav)
    g = lambda x, z: 1e4 * (800 - z) / ((x - 6500) ** 2 + (800 - z) ** 2)  # noqa: E731
    assert np.max(np.abs(tx - (g(su + 1, 0) - g(su - 1, 0)) / 2)) < 1e-3 * np.max(np.abs(tx))
    assert np.max(np.abs(tz - (g(su, 1) - g(su, -1)) / 2)) < 1e-2 * np.max(np.abs(tz))
    sol = PR.euler_2d(ln, "grav", index=1.0, window=2000.0, max_error=5.0)
    assert sol.z0.size > 5
    near = np.abs(sol.x0 - 6500) < 300
    assert near.any() and abs(np.median(sol.z0[near]) - 800.0) < 30.0
    auto = PR.euler_2d(ln, "grav", index=None, window=2000.0, max_error=5.0)
    good = np.abs(auto.x0 - 6500) < 300
    assert abs(np.median(auto.index[good]) - 1.0) <= 0.5


def test_simple_operations():
    s = np.linspace(0, 1000, 101)
    v = np.sin(s / 100) + 0.01 * s
    sm = PR.smooth_local_quadratic(s, v, 30.0)
    assert np.max(np.abs(sm - v)) < 0.05
    sp_ = v.copy(); sp_[50] += 5
    cl, flag = PR.despike(sp_)
    assert flag[50] and abs(cl[50] - v[50]) < 0.3
    assert np.allclose(PR.free_air_bouguer([0.0], [100.0], 2.67), 0.3086 * 100 - 0.04193 * 2.67 * 100)
    assert np.allclose(PR.free_air_bouguer([0.0], [100.0], 2670), PR.free_air_bouguer([0.0], [100.0], 2.67))


# ============================================================================ data import and survey lines
def test_table_import_lines_projection_and_merge(tmp_path):
    p = tmp_path / "lines.csv"
    rows = ["Line,Station,Easting,Northing,Elevation,Bouguer"]
    for L, y0 in (("1", 0.0), ("2", 1000.0)):
        for i in range(12):
            x = 1000 + 100 * i
            rows.append(f"{L},S{i},{x},{y0 + 0.05 * x + (3 if i == 4 else 0)},{800 + i},{-50 + i}")
    rows.append("1,S11b,2100,105,811,-39")            # repeat of the last station
    p.write_text("\n".join(rows))
    sv = read_survey_table(str(p))
    assert sv.names() == ["1", "2"]
    ln = sv.line("1")
    assert len(ln) == 12                                # repeat averaged
    assert abs(np.max(np.abs(ln.offset)) - 3 / np.hypot(1, 0.05)) < 0.6
    assert np.all(np.diff(ln.s) > 0) and abs(ln.azimuth - np.degrees(np.arctan2(1, 0.05))) < 0.5


def test_line_names_from_stations_and_geographic(tmp_path):
    p = tmp_path / "geo.txt"
    lines = ["name lon lat elev cba"]
    for i in range(6):
        lines.append(f"L5-P{i} {30.40 + 0.001 * i} 39.83 840 {-40 + i}")
        lines.append(f"L4-P{i} {30.40 + 0.001 * i} 39.84 850 {-45 + i}")
    p.write_text("\n".join(lines))
    sv = read_survey_table(str(p), line_from_station=True)
    assert sorted(sv.names()) == ["L4", "L5"]
    assert sv.crs["zone"] == 36
    assert 270000 < sv.line("L5").x.mean() < 290000


def test_data_file_roundtrip_and_band_selection(tmp_path):
    from potensoft.io.datafile import load_survey2d, write_lines
    ln = line42()
    ln.grav_sd = np.full(len(ln), 0.5)
    ln.grav_sd[3] = np.inf
    sv = Survey([ln])
    p = tmp_path / "a.pspyd"
    write_lines(str(p), sv, {ln.name: {"grav": ln.grav + 1.0}})
    sv2 = load_survey2d(str(p))
    l2 = sv2.lines[0]
    assert np.allclose(l2.grav, OBS42) and np.allclose(l2.s, ln.s) and np.allclose(l2.x, ln.x)
    assert np.isinf(l2.grav_sd[3]) and l2.grav_sd[0] == 0.5
    assert l2.obs.to_dict() == ln.obs.to_dict() and np.allclose(l2.path, ln.path)
    new = line_from_points("cut", sv, [(322500, 4094000), (360000, 4096000)], half_width=2000)
    assert len(new) >= 20 and new.s.min() >= -1


# ============================================================================ volume and project
def test_fence_and_slices_from_parallel_lines():
    sv = Survey()
    models = {}
    for j, y0 in enumerate((0.0, 1000.0, 2000.0)):
        s = np.linspace(0, 4000, 21)
        ln = finish_line(SurveyLine(f"L{j}", x=s, y=np.full(21, y0), z=np.full(21, 100.0), s=None, grav=0 * s))
        sv.lines.append(ln)
        mesh = build_mesh(ln, MeshSettings(start_h=100, factor=1.0, n_layers=10, pad_cells=3))
        lm = LineModel.new(mesh)
        _, zc = mesh.centers
        lm.props["grav"].values = np.where(-zc < -300, 0.2, 0.0) + 0.01 * j
        models[ln.name] = lm
    g = horizontal_slice(sv, models, "grav", -550.0)
    assert np.nanmax(g.z) <= 0.22 + 1e-9 and np.nanmin(g.z) >= 0.2 - 1e-9
    g2 = horizontal_slice(sv, models, "grav", 150.0, mode="depth")
    assert np.nanmax(g2.z) <= 0.03
    geo = section_geometry(sv.lines[0], models["L0"], "grav")
    assert geo["values"].shape[1] == geo["x"].shape[1] - 1
    C = slice_correlation(sv, models, "grav", [-150.0, -550.0])
    assert C.shape == (2, 2)


def test_project_roundtrip_and_exports(tmp_path):
    ln = synthetic_line()
    pj = Project2D(survey=Survey([ln]))
    lm = pj.model("syn")
    invert(ln, lm, pj.inversion["grav"])
    path = tmp_path / "p.p2d"
    pj.save(str(path))
    pj2 = Project2D.load(str(path))
    assert np.allclose(pj2.models["syn"].props["grav"].values, lm.props["grav"].values)
    assert np.allclose(forward(pj2.survey.line("syn"), pj2.models["syn"], "grav"), forward(ln, lm, "grav"))
    files = export_line(pj2, "syn", str(tmp_path / "out"))
    assert all(os.path.exists(f) for f in files)
    meta = json.load(open(files[2]))
    assert "grav" in meta["results"]
    g = section_grid(ln, lm, "grav")
    assert np.isfinite(g.z).mean() > 0.5
    write_dxf(str(tmp_path / "m.dxf"), ln, lm)
    assert "POLYLINE" in (tmp_path / "m.dxf").read_text()


def test_same_dc_for_all_lines():
    from potensoft.model2d.inversion import common_dc, invert_lines
    sv = Survey()
    models = {}
    for j in range(2):
        ln = synthetic_line(dc=-40.0, noise=0.02, seed=j)
        ln.name = f"S{j}"
        sv.lines.append(ln)
        models[ln.name] = LineModel.new(build_mesh(ln, MeshSettings(start_h=100, factor=1.15, n_layers=10,
                                                                    pad_cells=4)))
    c = common_dc(sv, "grav")
    assert -40.5 < c < -35
    out = invert_lines(sv, models, InversionSettings(kind="grav", uncertainty=0.05, lower=-0.2, upper=0.5), same_dc=c)
    assert all(abs(r.dc - c) < 1e-12 for r in out.values())
    assert all(ln.obs.dc_grav == c for ln in sv.lines)


def test_minimum_support_focuses_with_default_weight():
    # With the minimum support term weighted like the tiny smallness term (1e-4) the L0 stabiliser
    # returned the smooth model; its own weight (default 100) must make the model compact.
    ln = synthetic_line(noise=0.05)
    ln.obs.dc_grav = 0.0
    mesh = build_mesh(ln, MeshSettings(start_h=100, factor=1.15, n_layers=14, pad_cells=6))
    xc, zc = mesh.centers
    inb = (xc > 4000) & (xc < 6000) & (zc > 500) & (zc < 1500)
    out = {}
    for norm in ("L2", "L0"):
        lm = LineModel.new(mesh)
        st = InversionSettings(kind="grav", uncertainty=0.05, lower=-0.1, upper=0.5, dc="fixed", depth_beta=1.0, norm=norm)
        r = invert(ln, lm, st)
        assert abs(r.stats["chi"] - 1.0) < 0.05
        v = lm.props["grav"].values
        pos = v > 0
        out[norm] = (np.sum(v[pos] * mesh.areas[pos] * zc[pos]) / np.sum(v[pos] * mesh.areas[pos]), v[inb].mean())
    assert InversionSettings().support_weight == 100.0
    assert out["L0"][0] < out["L2"][0] - 400          # centroid at least 400 m shallower (truth 1000 m)
    assert out["L0"][1] > 1.3 * out["L2"][1]          # more contrast inside the true body


def test_edge_stabilisers_make_sharp_edges_with_automatic_threshold():
    # Neighbour contrasts of a smooth model are far below the contrasts themselves; with the property
    # threshold (0.05) the L1 and focused weights stayed near 1 and both returned the smooth model.
    ln = synthetic_line(noise=0.05)
    ln.obs.dc_grav = 0.0
    mesh = build_mesh(ln, MeshSettings(start_h=100, factor=1.15, n_layers=14, pad_cells=6))
    from potensoft.model2d.inversion import difference_rows
    D, _, _ = difference_rows(mesh)
    flat = {}
    for key, kw in (("L2", dict(norm="L2")), ("L1", dict(norm="L1")), ("focused", dict(method="focused"))):
        lm = LineModel.new(mesh)
        st = InversionSettings(kind="grav", uncertainty=0.05, lower=-0.1, upper=0.5, dc="fixed", depth_beta=1.0, **kw)
        r = invert(ln, lm, st)
        assert abs(r.stats["chi"] - 1.0) < 0.05
        if key != "L2":
            assert 0 < r.stats["edge_threshold"] < 0.01          # automatic, from the smooth model
        flat[key] = np.mean(np.abs(D @ lm.props["grav"].values) < 0.002)
    assert flat["L1"] > flat["L2"] + 0.2 and flat["focused"] > flat["L2"] + 0.3
