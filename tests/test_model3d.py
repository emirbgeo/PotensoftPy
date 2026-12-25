"""3-D modelling: prism kernels against independent code and analytic limits, data files, mesh, inversion,
solver, equivalent layer, Euler deconvolution, smoothing, projects and the 2-D to 3-D start model."""
import numpy as np
import pytest

from potensoft.core.prism import Prism, prism_fields
from potensoft.model2d.inversion import InversionSettings, invert, smallest_bound
from potensoft.model2d.solver import BoxQP
from potensoft.model3d import processing as PR
from potensoft.model3d import project as PJ
from potensoft.io.datafile import load_survey2d, load_survey3d, write_areal
from potensoft.model3d.data import Survey3D, survey3d_from_rows, synthetic_survey
from potensoft.model3d.forward import column_kernel, field_direction_3d, prism_gz, prism_mag, prism_terms
from potensoft.model3d.mesh import MeshSettings3D, auto_angle, build_mesh3d
from potensoft.model3d.model import Model3D, add_body, forward

A = np.array


def box(*v):
    return [A([x]) for x in v]


def _slope_survey():
    """Stations on a slope of 100 m/km with 500 m cells: half of them lie below the surface at the cell centre."""
    sv = synthetic_survey(0, 6000, 0, 6000, 25, 25)
    sv.z = 900 + 0.1 * sv.x + 20 * np.sin(sv.y / 400.0)
    return sv


def test_every_sensor_keeps_its_height_above_the_mesh():
    from potensoft.model3d.model import station_coords
    sv = _slope_survey()
    kw = dict(cell_x=500.0, cell_y=500.0, angle=0.0)
    lift = {}
    for on in (True, False):
        mesh = build_mesh3d(sv, MeshSettings3D(tops_below_stations=on, **kw))
        lift[on] = -station_coords(sv, "grav", mesh)[2] - sv.sensor_elevation("grav")
    assert np.abs(lift[True]).max() < 2e-3
    assert lift[False].max() > 10                    # interpolated tops alone lift the sensors downhill
    assert (np.diff(mesh.znode, axis=0) > 0).all()


def test_constant_shift_sets_the_level_of_a_model_but_not_its_contrasts():
    """Data without a known datum: fixing the shift 6 mGal apart moves every density, not their differences."""
    sv = synthetic_survey(0, 6000, 0, 6000, 13, 13)
    sv.grav = prism_gz(sv.x, sv.y, -sv.z, *box(2000., 4000., 2000., 4000., 500., 1500.), 0.3)[:, 0]
    mesh = build_mesh3d(sv, MeshSettings3D(n_layers=8))
    top, contrast = [], []
    for dc in (-3.0, 3.0):
        sv.obs.dc_grav = dc
        st = InversionSettings(kind="grav", uncertainty=0.1, dc="fixed", depth_beta=2.0, lower=-1, upper=1)
        r = invert(sv, Model3D.new(mesh), st)
        assert abs(r.stats["chi"] - 1) < 0.01
        layer = r.model.reshape(mesh.nl, -1)[2][mesh.core_mask().ravel()]
        top.append(layer.max())
        contrast.append(layer.max() - np.median(layer))
    assert top[0] - top[1] > 0.03
    assert abs(contrast[0] - contrast[1]) < 0.15 * contrast[0]


# ============================================================================ kernels
def test_prism_gz_and_total_field_match_core_prism():
    rng = np.random.default_rng(1)
    xs, ys = rng.uniform(-3000, 3000, 30), rng.uniform(-3000, 3000, 30)
    h = rng.uniform(0, 200, 30)
    b = box(-400., 600., -300., 500., 150., 900.)
    g = prism_gz(xs, ys, -h, *b, 0.3)[:, 0]
    p = Prism(east=100, north=100, size_east=1000, size_north=800, top=150, bottom=900, density=0.3)
    ref = A([prism_fields(A([xs[i]]), A([ys[i]]), h[i], [p], components=("gz",), length_unit="m")["gz"][0]
             for i in range(30)])
    assert np.max(np.abs(g - ref)) < 1e-9 * np.max(np.abs(ref))
    T = prism_mag(xs, ys, -h, *b, 0.02, 48000, 60, 10)[:, 0]
    p = Prism(east=100, north=100, size_east=1000, size_north=800, top=150, bottom=900,
              magnetization=0.02 * 48000 / (400 * np.pi), mag_inc=60, mag_dec=10)
    ref = A([prism_fields(A([xs[i]]), A([ys[i]]), h[i], [p], 60, 10, components=("tt",), length_unit="m")["tt"][0]
             for i in range(30)])
    assert np.max(np.abs(T - ref)) < 1e-9 * np.max(np.abs(ref))


def test_point_mass_dipole_and_laplace_limits():
    c = prism_gz(A([0.]), A([0.]), A([0.]), *box(-5., 5., -5., 5., 995., 1005.), 1.0)[0, 0]
    assert abs(c - 6.674e-11 * 1e6 / 1e6 * 1e5) < 1e-6 * abs(c)
    f = A(field_direction_3d(60, 10))
    sx, sy, sz = A([300., -200]), A([100., 400]), A([0., -50])
    T = prism_mag(sx, sy, sz, *box(-5., 5., -5., 5., 495., 505.), 0.05, 50000, 60, 10)[:, 0]
    m = 0.05 * 50000e-9 / (4e-7 * np.pi) * 1000 * f
    for i in range(2):
        r = A([-sx[i], -sy[i], 500 - sz[i]])
        R = np.linalg.norm(r)
        u = r / R
        B = 1e-7 * (3 * u * (m @ u) - m) / R ** 3 * 1e9
        assert abs(T[i] - B @ f) < 1e-5 * abs(B @ f)
    t = prism_terms(sx, sy, sz, *box(-400., 600., -300., 500., 150., 900.), ("xx", "yy", "zz"))
    assert np.max(np.abs(t["xx"] + t["yy"] + t["zz"])) < 1e-12


def test_components_on_rotated_mesh_match_core_prism():
    sv = synthetic_survey(-1000, 1000, -1000, 1000, 7, 7)
    sv.obs.inclination, sv.obs.declination = 55, 20
    mesh = build_mesh3d(sv, MeshSettings3D(angle=30, cell_x=200, cell_y=200, n_layers=4, start_h=100, factor=1.0,
                                           pad_cells=0))
    m = Model3D.new(mesh)
    k = mesh.index(1, 3, 4)
    m.props["mag"].values[k] = 0.1
    kk, iy, ix = mesh.kji(k)
    ec, nc = mesh.to_map(0.5 * (mesh.xnode[ix] + mesh.xnode[ix + 1]), 0.5 * (mesh.ynode[iy] + mesh.ynode[iy + 1]))
    p = Prism(east=float(ec), north=float(nc), size_east=float(np.diff(mesh.xnode)[ix]),
              size_north=float(np.diff(mesh.ynode)[iy]), top=float(mesh.znode[kk, iy, ix]),
              bottom=float(mesh.znode[kk + 1, iy, ix]), magnetization=0.1 * 50000 / (400 * np.pi), mag_inc=55,
              mag_dec=20, rotation=30)
    for dt, c in (("T", "tt"), ("Bx", "ty"), ("By", "tx"), ("Bz", "tz")):
        sv.obs.mag_type = dt
        ref = A([prism_fields(A([sv.x[i]]), A([sv.y[i]]), 1e-3, [p], 55, 20, components=(c,), length_unit="m")[c][0]
                 for i in range(len(sv))])
        assert np.max(np.abs(forward(sv, m, "mag") - ref)) < 1e-8 * np.max(np.abs(ref)), dt


def test_column_kernel_equals_prism_by_prism():
    rng = np.random.default_rng(2)
    xn, yn = np.linspace(-1000, 1000, 5), np.linspace(-800, 800, 4)
    zn = np.stack([rng.uniform(-50, 50, (3, 4)) + k * 150 for k in range(4)])
    xs, ys, zs = rng.uniform(-1200, 1200, 20), rng.uniform(-900, 900, 20), np.full(20, -70.0)
    f = field_direction_3d(60, 5)
    for kind in ("gz", "mag"):
        K = column_kernel(xs, ys, zs, xn, yn, zn, kind, f=f, field_nT=50000, max_bytes=1e4)
        cols = []
        for k in range(3):
            for iy in range(3):
                for ix in range(4):
                    b = box(xn[ix], xn[ix + 1], yn[iy], yn[iy + 1], zn[k, iy, ix], zn[k + 1, iy, ix])
                    cols.append(prism_gz(xs, ys, zs, *b, 1.0)[:, 0] if kind == "gz" else
                                prism_mag(xs, ys, zs, *b, 1.0, 50000, 60, 5)[:, 0])
        assert np.allclose(K, A(cols).T, rtol=1e-10, atol=1e-10)


# ============================================================================ data
def test_data_file_round_trip_weights_and_both_layouts(tmp_path):
    sv = synthetic_survey(0, 300, 0, 200, 4, 3, elevation=850.0)
    sv.grav = 0.01 * sv.x + 0.02 * sv.y
    sv.mag = np.full(len(sv), np.nan)
    sv.mag[:5] = np.arange(5.0)
    sv.grav_weight = np.ones(len(sv)); sv.grav_weight[1] = 0.5; sv.grav_weight[2] = 0.0
    sv.mheight = np.full(len(sv), 2.0)
    sv.obs.inclination, sv.obs.declination, sv.obs.field_nT = 65.0, 5.0, 49000.0
    p = tmp_path / "a.pspyd"
    write_areal(str(p), sv, {"grav": sv.grav + 0.1})
    s2 = load_survey3d(str(p))
    assert len(s2) == len(sv) and np.allclose(s2.grav, sv.grav) and np.allclose(s2.z, 850.0)
    assert np.isnan(s2.mag[6]) and np.allclose(s2.mag[:5], np.arange(5.0))
    assert np.allclose(s2.grav_weight, sv.grav_weight) and np.allclose(s2.mheight, 2.0)
    assert s2.obs.to_dict() == sv.obs.to_dict()
    lines = load_survey2d(str(p))
    assert len(lines.lines) == len(sv.lines()) and lines.lines[0].obs.inclination == 65.0


def test_relative_weights_set_the_uncertainty():
    sv = synthetic_survey(0, 1000, 0, 1000, 6, 6)
    sv.grav = 0.01 * sv.x
    sv.grav_weight = np.ones(len(sv)); sv.grav_weight[0] = 0.0; sv.grav_weight[1] = 0.5
    m = Model3D.new(build_mesh3d(sv, MeshSettings3D(n_layers=4)))
    from potensoft.model2d.inversion import _Problem
    pb = _Problem(sv, m, InversionSettings(kind="grav", uncertainty=0.1))
    assert not pb.active[0] and abs(pb.sigma[1] - 0.2) < 1e-12


def test_table_import_geographic_to_utm():
    header = ["line", "lon", "lat", "elev", "cba"]
    rows = [[1, 30.5 + 0.01 * i, 39.75 + 0.01 * j, 800 + i, -50 + i + j] for i in range(4) for j in range(3)]
    sv = survey3d_from_rows(header, rows, {"line": 0, "x": 1, "y": 2, "z": 3, "grav": 4})
    assert len(sv) == 12 and sv.x.min() > 100000 and "UTM" in sv.notes[0].upper()


# ============================================================================ mesh
def test_mesh_auto_angle_frames_and_operators():
    t = np.radians(25.0)
    u, v = np.meshgrid(np.linspace(0, 3000, 16), np.linspace(0, 800, 5))
    x = 5e5 + u.ravel() * np.cos(t) + v.ravel() * np.sin(t)
    y = 4.4e6 - u.ravel() * np.sin(t) + v.ravel() * np.cos(t)
    assert abs(auto_angle(x, y) - 25.0) <= 1.0
    sv = Survey3D(x=x, y=y, z=900 + 0.01 * u.ravel(), grav=np.zeros(x.size))
    mesh = build_mesh3d(sv, MeshSettings3D(n_layers=6, pad_cells=2))
    e, n = mesh.to_map(*mesh.to_local(x, y))
    assert np.allclose(e, x) and np.allclose(n, y)
    k, iy, ix = mesh.kji(np.arange(mesh.n))
    assert np.array_equal(mesh.index(k, iy, ix), np.arange(mesh.n))
    D, pairs, w = mesh.difference_rows()
    nx, ny, nl = mesh.nx, mesh.ny, mesh.nl
    assert D.shape[0] == (nx - 1) * ny * nl + nx * (ny - 1) * nl + nx * ny * (nl - 1)
    assert np.allclose(D @ np.ones(mesh.n), 0)
    lab = mesh.group_labels(2, 2, 1)
    assert np.unique(lab).size == ((nx + 1) // 2) * ((ny + 1) // 2) * nl
    tab = mesh.group_labels(table=[(1, 1, 1)] * 2 + [(2, 2, 2)] * 4)
    assert np.unique(tab).size < mesh.n
    assert np.all(np.diff(mesh.znode, axis=0) > 0)
    top = -mesh.znode[0]
    assert abs(top.max() - top.min() - (sv.z.max() - sv.z.min())) < 0.2 * np.ptp(sv.z) + 1


# ============================================================================ solver and inversion
def test_pdas_matches_projected_newton():
    rng = np.random.default_rng(5)
    m, n = 40, 300
    Amat = rng.normal(size=(m, n))
    y = Amat @ np.clip(rng.normal(size=n), 0, None) + rng.normal(0, 0.1, m)
    import scipy.sparse as sp
    D = sp.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n))
    Q = (D.T @ D + 1e-3 * sp.identity(n)).tocsr()
    qa = BoxQP(Amat, y, Q, 0.0, 0.8)
    qb = BoxQP(Amat, y, Q, 0.0, 0.8)
    qb.large_size = 10
    for mu in (10.0, 0.1):
        xa, xb = qa.solve(mu), qb.solve(mu)
        assert abs(qa.objective(xa, mu, np.zeros(n)) - qb.objective(xb, mu, np.zeros(n))) < 1e-8 * \
            qa.objective(xa, mu, np.zeros(n))
        assert np.max(np.abs(xa - xb)) < 1e-5
    assert qb.stats["pdas_iterations"] > 0


def block_survey():
    sv = synthetic_survey(0, 2000, 0, 1500, 17, 13, elevation=800.0)
    sv.z = 800 + 30 * np.sin(sv.x / 500)
    b = box(800., 1200., 600., 900., -650., -350.)
    sv.grav = prism_gz(sv.x, sv.y, -sv.z, *b, 0.3)[:, 0] + 5.0
    sv.grav += np.random.default_rng(0).normal(0, 0.02, len(sv))
    return sv


def test_inversion_finds_the_block_and_reaches_the_target():
    sv = block_survey()
    mesh = build_mesh3d(sv, MeshSettings3D(n_layers=10))
    m = Model3D.new(mesh)
    r = invert(sv, m, InversionSettings(kind="grav", uncertainty=0.02, depth_beta=2.0, lower=-0.5, upper=0.5))
    assert abs(r.stats["chi"] - 1.0) < 0.01
    x, y, z = mesh.centers
    e, n = mesh.to_map(x, y)
    i = int(np.argmax(r.model))
    assert 800 <= e[i] <= 1200 and 600 <= n[i] <= 900
    assert "max_at_x" in r.stats and "max_at_line" in r.stats
    assert r.stats["saturation"]["n_free"] == mesh.n
    txt = PJ.methods_paragraph(sv, m, r)
    assert "Nagy" in txt and str(mesh.n) in txt
    b = smallest_bound(sv, m, "grav", 0.05)
    assert 0 < b < 0.5


def test_positivity_inversion_uses_pdas_and_keeps_limits():
    sv = block_survey()
    sv.mag = prism_mag(sv.x, sv.y, -sv.z, *box(800., 1200., 600., 900., -650., -350.), 0.02, 50000, 60, 0)[:, 0]
    sv.obs.inclination, sv.obs.declination = 60, 0
    m = Model3D.new(build_mesh3d(sv, MeshSettings3D(n_layers=10)))
    r = invert(sv, m, InversionSettings(kind="mag", uncertainty=1.0, depth_beta=3.0, lower=0.0, upper=0.1))
    assert r.model.min() >= -1e-12 and r.model.max() <= 0.1 + 1e-12
    assert abs(r.stats["chi"] - 1.0) < 0.01


# ============================================================================ processing
def test_equivalent_layer_derivatives_and_rtp():
    sv = synthetic_survey(0, 3000, 0, 3000, 25, 25)
    b = box(1300., 1700., 1300., 1700., 300., 1500.)
    sv.mag = prism_mag(sv.x, sv.y, -sv.z, *b, 0.05, 50000, 50, 15)[:, 0]
    sv.obs.inclination, sv.obs.declination = 50, 15
    L = PR.equivalent_layer3d(sv, "mag", auto=True)
    assert L.rms_error < 1.0 and len(L.depth_scan) == 6 and L.holdout_error is not None
    pr = PR.layer_products(sv, L)
    h = 0.5
    tx = (prism_mag(sv.x + h, sv.y, -sv.z, *b, 0.05, 50000, 50, 15)[:, 0] -
          prism_mag(sv.x - h, sv.y, -sv.z, *b, 0.05, 50000, 50, 15)[:, 0]) / (2 * h)
    rtp = prism_mag(sv.x, sv.y, -sv.z, *b, 0.05, 50000, 90, 0)[:, 0]
    assert np.corrcoef(pr["dx"], tx)[0, 1] > 0.999
    assert np.corrcoef(pr["rtp"], rtp)[0, 1] > 0.995
    up = PR.upward_regional(sv, "mag", 500.0, L)
    assert np.ptp(up) < np.ptp(sv.mag)


def test_euler_3d_point_mass_depth():
    sv = synthetic_survey(0, 2000, 0, 2000, 21, 21)
    sv.grav = prism_gz(sv.x, sv.y, -sv.z, *box(990., 1010., 990., 1010., 390., 410.), 50.0)[:, 0]
    sol = PR.euler_3d(sv, "grav", indices=(2.0,), radius=300.0, iterations=2)
    good = sol.filtered(5.0)
    assert good.x.size > 20
    assert abs(np.median(good.depth) - 400) < 30
    assert abs(np.median(good.x) - 1000) < 20 and abs(np.median(good.y) - 1000) < 20


def test_local_quadratic_is_exact_for_quadratics():
    rng = np.random.default_rng(4)
    x, y = rng.uniform(0, 1000, 400), rng.uniform(0, 1000, 400)
    v = 3 + 0.01 * x - 0.02 * y + 1e-5 * x * x + 2e-5 * x * y
    sm, gx, gy = PR.local_quadratic(x, y, v, 150.0, derivatives=True)
    ok = np.isfinite(sm)
    assert np.allclose(sm[ok], v[ok], atol=1e-8)
    assert np.allclose(gx[ok], 0.01 + 2e-5 * x[ok] + 2e-5 * y[ok], atol=1e-8)


# ============================================================================ projects and exports
def test_project_round_trip_exports_and_slices(tmp_path):
    sv = block_survey()
    pj = PJ.Project3D.new(sv, MeshSettings3D(angle=15, n_layers=6))
    n = add_body(pj.model, "grav", 0.2, 800, 1200, 600, 900, 100, 400)
    assert n > 0
    pj.settings["grav"] = InversionSettings(kind="grav", depth_beta=2.0)
    p = str(tmp_path / "a.pspy3d")
    pj.save(p)
    q = PJ.Project3D.load(p)
    assert np.allclose(forward(q.survey, q.model, "grav"), forward(sv, pj.model, "grav"))
    assert q.settings["grav"].depth_beta == 2.0
    PJ.write_xyzv(str(tmp_path / "c.csv"), pj.model, "grav")
    PJ.write_vtk(str(tmp_path / "m.vtk"), pj.model)
    txt = open(tmp_path / "m.vtk").read()
    assert f"CELLS {pj.model.mesh.n}" in txt and "density_contrast" in txt
    top = float(np.max(pj.model.mesh.surface))
    g = PJ.depth_slices(pj.model, "grav", [top - 250])[0]
    assert np.nanmax(g.z) == pytest.approx(0.2)
    PJ.export_data(str(tmp_path / "c.pspyd"), sv, pj.model)
    r = load_survey3d(str(tmp_path / "c.pspyd"))
    assert np.allclose(r.grav, sv.grav)
    assert "grav_calc" in open(tmp_path / "c.pspyd").read()


def test_line_models_fill_the_3d_start_model():
    from potensoft.model2d.data import Survey, SurveyLine, finish_line
    from potensoft.model2d.mesh import build_mesh
    from potensoft.model2d.model import LineModel
    sv2 = Survey()
    models = {}
    for j, y0 in enumerate((0.0, 500.0, 1000.0)):
        s = np.linspace(0, 2000, 21)
        ln = finish_line(SurveyLine(f"L{j}", x=s, y=np.full(s.size, y0), z=np.full(s.size, 800.0), s=None,
                                    grav=0 * s))
        sv2.lines.append(ln)
        lm = LineModel.new(build_mesh(ln))
        lm.props["grav"].values[:] = 0.1 * (j + 1)
        models[ln.name] = lm
    sv3 = synthetic_survey(0, 2000, 0, 1000, 11, 6, elevation=800.0)
    m3 = Model3D.new(build_mesh3d(sv3, MeshSettings3D(n_layers=5, pad_cells=1)))
    n = PJ.from_line_models(m3, sv2, models, "grav")
    assert n > 0
    x, y, z = m3.mesh.centers
    e, nn = m3.mesh.to_map(x, y)
    v = m3.props["grav"].values
    near0 = (np.abs(nn - 0) < 60) & (e > 200) & (e < 1800) & (v != 0)
    mid = (np.abs(nn - 250) < 60) & (e > 200) & (e < 1800) & (v != 0)
    assert np.allclose(v[near0], 0.1, atol=0.03) and np.all((v[mid] > 0.11) & (v[mid] < 0.19))
