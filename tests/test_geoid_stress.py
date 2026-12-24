"""Local stress from geoid heights (Camelbeeck et al. 2013; Oruç and Balkan 2021)."""
import os

import numpy as np
import pytest

from potensoft.core import geoid_stress as GS
from potensoft.core.grid import Grid
from potensoft.gravred.geodesy import tm_forward

A, S = 2.0, 30e3
X1 = np.arange(-150e3, 150e3 + 1, 2e3)


def _gauss(a=A, s=S, theta=0.0, sx=None, sy=None):
    X, Y = np.meshgrid(X1, X1)
    th = np.radians(theta)
    u = X * np.cos(th) + Y * np.sin(th)
    v = -X * np.sin(th) + Y * np.cos(th)
    sx = sx or s
    sy = sy or s
    return Grid(a * np.exp(-(u ** 2 / (2 * sx ** 2) + v ** 2 / (2 * sy ** 2))), X1[0], X1[-1], X1[0], X1[-1])


def test_k_factor():
    assert GS.k_factor() == pytest.approx(9.81 ** 2 / (2 * np.pi * 6.6743e-11))
    assert GS.k_factor() == pytest.approx(2.3e11, rel=0.01)       # the rounded value of both papers


@pytest.mark.parametrize("method,tol", [("fd", 2e-3), ("fft", 1e-4)])
def test_second_derivatives_match_the_analytic_values(method, tol):
    g = _gauss()
    r = GS.geoid_stress(g, method=method)
    X, Y = g.meshgrid()
    e = A * np.exp(-(X ** 2 + Y ** 2) / (2 * S * S))
    exx = e * (X ** 2 / S ** 4 - 1 / S ** 2)
    eyy = e * (Y ** 2 / S ** 4 - 1 / S ** 2)
    exy = e * X * Y / S ** 4
    inner = (slice(10, -10), slice(10, -10))
    ref = np.abs(exx).max()
    for got, want in ((r.nxx, exx), (r.nyy, eyy), (r.nxy, exy)):
        assert np.abs(got - want)[inner].max() / ref < tol


def test_fd_mixed_stencil_is_the_four_corner_formula():
    z = np.random.default_rng(1).normal(size=(9, 11))
    _, _, nxy = GS.second_derivatives_fd(z, 2.0, 3.0)
    i, j = 4, 5
    want = (z[i + 1, j + 1] - z[i + 1, j - 1] - z[i - 1, j + 1] + z[i - 1, j - 1]) / (4 * 2.0 * 3.0)
    assert nxy[i, j] == pytest.approx(want)


def test_quadratic_surface_is_exact_with_both_methods():
    X, Y = np.meshgrid(np.arange(40) * 1000.0, np.arange(30) * 1000.0)
    z = 1e-9 * X ** 2 - 2e-9 * X * Y + 3e-9 * Y ** 2 + 1e-4 * X + 37
    g = Grid(z, 0, 39000, 0, 29000)
    for m in ("fd", "fft"):
        r = GS.geoid_stress(g, method=m)
        assert np.allclose(r.nxx, 2e-9, atol=1e-13) and np.allclose(r.nyy, 6e-9, atol=1e-13)
        assert np.allclose(r.nxy, -2e-9, atol=1e-13)


def test_geoid_high_is_extension_and_its_flanks_compression():
    """Camelbeeck et al. (2013), Fig. 2: extension where the geoid is highest, compression outside."""
    r = GS.geoid_stress(_gauss())
    c = len(X1) // 2
    assert r.divergence[c, c] > 0 and r.regime[c, c] == 1
    assert r.divergence[c, c + 30] < 0 and r.regime[c, c + 30] == 3         # 60 km = 2 sigma away
    expected = -GS.k_factor() * (-A / S ** 2) * 2e3 ** 2                   # S_xx at the centre
    assert r.sxx[c, c] == pytest.approx(expected, rel=2e-3)
    # local sources sum to zero over the plate
    assert abs(np.sum(r.divergence)) < 1e-3 * np.sum(np.abs(r.divergence))


def test_low_is_compression():
    r = GS.geoid_stress(_gauss(a=-1.0))
    c = len(X1) // 2
    assert r.divergence[c, c] < 0 and r.regime[c, c] == 3


def test_principal_axes_rotate_with_the_anomaly():
    """An elongated high: SH along its long axis (as at the continental side of a margin)."""
    c = len(X1) // 2
    r0 = GS.geoid_stress(_gauss(sx=60e3, sy=20e3))
    r30 = GS.geoid_stress(_gauss(sx=60e3, sy=20e3, theta=30.0))
    assert r0.az_sh[c, c] == pytest.approx(90.0, abs=0.1)           # long axis east-west
    assert r30.az_sh[c, c] == pytest.approx(60.0, abs=0.5)          # rotated 30 degrees anticlockwise
    assert r30.s1[c, c] == pytest.approx(r0.s1[c, c], rel=2e-3)
    assert r30.s2[c, c] == pytest.approx(r0.s2[c, c], rel=2e-2)


def test_principal_values_and_azimuth():
    s1, s2, az = GS.principal(np.array([3.0]), np.array([1.0]), np.array([0.0]))
    assert s1[0] == 3 and s2[0] == 1 and az[0] == pytest.approx(90.0)      # x is east
    s1, s2, az = GS.principal(np.array([0.0]), np.array([0.0]), np.array([1.0]))
    assert s1[0] == 1 and s2[0] == -1 and az[0] == pytest.approx(45.0)      # north-east


def test_anderson_regimes():
    reg = GS.anderson_regime(np.array([2.0, 2.0, -1.0]), np.array([1.0, -2.0, -2.0]),
                             np.array([-3.0, 0.0, 3.0]))
    assert list(reg) == [1, 2, 3]


def test_convention_column_and_thickness():
    g = _gauss()
    c = len(X1) // 2
    a = GS.geoid_stress(g)
    b = GS.geoid_stress(g, convention="oruc_balkan")
    assert np.allclose(a.divergence, -b.divergence)
    one = GS.geoid_stress(g, column_km=(1.0, 1.0))
    assert one.divergence[c, c] == pytest.approx(a.divergence[c, c] / 4.0)      # 1 km versus the 2 km grid
    # O&B Fig. 6 values: K times the curvature in m/km^2 (a 1 km column)
    ob = GS.geoid_stress(g, column_km=(1.0, 1.0), convention="oruc_balkan")
    assert ob.divergence[c, c] == pytest.approx(GS.k_factor() * (a.nxx[c, c] + a.nyy[c, c]) * 1e6)
    mpa = GS.geoid_stress(g, column_km=(5.0, 5.0), thickness_km=10.0)
    nm = GS.geoid_stress(g, column_km=(5.0, 5.0))
    assert mpa.unit == "MPa" and mpa.divergence[c, c] == pytest.approx(nm.divergence[c, c] / 1e10)


def test_km_coordinates_give_the_same_stress():
    g = _gauss()
    gk = Grid(g.z, g.xmin / 1000, g.xmax / 1000, g.ymin / 1000, g.ymax / 1000)
    a, b = GS.geoid_stress(g), GS.geoid_stress(gk, length_unit="km")
    assert np.allclose(a.divergence, b.divergence)


def test_smoothing_keeps_blanks_and_flattens():
    g = _gauss()
    z = g.z.copy()
    z[0, :5] = np.nan
    sm = GS.gaussian_smooth(z, 1.6, 11)
    assert np.isnan(sm[0, :5]).all() and np.isfinite(sm[1:]).all()
    r0, r1 = GS.geoid_stress(g), GS.geoid_stress(g, smooth_sigma=3.0)
    c = len(X1) // 2
    assert 0 < r1.divergence[c, c] < r0.divergence[c, c]


def test_outputs_table_and_arrows():
    r = GS.geoid_stress(_gauss())
    for k in GS.OUTPUTS:
        og = GS.output_grid(r, k)
        assert og.z.shape == r.grid.z.shape
    t = GS.node_table(r, step=5)
    assert t.shape[1] == len(GS.TABLE_HEADER)
    ov = GS.axes_overlay(r)
    assert 50 < len(ov["x"]) <= 400 and ov["spacing"] > r.grid.dx


def _projected_points(step=0.05):
    lon, lat = np.meshgrid(np.arange(26.0, 27.5001, step), np.arange(37.5, 38.5001, step))
    E, N = tm_forward(lon.ravel(), lat.ravel(), 27.0)
    return E, N


def test_projected_geographic_points_are_gridded_inside_the_data():
    E, N = _projected_points()
    z = 38 + np.exp(-((E - E.mean()) ** 2 + (N - N.mean()) ** 2) / (2 * 30e3 ** 2))
    assert GS.regular_grid_from_points(E, N, z) is None
    g, desc = GS.grid_points(E, N, z)
    assert np.isfinite(g.z).all() and "thin plate spline" in desc
    assert g.xmin >= E.min() and g.xmax <= E.max() and g.ymin >= N.min() and g.ymax <= N.max()
    gb, _ = GS.grid_points(E, N, z, area="box")
    assert np.isnan(gb.z).any() and gb.nx >= g.nx
    X, Y = g.meshgrid()
    truth = 38 + np.exp(-((X - E.mean()) ** 2 + (Y - N.mean()) ** 2) / (2 * 30e3 ** 2))
    assert np.nanmax(np.abs(g.z - truth)) < 2e-3


def test_degrees_are_recognised():
    lon, lat = np.meshgrid(np.arange(26.0, 28.0, 0.1), np.arange(37.0, 39.0, 0.1))
    assert GS.looks_geographic(lon.ravel(), lat.ravel())
    E, N = _projected_points()
    assert not GS.looks_geographic(E, N) and not GS.looks_geographic(E / 1000, N / 1000)


def test_regular_points_are_used_as_they_are():
    X, Y = np.meshgrid(np.arange(12) * 500.0, np.arange(9) * 500.0)
    z = (X + 2 * Y) / 1000.0
    idx = np.random.default_rng(0).permutation(z.size)
    g, desc = GS.grid_points(X.ravel()[idx], Y.ravel()[idx], z.ravel()[idx])
    assert "regular" in desc and np.allclose(g.z, z)


def test_read_points_excel_and_text(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Projection: UTM 35N"])
    ws.append(["No", "Easting", "Northing", "Geoid height (m)"])
    for k in range(6):
        ws.append([k + 1, 500000.0 + k * 1000, 4200000.0 + k * 500, 37.0 + k / 10])
    p = tmp_path / "g.xlsx"
    wb.save(p)
    x, y, n, labels, cols = GS.read_points(str(p))
    assert cols == (1, 2, 3) and n[2] == pytest.approx(37.2) and x[0] == 500000.0
    t = tmp_path / "g.dat"
    t.write_text("E N H\n500000 4200000 37.1\n501000 4200500 37.2\n502000 4201000 37.3\n")
    x, y, n, labels, cols = GS.read_points(str(t))
    assert cols == (0, 1, 2) and y[1] == 4200500 and n[1] == pytest.approx(37.2)
    t2 = tmp_path / "g2.txt"
    t2.write_text("X Y N\n1 2 30.5\n3 4 30.6\n5 6 30.7\n")
    *_r, cols2 = GS.read_points(str(t2))
    assert cols2 == (0, 1, 2)
    t3 = tmp_path / "plain.dat"
    t3.write_text("500000 4200000 37.1\n501000 4200500 37.2\n502000 4201000 37.3\n")
    x, y, n, _l, cols3 = GS.read_points(str(t3))
    assert cols3 == (0, 1, 2) and len(x) == 3


def test_gui_dialog_end_to_end(qtbot, tmp_path):
    from potensoft.gui.main_window import MainWindow
    E, N = _projected_points(0.05)
    geo = 38 + np.exp(-((E - E.mean()) ** 2 + (N - N.mean()) ** 2) / (2 * 30e3 ** 2))
    p = tmp_path / "geoid.dat"
    np.savetxt(p, np.column_stack([E, N, geo]), header="X Y GEOID", comments="")
    w = MainWindow()
    qtbot.addWidget(w)
    w.state.new_project(str(tmp_path / "p.pspy"))
    d = w.run_op("geoid_stress")
    d.load(str(p))
    assert d.points is not None and d.unit.currentData() == "m"
    d.compute()
    qtbot.waitUntil(lambda: d.res is not None, timeout=60000)
    assert "extension" in d.msg.text()
    for key in ("regime", "max_shear", "az_sh"):
        d.show_key.setCurrentIndex(d.show_key.findData(key))
    for style in ARROW_KEYS:
        d.arrows.setCurrentIndex(d.arrows.findData(style))
    d.arrows.setCurrentIndex(d.arrows.findData("axes"))
    d.show_key.setCurrentIndex(d.show_key.findData("divergence"))
    d.out.folder.setText(str(tmp_path))
    d.save()
    files = os.listdir(tmp_path)
    assert any(f.endswith("_divergence.grd") for f in files) and any(f.endswith("_nodes.csv") for f in files)
    v = w.tabs.currentWidget()
    assert v.overlay_stress is not None and v.settings.cmap == "RdBu_r" and not v.settings.auto_limits
    tab = np.loadtxt(tmp_path / [f for f in files if f.endswith("_nodes.csv")][0], delimiter=",", skiprows=1)
    assert tab.shape[1] == len(GS.TABLE_HEADER)
    arrows = np.loadtxt(tmp_path / [f for f in files if f.endswith("_arrows.csv")][0], delimiter=",", skiprows=1)
    assert arrows.shape[1] == len(GS.ARROWS_HEADER.split(",")) and (arrows[:, -1] > 1).all()
    assert "Neighbouring SH directions differ" in d.msg.text()
    # a cutoff wavelength blanks the edge band and is reported
    d.cutoff.setValue(60.0)
    d.res = None
    d.compute()
    qtbot.waitUntil(lambda: d.res is not None, timeout=60000)
    assert "amplitude halved at 60 km" in d.msg.text() and np.isnan(d.res.divergence[0, 0])
    d.average.setChecked(False)
    assert not d.overlay()["average"]
    w.state.dirty = False
    d.close()


ARROW_KEYS = ("axes", "sh", "components", "none")


# ---------------------------------------------------------------- cutoff wavelength and cell averaged arrows
def _sine_grid(lam, n=401, h=1000.0, axis=1):
    X, Y = np.meshgrid(np.arange(n) * h, np.arange(n) * h)
    u = X if axis == 1 else Y
    return Grid(np.sin(2 * np.pi * u / lam), 0, (n - 1) * h, 0, (n - 1) * h), X, Y


def test_lowpass_halves_the_amplitude_at_the_cutoff():
    assert GS.lowpass_sigma(100.0) == pytest.approx(100.0 * np.sqrt(2 * np.log(2)) / (2 * np.pi))
    assert GS.lowpass_response(100.0, 100.0) == pytest.approx(0.5)
    assert GS.lowpass_response(200.0, 100.0) == pytest.approx(0.5 ** 0.25)
    assert GS.lowpass_response(50.0, 100.0) == pytest.approx(0.5 ** 4)
    for lam, want in ((50e3, 0.5), (25e3, 0.5 ** 4), (100e3, 0.5 ** 0.25)):
        g, X, Y = _sine_grid(lam)
        out = GS.lowpass(g.z, 1000.0, 1000.0, 50e3)
        inner = (slice(150, -150), slice(150, -150))
        amp = np.std(out[inner]) / np.std(g.z[inner])
        assert amp == pytest.approx(want, rel=0.03)


def test_lowpass_leaves_a_quadratic_surface_and_its_curvature_alone():
    X, Y = np.meshgrid(np.arange(120) * 1000.0, np.arange(90) * 1000.0)
    z = 1e-9 * X ** 2 - 2e-9 * X * Y + 3e-9 * Y ** 2 + 1e-4 * X + 37
    out = GS.lowpass(z, 1000.0, 1000.0, 40e3)
    assert np.allclose(out, z, atol=1e-9)


def test_curvature_share_by_wavelength():
    short, _, _ = _sine_grid(20e3)
    long, _, _ = _sine_grid(300e3)
    assert GS.curvature_share(short.z, 1000.0, 1000.0, 100e3) > 0.95
    assert GS.curvature_share(long.z, 1000.0, 1000.0, 100e3) < 0.05


def _two_scale_geoid(noise=0.02, seed=4):
    """A broad geoid high (sigma 60 km) plus short wavelength relief of a few km (small heights, large curvature)."""
    from scipy.ndimage import gaussian_filter
    X1b = np.arange(-200e3, 200e3 + 1, 1e3)
    X, Y = np.meshgrid(X1b, X1b)
    broad = 3.0 * np.exp(-(X ** 2 / (2 * 80e3 ** 2) + Y ** 2 / (2 * 40e3 ** 2)))
    rough = gaussian_filter(np.random.default_rng(seed).normal(size=X.shape), 4.0)
    rough *= noise / rough.std()
    return Grid(broad + rough, X1b[0], X1b[-1], X1b[0], X1b[-1]), Grid(broad, X1b[0], X1b[-1], X1b[0], X1b[-1])


def test_cutoff_recovers_the_broad_signal_and_blanks_the_edge():
    rough, broad = _two_scale_geoid()
    raw = GS.geoid_stress(rough)
    assert raw.meta["share_below"] > 0.5 and "set a cutoff wavelength" in raw.summary()
    lp = GS.geoid_stress(rough, cutoff_km=100.0)
    ref = GS.geoid_stress(Grid(GS.lowpass(broad.z, 1e3, 1e3, 100e3), broad.xmin, broad.xmax, broad.ymin, broad.ymax))
    band = int(np.ceil(GS.EDGE_SIGMAS * GS.lowpass_sigma(100.0)))     # km = nodes here
    assert np.isnan(lp.divergence[:band - 1]).all() and np.isnan(lp.divergence[:, -band + 1:]).all()
    inner = np.isfinite(lp.divergence)
    assert inner.sum() > 0.4 * inner.size
    # the low passed rough geoid gives the low passed broad geoid's stress
    c = np.corrcoef(lp.divergence[inner], ref.divergence[inner])[0, 1]
    assert c > 0.98
    assert np.corrcoef(raw.divergence[inner], ref.divergence[inner])[0, 1] < 0.5
    text = lp.summary()
    assert "Low pass" in text and "amplitude halved at 100 km" in text and "set a cutoff" not in text
    assert 0 < lp.meta["kept_rms"] < 1
    assert np.isnan(GS.output_grid(lp, "regime").z[0, 0]) and np.isnan(GS.output_grid(lp, "az_sh").z[0, 0])
    t = GS.node_table(lp)
    assert np.isfinite(t[:, 9]).all() and len(t) == inner.sum()


def test_cutoff_too_long_for_the_grid():
    with pytest.raises(ValueError, match="leaves no node"):
        GS.geoid_stress(_gauss(), cutoff_km=2000.0)


def test_averaged_arrows_of_a_uniform_tensor_and_their_table():
    X, Y = np.meshgrid(np.arange(60) * 1000.0, np.arange(40) * 1000.0)
    z = -2e-9 * X ** 2 - 1e-9 * Y ** 2 + 2e-9 * X * Y            # constant curvature everywhere
    r = GS.geoid_stress(Grid(z, 0, 59000, 0, 39000))
    ov = GS.axes_overlay(r, step=10)
    assert ov["average"] and len(ov["x"]) == 6 * 4
    assert np.allclose(ov["s1"], r.s1[5, 5]) and np.allclose(ov["az1"], r.az1[5, 5])
    assert ov["sh_change"] == pytest.approx(0.0, abs=1e-6) and ov["pairs"] == 5 * 4 + 6 * 3
    assert ov["x"][0] == pytest.approx(4500.0) and ov["y"][0] == pytest.approx(4500.0)   # centre of its cell
    assert np.all(ov["nodes"] == 100)
    tab = GS.arrows_table(ov)
    assert tab.shape == (24, len(GS.ARROWS_HEADER.split(",")))
    single = GS.axes_overlay(r, step=10, average=False)
    assert not single["average"] and np.all(single["nodes"] == 1)
    assert "averaged over cells of 10 x 10 nodes" in GS.arrows_text(ov)


def test_averaged_arrows_are_less_aliased_and_the_cutoff_makes_them_coherent():
    """Single nodes of a rough field give unrelated directions (near 45 degrees between neighbours).
    Cell means help, but a box of the arrow spacing still passes much of the short wavelength
    curvature; only the low pass brings the arrows close to those of the broad signal alone."""
    rough, broad = _two_scale_geoid(noise=0.02)
    r = GS.geoid_stress(rough)
    single = GS.axes_overlay(r, step=26, average=False)
    mean = GS.axes_overlay(r, step=26)
    assert single["sh_change"] > 38.0
    assert mean["sh_change"] < single["sh_change"] - 8.0
    smooth = GS.axes_overlay(GS.geoid_stress(rough, cutoff_km=100.0), step=26)
    truth = GS.axes_overlay(GS.geoid_stress(broad), step=26)
    assert smooth["sh_change"] < 15.0 and truth["sh_change"] < 10.0


def test_averaged_arrows_do_not_depend_on_the_axes():
    """The mean tensor of a cell is rotation invariant: (Sxx, Syy, Sxy) averaged, then rotated, equals the
    principal axes found from the rotated mean."""
    rng = np.random.default_rng(7)
    sxx, syy, sxy = rng.normal(size=(3, 50))
    s1, s2, az = GS.principal(sxx.mean(), syy.mean(), sxy.mean())
    th = np.radians(30.0)
    c, s = np.cos(th), np.sin(th)
    rxx = c * c * sxx + s * s * syy + 2 * s * c * sxy
    ryy = s * s * sxx + c * c * syy - 2 * s * c * sxy
    rxy = (c * c - s * s) * sxy + s * c * (syy - sxx)
    t1, t2, taz = GS.principal(rxx.mean(), ryy.mean(), rxy.mean())
    assert t1 == pytest.approx(s1) and t2 == pytest.approx(s2)
    assert np.mod(taz - az + 90.0, 180.0) - 90.0 == pytest.approx(30.0, abs=1e-9) or \
        np.mod(az - taz + 90.0, 180.0) - 90.0 == pytest.approx(30.0, abs=1e-9)
