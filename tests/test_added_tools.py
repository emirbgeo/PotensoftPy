"""Tools added to Potensoft: checks against exact results, independent formulations and published numbers."""

import numpy as np
import pytest

from potensoft.core import enhance as EN
from potensoft.core import gridding as GD
from potensoft.core import gridops as GO
from potensoft.core import profile_tools as PT
from potensoft.core import separation as SEP
from potensoft.core.fft import Padding, pad_array, ramp_augment
from potensoft.core.grid import Grid
from potensoft.core.spectrum import autocorrelation_map, spectrum_maps
from potensoft.core.transforms import derivative_z, reduction_to_pole
from potensoft.core.trend import fit_trend


def _grid(fun, nx=61, ny=41, x1=60.0, y1=40.0, name="t.grd"):
    g = Grid(np.zeros((ny, nx)), 0, x1, 0, y1, name=name)
    X, Y = g.meshgrid()
    return g.copy(z=fun(X, Y))


# ============================================================================ FEM: shape functions
@pytest.mark.parametrize("n", [8, 12])
def test_shape_functions_kronecker_unity_and_derivatives(n):
    ref = SEP.REFERENCE_NODES[n]
    assert np.allclose(SEP.shape_functions(ref[:, 0], ref[:, 1], n), np.eye(n))
    rng = np.random.default_rng(0)
    xi, eta = rng.uniform(-1, 1, 50), rng.uniform(-1, 1, 50)
    assert np.allclose(SEP.shape_functions(xi, eta, n).sum(-1), 1.0)
    h = 1e-6
    dxi, deta = SEP.shape_derivatives(xi, eta, n)
    fdx = (SEP.shape_functions(xi + h, eta, n) - SEP.shape_functions(xi - h, eta, n)) / (2 * h)
    fde = (SEP.shape_functions(xi, eta + h, n) - SEP.shape_functions(xi, eta - h, n)) / (2 * h)
    assert np.allclose(dxi, fdx, atol=1e-7) and np.allclose(deta, fde, atol=1e-7)


def test_harris_county_weights_of_mallick_and_sharma():
    # Mallick and Sharma (1999), step 2: at the element centre the weights are -0.25 (corners) and 0.5 (edges).
    w = SEP.shape_functions(0.0, 0.0, 8)
    assert np.allclose(w, [-0.25, 0.5, -0.25, 0.5, -0.25, 0.5, -0.25, 0.5])
    # With the nodal values printed in the paper the sum is 1.95 mGal; the paper prints 2.04 mGal, which these
    # values cannot give (a misprint in a value or in the result; see docs/ADDED_TOOLS.md).
    g = np.array([0.6, 0.2, 0.0, 1.6, 3.0, 3.2, 3.4, 2.4])
    assert w @ g == pytest.approx(1.95)


def test_fem_is_the_polynomial_through_its_eight_nodes():
    # The 8 node element spans 1, x, y, xy, x^2, y^2, x^2 y and x y^2: solve for the coefficients that honour the
    # eight node values and compare, on random data, with the regional built from the shape functions.
    z = np.random.default_rng(3).normal(size=(21, 31))
    g = Grid(z, 100, 400, 50, 250)
    r = SEP.fem_regional(g)
    X, Y = g.meshgrid()
    basis = lambda x, y: np.stack([np.ones_like(x), x, y, x * y, x * x, y * y, x * x * y, x * y * y], axis=-1)
    u, v = (X - 250) / 150, (Y - 150) / 100
    rows, cols = [0, 0, 0, 10, 20, 20, 20, 10], [0, 15, 30, 30, 30, 15, 0, 0]
    coef = np.linalg.solve(basis(u[rows, cols], v[rows, cols]), z[rows, cols])
    assert np.allclose(r.regional.z, basis(u, v) @ coef, atol=1e-12)
    assert np.allclose(r.residual.z, z - r.regional.z)
    assert r.correlation == pytest.approx(np.corrcoef(z.ravel(), r.regional.z.ravel())[0, 1])


def test_fem_reproduces_quadratic_and_cubic_regionals_exactly():
    q = lambda X, Y: 1 + 0.3 * X - 0.2 * Y + 0.01 * X * Y + 0.002 * X ** 2 - 0.004 * Y ** 2
    g = _grid(q)
    assert np.allclose(SEP.fem_regional(g).regional.z, g.z, atol=1e-10)
    # 12 nodes at the third points of each edge: nodes fall on grid nodes when n - 1 is divisible by 3
    c = lambda X, Y: 1 + 1e-3 * X ** 3 - 5e-4 * X * Y ** 2 + 2e-4 * X ** 2 * Y - 3e-4 * Y ** 3 + 0.02 * Y
    g = _grid(c, nx=61, ny=43, x1=60.0, y1=42.0)
    assert np.allclose(SEP.fem_regional(g, 12).regional.z, g.z, atol=1e-9)


def test_fem_rotated_element_and_inverse_mapping():
    lin = lambda X, Y: 5 + 0.1 * X - 0.3 * Y
    g = _grid(lin, nx=101, ny=101, x1=100.0, y1=100.0)
    c, a = np.array([50.0, 50.0]), np.radians(20)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    nodes = (SEP.REFERENCE_NODES[8] * [30.0, 20.0]) @ R.T + c
    r = SEP.fem_regional(g, 8, nodes, outside="blank")
    ok = np.isfinite(r.regional.z)
    assert ok.sum() > 1000 and r.outside > 0
    assert np.allclose(r.regional.z[ok], g.z[ok], atol=1e-9)
    xi, eta, conv = SEP.map_to_element(nodes[:, 0], nodes[:, 1], nodes)
    assert conv.all() and np.allclose(np.column_stack([xi, eta]), SEP.REFERENCE_NODES[8], atol=1e-9)


def test_fem_curved_element_and_moved_nodes():
    g = _grid(lambda X, Y: 0.05 * X + 0.02 * Y, nx=81, ny=61, x1=80.0, y1=60.0)
    nodes = SEP.default_nodes(0, 80, 0, 60, 8)
    nodes[1] += (6.0, 4.0)        # move the south edge mid node inwards (off an anomaly)
    r = SEP.fem_regional(g, 8, nodes, outside="extrapolate")
    # an isoparametric element still reproduces a linear field exactly
    assert np.nanmax(np.abs(r.regional.z - g.z)) < 1e-8
    assert 0 < r.quality < 1


def test_fem_folded_element_and_bad_nodes_are_refused():
    g = _grid(lambda X, Y: X)
    nodes = SEP.default_nodes(0, 60, 0, 40, 8)
    bad = nodes.copy()
    bad[[0, 2]] = bad[[2, 0]]
    with pytest.raises(ValueError):
        SEP.fem_regional(g, 8, bad)
    out = nodes.copy()
    out[4] = (90.0, 60.0)
    with pytest.raises(ValueError, match="outside the grid"):
        SEP.fem_regional(g, 8, out)
    with pytest.raises(ValueError, match="needs 8"):
        SEP.parse_nodes("0 0; 1 1", 8)
    assert np.allclose(SEP.parse_nodes(SEP.format_nodes(nodes), 8), nodes)


def test_fem_node_windows_resist_noise_and_blanks():
    rng = np.random.default_rng(5)
    plane = lambda X, Y: 10 + 0.2 * X - 0.1 * Y
    g = _grid(plane, nx=101, ny=81, x1=100.0, y1=80.0)
    e_node, e_plane = [], []
    for _ in range(20):
        noisy = g.copy(z=g.z + rng.normal(0, 1.0, g.shape))
        e_node.append(np.sqrt(np.mean((SEP.fem_regional(noisy).regional.z - g.z) ** 2)))
        e_plane.append(np.sqrt(np.mean((SEP.fem_regional(noisy, mode="plane", window=9).regional.z - g.z) ** 2)))
    assert np.mean(e_plane) < 0.5 * np.mean(e_node)
    # a plane fit is not biased at the corners, where the window is one-sided; a window mean is
    corner_plane = SEP.node_values(g, SEP.default_nodes(0, 100, 0, 80)[:1], "plane", 9)[0]
    corner_mean = SEP.node_values(g, SEP.default_nodes(0, 100, 0, 80)[:1], "mean", 9)[0]
    assert corner_plane == pytest.approx(g.z[0, 0]) and abs(corner_mean - g.z[0, 0]) > 0.1
    holed = g.copy(z=g.z.copy())
    holed.z[0, 0] = np.nan
    assert np.isfinite(SEP.fem_regional(holed).regional.z).sum() == g.z.size


def test_fem_profile_quadratic_exact():
    s = np.linspace(0, 100, 51)
    v = 3 + 0.1 * s - 0.002 * s ** 2
    reg, pos, vals = SEP.fem_regional_profile(s, v, 3)
    assert np.allclose(reg, v) and np.allclose(pos, [0, 50, 100])


# ============================================================================ polynomial fitting
@pytest.mark.parametrize("order", [4, 5, 6])
def test_trend_high_orders_recover_polynomials(order):
    rng = np.random.default_rng(order)
    g = _grid(lambda X, Y: 0 * X)
    X, Y = g.meshgrid()
    u, v = (X - 30) / 30, (Y - 20) / 20
    z = sum(rng.normal() * u ** a * v ** (d - a) for d in range(order + 1) for a in range(d + 1))
    trend, coef = fit_trend(g.copy(z=z), order)
    assert np.allclose(trend, z, atol=1e-8)
    st = SEP.trend_statistics(z + 0.01 * rng.normal(size=z.shape), trend, (order + 1) * (order + 2) // 2)
    assert st.r2 > 0.99 and st.p < 1e-10 and st.r > 0.99


def test_trend_operation_reports_statistics():
    from potensoft.gui.operations import OPERATIONS
    g = _grid(lambda X, Y: 1 + 0.1 * X + np.sin(X / 5))
    res = OPERATIONS["gm_trend"].run(g, order=6, save_trend=True)
    assert len(res.outputs) == 2 and "R^2" in res.message and "with u = (x" in res.message


# ============================================================================ Hilbert, tensor, second vertical derivative
def _sphere(X, Y, x0=50.0, y0=40.0, h=12.0):
    return h / ((X - x0) ** 2 + (Y - y0) ** 2 + h ** 2) ** 1.5 * 1e4


def test_hilbert_identity_vertical_derivative():
    g = _grid(_sphere, nx=101, ny=81, x1=100.0, y1=80.0)
    pad = Padding("cubic")
    hx, hy = EN.hilbert_transforms(g, pad)
    gx = g.copy(z=np.gradient(g.z, g.dx, axis=1))
    gy = g.copy(z=np.gradient(g.z, g.dy, axis=0))
    fx = EN.hilbert_transforms(gx, pad)[0].z
    fy = EN.hilbert_transforms(gy, pad)[1].z
    fz = derivative_z(g, 1, False, pad).z
    inner = (slice(10, -10), slice(10, -10))
    assert np.abs((fx + fy) - fz)[inner].max() < 0.03 * np.abs(fz).max()
    assert hx.shape == g.shape


def test_gradient_tensor_trace_and_tzz():
    g = _grid(_sphere, nx=101, ny=81, x1=100.0, y1=80.0)
    t = EN.gradient_tensor(g, "other")
    assert np.abs(t["xx"].z + t["yy"].z + t["zz"].z).max() < 1e-9 * np.abs(t["zz"].z).max()
    assert np.allclose(t["zz"].z, derivative_z(g, 1).z)
    assert np.allclose(EN.gradient_tensor(g, "km")["zz"].z, 10 * t["zz"].z)


@pytest.mark.parametrize("op", list(EN.SVD_OPERATORS))
def test_second_vertical_operators_are_consistent(op):
    g = _grid(lambda X, Y: X ** 2 + Y ** 2, nx=21, ny=21, x1=20.0, y1=20.0)
    out = EN.second_vertical_operator(g, op).z
    band = EN.SVD_OPERATORS[op][2]
    assert np.allclose(out[band:-band, band:-band], -4.0)
    assert np.isnan(out[0]).all()
    harmonic = g.copy(z=g.meshgrid()[0] ** 2 - g.meshgrid()[1] ** 2)
    assert np.allclose(EN.second_vertical_operator(harmonic, op).z[band:-band, band:-band], 0.0, atol=1e-9)


def test_second_vertical_operators_need_square_cells():
    with pytest.raises(ValueError, match="square cells"):
        EN.second_vertical_operator(_grid(lambda X, Y: X, nx=21, ny=11, x1=20.0, y1=20.0), "elkins")


def test_second_vertical_operators_approximate_the_fft_derivative():
    g = _grid(_sphere, nx=101, ny=81, x1=100.0, y1=80.0)
    ref = derivative_z(g, 2).z
    for op in ("elkins", "laplace"):
        d = EN.second_vertical_operator(g, op).z
        inner = (slice(20, -20), slice(20, -20))
        assert np.nanmax(np.abs(d - ref)[inner]) < 0.15 * np.abs(ref[inner]).max(), op


# ============================================================================ edge enhancement
def test_local_wavenumber_of_a_sphere_is_three_over_depth():
    h = 10.0
    g = _grid(lambda X, Y: _sphere(X, Y, 100.0, 100.0, h), nx=201, ny=201, x1=200.0, y1=200.0)
    k = EN.local_wavenumber(g, Padding("cubic"))["result"].z
    assert k[100, 100] == pytest.approx(3.0 / h, rel=0.03)


def test_nstd_tdx_curvature_ranges():
    g = _grid(_sphere, nx=101, ny=81, x1=100.0, y1=80.0)
    n = EN.normalized_standard_deviation(g, 5).z
    assert np.isnan(n[:2]).all() and np.nanmin(n) >= 0 and np.nanmax(n) <= 1
    t = EN.balanced_horizontal_derivative(g).z
    assert t.min() >= 0 and t.max() <= np.pi / 2 + 1e-12 and t[40, 50] < 0.05
    c = EN.profile_curvature(g)
    assert np.nanmax(np.abs(c["balanced"].z)) <= 1 + 1e-9
    assert np.nanmin(c["balanced_as"].z) >= 0


def test_nfg_map_peaks_over_the_source():
    g = _grid(_sphere, nx=101, ny=81, x1=100.0, y1=80.0)
    n0 = EN.normalized_full_gradient(g, 0.0).z
    n = EN.normalized_full_gradient(g, 4.0, 0.01).z
    i, j = np.unravel_index(np.nanargmax(n), n.shape)
    assert abs(i - 40) <= 1 and abs(j - 50) <= 1 and n.max() > n0.max() > 3


def test_maxspot_parabola_and_significance():
    x0, y0 = 30.37, 20.61
    g = _grid(lambda X, Y: 100 - (X - x0) ** 2 - 2 * (Y - y0) ** 2)
    # every row and column has its own maximum (significance 1 to 3); only the peak is a maximum in all four
    # directions
    pts = EN.maxspot(g, 4)
    assert len(pts) == 1 and pts[0, 3] == 4
    # the direction whose parabola is highest wins; here the south east diagonal through node (30, 21), whose
    # parabola peaks at (30 + u, 21 - u), u = 0.3833
    assert pts[0, 0] == pytest.approx(30 + 2.3 / 6) and pts[0, 1] == pytest.approx(21 - 2.3 / 6)
    assert pts[0, 2] == pytest.approx(100 - (2.3 / 6 - 0.37) ** 2 - 2 * (0.39 - 2.3 / 6) ** 2)
    assert len(EN.maxspot(g, 1)) > 1
    ridge = _grid(lambda X, Y: -np.abs(X - 30.0))
    pr = EN.maxspot(ridge, 1)
    assert np.allclose(pr[:, 0], 30.0) and np.all(pr[:, 3] >= 1)
    assert len(EN.maxspot(ridge, 2, exact=True)) == 0 or np.all(EN.maxspot(ridge, 2, exact=True)[:, 3] == 2)
    m = EN.maxspot_grid(ridge, pr)
    assert np.nansum(m.z) == pr[:, 3].sum()


def test_maxspot_threshold_drops_ripples():
    g = _grid(lambda X, Y: 100 * np.exp(-((X - 30) ** 2 + (Y - 20) ** 2) / 50) + 0.01 * np.sin(X * 3) * np.cos(Y * 3))
    assert len(EN.maxspot(g, 1, min_fraction=0.05)) < len(EN.maxspot(g, 1))


def test_image_edge_detectors_find_a_step():
    g = _grid(lambda X, Y: np.where(X > 30.5, 10.0, 0.0))
    for fn in (EN.log_edges, EN.canny_edges):
        e = fn(g).z
        cols = np.where(e[5:-5].any(axis=0))[0]
        assert set(cols) <= {28, 29, 30, 31, 32, 33} and len(cols) >= 1, fn.__name__
    s = EN.sobel_magnitude(g).z
    assert np.isnan(s[0]).all() and np.nanargmax(s[20]) in (30, 31)
    m = EN.multi_edge(g, 2).z
    assert np.argmax(m[20]) in (30, 31)


def test_multi_edge_keeps_ramps_and_removes_noise():
    ramp = _grid(lambda X, Y: 3.0 * X - 4.0 * Y)          # Sobel sums 8 times the slope: 8 * hypot(3, 4) = 40
    for levels in (0, 1, 4):
        assert np.allclose(EN.multi_edge(ramp, levels).z[10:-10, 10:-10], 40.0)
    noise = _grid(lambda X, Y: np.random.default_rng(1).normal(size=X.shape))
    m = [EN.multi_edge(noise, levels).z for levels in range(5)]
    assert np.allclose(m[0][1:-1, 1:-1], 8 * EN.sobel_magnitude(noise).z[1:-1, 1:-1])
    assert all((b <= a + 1e-12).all() for a, b in zip(m, m[1:]))          # a level can only lower the response
    assert 0.45 < m[4].mean() / m[0].mean() < 0.6                        # white noise: about half after four levels
    hole = _grid(lambda X, Y: X)
    hole.z[5:9, 5:9] = np.nan
    assert (np.isnan(EN.multi_edge(hole, 3).z) == np.isnan(hole.z)).all()


# ============================================================================ spectra, padding, grid utilities
def test_spectrum_maps_and_autocorrelation():
    g = _grid(lambda X, Y: np.cos(2 * np.pi * X / 10.0))
    a, p = spectrum_maps(g)
    i, j = np.unravel_index(np.argmax(p.z), p.shape)
    fx = a.xmin + j * a.dx
    assert abs(abs(fx) - 0.1) < 0.02
    ac = autocorrelation_map(g)
    c = ac.z[ac.ny // 2, ac.nx // 2]
    assert c == pytest.approx(1.0) and np.nanmax(np.abs(ac.z)) <= 1 + 1e-12
    assert np.allclose(ac.z, ac.z[::-1, ::-1], equal_nan=True)


def test_ramp_padding_is_square_linear_and_periodic():
    z = np.random.default_rng(2).normal(size=(37, 53))
    out = ramp_augment(z)
    assert out.shape == (64, 64) and np.array_equal(out[:37, :53], z)
    # straight lines beyond the data that meet the first value again after one period
    north = np.vstack([out[36:, :53], z[:1]])
    east = np.column_stack([out[:, 52:], out[:, 0]])
    assert np.allclose(np.diff(north, 2, axis=0), 0, atol=1e-12)
    assert np.allclose(np.diff(east, 2, axis=1), 0, atol=1e-12)
    p, off = pad_array(z, Padding("ramp"))
    assert off == (0, 0) and np.array_equal(p, out)


def test_extend_and_resample_to_spacing():
    g = _grid(lambda X, Y: 3 + X)
    e = GO.extend_grid(g, Padding("mirror"))
    r0 = int(round((g.ymin - e.ymin) / g.dy))
    c0 = int(round((g.xmin - e.xmin) / g.dx))
    assert np.allclose(e.z[r0:r0 + g.ny, c0:c0 + g.nx], g.z) and e.dx == pytest.approx(g.dx)
    r = GO.resample_to_spacing(g, 2.5)
    assert r.dx == pytest.approx(2.5) and r.xmin == 0 and np.allclose(r.z, 3 + r.meshgrid()[0])


def test_matrix_text_round_trip(tmp_path):
    from potensoft.io import grids as GI
    z = np.arange(12.0).reshape(3, 4)
    z[1, 2] = np.nan
    g = Grid(z, 10, 40, 5, 25)
    p = str(tmp_path / "m.txt")
    GI.write_matrix_text(p, g, "north")
    back = GI.read_matrix_text(p, 10, 5, 10, 10, "north")
    assert np.allclose(back.z, z, equal_nan=True) and back.extent == g.extent


# ============================================================================ profiles
def test_profile_derivatives_have_the_right_scale_and_no_mean():
    s = np.arange(0, 1000.0, 10.0)
    v = 5.0 + 0.3 * s
    assert np.allclose(PT.derivative_x(v, 10.0, 1, "fd"), 0.3)
    cyl = 200.0 / ((s - 500.0) ** 2 + 200.0 ** 2)
    d = PT.derivative_x(cyl + 100.0, 10.0, 1, "fft")
    fd = PT.derivative_x(cyl + 100.0, 10.0, 1, "fd")
    # the constant 100 must not come back in the derivative
    assert np.abs(d - fd)[5:-5].max() < 0.02 * np.abs(fd).max()


def test_profile_vertical_derivative_hilbert_and_continuation():
    s = np.arange(0, 2000.0, 10.0)
    g = lambda z: (200.0 - z) / ((s - 1000.0) ** 2 + (200.0 - z) ** 2) * 1e4
    v = g(0.0)
    exact = (g(0.01) - g(-0.01)) / 0.02
    assert np.abs(PT.derivative_z(v, 10.0) - exact)[20:-20].max() < 0.01 * np.abs(exact).max()
    assert np.abs(PT.derivative_z_hilbert(v, 10.0) - exact)[20:-20].max() < 0.01 * np.abs(exact).max()
    up = PT.continuation(v, 10.0, -50.0)
    assert np.abs(up - g(-50.0)).max() < 0.005 * v.max()


def test_profile_rtp_matches_grid_rtp_for_a_2d_body():
    # a body striking north: the grid is the same on every row; the profile runs east (azimuth 90)
    x = np.arange(0, 4000.0, 20.0)
    T = 300.0 * (x - 2000) / ((x - 2000) ** 2 + 300.0 ** 2) + 100.0 * 300.0 / ((x - 2000) ** 2 + 300.0 ** 2)
    g = Grid(np.tile(T, (40, 1)), 0, x[-1], 0, 39 * 20.0)
    pad = Padding("cubic")
    grid_rtp = reduction_to_pole(g, 50.0, 20.0, detrend=False, padding=pad).z[20]
    prof_rtp = PT.reduce_to_pole(T, 20.0, 50.0, 20.0, 90.0, padding="cubic")
    inner = slice(30, -30)
    assert np.abs(grid_rtp[inner] - prof_rtp[inner]).max() < 0.02 * np.abs(prof_rtp).max()
    at_pole = PT.reduce_to_pole(T, 20.0, 90.0, 0.0, 33.0)
    assert np.ptp(at_pole - T) < 1e-9          # identity up to a constant (no zero wavenumber term, as the grid)


def test_profile_running_average_is_centred():
    v = np.zeros(41)
    v[20] = 1.0
    r = PT.running_average(v, 5)
    assert np.allclose(r, r[::-1]) and r[20] == pytest.approx(0.2) and r[17] == 0 and r[18] == pytest.approx(0.2)


def test_nfg_section_finds_the_cylinder():
    s = np.arange(0, 2001, 10.0)
    v = 200.0 / ((s - 1000.0) ** 2 + 200.0 ** 2) * 1e4
    r = PT.nfg_section(s, v, 30, zmax=600, dz=10)
    assert abs(r.max_x - 1000.0) <= 10 and abs(r.max_depth - 200.0) <= 30
    tab = PT.nfg_harmonic_scan(s, v, [10, 20], 600, 20)
    assert tab.shape == (2, 4)


def test_profile_tools_registry_runs():
    from potensoft.gui.profile_ops import PROFILE_TOOLS
    s = np.arange(0, 1000.0, 10.0)
    v = 200.0 / ((s - 500.0) ** 2 + 200.0 ** 2) * 1e4 + 0.001 * s
    for tid, tool in PROFILE_TOOLS.items():
        kw = tool.defaults()
        res = tool.run(s, v, 10.0, "cubic", **kw)
        assert res.series or res.message or res.section is not None, tid


def test_profile_padding_methods():
    v = np.random.default_rng(0).normal(size=73)
    v -= v.mean()
    for m in PT.PAD1D_METHODS:
        p, off = PT.pad_1d(v, m)
        assert np.allclose(p[off:off + v.size], v), m
    p, off = PT.pad_1d(v, "ramp")
    assert p.size == 128 and off == 0


# ============================================================================ gridding
def _scatter(n=400, seed=1):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 100, n), rng.uniform(0, 80, n)


@pytest.mark.parametrize("method", ["idw", "shepard", "kriging", "rbf", "linear", "cubic"])
def test_interpolators_honour_data_on_nodes(method):
    xn, yn = np.linspace(0, 100, 26), np.linspace(0, 80, 21)
    X, Y = np.meshgrid(xn, yn)
    xs, ys = X.ravel()[::5], Y.ravel()[::5]
    zs = np.sin(xs / 15) + np.cos(ys / 12)
    g = GD.grid_scattered(xs, ys, zs, 26, 21, 0, 100, 0, 80, method=method, smoothness=0.0)
    assert np.abs(g.z.ravel()[::5] - zs).max() < 1e-6


def test_minimum_curvature_tension_and_accuracy():
    x, y = _scatter()
    f = lambda X, Y: np.sin(X / 15) + np.cos(Y / 12)
    X, Y = np.meshgrid(np.linspace(0, 100, 51), np.linspace(0, 80, 41))
    e = {T: np.abs(GD.grid_scattered(x, y, f(x, y), 51, 41, 0, 100, 0, 80, method="mincurv", tension=T).z
                   - f(X, Y))[5:-5, 5:-5].max() for T in (0.0, 0.25, 1.0)}
    # without tension the surface is the smoothest (best for this smooth field); tension trades accuracy for no
    # overshoot
    assert e[0.0] < 0.02 and e[0.25] < 0.05 and e[1.0] < 0.2


def test_kriging_and_variogram():
    x, y = _scatter(300)
    z = np.sin(x / 15) + np.cos(y / 12)
    nug, sill, rng, lags, gam = GD.fit_variogram(x, y, z)
    assert rng > 0 and sill > 0 and len(lags) == len(gam)
    zz, sd = GD.kriging_grid(x, y, z, np.linspace(0, 100, 21), np.linspace(0, 80, 17), return_std=True)
    assert np.isfinite(zz).all() and (sd >= 0).all()


def test_smoothing_gridders():
    x, y = _scatter(300)
    xn, yn = np.linspace(0, 100, 21), np.linspace(0, 80, 17)
    X, Y = np.meshgrid(xn, yn)
    plane = lambda X, Y: 2 + 0.1 * X - 0.05 * Y
    assert np.allclose(GD.local_poly_grid(x, y, plane(x, y), xn, yn, 1, 12), plane(X, Y))
    quad = lambda X, Y: 1 + 0.01 * X ** 2 - 0.02 * X * Y
    assert np.allclose(GD.polynomial_grid(x, y, quad(x, y), xn, yn, 2), quad(X, Y))
    ma = GD.moving_average_grid(x, y, np.full(len(x), 7.0), xn, yn, radius=15.0)
    assert np.allclose(ma[np.isfinite(ma)], 7.0)
    for k in GD.RBF_KERNELS:
        assert np.isfinite(GD.rbf_grid(x, y, plane(x, y), xn, yn, k, 0.0, 50)).all(), k


# ============================================================================ digitising
def test_affine_calibration():
    from potensoft.core.digitize import AffineCalibration
    rng = np.random.default_rng(0)
    M = np.array([[2.0, 0.3, 500.0], [-0.2, -1.5, 9000.0]])
    pix = rng.uniform(0, 800, (6, 2))
    xy = (np.column_stack([pix, np.ones(6)]) @ M.T)
    cal = AffineCalibration.from_points(pix, xy)
    assert np.allclose(cal.matrix, M) and cal.rms < 1e-8
    x, y = cal.to_map(*pix.T)
    assert np.allclose(np.column_stack([x, y]), xy)
    c, r = cal.to_pixel(x, y)
    assert np.allclose(np.column_stack([c, r]), pix)
    e = AffineCalibration.from_extent(100, 50, 0.0, 10.0, 0.0, 5.0)
    assert np.allclose(e.to_map(-0.5, -0.5), (0.0, 5.0)) and np.allclose(e.to_map(99.5, 49.5), (10.0, 0.0))
    with pytest.raises(ValueError, match="line"):
        AffineCalibration.from_points([[0, 0], [1, 1], [2, 2]], [[0, 0], [1, 1], [2, 2]])


# ============================================================================ forward model files
def _cells_gz(xn, zn, rho, x0):
    """Gravity (mGal) at (x0, 0) of infinitely long cells, by quadrature of 2 G rho z / (x^2 + z^2); km, kg/m3.

    The integral over depth is done in closed form, the one along x numerically."""
    from scipy.integrate import quad
    total = 0.0
    for j in range(len(xn) - 1):
        for i in range(len(zn) - 1):
            f = lambda x: 0.5 * np.log(((x - x0) ** 2 + zn[i + 1] ** 2) / ((x - x0) ** 2 + zn[i] ** 2))
            inside = [x0] if xn[j] < x0 < xn[j + 1] else None
            total += rho[i, j] * quad(f, xn[j], xn[j + 1], points=inside, limit=200)[0]
    return 2 * 6.674e-11 * total * 1e3 * 1e5


def test_2dman_mesh_gravity_against_quadrature(tmp_path):
    from potensoft.io import forward_files as FWD
    p = tmp_path / "2dMan.txt"
    idx = np.ones((4, 9), dtype=int)
    idx[1:3, 3:6] = 2
    p.write_text("9 4 1 0.5\n1\n" + "\n".join(" ".join(map(str, r)) for r in idx) + "\n0 300\n")
    assert FWD.detect(str(p)) == "2dman"
    mesh = FWD.read_2dman(str(p))
    xs, gz = FWD.forward_2dman(mesh)
    assert np.allclose(xs, np.arange(9) + 0.5)
    assert np.allclose(gz, [_cells_gz(mesh["xnode"], mesh["znode"], mesh["values"], x) for x in xs], rtol=1e-6)
    sec = FWD.section_grid_2dman(mesh)
    assert sec.shape == (4, 9) and sec.ymax == pytest.approx(-0.25)


def test_g3dfor_and_m3dfor_import(tmp_path):
    from potensoft.core.prism import model_grids
    from potensoft.io import forward_files as FWD
    pg = tmp_path / "g3dfor.txt"
    pg.write_text("20 20 1 1 1\n[x1 x2 y1 y2 z1 z2 rho]\n8 12 8 12 0.1 2 300\n")
    m = FWD.read_g3dfor(str(pg))
    assert (m.nx, m.ny, m.length_unit) == (21, 21, "km") and m.prisms[0].density == pytest.approx(0.3)
    gz = model_grids(m, ("gz",))["gz"]
    assert gz.z[10, 10] == pytest.approx(14.2976, rel=1e-4)      # closed form of a prism, G = 6.674e-11
    pm = tmp_path / "m3dfor.txt"
    pm.write_text("20 20 1 1 1 55 4 0\n8 12 8 12 1 3 60 0 10\n")
    mm, cr = FWD.read_m3dfor(str(pm))
    assert cr == 0 and mm.prisms[0].magnetization == pytest.approx(0.1) and mm.field_inc == 55
    tt = model_grids(mm, ("tt",))["tt"]
    assert tt.z[10, 10] == pytest.approx(13.9218, rel=1e-4)      # closed form of a magnetised prism


# ============================================================================ GUI registry and colour map
def test_new_operations_run_with_defaults():
    from potensoft.gui.operations import OPERATIONS
    g = _grid(_sphere, nx=61, ny=61, x1=60.0, y1=60.0)
    for oid in ("sep_fem", "gm_hilbert", "gm_tensor", "der_svd_ops", "edge_localwn", "edge_nstd", "edge_tdx",
                "edge_curv", "edge_nfg", "edge_maxspot", "edge_sobel", "edge_multi", "edge_log", "edge_canny",
                "an_spec2d", "an_autocorr", "grid_extend"):
        op = OPERATIONS[oid]
        kw = op.default_params(g)
        if op.uses_padding:
            kw["padding"] = Padding()
        res = op.run(g, **kw)
        assert res.outputs and op.help, oid
    res = OPERATIONS["sep_fem"].run(g)
    assert res.extra["nodes"].shape == (8, 2) and res.extra["tables"][0][2].shape == (8, 4)


def test_anatolia_colormap():
    import matplotlib
    import potensoft.gui.widgets.mapview  # noqa: F401  (registers it)
    c = matplotlib.colormaps["anatolia"]
    low, mid, high = (np.array(c(v)[:3]) for v in (0.0, 0.5, 1.0))
    assert low[2] > 0.9 > low[0] and mid.min() > 0.98 and high[0] > 0.8 > high[2]     # blue, white, red


def test_nfg_filon_option_is_the_modulus_of_a_complex_series():
    # V_x + i V_z = (pi / L) sum n B_n q_n^m exp(pi n (z + i x) / L), here with Filon's beta factor in B_n
    s = np.arange(0, 1001, 10.0)
    v = 150.0 / ((s - 400.0) ** 2 + 150.0 ** 2) * 1e4
    N, M, L, m = 9, s.size, s[-1], 0.1
    r = PT.nfg_section(s, v, N, 300, 50, m, remove_line=False, coefficients="filon")
    n = np.arange(1, N + 1)
    t = np.pi * n / (2 * (M - 1))
    beta = 2 * (t * (1 + np.cos(t) ** 2) - np.sin(2 * t)) / t ** 3
    sums = np.array([np.sum(v[:-1] * np.sin(k * np.pi * np.arange(1, M) / (M - 1))) for k in n])
    amp = n * beta * sums / (M - 1) * np.sinc(n / N) ** m
    x = s + 10.0                                                      # the series is read one sample further on
    for row, z in zip(r.nfg, np.arange(0, 301, 50.0)):
        w = np.abs(np.exp(np.pi * np.multiply.outer(z + 1j * x, n) / L) @ amp)
        assert np.allclose(row, w / w.mean(), rtol=1e-9)
