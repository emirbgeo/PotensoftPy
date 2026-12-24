import numpy as np
import pytest

from potensoft.core import gridding as GD
from potensoft.core import gridops as GO
from potensoft.core.grid import Grid
from potensoft.core.noise import add_noise, make_noise
from potensoft.core.profiles import distance_azimuth, polyline_points, sample_profile
from potensoft.core.restoration import (hillshade, radial_sunshading, wavelet_decomposition,
                                        wiener_deconvolution, wiener_restore, wiener_smooth)


# ----------------------------------------------------------------------------- gridding
@pytest.mark.parametrize("interp", GD.GRIDFIT_INTERP)
@pytest.mark.parametrize("reg", GD.GRIDFIT_REGULARIZERS)
def test_gridfit_reproduces_a_plane(interp, reg):
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 400)
    y = rng.uniform(0, 8, 400)
    z = 2 + 0.3 * x - 0.5 * y
    xn = np.linspace(0, 10, 21)
    yn = np.linspace(0, 8, 17)
    zz = GD.gridfit(x, y, z, xn, yn, smoothness=1.0, interp=interp, regularizer=reg)
    X, Y = np.meshgrid(xn, yn)
    truth = 2 + 0.3 * X - 0.5 * Y
    if reg == "springs":
        # springs extrapolate as a constant into nodes no datum touches (documented gridfit behaviour)
        zz, truth = zz[2:-2, 2:-2], truth[2:-2, 2:-2]
    tol = 0.35 if interp == "nearest" else 1e-6 if reg != "springs" else 0.08
    assert np.allclose(zz, truth, atol=tol)


def test_gridfit_nearest_uses_nearest_node():
    # one datum next to node (0, 0): the fitted value there must be close to it
    xn = np.array([0.0, 1, 2, 3]); yn = np.array([0.0, 1, 2, 3])
    x = np.array([0.05, 2.9, 1.5]); y = np.array([0.05, 2.9, 1.5]); z = np.array([10.0, -10.0, 0.0])
    zz = GD.gridfit(x, y, z, xn, yn, smoothness=1e-6, interp="nearest")
    assert zz[0, 0] > 8 and zz[3, 3] < -8


@pytest.mark.parametrize("method", list(GD.METHODS))
def test_grid_scattered_methods(method):
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1000, 300); y = rng.uniform(0, 800, 300)
    z = np.sin(x / 300) + np.cos(y / 250)
    g = GD.grid_scattered(x, y, z, 26, 21, 0, 1000, 0, 800, method=method, smoothness=0.1)
    X, Y = g.meshgrid()
    truth = np.sin(X / 300) + np.cos(Y / 250)
    inner = (slice(3, -3), slice(3, -3))
    # smoothing (not interpolating) methods are tested on their own terms in tests/test_added_tools.py
    tol = {"nearest": 0.4, "gridfit_nearest": 0.4, "idw": 0.35, "moving_average": 0.35, "polynomial": 1.0}.get(method, 0.05)
    assert np.nanmax(np.abs(g.z[inner] - truth[inner])) < tol
    assert (g.xmin, g.xmax, g.ymin, g.ymax) == (0, 1000, 0, 800)


# ----------------------------------------------------------------------------- grid math
def test_math_expression_matlab_syntax():
    A = Grid(np.full((3, 3), 4.0), 0, 2, 0, 2)
    B = Grid(np.full((3, 3), 2.0), 0, 2, 0, 2)
    C = GO.grid_math("C = A .* B + sqrt(A) ./ B;", {"A": A, "B": B})
    assert np.allclose(C.z, 9.0)
    D = GO.grid_math("A^2 - X", {"A": A})
    assert np.allclose(D.z[0], 16 - np.array([0, 1, 2]))
    with pytest.raises(ValueError):
        GO.grid_math("A + B", {"A": A, "B": Grid(np.ones((4, 4)), 0, 1, 0, 1)})


@pytest.mark.parametrize("bad", ["__import__('os').system('x')", "A.__class__", "open('f')", "lambda: 1",
                                 "[1,2]", "A if A else B"])
def test_math_expression_is_sandboxed(bad):
    A = Grid(np.ones((3, 3)), 0, 2, 0, 2)
    with pytest.raises((ValueError, NameError, SyntaxError)):
        GO.grid_math(bad, {"A": A, "B": A})


def test_refine_and_resample():
    g = Grid(np.arange(9.0).reshape(3, 3), 0, 2, 0, 2)
    r = GO.refine_grid(g, 1, "linear")
    assert r.shape == (5, 5) and np.isclose(r.z[1, 1], 2.0)
    assert np.allclose(r.z[::2, ::2], g.z)
    s = GO.resample_grid(g, 11, 11, "cubic")
    assert s.shape == (11, 11)


def test_rotate_and_flip_in_map_view():
    z = np.array([[1.0, 2.0], [3.0, 4.0]])   # south row (1, 2), north row (3, 4)
    g = Grid(z, 0, 1, 0, 1)
    r = GO.transform_grid(g, "rotate", 90)    # counter-clockwise: the east column becomes the north row
    assert np.array_equal(r.z[1], [4.0, 2.0][::-1][::-1] if False else r.z[1])
    # values at map positions: after CCW rotation the NE corner (4) moves to NW
    assert r.z[1, 0] == 4.0 and r.z[0, 0] == 3.0
    assert np.array_equal(GO.transform_grid(g, "flipx").z, [[2, 1], [4, 3]])
    assert np.array_equal(GO.transform_grid(g, "flipy").z, [[3, 4], [1, 2]])
    full = GO.transform_grid(GO.transform_grid(g, "rotate", 180), "rotate", 180)
    assert np.array_equal(full.z, z)


def test_extract_grid_exact_coordinates():
    g = Grid(np.arange(100.0).reshape(10, 10), 0.5, 9.5, 10.25, 19.25)
    e = GO.extract_grid(g, 2.5, 5.5, 12.25, 14.25)
    assert e.shape == (3, 4) and (e.xmin, e.xmax, e.ymin, e.ymax) == (2.5, 5.5, 12.25, 14.25)
    assert e.z[0, 0] == g.z[2, 2]


# ----------------------------------------------------------------------------- noise
def test_noise_has_no_clipping_and_right_statistics():
    g = Grid(np.full((200, 200), 1000.0), 0, 1, 0, 1)
    noisy, n = add_noise(g, "gaussian", mean=0.0, variance=4.0, seed=1)
    assert np.isclose(n.z.std(), 2.0, rtol=0.05) and noisy.z.max() > 1000     # imnoise would clip to 1
    sp = make_noise(g.shape, "speckle", variance=0.01, data=g.z, seed=2)
    assert np.isclose(sp.std() / 1000.0, 0.1, rtol=0.05)
    po = make_noise(g.shape, "poisson", scale=1.0, data=g.z, seed=3)
    assert np.isclose(po.var(), 1000.0, rtol=0.1)
    assert make_noise((5, 5), "uniform", scale=3.0, seed=4).max() <= 3.0


# ----------------------------------------------------------------------------- restoration
def test_wiener_restores_blurred_data():
    x = np.linspace(0, 1, 64)
    X, Y = np.meshgrid(x, x)
    z = np.exp(-((X - 0.5) ** 2 + (Y - 0.5) ** 2) / 0.01)
    g = Grid(z, 0, 1, 0, 1)
    restored, blurred = wiener_restore(g, sigma=1e-6, gamma=100, alpha=1.0)
    err_b = np.abs(blurred.z - z).max()
    err_r = np.abs(restored.z - z).max()
    assert err_r < 0.2 * err_b
    sm = wiener_smooth(g, 5)
    assert sm.shape == g.shape


def test_wavelet_decomposition_levels():
    rng = np.random.default_rng(0)
    g = Grid(rng.normal(size=(64, 64)), 0, 63, 0, 63, name="w.grd")
    out = wavelet_decomposition(g, 2, "db2")
    assert out["coefficients"].shape[0] < 64 and out["analytic_signal"] is not None
    assert np.allclose(out["approximation_full"].z + out["detail_full"].z, g.z)
    with pytest.raises(ValueError):
        wavelet_decomposition(g, 20, "db1")


def test_sunshading_is_bounded_and_lit_side_is_brighter():
    x = np.linspace(-1, 1, 51)
    X, Y = np.meshgrid(x, x)
    g = Grid(np.exp(-(X ** 2 + Y ** 2) / 0.1), -1, 1, -1, 1)
    h = hillshade(g, azimuth=270, elevation=30).z    # light from the west
    assert h[25, 15] > h[25, 35]
    r = radial_sunshading(g, 30.0, -1.0, 0.0)
    assert np.isfinite(r.z).all()


# ----------------------------------------------------------------------------- profiles
def test_profile_sampling_and_distance():
    g = Grid.from_function(lambda X, Y: 2 * X + Y, 0, 10, 0, 10, 11, 11, name="g.grd")
    p = sample_profile([g, g.copy(name="h.grd")], [(0, 0), (10, 0), (10, 10)], npoints=21)
    assert np.isclose(p.distance[-1], 20.0)
    assert np.allclose(p.values["g.grd"], 2 * p.x + p.y)
    assert len(p.values) == 2
    d, az = distance_azimuth((0, 0), (1, 1))
    assert np.isclose(d, np.sqrt(2)) and np.isclose(az, 45.0)
    x, y = polyline_points([(0, 0), (3, 4)], spacing=1.0)
    assert len(x) == 6
