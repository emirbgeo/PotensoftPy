import numpy as np
import pytest

from potensoft.core import edges as E
from potensoft.core import synthetic as S
from potensoft.core.grid import Grid
from potensoft.core.spectrum import depth_from_slope, moving_average, radial_spectrum
from potensoft.core.trend import fit_trend, remove_trend, trend_equation

from conftest import rel_rms


def test_edge_tools_ranges_and_peaks(xy, make_grid):
    X, Y = xy
    g = make_grid(S.sphere_gravity(X, Y, 0, 0, 800, 300, 0.5))
    t = E.tilt_angle(g)["result"].z
    assert t.min() >= -np.pi / 2 - 1e-9 and t.max() <= np.pi / 2 + 1e-9
    assert np.unravel_index(np.argmax(t), t.shape) in [(49, 49), (49, 50), (50, 49), (50, 50)]
    th = E.theta_map(g)["result"].z
    assert th.min() >= 0 and th.max() <= 1 + 1e-9
    a = E.analytic_signal(g)["result"].z
    i, j = np.unravel_index(np.argmax(a), a.shape)
    assert abs(i - 49.5) <= 1.5 and abs(j - 49.5) <= 1.5
    h = E.horizontal_gradient_magnitude(g)["result"].z
    i, j = np.unravel_index(np.argmax(h), h.shape)    # HGM of a sphere peaks on a ring of radius depth/2
    r = np.hypot(X[i, j], Y[i, j])
    assert abs(r - 400) < 120
    hta = E.hyperbolic_tilt_angle(g)["result"].z
    assert np.isfinite(hta).all()
    td = E.tilt_derivative(g)["result"].z
    assert np.isfinite(td).all()


def test_tilt_degrees_option(xy, make_grid):
    X, Y = xy
    g = make_grid(S.sphere_gravity(X, Y, 0, 0, 800, 300, 0.5))
    r = E.tilt_angle(g)["result"].z
    d = E.tilt_angle(g, degrees=True)["result"].z
    assert np.allclose(np.degrees(r), d)


def test_hgm_against_analytic(xy, make_grid):
    X, Y = xy
    g = S.sphere_gravity(X, Y, 0, 0, 800, 300, 0.5)
    h = 1e-3
    gx = (S.sphere_gravity(X + h, Y, 0, 0, 800, 300, 0.5) - S.sphere_gravity(X - h, Y, 0, 0, 800, 300, 0.5)) / (2 * h)
    gy = (S.sphere_gravity(X, Y + h, 0, 0, 800, 300, 0.5) - S.sphere_gravity(X, Y - h, 0, 0, 800, 300, 0.5)) / (2 * h)
    out = E.horizontal_gradient_magnitude(make_grid(g))["result"].z
    assert rel_rms(out, np.hypot(gx, gy)) < 2.0


@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_trend_recovers_polynomial_exactly(order):
    x = np.linspace(100, 900, 41)
    y = np.linspace(2000, 2600, 31)
    X, Y = np.meshgrid(x, y)
    coef = [3.0, 0.01, -0.02, 1e-5, 2e-5, -3e-5, 1e-8, -2e-8, 3e-9, 1e-9][: {0: 1, 1: 3, 2: 6, 3: 10}[order]]
    terms = [np.ones_like(X), X, Y, X * Y, X ** 2, Y ** 2, X ** 2 * Y, X * Y ** 2, X ** 3, Y ** 3]
    z = sum(c * t for c, t in zip(coef, terms))
    g = Grid(z, x[0], x[-1], y[0], y[-1])
    trend, cm = fit_trend(g, order)
    assert np.allclose(trend, z, rtol=1e-9, atol=1e-9 * np.abs(z).max())
    assert np.allclose(cm, coef, rtol=1e-5, atol=1e-12)
    resid, tgrid, _ = remove_trend(g, order)
    assert np.abs(resid.z).max() < 1e-8 * np.abs(z).max()
    assert trend_equation(cm, order).startswith("f(x,y) =")


def test_trend_ignores_blanks():
    X, Y = np.meshgrid(np.arange(20.0), np.arange(15.0))
    z = 2 + 0.5 * X - 0.25 * Y
    z[3:5, 3:5] = np.nan
    trend, cm = fit_trend(Grid(z, 0, 19, 0, 14), 1)
    assert np.allclose(cm, [2, 0.5, -0.25])


def test_radial_spectrum_depth_estimate():
    # Spector-Grant: ln P of a point source at depth h decays as exp(-2 h k)
    n, dx = 256, 50.0
    c = (n - 1) * dx / 2
    x = np.arange(n) * dx - c
    X, Y = np.meshgrid(x, x)
    depth = 1000.0
    g = Grid(S.sphere_gravity(X, Y, 0, 0, depth, 100, 1.0), -c, c, -c, c)
    f, P = radial_spectrum(g, window=False)
    sel = (f > 0.0003) & (f < 0.0012)
    h, slope, _ = depth_from_slope(f[sel], np.log(P[sel]))
    assert abs(h - depth) / depth < 0.1


def test_moving_average_matches_matlab_smooth():
    y = np.array([1.0, 2, 3, 4, 10, 6, 7])
    out = moving_average(y, 5)
    assert out[0] == 1 and out[1] == 2 and np.isclose(out[3], (2 + 3 + 4 + 10 + 6) / 5) and out[-1] == 7
