"""Analytic validation of the potential field transformations."""
import numpy as np
import pytest

from potensoft.core import synthetic as S
from potensoft.core import transforms as T
from potensoft.core.fft import Padding

from conftest import rel_rms


@pytest.mark.parametrize("inc,dec,tol", [(56, 5, 0.5), (75, -10, 0.5), (30, 40, 1.5)])
def test_rtp_against_analytic_pole_field(xy, make_grid, inc, dec, tol):
    X, Y = xy
    tmi = S.sphere_tmi(X, Y, 0, 0, 1000, 300, 1.0, inc, dec)
    truth = S.sphere_tmi(X, Y, 0, 0, 1000, 300, 1.0, 90, 0)
    out = T.reduction_to_pole(make_grid(tmi), inc, dec, detrend=False)
    assert rel_rms(out.z, truth) < tol


def test_rtp_with_remanence(xy, make_grid):
    X, Y = xy
    tmi = S.sphere_tmi(X, Y, 0, 0, 1000, 300, 1.0, 55, 5, m_inc=20, m_dec=60)
    truth = S.sphere_tmi(X, Y, 0, 0, 1000, 300, 1.0, 90, 0, m_inc=90, m_dec=0)
    out = T.reduction_to_pole(make_grid(tmi), 55, 5, mag_inc=20, mag_dec=60, detrend=False)
    assert rel_rms(out.z, truth) < 1.5


def test_rte_is_identity_at_equator_and_correct_elsewhere(xy, make_grid):
    X, Y = xy
    eq = S.sphere_tmi(X, Y, 0, 0, 1000, 300, 1.0, 0, 10)
    assert rel_rms(T.reduction_to_equator(make_grid(eq), 0, 10).z, eq) < 1e-6
    tm = S.sphere_tmi(X, Y, 0, 0, 1000, 300, 1.0, 56, 10)
    assert rel_rms(T.reduction_to_equator(make_grid(tm), 56, 10).z, eq) < 0.5


@pytest.mark.parametrize("src,dst", [("Z", "X"), ("Z", "Y"), ("Z", "T"), ("T", "Z"), ("T", "X"), ("T", "Y")])
def test_component_transforms(xy, make_grid, src, dst):
    X, Y = xy
    inc, dec = 56, 10
    bn, be, bz = S.dipole_field(X, Y, 0, 0, 1000, 1.1e8, inc, dec)
    tt = S.total_field_anomaly(bn, be, bz, inc, dec)
    comp = {"X": bn, "Y": be, "Z": bz, "T": tt}
    out = T.component_transform(make_grid(comp[src]), src, dst, inc, dec, detrend=False)
    assert rel_rms(out.z, comp[dst]) < 0.6


def test_component_transform_from_horizontal_is_approximate(xy, make_grid):
    """Bx has no energy on the ky = 0 line, so X -> Z cannot be exact (documented limitation)."""
    X, Y = xy
    bn, be, bz = S.dipole_field(X, Y, 0, 0, 1000, 1.1e8, 56, 10)
    out = T.component_transform(make_grid(bn), "X", "Z", 56, 10, detrend=False)
    assert rel_rms(out.z, bz) < 25
    assert np.corrcoef(out.z.ravel(), bz.ravel())[0, 1] > 0.95


def test_pseudo_gravity_and_pseudo_magnetic_poisson(xy, make_grid):
    X, Y = xy
    inc, dec, J, rho = 56, 10, 2.0, 0.5
    tmi = S.sphere_tmi(X, Y, 0, 0, 1500, 500, J, inc, dec)
    g = S.sphere_gravity(X, Y, 0, 0, 1500, 500, rho)
    pg = T.pseudo_gravity(make_grid(tmi), inc, dec, rho, J / 1000.0, detrend=False)
    assert rel_rms(pg.z, g) < 1.0
    assert np.isclose(pg.z.max(), g.max(), rtol=0.05)
    pm = T.pseudo_magnetic(make_grid(g), inc, dec, rho, J / 1000.0, detrend=False)
    assert rel_rms(pm.z, tmi) < 0.5


def test_upward_continuation(xy, make_grid):
    X, Y = xy
    g0 = S.sphere_gravity(X, Y, 0, 0, 1000, 300, 0.5)
    g1 = S.sphere_gravity(X, Y, 0, 0, 1000, 300, 0.5, height=500)
    out = T.upward_continuation(make_grid(g0), 500)
    assert rel_rms(out.z, g1) < 0.2
    # Potensoft sign convention: negative distance = upward
    assert np.allclose(T.continuation(make_grid(g0), -500).z, out.z)


def test_downward_continuation_small_distance(xy, make_grid):
    X, Y = xy
    g_deep = S.sphere_gravity(X, Y, 0, 0, 2000, 300, 0.5, height=200)
    g0 = S.sphere_gravity(X, Y, 0, 0, 2000, 300, 0.5)
    out = T.downward_continuation(make_grid(g_deep), 200)
    assert rel_rms(out.z, g0) < 1.0
    reg = T.downward_continuation(make_grid(g_deep), 200, regularization=1e-2)
    assert np.isfinite(reg.z).all()


def test_regularised_downward_continuation_is_stable_with_noise(xy, make_grid):
    X, Y = xy
    rng = np.random.default_rng(3)
    g1 = S.sphere_gravity(X, Y, 0, 0, 1500, 300, 0.5, height=300) + rng.normal(0, 1e-3, X.shape)
    g0 = S.sphere_gravity(X, Y, 0, 0, 1500, 300, 0.5)
    plain = T.downward_continuation(make_grid(g1), 300)
    reg = T.downward_continuation(make_grid(g1), 300, regularization=50.0)
    assert rel_rms(reg.z, g0) < rel_rms(plain.z, g0)


@pytest.mark.parametrize("depth,tol", [(300, 0.1), (1000, 0.5), (3000, 3.5)])
def test_vertical_derivative_against_analytic(xy, make_grid, depth, tol):
    X, Y = xy
    g = S.sphere_gravity(X, Y, 0, 0, depth, 200, 0.5)
    truth = S.sphere_gz_derivative(X, Y, 0, 0, depth, 200, 0.5)
    out = T.derivative_z(make_grid(g), 1)
    assert rel_rms(out.z, truth) < tol


def test_horizontal_derivatives(xy, make_grid):
    X, Y = xy
    g = S.sphere_gravity(X, Y, 300, -200, 800, 200, 0.5)
    h = 1e-3
    tx = (S.sphere_gravity(X + h, Y, 300, -200, 800, 200, 0.5) - S.sphere_gravity(X - h, Y, 300, -200, 800, 200, 0.5)) / (2 * h)
    ty = (S.sphere_gravity(X, Y + h, 300, -200, 800, 200, 0.5) - S.sphere_gravity(X, Y - h, 300, -200, 800, 200, 0.5)) / (2 * h)
    for method, tol in (("fd", 2.0), ("fft", 1.0)):
        assert rel_rms(T.derivative_x(make_grid(g), 1, method).z, tx) < tol
        assert rel_rms(T.derivative_y(make_grid(g), 1, method).z, ty) < tol


def test_vertical_integration_inverts_derivative(xy, make_grid):
    X, Y = xy
    g = S.sphere_gravity(X, Y, 0, 0, 800, 200, 0.5)
    d = T.derivative_z(make_grid(g), 1)
    back = T.vertical_integration(d, 1)
    assert rel_rms(back.z, g) < 1.5   # DC and edge content of the derivative are not recoverable


def test_layer_filter_dc_and_shape(xy, make_grid):
    X, Y = xy
    z = np.full(X.shape, 7.0)
    out = T.layer_filter(make_grid(z), 100, 500, normalize=True, detrend=False)
    assert np.allclose(out.z, 7.0)
    with pytest.raises(ValueError):
        T.layer_filter(make_grid(z), 500, 100)


def test_rtp_legacy_padding_still_accurate(xy, make_grid):
    X, Y = xy
    tmi = S.sphere_tmi(X, Y, 0, 0, 1000, 300, 1.0, 56, 5)
    truth = S.sphere_tmi(X, Y, 0, 0, 1000, 300, 1.0, 90, 0)
    out = T.reduction_to_pole(make_grid(tmi), 56, 5, detrend=False, padding=Padding("legacy"))
    assert rel_rms(out.z, truth) < 0.5
