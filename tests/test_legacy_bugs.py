"""Each test reproduces one defect of Potensoft 1.0 (via a faithful port in
potensoft.core.legacy) and checks that PotensoftPy does not have it.
The numbers are the ones quoted in docs/BUG_REPORT.md.
"""
import numpy as np

from potensoft.core import fft as F
from potensoft.core import legacy as L
from potensoft.core import synthetic as S
from potensoft.core import transforms as T
from potensoft.core.filters_freq import filter_grid
from potensoft.core.grid import Grid
from potensoft.core.trend import fit_trend

from conftest import rel_rms


def test_bug01_rtp_linspace_wavenumbers(xy, make_grid):
    X, Y = xy
    tmi = S.sphere_tmi(X, Y, 0, 0, 1000, 300, 1.0, 56, 5)
    truth = S.sphere_tmi(X, Y, 0, 0, 1000, 300, 1.0, 90, 0)
    legacy = L.rtp(tmi, 56, 5, 100.0, 100.0, "potensoft")
    new = T.reduction_to_pole(make_grid(tmi), 56, 5, detrend=False).z
    assert rel_rms(legacy, truth) > 5.0
    assert rel_rms(new, truth) < 0.5


def test_bug02_dzder_one_bin_low(xy, make_grid):
    X, Y = xy
    g = S.sphere_gravity(X, Y, 0, 0, 1000, 200, 0.5)
    truth = S.sphere_gz_derivative(X, Y, 0, 0, 1000, 200, 0.5)
    legacy = L.dz_kernel(g, 100.0, 1, "potensoft")
    legacy = legacy if rel_rms(legacy, truth) < rel_rms(-legacy, truth) else -legacy
    assert rel_rms(legacy, truth) > 15.0
    assert rel_rms(T.derivative_z(make_grid(g), 1).z, truth) < 0.5
    idx = np.round(L.kmag_dzder(8, 1, 1)[:, 4] / (2 * np.pi / 8)).astype(int)
    assert list(idx) == [4, 3, 2, 1, 0, 0, 1, 2]


def test_bug03_gaussian_filter_half_bin_offset():
    x = np.arange(100) * 100.0
    X, Y = np.meshgrid(x, x)
    field = S.sphere_gravity(X, Y, 5000, 5000, 6000, 800, 0.5) + S.sphere_gravity(X, Y, 3000, 6000, 800, 200, 0.5)
    s = 1 / 10000.0
    a = L.gaussian_lp(field, 100.0, s, "potensoft")
    b = L.gaussian_lp(field, 100.0, s, "dft")
    assert rel_rms(a, b) > 5.0


def test_bug04_rte_sign(xy, make_grid):
    X, Y = xy
    eq = S.sphere_tmi(X, Y, 0, 0, 1000, 300, 1.0, 0, 10)
    legacy = L.rte_legacy(eq, 0.0, 10.0, 100.0, 100.0)
    assert np.corrcoef(legacy.ravel(), eq.ravel())[0, 1] < -0.9      # returns roughly -data
    new = T.reduction_to_equator(make_grid(eq), 0, 10).z
    assert rel_rms(new, eq) < 1e-6          # identical apart from the mean (H(0) is undefined)


def test_bug05_component_transform_discards_phase(xy, make_grid):
    X, Y = xy
    bn, be, bz = S.dipole_field(X, Y, 0, 0, 1000, 1.1e8, 56, 10)
    tt = S.total_field_anomaly(bn, be, bz, 56, 10)
    # rows south to north, as read_ASCII_grid.m stores a grid and TMI_Trans.m passes it
    legacy = L.transformation_T_to_z_legacy(tt, 100.0, 100.0, 56, 10)
    new = T.component_transform(make_grid(tt), "T", "Z", 56, 10, detrend=False).z
    assert rel_rms(legacy, bz) > 20.0
    assert rel_rms(new, bz) < 0.5


def test_bug06_cubic_trend_normal_matrix():
    x = np.arange(30.0)
    X, Y = np.meshgrid(x, x, indexing="ij")
    z = 1 + 0.1 * X + 0.2 * Y + 0.01 * X * Y + 0.001 * X ** 3 - 0.002 * Y ** 2 * X
    resid_legacy, ts, co = L.remove_trend_legacy(z, 3)
    g = Grid(z.T, 0, 29, 0, 29)
    trend, _ = fit_trend(g, 3)
    assert np.abs(resid_legacy).max() > 1e-3 * np.abs(z).max()
    assert np.abs(g.z - trend).max() < 1e-9 * np.abs(z).max()


def test_bug07_geosoft_2byte_export_offset():
    z = np.linspace(40000.0, 40100.0, 400).reshape(20, 20)   # e.g. a total field grid in nT
    stored, back = L.export_geogrd_legacy_values(z)
    assert np.abs(back - z).max() > 100.0                     # the MATLAB writer could not round-trip it


def test_bug08_taper2d_zero_column_for_odd_padding():
    g = np.ones((101, 101))
    gt = L.taper2d(g, 128, 101, 101, 13, 13)
    assert np.sum(np.all(gt == 0, axis=0)) == 1
    assert not np.any(np.all(F.legacy_taper(g, 128, 128, 13, 13) == 0, axis=0))


def test_bug09_cubic_edge_overshoot_with_noise(xy):
    rng = np.random.default_rng(1)
    noise = rng.normal(size=(100, 100))
    legacy = L.taper2d(noise, 128, 100, 100, 14, 14)
    assert np.abs(legacy).max() > 4 * np.abs(noise).max()          # MATLAB taper2d: about 6x
    X, Y = xy
    noisy = S.sphere_gravity(X, Y, 0, 0, 1000, 300, 0.5) + rng.normal(0, 0.02, X.shape)
    d = noisy - noisy.mean()
    plain = F.legacy_taper(d, 200, 200, 50, 50, adaptive=False)     # plain cubic over 50 % padding
    adaptive = F.legacy_taper(d, 200, 200, 50, 50, adaptive=True)
    assert np.abs(plain).max() > 5 * np.abs(d).max()
    assert np.abs(adaptive).max() < 1.5 * np.abs(d).max()
    padded, _ = F.pad_array(noise, F.Padding())                     # the default padding
    assert np.abs(padded).max() < 1.5 * np.abs(noise).max()


def test_filters_on_noisy_edges_do_not_amplify():
    rng = np.random.default_rng(0)
    g = Grid(rng.normal(size=(80, 80)), 0, 79, 0, 79)
    out = filter_grid(g, "gauss_lp", fc=0.1)
    assert np.abs(out.z).max() < np.abs(g.z).max()
