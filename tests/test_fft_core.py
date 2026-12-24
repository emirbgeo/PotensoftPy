import numpy as np
import pytest

from potensoft.core import fft as F
from potensoft.core.grid import Grid


def test_wavenumber_grid_has_exact_zero_and_symmetry():
    KX, KY, K = F.wavenumbers((8, 10), 2.0, 1.0)
    assert K[0, 0] == 0.0
    # spacing is 2 pi / (N d)
    assert np.isclose(KX[0, 1], 2 * np.pi / (10 * 2.0))
    assert np.isclose(KY[1, 0], 2 * np.pi / (8 * 1.0))
    # Hermitian symmetry of |k|: K[i, j] == K[-i, -j]
    Kf = np.roll(np.flip(K, (0, 1)), 1, axis=(0, 1))
    assert np.allclose(K, Kf)


def test_shifted_wavenumbers_centre():
    KX, KY, K = F.wavenumbers((8, 8), 1.0, 1.0, shifted=True)
    assert K[4, 4] == 0.0


@pytest.mark.parametrize("method", F.PAD_METHODS)
def test_padding_contains_data_block(method):
    z = np.random.default_rng(0).normal(size=(37, 53))
    z -= z.mean()
    p, (r0, c0) = F.pad_array(z, F.Padding(method))
    assert np.allclose(p[r0:r0 + 37, c0:c0 + 53], z)
    if method != "none":
        assert p.shape[0] > 37 and p.shape[1] > 53
        assert p.shape[0] % 2 == 0 and p.shape[1] % 2 == 0


def test_cubic_bridge_fills_every_node_and_is_periodic():
    # odd padding size: the MATLAB taper2d left a zero column here
    z = np.ones((101, 101)) * 3.0
    gt = F.legacy_taper(z, 128, 128, 13, 13)
    assert not np.any(np.all(gt == 0, axis=0))
    assert np.allclose(gt, 3.0)
    # smooth periodic continuation of a ramp: wrap-around jump comparable to interior steps
    x = np.linspace(0, 1, 50)
    ramp = np.tile(x, (40, 1))
    g = F.legacy_taper(ramp, 64, 80, 12, 15)
    steps = np.abs(np.diff(np.concatenate([g[20], g[20, :1]])))
    assert steps.max() < 5 * np.abs(np.diff(x)).max()


def test_apply_filter_identity_and_mean():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(40, 60)) + 100.0
    out = F.apply_filter(z, 1.0, 1.0, lambda KX, KY, K: np.ones_like(K))
    assert np.allclose(out, z, atol=1e-9)


def test_apply_filter_restores_blanks():
    z = np.ones((30, 30))
    z[5:8, 5:8] = np.nan
    out = F.apply_filter(z, 1.0, 1.0, lambda KX, KY, K: np.exp(-K))
    assert np.isnan(out[6, 6]) and np.isfinite(out[20, 20])
    assert np.allclose(out[np.isfinite(out)], 1.0)


def test_fill_blanks_nearest():
    z = np.array([[1.0, np.nan], [3.0, 4.0]])
    f, m = F.fill_blanks(z)
    assert m[0, 1] and np.isfinite(f).all()


def test_impulse_response_of_identity_is_delta():
    k = F.impulse_response((16, 16), 1.0, 1.0, lambda KX, KY, K: np.ones_like(K))
    assert np.isclose(k[8, 8], 1.0) and np.isclose(np.abs(k).sum(), 1.0)


def test_filter_response_grid_units():
    fx, fy, H = F.filter_response_grid((50, 50), 2.0, 2.0, lambda KX, KY, K: K)
    assert np.isclose(np.abs(fx).max(), 1 / (2 * 2.0), rtol=0.05)


def test_grid_basics():
    g = Grid(np.arange(12.0).reshape(3, 4), 0, 3, 10, 30, name="a.grd")
    assert g.nx == 4 and g.ny == 3 and g.dx == 1 and g.dy == 10
    assert np.isclose(g.value_at(1.5, 20.0), 5.5)
    s = g.stats()
    assert s["zmin"] == 0 and s["zmax"] == 11
    with pytest.raises(ValueError):
        Grid(np.zeros((1, 4)))
