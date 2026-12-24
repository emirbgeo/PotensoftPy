import numpy as np
import pytest

from potensoft.core import filters_freq as FF
from potensoft.core import filters_spatial as FS
from potensoft.core.fft import wavenumbers
from potensoft.core.grid import Grid


def _resp_at(resp, f, angle=0.0):
    """Evaluate a response at radial frequency f (cycles/unit) and wavenumber azimuth angle."""
    k = 2 * np.pi * np.atleast_1d(f)
    KX = k * np.sin(np.radians(angle))
    KY = k * np.cos(np.radians(angle))
    return resp(KX, KY, np.hypot(KX, KY))


def test_radial_lowpass_family_dc_and_cutoff():
    fc = 0.2
    assert np.isclose(_resp_at(FF.gaussian_lowpass_response(fc), 0.0)[0], 1.0)
    assert np.isclose(_resp_at(FF.gaussian_lowpass_response(fc), fc)[0], np.exp(-0.5))
    assert np.isclose(_resp_at(FF.butterworth_lowpass_response(fc, 8), fc)[0], 0.5)
    assert np.isclose(_resp_at(FF.ideal_lowpass_response(fc), fc * 0.99)[0], 1.0)
    assert np.isclose(_resp_at(FF.ideal_lowpass_response(fc), fc * 1.01)[0], 0.0)
    assert np.isclose(_resp_at(FF.tanh_lowpass_response(fc, 0.02), 0.0)[0], 1.0)
    assert _resp_at(FF.tanh_lowpass_response(fc, 0.02), 2 * fc)[0] < 1e-3


@pytest.mark.parametrize("lp,hp,args", [
    (FF.gaussian_lowpass_response, FF.gaussian_highpass_response, (0.2,)),
    (FF.butterworth_lowpass_response, FF.butterworth_highpass_response, (0.2, 6)),
    (FF.tanh_lowpass_response, FF.tanh_highpass_response, (0.2, 0.03)),
    (FF.cosine_rolloff_lowpass_response, FF.cosine_rolloff_highpass_response, (0.1, 0.3, 2)),
])
def test_lowpass_highpass_complementary(lp, hp, args):
    f = np.linspace(0, 0.5, 51)
    assert np.allclose(_resp_at(lp(*args), f) + _resp_at(hp(*args), f), 1.0)


def test_bandpass_bandstop():
    f = np.linspace(0, 0.5, 101)
    bp = _resp_at(FF.ideal_bandpass_response(0.1, 0.3), f)
    bs = _resp_at(FF.ideal_bandstop_response(0.1, 0.3), f)
    assert bp[f == 0.2] == 1 and bp[0] == 0
    inner = (f > 0.1001) & (f < 0.2999)
    assert np.all(bs[inner] == 0) and bs[0] == 1
    tb = _resp_at(FF.tanh_bandpass_response(0.1, 0.3, 0.02), f)
    assert tb.max() <= 1 + 1e-12 and tb[0] < 1e-3


def test_cosine_rolloff_degrees_are_cos_powers():
    f = np.array([0.15])
    for n in (1, 2, 3, 4):
        h = _resp_at(FF.cosine_rolloff_lowpass_response(0.1, 0.2, n), f)[0]
        assert np.isclose(h, np.cos(np.pi / 4) ** n)


def test_log_peak_is_one():
    s = 0.1
    f = np.linspace(0, 0.5, 2001)
    h = _resp_at(FF.log_response(s), f)
    assert np.isclose(h.max(), 1.0, atol=1e-4)
    assert np.isclose(f[h.argmax()], np.sqrt(2) * s, atol=1e-3)


def _linear_features(strikes, n=128):
    x = np.arange(n, dtype=float)
    X, Y = np.meshgrid(x, x)
    out = {}
    for s in strikes:
        t = np.radians(s)
        # coordinate across the strike direction (unit vector along strike = (sin t, cos t))
        across = X * np.cos(t) - Y * np.sin(t)
        out[s] = np.cos(2 * np.pi * across / 8.0)
    return out


def test_directional_pass_and_reject_separate_strikes():
    feats = _linear_features([30.0, 120.0])
    z = feats[30.0] + feats[120.0]
    g = Grid(z, 0, 127, 0, 127)
    kept = FF.filter_grid(g, "dir_pass", strike1=20, strike2=40).z
    c30 = np.corrcoef(kept[20:-20, 20:-20].ravel(), feats[30.0][20:-20, 20:-20].ravel())[0, 1]
    c120 = np.corrcoef(kept[20:-20, 20:-20].ravel(), feats[120.0][20:-20, 20:-20].ravel())[0, 1]
    assert c30 > 0.9 and abs(c120) < 0.2
    rej = FF.filter_grid(g, "dir_reject", strike1=20, strike2=40).z
    c120r = np.corrcoef(rej[20:-20, 20:-20].ravel(), feats[120.0][20:-20, 20:-20].ravel())[0, 1]
    assert c120r > 0.9


def test_directional_cosine_pass():
    feats = _linear_features([30.0, 120.0])
    g = Grid(feats[30.0] + feats[120.0], 0, 127, 0, 127)
    kept = FF.filter_grid(g, "dircos_pass", strike=30, degree=3).z
    c30 = np.corrcoef(kept[20:-20, 20:-20].ravel(), feats[30.0][20:-20, 20:-20].ravel())[0, 1]
    assert c30 > 0.9


def test_strike_filter_keeps_features_along_strike():
    feats = _linear_features([30.0, 120.0])
    g = Grid(feats[30.0] + feats[120.0], 0, 127, 0, 127)
    out = FF.filter_grid(g, "strike", strike=30, height=10.0).z
    c30 = np.corrcoef(out[20:-20, 20:-20].ravel(), feats[30.0][20:-20, 20:-20].ravel())[0, 1]
    assert c30 > 0.9


def test_elliptic_butterworth_orientation():
    resp = FF.butterworth_elliptic_lowpass_response(0.3, angle=0.0, degree=8, minor=0.05)
    along = _resp_at(resp, 0.2, angle=0.0)[0]      # inside the long axis
    across = _resp_at(resp, 0.2, angle=90.0)[0]    # outside the short axis
    assert along > 0.9 and across < 0.01


@pytest.mark.parametrize("key", list(FF.FILTERS))
def test_every_registered_filter_runs(key):
    rng = np.random.default_rng(0)
    g = Grid(rng.normal(size=(40, 50)) + 10, 0, 49, 0, 39, name="r.grd")
    params = FF.scaled_defaults(key, g)
    out = FF.filter_grid(g, key, **params)
    assert out.shape == g.shape and np.isfinite(out.z).all()


# ----------------------------------------------------------------------------- spatial
def test_imfilter_conv_matches_manual_matlab_definition():
    rng = np.random.default_rng(2)
    z = rng.normal(size=(7, 9))
    k = np.array([[1.0, 2, 3], [4, 5, 6], [7, 8, 9]])
    out = FS.imfilter(z, k, "zero", "conv")
    zp = np.pad(z, 1)
    ref = np.zeros_like(z)
    kr = k[::-1, ::-1]
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            ref[i, j] = np.sum(zp[i:i + 3, j:j + 3] * kr)
    assert np.allclose(out, ref)


def test_imfilter_even_kernel_centre_matches_matlab():
    z = np.zeros((5, 5)); z[2, 2] = 1.0
    k = np.array([[1.0, 2.0], [3.0, 4.0]])
    corr = FS.imfilter(z, k, "zero", "corr")
    # MATLAB: centre of a 2x2 kernel is element (1,1); correlation places k(1,1) at the impulse
    assert corr[2, 2] == 1.0 and corr[1, 1] == 4.0


def test_lowpass_presets_preserve_constant_and_highpass_kills_it():
    g = Grid(np.full((20, 20), 5.0), 0, 19, 0, 19)
    for key, p in FS.PRESETS.items():
        out = FS.apply_preset(g, key, boundary="replicate")
        s = p.array.sum()
        expected = 5.0 if p.normalize else 5.0 * s
        assert np.allclose(out.z, expected), key


def test_compass_kernels_sum_to_zero_and_are_rotations():
    for key in [k for k in FS.PRESETS if k.startswith("grad_")]:
        assert FS.PRESETS[key].array.sum() == 0, key
    pairs = [("grad_north", "grad_south"), ("grad_east", "grad_west"),
             ("grad_northeast", "grad_southwest"), ("grad_northwest", "grad_southeast")]
    for a, b in pairs:
        assert np.array_equal(FS.PRESETS[a].array, FS.PRESETS[b].array[::-1, ::-1])


def test_fixed_typo_kernels_are_symmetric():
    for key in ("hp_2", "lap_3"):
        k = FS.PRESETS[key].array
        assert np.array_equal(k, k.T) and np.array_equal(k, k[::-1, ::-1])


def test_user_kernel_with_blanks():
    z = np.ones((10, 10)); z[3, 3] = np.nan
    g = Grid(z, 0, 9, 0, 9)
    out = FS.convolve_grid(g, np.ones((3, 3)), normalize=True)
    assert np.isnan(out.z[3, 3]) and np.allclose(out.z[np.isfinite(out.z)], 1.0)
