import numpy as np
import pytest

from potensoft.core import synthetic as S
from potensoft.core.euler import euler_deconvolution
from potensoft.core.grid import Grid
from potensoft.core.prism import Prism, PrismModel, model_grids, prism_fields

COMPS = ("gz", "tt", "tx", "ty", "tz", "gzz", "gzx", "gzy")


def _obs():
    e = np.linspace(0, 6, 61)
    n = np.linspace(-1, 4.5, 56)
    return np.meshgrid(e, n)


def test_prism_matches_harmonica():
    hm = pytest.importorskip("harmonica")
    E, N = _obs()
    p = Prism(east=3.0, north=1.75, size_east=2.0, size_north=1.5, top=0.5, bottom=1.5, density=0.3,
              magnetization=2.0, mag_inc=50, mag_dec=20)
    res = prism_fields(E, N, 0.1, [p], 55, 5, COMPS, "km")
    coords = (E * 1000, N * 1000, np.full_like(E, 100.0))
    pr = [2000, 4000, 1000, 2500, -1500, -500]
    gfac = 6.674 / 6.6743
    G = lambda f: hm.prism_gravity(coords, pr, 300.0, field=f) * gfac
    mi, md = np.radians(50), np.radians(20)
    mvec = tuple(np.array([v]) for v in 2.0 * np.array([np.cos(mi) * np.sin(md), np.cos(mi) * np.cos(md), -np.sin(mi)]))
    be, bn, bu = hm.prism_magnetic(coords, [pr], mvec, field="b")
    fi, fd = np.radians(55), np.radians(5)
    tt = bn * np.cos(fi) * np.cos(fd) + be * np.cos(fi) * np.sin(fd) - bu * np.sin(fi)
    refs = {"gz": G("g_z"), "tt": tt, "tx": bn, "ty": be, "tz": -bu,
            "gzz": G("g_zz"), "gzx": G("g_nz"), "gzy": G("g_ez")}
    for c in COMPS:
        assert np.max(np.abs(res[c] - refs[c])) / np.max(np.abs(refs[c])) < 1e-8, c


def test_nodes_exactly_above_corners_are_finite():
    # the MATLAB formula took log(0) here
    E, N = np.meshgrid(np.arange(0.0, 6.5, 0.5), np.arange(0.0, 6.5, 0.5))
    p = Prism(east=3.0, north=3.0, size_east=2.0, size_north=2.0, top=0.5, bottom=1.0,
              density=0.2, magnetization=1.0, mag_inc=40, mag_dec=30)
    res = prism_fields(E, N, 0.0, [p], 50, 10, COMPS)
    for c in COMPS:
        assert np.isfinite(res[c]).all(), c


def test_rotation_by_90_equals_swapped_sizes():
    E, N = _obs()
    a = Prism(3.0, 1.75, 1.5, 2.0, 0.5, 1.5, 0.3, 2.0, 50, 20, rotation=90)
    b = Prism(3.0, 1.75, 2.0, 1.5, 0.5, 1.5, 0.3, 2.0, 50, 20)
    ra = prism_fields(E, N, 0.1, [a], 55, 5, COMPS)
    rb = prism_fields(E, N, 0.1, [b], 55, 5, COMPS)
    for c in COMPS:
        assert np.allclose(ra[c], rb[c], atol=1e-10 * np.abs(rb[c]).max()), c


def test_slab_limit_and_length_units():
    p = Prism(0.0, 0.0, 400.0, 400.0, 1.0, 2.0, density=1.0)
    g_km = prism_fields(np.array([0.0]), np.array([0.0]), 0.0, [p], components=("gz",))["gz"][0]
    assert np.isclose(g_km, 2 * np.pi * 6.674e-11 * 1000 * 1000 * 1e5, rtol=0.01)   # 2 pi G rho t
    pm = Prism(0.0, 0.0, 400000.0, 400000.0, 1000.0, 2000.0, density=1.0)
    g_m = prism_fields(np.array([0.0]), np.array([0.0]), 0.0, [pm], components=("gz",), length_unit="m")["gz"][0]
    assert np.isclose(g_m, g_km, rtol=1e-9)


def test_model_grid_and_validation():
    m = PrismModel(prisms=[Prism(5, 5, 2, 2, 1, 2, density=0.5)], xmin=0, xmax=10, ymin=0, ymax=10, nx=21, ny=11)
    grids = model_grids(m, ("gz", "gzz"))
    assert grids["gz"].shape == (11, 21) and grids["gz"].units == "mGal"
    assert np.unravel_index(np.argmax(grids["gz"].z), (11, 21)) == (5, 10)
    with pytest.raises(ValueError):
        prism_fields(np.zeros(1), np.zeros(1), 0.0, [Prism(0, 0, 1, 1, 2, 1)], components=("gz",))
    with pytest.raises(ValueError):
        prism_fields(np.zeros(1), np.zeros(1), 0.0, [Prism(0, 0, 1, 1, 0, 1)], components=("gz",))


def test_magnetic_poisson_relation_for_prism():
    """Pseudo-gravity of a prism's TMI equals its gravity (independent check of both codes)."""
    from potensoft.core.transforms import pseudo_gravity
    x = np.linspace(-10, 10, 101)
    E, N = np.meshgrid(x, x)
    p = Prism(0.0, 0.0, 3.0, 2.0, 1.0, 2.5, density=0.4, magnetization=2.0, mag_inc=55, mag_dec=5)
    r = prism_fields(E, N, 0.0, [p], 55, 5, ("gz", "tt"), "km")
    g = Grid(r["tt"], -10000, 10000, -10000, 10000)          # metres for the FFT tools
    pg = pseudo_gravity(g, 55, 5, 0.4, 2.0 / 1000.0, detrend=False)
    err = np.sqrt(np.mean((pg.z - pg.z.mean() - (r["gz"] - r["gz"].mean())) ** 2)) / r["gz"].std()
    assert err < 0.02


def test_euler_recovers_sphere_depth(xy, make_grid):
    X, Y = xy
    g = make_grid(S.sphere_gravity(X, Y, 500, -300, 1200, 300, 0.5))
    sol = euler_deconvolution(g, structural_index=2.0, window=12, max_depth_uncertainty=5.0)
    assert len(sol) > 5
    best = np.median(sol.depth)
    assert abs(best - 1200) / 1200 < 0.08
    assert abs(np.median(sol.x) - 500) < 100 and abs(np.median(sol.y) + 300) < 100


def test_euler_with_vertical_derivative_mode(xy, make_grid):
    X, Y = xy
    g = make_grid(S.sphere_gravity(X, Y, 0, 0, 1000, 300, 0.5))
    sol = euler_deconvolution(g, structural_index=2.0, window=12, use_vertical_derivative=True,
                              max_depth_uncertainty=10.0)
    assert sol.structural_index == 3.0 and len(sol) > 3
    assert abs(np.median(sol.depth) - 1000) / 1000 < 0.12
