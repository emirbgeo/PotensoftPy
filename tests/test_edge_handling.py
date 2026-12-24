"""Blank filling, edge band blanking and the derivative edge error they control.

The reference model is a set of prisms whose vertical gravity gradient is known
in closed form, observed inside an irregular survey outline (see
docs/EDGE_EFFECTS.md for the full benchmark).
"""
import time

import numpy as np
import pytest

from potensoft.core import inpaint
from potensoft.core.fft import Padding
from potensoft.core.grid import Grid
from potensoft.core.gridops import blank_edge_band, data_boundary_distance
from potensoft.core.prism import Prism, prism_fields
from potensoft.core.transforms import derivative_z

PRISMS = [
    Prism(east=4, north=16, size_east=16, size_north=14, top=0.2, bottom=2.5, density=-0.35),
    Prism(east=24, north=30, size_east=8, size_north=10, top=0.5, bottom=3.0, density=0.25),
    Prism(east=41, north=10, size_east=6, size_north=7, top=0.4, bottom=2.0, density=0.3),
    Prism(east=26, north=15, size_east=5, size_north=4, top=0.6, bottom=2.5, density=0.3),
    Prism(east=20, north=12, size_east=3, size_north=60, top=0.8, bottom=4.0, density=0.2, rotation=55),
]


def survey_mask(shape):
    ny, nx = shape
    iy, ix = np.mgrid[0:ny, 0:nx]
    valid = ~((ix / nx + iy / ny) > 1.55)
    valid &= ~((ix < nx * 0.18) & (np.abs(iy - ny * 0.35) < ny * 0.12))
    valid &= ~(((ix - nx * 0.62) ** 2 + (iy - ny * 0.12) ** 2) < (nx * 0.06) ** 2)
    return valid


@pytest.fixture(scope="module")
def model():
    x = np.arange(0, 40.001, 0.5)
    y = np.arange(0, 30.001, 0.5)
    E, N = np.meshgrid(x, y)
    f = prism_fields(E, N, 0.0, PRISMS, components=("gz", "gzz"))
    valid = survey_mask(f["gz"].shape)
    g = Grid(np.where(valid, f["gz"], np.nan), x[0], x[-1], y[0], y[-1])
    return g, f["gzz"] * 0.1, valid          # Eotvos -> mGal/km


def test_fill_keeps_data_and_fills_every_blank(model):
    g, _, valid = model
    inpaint.clear_cache()
    out, mask = inpaint.polyharmonic_fill(g.z)
    assert np.array_equal(mask, ~valid)
    assert np.isfinite(out).all()
    assert np.array_equal(out[valid], g.z[valid])


def test_fill_is_cached(model):
    g, _, _ = model
    inpaint.clear_cache()
    t = time.perf_counter()
    a, _ = inpaint.polyharmonic_fill(g.z)
    first = time.perf_counter() - t
    t = time.perf_counter()
    b, _ = inpaint.polyharmonic_fill(g.z)
    second = time.perf_counter() - t
    assert np.array_equal(a, b)
    assert second < first / 5


def test_fill_reproduces_a_smooth_field_in_a_hole():
    x = np.linspace(-1, 1, 81)
    X, Y = np.meshgrid(x, x)
    f = np.sin(2 * X) + 0.5 * np.cos(3 * Y) + X * Y
    z = f.copy()
    hole = (X ** 2 + Y ** 2) < 0.15
    z[hole] = np.nan
    poly, _ = inpaint.polyharmonic_fill(z, 3)
    near, _ = inpaint.fill(z, "nearest")
    err_poly = np.abs(poly - f)[hole].max()
    err_near = np.abs(near - f)[hole].max()
    assert err_poly < 0.02 * np.ptp(f)
    assert err_poly < err_near / 10


def test_derivative_edge_error_halved_by_smooth_fill(model):
    g, dz_true, valid = model
    errs = {}
    for method in ("nearest", "polyharmonic"):
        est = derivative_z(g, 1, padding=Padding(blank_fill=method)).z
        e = (est - dz_true)[valid]
        d = data_boundary_distance(valid)[valid]
        errs[method] = (np.sqrt(np.mean(e[d <= 2] ** 2)), np.abs(e).max())
    rms_near, max_near = errs["nearest"]
    rms_poly, max_poly = errs["polyharmonic"]
    assert rms_poly < 0.7 * rms_near
    assert max_poly < 0.5 * max_near


def test_no_blanks_means_no_change():
    z = np.random.default_rng(0).normal(size=(40, 50))
    out, mask = inpaint.polyharmonic_fill(z)
    assert not mask.any() and np.array_equal(out, z)


def test_fill_rejects_bad_input():
    with pytest.raises(ValueError):
        inpaint.polyharmonic_fill(np.full((5, 5), np.nan))
    with pytest.raises(ValueError):
        inpaint.polyharmonic_fill(np.ones((5, 5)), order=4)
    with pytest.raises(ValueError):
        Padding(blank_fill="spline")


def test_minimum_curvature_order_two_also_works(model):
    g, _, valid = model
    out, _ = inpaint.polyharmonic_fill(g.z, 2)
    assert np.isfinite(out).all() and np.array_equal(out[valid], g.z[valid])


def test_large_empty_area_is_bounded():
    """Nodes far from the data are pre filled, so a mostly empty grid still solves quickly."""
    z = np.full((300, 300), np.nan)
    z[140:160, 140:160] = 1.0
    t = time.perf_counter()
    out, _ = inpaint.polyharmonic_fill(z)
    assert np.isfinite(out).all()
    assert time.perf_counter() - t < 60


def test_boundary_distance_and_band():
    v = np.ones((7, 9), bool)
    v[3, 4] = False
    d = data_boundary_distance(v)
    assert d[0, 0] == 0 and d[1, 1] == 1 and d[2, 3] == 0 and d[3, 4] == -1
    g = Grid(np.where(v, 1.0, np.nan), 0, 8, 0, 6)
    t1 = blank_edge_band(g, 1)
    assert np.isfinite(t1.z).sum() == 5 * 7 - 9
    t2 = blank_edge_band(g, 1, include_blanks=False)
    assert np.isfinite(t2.z).sum() == 5 * 7 - 1
    t0 = blank_edge_band(g, 0)
    assert np.array_equal(np.isfinite(t0.z), v)


def test_trim_and_fill_operations_run(model):
    from potensoft.gui.operations import OPERATIONS
    g, _, valid = model
    for method in ("polyharmonic", "mincurv", "nearest"):
        res = OPERATIONS["grid_fill"].run(g, method=method)
        assert np.isfinite(res.outputs[0][0].z).all()
    res = OPERATIONS["grid_trim"].run(g, cells=3)
    assert np.isfinite(res.outputs[0][0].z).sum() < valid.sum()
