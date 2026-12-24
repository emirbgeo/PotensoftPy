"""Density interface tools (potensoft.core.interface): Parker forward, Oldenburg inversion.

Reproduce / Measure / Guard as for the ported tools:
* the forward series is checked against exact integrals (2-D line integral, 3-D vertical line elements),
  and against the analytic first and second harmonics of a cosine interface;
* the inversion recovers known interfaces from exact, non periodic data;
* a copy of the algorithm of the earlier MATLAB script (derived from 3DINVER.M) is kept here, pinned to the
  Octave run of that script, so its two main defects stay measured: the wavenumber axis fixed by
  longx = longy = 666 km, and the sign of the even series terms (Gao and Sun, 2019).
"""
from math import factorial

import numpy as np
import pytest

from potensoft.core import interface as IF
from potensoft.core.fft import Padding
from potensoft.core.grid import Grid

GK = 2 * np.pi * IF.G_SI * 1e3 * 1e3 * 1e5 / (2 * np.pi)      # G in mGal per (g/cm3 km) = 6.6743


# ----------------------------------------------------------------------------- references
def exact_2d(x, h, z0, drho, period, images=3):
    """Exact vertical gravity of a 2-D interface (km, g/cm3, mGal), periodic: line integral exact in z."""
    dx = x[1] - x[0]
    g = np.zeros_like(x)
    for m in range(-images, images + 1):
        X = x[:, None] - (x[None, :] + m * period)
        g += np.log((X ** 2 + (z0 + h[None, :]) ** 2) / (X ** 2 + z0 ** 2)).sum(axis=1)
    return -GK * drho * dx * g


def exact_columns(X, Y, h, z0, drho):
    """Exact in z, midpoint in x and y: vertical line elements from z0 to z0 + h, no wrap around (km)."""
    dA = (X[0, 1] - X[0, 0]) * (Y[1, 0] - Y[0, 0])
    xo, yo, zs = X.ravel(), Y.ravel(), (z0 + h).ravel()
    g = np.zeros(xo.size)
    for i in range(0, xo.size, 1024):
        r2 = (xo[i:i + 1024, None] - xo[None, :]) ** 2 + (yo[i:i + 1024, None] - yo[None, :]) ** 2
        g[i:i + 1024] = (1 / np.sqrt(r2 + z0 ** 2) - 1 / np.sqrt(r2 + zs[None, :] ** 2)).sum(axis=1)
    return (-GK * drho * dA * g).reshape(X.shape)


def bumps(X, Y, spec):
    L = X.max() - X.min(), Y.max() - Y.min()
    x0, y0 = X.min(), Y.min()
    return sum(a * np.exp(-((X - x0 - cx * L[0]) ** 2 + (Y - y0 - cy * L[1]) ** 2) / w ** 2) for a, cx, cy, w in spec)


def _tukeywin(n, r):
    t = np.linspace(0, 1, n)
    per = r / 2
    tl = int(np.floor(per * (n - 1))) + 1
    th = n - tl + 1
    return np.concatenate([(1 + np.cos(np.pi / per * (t[:tl] - per))) / 2, np.ones(th - tl - 1),
                           (1 + np.cos(np.pi / per * (t[th - 1:] - 1 + per))) / 2])


def old_script(Z, z0, drho, WH, SH, longx, longy, crit, trunc=0.1):
    """The algorithm of the earlier MATLAB script (a wrapper of 3DINVER.M), rows = y.

    Its defects are kept on purpose: rows divided by longx, all series terms positive with h added to z0 as a
    depth, one more series term per iteration (at most 10), RMS divided by 2N, Tukey taper of the data.
    Agrees with the original script run in Octave 8.4 to 1e-8 km (test_old_script_matches_the_octave_run)."""
    ny, nx = Z.shape
    m = (Z - Z.mean()) * np.outer(_tukeywin(ny, trunc), _tukeywin(nx, trunc))
    F = np.fft.fft2(m)
    ir = np.minimum(np.arange(ny), ny - np.arange(ny))
    ic = np.minimum(np.arange(nx), nx - np.arange(nx))
    f = np.sqrt((ir[:, None] / longx) ** 2 + (ic[None, :] / longy) ** 2)
    filt = np.where(f < WH, 1.0, np.where(f < SH, 0.5 * (1 + np.cos(np.pi * (f - WH) / (SH - WH))), 0.0))
    K = 2 * np.pi * f
    const = -F * np.exp(z0 * K) / (2 * np.pi * 6.67 * drho) * filt
    h = np.real(np.fft.ifft2(const))
    for it in range(2, 11):
        S = sum(K ** (n - 1) / factorial(n) * np.fft.fft2(h ** n) for n in range(2, it + 1))
        hn = np.real(np.fft.ifft2(const - S * filt))
        r = np.sqrt(np.sum((hn - h) ** 2) / (2 * nx * ny))
        h = hn
        if r < crit:
            break
    return h + z0


@pytest.fixture(scope="module")
def moho():
    """Exact, non periodic anomaly of a Moho with 9 km roots and 7 km highs about 30 km (64 x 64, 7.5 km)."""
    x = np.arange(64) * 7.5
    X, Y = np.meshgrid(x, x)
    h = bumps(X, Y, [(9, .40, .45, 45), (-7, .62, .58, 40), (4, .72, .28, 35)])
    g = exact_columns(X, Y, h, 30.0, 0.4)
    return Grid(g, 0, x[-1], 0, x[-1], name="moho_synthetic.grd", units="mGal"), 30.0 + h


INNER = (slice(8, -8), slice(8, -8))


# ----------------------------------------------------------------------------- forward
def test_forward_series_equals_the_exact_2d_integral():
    x = np.arange(1024) * 2.0
    L = x.size * 2.0
    h = 10 * np.exp(-((x - .45 * L) / 50) ** 2) - 8 * np.exp(-((x - .57 * L) / 40) ** 2)
    h -= h.mean()
    ex = exact_2d(x, h, 30.0, 0.4, L)
    g, n, ok = IF.interface_gravity_array(np.tile(h, (4, 1)), 2.0, 2.0, 30.0, 0.4, "km")
    assert ok
    err = (g[0] - g[0].mean()) - (ex - ex.mean())
    assert np.abs(err).max() < 0.002            # of a 158 mGal anomaly; the nonlinear part alone is 1.3 mGal rms


def test_forward_tool_equals_exact_3d_columns():
    x = np.arange(48) * 8.0
    X, Y = np.meshgrid(x, x)
    h = bumps(X, Y, [(8, .4, .45, 45), (-8, .62, .58, 45)])
    ex = exact_columns(X, Y, h, 30.0, 0.4)
    g, text = IF.interface_gravity(Grid(30.0 + h, 0, x[-1], 0, x[-1]), 0.4, z0=30.0, length_unit="km",
                                   padding=Padding("zero"))
    err = (g.z - g.z.mean()) - (ex - ex.mean())
    assert np.abs(err).max() < 0.02 and "converged" in text
    assert np.ptp(ex) > 50


def test_forward_stays_exact_for_an_interface_deeper_than_twice_the_reference():
    """Depths 3 to 14 km about z0 = 5 km on a 250 m grid.  Expanded about z0, Parker's terms grow like
    exp(|k| (h - z0)) before they cancel and lose every digit at short wavelengths (an error of hundreds of
    mGal); summed about the middle of the depth range, with the slab between the two levels added back, the
    series matches the exact integral."""
    x = np.arange(1024) * 0.25
    L = x.size * 0.25
    d = 5.0 + 9.0 * np.exp(-((x - .45 * L) / 4) ** 2) - 2.0 * np.exp(-((x - .6 * L) / 3) ** 2)
    ex = exact_2d(x, d - 5.0, 5.0, 0.4, L)
    h = np.tile(d - 5.0, (4, 1))
    g, n, ok = IF.interface_gravity_array(h, 0.25, 0.25, 5.0, 0.4, "km")
    assert ok and d.max() > 2.5 * 5.0
    err = (g[0] - g[0].mean()) - (ex - ex.mean())
    assert np.abs(err).max() < 0.005                       # of a 48 mGal anomaly
    assert g[0].mean() == pytest.approx(-IF.gravity_constant(0.4, "km") * (d.mean() - 5.0), rel=1e-6)
    K = IF.wavenumbers(h.shape, 0.25, 0.25)[2]           # the same series about z0
    with np.errstate(all="ignore"):
        s, _, ok_z0 = IF._series(h, K, np.exp(-K * 5.0), 1, 1e-10, 200)
        about_z0 = -IF.gravity_constant(0.4, "km") * np.fft.ifft2(s).real[0]
    assert not ok_z0 and np.nanmax(np.abs(about_z0 - about_z0.mean() - (ex - ex.mean()))) > 50


def test_cosine_interface_first_and_second_harmonics():
    """h = a cos(kx) positive down: g = -c a e^(-k z0) cos(kx) + c k a^2/2 e^(-2k z0) cos(2kx) + O(a^3).

    The second harmonic is positive: the series alternates for a depth positive down.  With every term
    positive (the form of 3DINVER.M and of Eq. 2 in many papers) it would come out negative."""
    n, dx, z0, drho, a = 256, 1.0, 20.0, 0.4, 0.5
    x = np.arange(n) * dx
    k = 2 * np.pi * 4 / (n * dx)
    h = np.tile(a * np.cos(k * x), (4, 1))
    g = IF.interface_gravity_array(h, dx, dx, z0, drho, "km")[0][0]
    F = np.fft.rfft(g) / (n / 2)
    c = IF.gravity_constant(drho, "km")
    assert F[4].real == pytest.approx(-c * a * np.exp(-k * z0), rel=1e-3)
    second = c * k * a ** 2 / 2 * np.exp(-2 * k * z0)
    assert F[8].real == pytest.approx(second, rel=2e-3) and F[8].real > 0


def test_gravity_constant():
    assert IF.gravity_constant(1.0, "km") == pytest.approx(41.93, abs=0.01)      # mGal per km of a 1 g/cm3 slab
    assert IF.gravity_constant(0.4, "m") == pytest.approx(0.4 * 0.04193, rel=1e-3)
    with pytest.raises(ValueError):
        IF.gravity_constant(0.4, "ft")


def test_forward_reference_depth_adds_the_slab():
    x = np.arange(32) * 5.0
    X, Y = np.meshgrid(x, x)
    d = Grid(30.0 + bumps(X, Y, [(5, .5, .5, 30)]), 0, x[-1], 0, x[-1])
    g_mean, _ = IF.interface_gravity(d, 0.4, None, "km")
    g_ref, _ = IF.interface_gravity(d, 0.4, 25.0, "km")
    shift = -IF.gravity_constant(0.4, "km") * (np.mean(d.z) - 25.0)
    assert np.allclose(g_ref.z - g_mean.z, shift)
    with pytest.raises(ValueError):
        IF.interface_gravity(d.copy(z=d.z - 40.0), 0.4)


# ----------------------------------------------------------------------------- inversion
def test_inversion_recovers_an_exact_moho(moho):
    grid, true = moho
    r = IF.invert_interface(grid, 30.0, 0.4, 1 / 90, 1 / 60, "km")
    err = (r.depth.z - true)[INNER]
    assert r.converged and not r.warnings
    assert np.abs(err).max() < 0.6 and np.sqrt(np.mean(err ** 2)) < 0.1       # relief 16 km
    assert np.sqrt(np.nanmean(r.misfit.z ** 2)) < 0.01 * np.std(r.filtered.z)
    assert r.history[-1] < 1e-4 * 30 and len(r.terms) == r.iterations


def test_inversion_in_metres_on_a_utm_grid_that_is_not_square():
    x = 264500.0 + np.arange(120) * 500.0
    y = 4395000.0 + np.arange(80) * 600.0
    X, Y = np.meshgrid(x, y)
    h = bumps(X, Y, [(1200, .40, .45, 6000), (-800, .62, .58, 5000), (600, .75, .30, 4000)])
    g = exact_columns(X / 1000, Y / 1000, h / 1000, 2.5, 0.3)
    grid = Grid(g, x[0], x[-1], y[0], y[-1], name="basin.grd")
    r = IF.invert_interface(grid, 2500.0, 0.3, 1 / 9000, 1 / 6000, "m")
    assert r.depth.same_geometry(grid) and (r.depth.xmin, r.depth.ymin) == (grid.xmin, grid.ymin)
    inner = (slice(10, -10), slice(15, -15))
    err = (r.depth.z - 2500.0 - h)[inner]
    assert np.abs(err).max() < 60.0          # metres, relief 2000 m
    # the same data with coordinates in km give the same depths in km
    rk = IF.invert_interface(Grid(g, x[0] / 1000, x[-1] / 1000, y[0] / 1000, y[-1] / 1000), 2.5, 0.3,
                             1 / 9.0, 1 / 6.0, "km")
    assert np.allclose(rk.depth.z * 1000, r.depth.z, rtol=0, atol=1e-6)


def test_mean_anomaly_belongs_to_the_reference_depth(moho):
    grid, _ = moho
    a = IF.invert_interface(grid, 30.0, 0.4, 1 / 90, 1 / 60, "km")
    b = IF.invert_interface(grid.copy(z=grid.z + 57.0), 30.0, 0.4, 1 / 90, 1 / 60, "km")
    assert np.allclose(a.depth.z, b.depth.z, atol=1e-9)
    assert np.allclose(b.forward.z - a.forward.z, 57.0)


def test_blank_nodes_stay_blank(moho):
    grid, _ = moho
    z = grid.z.copy()
    z[20:26, 30:40] = np.nan
    r = IF.invert_interface(grid.copy(z=z), 30.0, 0.4, 1 / 90, 1 / 60, "km")
    for out in (r.depth, r.forward, r.filtered, r.misfit):
        assert np.isnan(out.z[20:26, 30:40]).all() and np.isfinite(out.z[:20]).all()


def test_bad_settings_give_warnings_not_nan(moho):
    grid, _ = moho
    r = IF.invert_interface(grid.copy(z=grid.z * 6), 30.0, 0.4, 1 / 50, 1 / 30, "km")
    assert not r.converged and np.isfinite(r.depth.z).all()
    assert any("diverg" in w for w in r.warnings) and "WARNING" in r.report()
    with np.errstate(all="raise"):        # a magnetic grid taken for gravity: stops cleanly, no overflow
        r = IF.invert_interface(grid.copy(z=grid.z * 200), 30.0, 0.4, 1 / 90, 1 / 60, "km")
    assert any("diverged" in w for w in r.warnings) and np.isfinite(r.depth.z).all()
    r = IF.invert_interface(grid, 30.0, 0.4, 1 / 900, 1 / 600, "km")
    assert any("longer than the grid" in w for w in r.warnings)
    for kw in (dict(z0=0.0), dict(drho=0.0), dict(f_pass=1 / 50, f_cut=1 / 60)):
        args = dict(z0=30.0, drho=0.4, f_pass=1 / 90, f_cut=1 / 60, length_unit="km")
        args.update(kw)
        with pytest.raises(ValueError):
            IF.invert_interface(grid, **args)


def test_relaxed_step_rescues_a_diverging_iteration(monkeypatch):
    """Basement relief of 5 km about 2.5 km (depths 0.29 to 5.38 km) with a gain of 20 at the cut-off: the
    plain fixed point iteration diverges; restarted with half steps it converges to the true interface."""
    x = np.arange(72) * 0.4
    X, Y = np.meshgrid(x, x)
    h = bumps(X, Y, [(2.88, .38, .42, 4.0), (-2.24, .64, .60, 3.5), (1.28, .72, .25, 3.0)])
    grid = Grid(exact_columns(X, Y, h, 2.5, 0.3), 0, x[-1], 0, x[-1])
    fc = np.log(20) / (2 * np.pi * 2.5)
    r = IF.invert_interface(grid, 2.5, 0.3, 0.6 * fc, fc, "km")
    inner = (slice(9, -9),) * 2
    assert r.converged and r.relaxation == 0.5 and r.total_iterations > r.iterations
    assert np.abs(r.depth.z - 2.5 - h)[inner].max() < 0.3 and "step 0.5" in r.report()
    assert r.history[-1] < 1e-4 * 2.5          # the fixed point residual, not the (halved) step
    monkeypatch.setattr(IF, "RELAXATION_STEPS", (1.0,))
    plain = IF.invert_interface(grid, 2.5, 0.3, 0.6 * fc, fc, "km")
    assert not plain.converged and any("diverged" in w for w in plain.warnings)


def test_suggested_parameters_are_usable():
    from potensoft.core.synthetic import demo_gravity_grid
    g = demo_gravity_grid()
    s = IF.suggest_parameters(g)
    assert 500 < s["z0"] < 3000                     # spheres at 900 and 1500 m
    assert 0 < s["f_pass"] < s["f_cut"] <= 0.5 / (2 * g.dx)
    assert np.exp(2 * np.pi * s["z0"] * s["f_cut"]) == pytest.approx(5, rel=0.02)
    r = IF.invert_interface(g, s["z0"], 0.4, s["f_pass"], s["f_cut"], "m", tol=s["tol"])
    assert r.converged and np.isfinite(r.depth.z).all()


# ----------------------------------------------------------------------------- the earlier script
def test_old_script_matches_the_octave_run():
    """Periodic basement case on which Gravimetrik_Moho.m was run in Octave 8.4 (only plotting removed,
    -ASCII written -ascii, z0 2.5 km, 0.3 g/cm3, longx = longy = 666): inner depths 2.059034 to 3.033597 km."""
    x = np.arange(128) * 0.5
    X, Y = np.meshgrid(x, x)
    L = 64.0
    h = sum(a * np.exp(-((X - cx * L) ** 2 + (Y - cy * L) ** 2) / w ** 2)
            for a, cx, cy, w in [(1.2, .40, .45, 6), (-0.8, .62, .58, 5), (0.6, .70, .30, 4)])
    g = IF.interface_gravity_array(h, 0.5, 0.5, 2.5, 0.3, "km", max_terms=80)[0] * 6.67 / GK
    d = old_script(g, 2.5, 0.3, (1 / 9) * L / 666, (1 / 6) * L / 666, 666, 666, 0.01)
    inner = (slice(16, -16),) * 2
    assert d[inner].min() == pytest.approx(2.059034, abs=1e-5)
    assert d[inner].max() == pytest.approx(3.033597, abs=1e-5)
    assert (2.5 + h)[inner].min() == pytest.approx(1.70, abs=0.01) and (2.5 + h)[inner].max() == pytest.approx(3.70, abs=0.01)


def test_old_script_defects_stay_measured(moho):
    """Same exact Moho: the earlier script errs by about 4 km as written (axis fixed at 666 km) and still by
    2.7 km with the axis corrected (sign of the even terms); the new tool by under 0.6 km."""
    grid, true = moho
    L = grid.nx * grid.dx
    as_written = old_script(grid.z, 30.0, 0.4, (1 / 90) * L / 666, (1 / 60) * L / 666, 666, 666, 0.01)
    axis_fixed = old_script(grid.z, 30.0, 0.4, 1 / 90, 1 / 60, L, L, 0.01)
    new = IF.invert_interface(grid, 30.0, 0.4, 1 / 90, 1 / 60, "km").depth.z
    e = {k: np.abs(v - true)[INNER].max() for k, v in (("old", as_written), ("axis", axis_fixed), ("new", new))}
    assert e["old"] > 3.5 and e["axis"] > 2.3 and e["new"] < 0.6
    # the old sign error pulls the deepest root up: too shallow by more than 2 km
    assert true[INNER].max() - axis_fixed[INNER].max() > 1.5


# ----------------------------------------------------------------------------- registration
def test_operations_are_registered():
    from potensoft.gui.operations import OPERATIONS
    inv, fwd = OPERATIONS["iface_inv"], OPERATIONS["iface_fwd"]
    assert inv.menu[:2] == ("3-D Modeling", "Density Interface") and fwd.menu[:2] == inv.menu[:2]
    assert inv.preview == "freq" and not inv.spectrum_of_output and inv.spectrum_zoom == 4.0 and inv.uses_padding
    from potensoft.core.synthetic import demo_gravity_grid
    g = demo_gravity_grid()
    p = inv.default_params(g)
    res = inv.run(g, **p)
    assert [role for _, role in res.outputs] == ["interface depth", "forward anomaly", "inverted anomaly", "misfit"]
    suffix, header, table = res.extra["tables"][0]
    assert suffix == "convergence" and table.shape[1] == len(header) == 3
    H = inv.response(g, dict(p, f_pass=p["f_cut"] * 2))      # an impossible band while dragging: no exception
    assert np.all(H(np.zeros((2, 2)), np.zeros((2, 2)), np.ones((2, 2))) == 0)
    depth = res.outputs[0][0]
    p = fwd.default_params(depth)
    assert p["kind"] == "depth"
    out = fwd.run(depth, **p)
    assert np.isfinite(out.outputs[0][0].z).all()
    # the same interface as elevations below sea level gives the same anomaly
    elev = depth.copy(z=-depth.z)
    pe = fwd.default_params(elev)
    assert pe["kind"] == "elevation" and pe["obs"] == 0.0
    assert np.allclose(fwd.run(elev, **pe).outputs[0][0].z, out.outputs[0][0].z)
    # any grid (here the demo magnetic grid, values of both signs) gets usable defaults
    from potensoft.core.synthetic import demo_magnetic_grid
    m = demo_magnetic_grid()
    assert np.isfinite(fwd.run(m, **fwd.default_params(m)).outputs[0][0].z).all()
