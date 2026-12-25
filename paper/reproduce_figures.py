"""Regenerate the numbers and figures of the PotensoftPy paper from this release.

    python paper/reproduce_figures.py --out results
    python paper/reproduce_figures.py --out results --eskisehir paper/data/eskisehir

Writes fig3_defects.png, fig4_validation.png and fig5_inversion_tests.png, and with --eskisehir also
fig6_eskisehir.png, and prints the numerical results that the paper quotes, labelled with the section
that quotes them. The errors of Table 1 that are not listed here are measured by the test suite and by
paper/matlab_checks.
The survey files are in paper/data/eskisehir (see its README); a folder given to --eskisehir must hold
Eskisehir_gravity_reduced.xlsx, Eskisehir_L1-L5_2D.p2d and Eskisehir_L1-L5_3D.p3d; the inversions run with the
settings the paper states, whatever settings the project files were last saved with (any it replaces are listed).
paper/make_eskisehir_projects.py builds the two project files from the workbook.  The models and the numbers of the
survey use the 445 stations; the bases serve the drift and the tie to the absolute datum.
The survey part needs pandas and openpyxl. Harmonica (0.7.0 in the paper) and xrft are needed for the comparisons with
independent code; without them those numbers are skipped and the script says so. Run times depend on the computer;
the script prints the processor it ran on.

Settings of the tests in Sections 3.1 and 3.2 unless a line says otherwise: 100 x 100 grid of 100 m, plane removal off,
the program's default padding for each operator, errors over the whole grid after removing both means.
"""
import argparse
import dataclasses
import os
import platform
import sys
import time
import warnings

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import matplotlib                                                   # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
from matplotlib.colors import TwoSlopeNorm                          # noqa: E402
from matplotlib.patches import Rectangle                            # noqa: E402

from potensoft.core import legacy as L                              # noqa: E402
from potensoft.core import synthetic as S                           # noqa: E402
from potensoft.core import transforms as T                          # noqa: E402
from potensoft.core.fft import DEFAULT_PADDING, DIRECTION_PADDING, pad_array           # noqa: E402
from potensoft.core.grid import Grid                                # noqa: E402
from potensoft.core.prism import Prism, prism_fields                # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
import edge_effects as EDGE                                         # noqa: E402

C_OLD, C_NEW, C_TRUE = "#D55E00", "#0072B2", "#999999"
N, DX = 100, 100.0
C = (N - 1) * DX / 2
X, Y = np.meshgrid(np.arange(N) * DX - C, np.arange(N) * DX - C)
NUMBERS = []


def grid(z):
    return Grid(z, -C, C, -C, C)


def rel(a, b):
    """Root mean square difference relative to the root mean square of b, both means removed (percent)."""
    a = np.asarray(a, float) - np.nanmean(a)
    b = np.asarray(b, float) - np.nanmean(b)
    return 100.0 * np.sqrt(np.nanmean((a - b) ** 2) / np.nanmean(b ** 2))


def report(where, what, value):
    NUMBERS.append((where, what, value))
    print(f"[{where}] {what}: {value}")


def style():
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    sans = [f for f in ("Arial", "Helvetica", "Liberation Sans") if f in have][:1]
    plt.rcParams.update({"font.family": sans + ["DejaVu Sans"], "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                         "axes.titlelocation": "left", "legend.frameon": False})


def letter(ax, s, dx=-0.2):
    ax.text(dx, 1.06, s, transform=ax.transAxes, fontweight="bold", fontsize=11, va="bottom")


# ----------------------------------------------------------------------------------------------- Section 3.1
def section3(out):
    incs = np.arange(15, 90, 5)
    rtp_leg, rtp_axis, rtp_new = [], [], []
    for inc in incs:
        tmi = S.sphere_tmi(X, Y, 0, 0, 1000, 300, 1.0, inc, 5)
        truth = S.sphere_tmi(X, Y, 0, 0, 1000, 300, 1.0, 90, 0)
        rtp_leg.append(rel(L.rtp(tmi, inc, 5, DX, DX, "potensoft"), truth))
        rtp_axis.append(rel(L.rtp(tmi, inc, 5, DX, DX, "dft"), truth))      # only the wavenumber axis corrected
        rtp_new.append(rel(T.reduction_to_pole(grid(tmi), inc, 5, detrend=False).z, truth))
    for inc in (15, 30, 55, 85):
        k = list(incs).index(inc)
        report("3.1", f"reduction to the pole, I = {inc}: Potensoft 1.0 / the same with the correct wavenumber axis / "
                      f"PotensoftPy (%)", f"{rtp_leg[k]:.1f} / {rtp_axis[k]:.2f} / {rtp_new[k]:.2f}")
    depths = np.array([300, 500, 750, 1000, 1500, 2000, 2500, 3000.0])
    dz_leg, dz_new = [], []
    for h in depths:
        g = S.sphere_gravity(X, Y, 0, 0, h, 200, 0.5)
        truth = S.sphere_gz_derivative(X, Y, 0, 0, h, 200, 0.5)
        dz_leg.append(rel(L.dz_kernel(g, DX, 1, "potensoft"), truth))       # z down in both, no change of sign
        dz_new.append(rel(T.derivative_z(grid(g), 1).z, truth))
    report("3.1", "first vertical derivative, 0.3 to 3 km: Potensoft 1.0 (%)", ", ".join(f"{v:.1f}" for v in dz_leg))
    report("3.1, 3.2", "first vertical derivative, 0.3 to 3 km: PotensoftPy (%)", ", ".join(f"{v:.3f}" for v in dz_new))
    eq = S.sphere_tmi(X, Y, 0, 0, 1000, 300, 1.0, 0, 10)
    rte_leg = L.rte_legacy(eq, 0.0, 10.0, DX, DX)
    rte_new = T.reduction_to_equator(grid(eq), 0, 10).z
    report("3.1", "reduction to the equator at I = 0: correlation of Potensoft 1.0 output with its input",
           f"{np.corrcoef(rte_leg.ravel(), eq.ravel())[0, 1]:.3f}")
    bn, be, bz = S.dipole_field(X, Y, 0, 0, 1000, 1.1e8, 56, 10)
    tt = S.total_field_anomaly(bn, be, bz, 56, 10)
    tz_leg = L.transformation_T_to_z_legacy(tt, DX, DX, 56, 10)      # as TMI_Trans.m passes the grid
    tz_new = T.component_transform(grid(tt), "T", "Z", 56, 10, detrend=False).z
    report("3.1", "total to vertical field: Potensoft 1.0 / PotensoftPy (%)", f"{rel(tz_leg, bz):.1f} / {rel(tz_new, bz):.3f}")

    style()
    fig, axs = plt.subplots(2, 2, figsize=(6.85, 5.3))
    (a, b), (c, d) = axs
    xs, row = X[0] / 1000, N // 2
    a.semilogy(incs, rtp_leg, "o-", mfc="white", mec=C_OLD, color=C_OLD, ms=5, lw=1.2, label="Potensoft 1.0")
    a.semilogy(incs, rtp_axis, "--", color=C_OLD, lw=1.2, label="Potensoft 1.0, axis corrected")
    a.semilogy(incs, rtp_new, "o-", color=C_NEW, ms=4.5, lw=1.4, label="PotensoftPy")
    a.set_xlabel("Field inclination (°)"); a.set_ylabel("RMS error (%)"); a.set_title("Reduction to the pole")
    a.set_ylim(0.02, 150)
    a.legend(loc="lower left", bbox_to_anchor=(0.0, -0.02), labelspacing=0.25, borderpad=0.1)
    b.semilogy(depths / 1000, dz_leg, "o-", mfc="white", mec=C_OLD, color=C_OLD, ms=5, lw=1.2)
    b.semilogy(depths / 1000, dz_new, "o-", color=C_NEW, ms=4.5, lw=1.4)
    b.set_xlabel("Depth of the sphere (km)"); b.set_ylabel("RMS error (%)"); b.set_title("First vertical derivative")
    c.plot(xs, eq[row], color=C_TRUE, lw=2.4, label="exact field (in c, the input itself)")
    c.plot(xs, rte_new[row], color=C_NEW, lw=1.2, ls=(0, (4, 2)), label="PotensoftPy")
    c.plot(xs, rte_leg[row], color=C_OLD, lw=1.4, label="Potensoft 1.0")
    c.set_xlabel("Distance (km)"); c.set_ylabel("Total field anomaly (nT)"); c.set_title("Reduction to the equator at I = 0°")
    d.plot(xs, bz[row], color=C_TRUE, lw=2.4)
    d.plot(xs, tz_new[row] - tz_new.mean() + bz.mean(), color=C_NEW, lw=1.2, ls=(0, (4, 2)))
    d.plot(xs, tz_leg[row] - tz_leg.mean() + bz.mean(), color=C_OLD, lw=1.4)
    d.set_xlabel("Distance (km)"); d.set_ylabel("Vertical field (nT)"); d.set_title("Total field to vertical field")
    for ax, s in zip((a, b, c, d), "abcd"):
        letter(ax, s)
    fig.tight_layout(h_pad=1.6, w_pad=1.6)
    fig.legend(*c.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.005), ncol=3, handlelength=2.8)
    fig.savefig(os.path.join(out, "fig3_defects.png"))
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- Section 3.2
def harmonica_fourier():
    try:
        import harmonica as hm
        import xarray as xr
        import xrft
    except ImportError:
        print("[4] Harmonica, xarray or xrft not installed: Fourier comparison skipped")
        return
    e = X[0] + C
    n_ = Y[:, 0] + C

    def da(z, ee=e, nn=n_):
        return xr.DataArray(z, coords={"northing": nn, "easting": ee}, dims=("northing", "easting"))

    def run(fun, z, mode, padding=DEFAULT_PADDING):
        if mode == "none":
            return fun(da(z)).values
        if mode == "xrft":
            pw = {"northing": N // 3, "easting": N // 3}
            return xrft.unpad(fun(xrft.pad(da(z), pw)), pw).values
        p, (r0, c0) = pad_array(z - z.mean(), padding)
        ny, nx = p.shape
        dap = da(p, (np.arange(nx) - c0) * DX, (np.arange(ny) - r0) * DX)
        return fun(dap).values[r0:r0 + N, c0:c0 + N]

    g = S.sphere_gravity(X, Y, 0, 0, 1000, 200, 0.5)
    tmi = S.sphere_tmi(X, Y, 0, 0, 1000, 300, 1.0, 56, 5)
    cases = {
        "reduction to the pole": (tmi, S.sphere_tmi(X, Y, 0, 0, 1000, 300, 1.0, 90, 0),
                                  T.reduction_to_pole(grid(tmi), 56, 5, detrend=False).z,
                                  lambda x: hm.reduction_to_pole(x, 56, 5), DIRECTION_PADDING),
        "vertical derivative": (g, S.sphere_gz_derivative(X, Y, 0, 0, 1000, 200, 0.5), T.derivative_z(grid(g), 1).z,
                                lambda x: -hm.derivative_upward(x), DEFAULT_PADDING),
        "upward continuation 500 m": (g, S.sphere_gravity(X, Y, 0, 0, 1000, 200, 0.5, height=500.0),
                                      T.upward_continuation(grid(g), 500.0).z, lambda x: hm.upward_continuation(x, 500.0),
                                      DEFAULT_PADDING),
    }
    for name, (z, exact, ours, fun, padding) in cases.items():
        same = run(fun, z, "pspy", padding)
        d = (ours - ours.mean()) - (same - same.mean())
        report("3.2", f"{name}: PotensoftPy | Harmonica unpadded | Harmonica, xrft.pad by a third (% against the exact "
                    f"field); largest difference between PotensoftPy and Harmonica on the same padded grid, relative to "
                    f"the largest value",
               f"{rel(ours, exact):.3f} | {rel(run(fun, z, 'none'), exact):.2f} | {rel(run(fun, z, 'xrft'), exact):.2f}; "
               f"{np.abs(d).max() / np.abs(same).max():.0e}")


def beyond_ideal_grids():
    """What the menus' defaults, noise and cut anomalies do to the numbers of Fig. 4a."""
    tmi = S.sphere_tmi(X, Y, 0, 0, 1000, 300, 1.0, 56, 5)
    bn, be, bz = S.dipole_field(X, Y, 0, 0, 1000, 1.1e8, 56, 10)
    tt = S.total_field_anomaly(bn, be, bz, 56, 10)
    tm = S.sphere_tmi(X, Y, 0, 0, 1500, 500, 2.0, 56, 10)
    gg = S.sphere_gravity(X, Y, 0, 0, 1500, 500, 0.5)
    runs = {"reduction to the pole, I = 56": (lambda d: T.reduction_to_pole(grid(tmi), 56, 5, detrend=d).z,
                                              S.sphere_tmi(X, Y, 0, 0, 1000, 300, 1.0, 90, 0)),
            "total to vertical field": (lambda d: T.component_transform(grid(tt), "T", "Z", 56, 10, detrend=d).z, bz),
            "pseudo gravity": (lambda d: T.pseudo_gravity(grid(tm), 56, 10, 0.5, 2.0 / 1000.0, detrend=d).z, gg),
            "pseudo magnetic": (lambda d: T.pseudo_magnetic(grid(gg), 56, 10, 0.5, 2.0 / 1000.0, detrend=d).z, tm)}
    for name, (fun, truth) in runs.items():
        report("3.2", f"{name}: plane removal off | on, as the menus start (%)",
               f"{rel(fun(False), truth):.2f} | {rel(fun(True), truth):.2f}")
    planes = (0.0, 0.5, 1.0, 2.0, 5.0)
    for on in (False, True):
        v = [EDGE.direction_operator_errors(56, 0.6, 0.0, plane=q, detrend=on)["RTP"][0] for q in planes]
        report("3.2", f"24 random surveys with a regional plane of {', '.join(f'{q:g}' for q in planes)} standard deviations "
                      f"peak to peak: median error of the reduction to the pole, plane removal {'on' if on else 'off'} (%)",
               ", ".join(f"{q:.1f}" for q in v))
    for name, reach, noise in EDGE.SURVEY_KINDS:
        t = [EDGE.direction_operator_errors(i, reach, noise, original=True)["RTP"] for i in (30, 45, 56, 70)]
        report("3.2", f"24 random surveys, sources {name}: median error of the reduction to the pole at I = 30, 45, 56, 70, "
                      f"Potensoft 1.0 | PotensoftPy (%)",
               ", ".join(f"{q[0]:.1f}" for q in t) + " | " + ", ".join(f"{q[1]:.1f}" for q in t))


def section4(out):
    val = {}
    tmi = S.sphere_tmi(X, Y, 0, 0, 1000, 300, 1.0, 56, 5)
    val["Reduction to pole, I = 56°"] = rel(T.reduction_to_pole(grid(tmi), 56, 5, detrend=False).z,
                                            S.sphere_tmi(X, Y, 0, 0, 1000, 300, 1.0, 90, 0))
    val["Reduction to equator"] = rel(T.reduction_to_equator(grid(tmi), 56, 5, detrend=False).z,
                                      S.sphere_tmi(X, Y, 0, 0, 1000, 300, 1.0, 0, 5))
    g = S.sphere_gravity(X, Y, 0, 0, 1000, 200, 0.5)
    val["Vertical derivative"] = rel(T.derivative_z(grid(g), 1).z, S.sphere_gz_derivative(X, Y, 0, 0, 1000, 200, 0.5))
    bn, be, bz = S.dipole_field(X, Y, 0, 0, 1000, 1.1e8, 56, 10)
    tt = S.total_field_anomaly(bn, be, bz, 56, 10)
    val["Total to vertical field"] = rel(T.component_transform(grid(tt), "T", "Z", 56, 10, detrend=False).z, bz)
    g3 = S.sphere_gravity(X, Y, 0, 0, 1000, 300, 0.5)
    val["Upward continuation"] = rel(T.upward_continuation(grid(g3), 500.0).z, S.sphere_gravity(X, Y, 0, 0, 1000, 300, 0.5, height=500.0))
    tm = S.sphere_tmi(X, Y, 0, 0, 1500, 500, 2.0, 56, 10)
    gg = S.sphere_gravity(X, Y, 0, 0, 1500, 500, 0.5)
    val["Pseudo gravity"] = rel(T.pseudo_gravity(grid(tm), 56, 10, 0.5, 2.0 / 1000.0, detrend=False).z, gg)
    val["Pseudo magnetic"] = rel(T.pseudo_magnetic(grid(gg), 56, 10, 0.5, 2.0 / 1000.0, detrend=False).z, tm)
    for k, v in val.items():
        report("3.2", f"{k} against the analytic field (%)", f"{v:.3f}")
    harmonica_fourier()
    beyond_ideal_grids()

    perr = {}
    try:
        import harmonica as hm
        e, n_ = np.meshgrid(np.linspace(0, 6, 61), np.linspace(-1, 4.5, 56))
        p = Prism(east=3.0, north=1.75, size_east=2.0, size_north=1.5, top=0.5, bottom=1.5, density=0.3,
                  magnetization=2.0, mag_inc=50, mag_dec=20)
        comps = ("gz", "tt", "tx", "ty", "tz", "gzz", "gzx", "gzy")
        res = prism_fields(e, n_, 0.1, [p], 55, 5, comps, "km")
        coords = (e * 1000, n_ * 1000, np.full_like(e, 100.0))
        pr = [2000, 4000, 1000, 2500, -1500, -500]
        # The forward model keeps Potensoft's G = 6.674e-11, Harmonica uses 6.6743e-11 (CODATA 2018): its gravity is
        # scaled to the same constant, so that the comparison is one of the geometry.
        gfac = 6.674 / 6.6743
        G = lambda f: hm.prism_gravity(coords, pr, 300.0, field=f) * gfac          # noqa: E731
        mi, md = np.radians(50), np.radians(20)
        mvec = tuple(np.array([v]) for v in 2.0 * np.array([np.cos(mi) * np.sin(md), np.cos(mi) * np.cos(md), -np.sin(mi)]))
        bx, by, bu = hm.prism_magnetic(coords, [pr], mvec, field="b")
        fi, fd = np.radians(55), np.radians(5)
        ttt = by * np.cos(fi) * np.cos(fd) + bx * np.cos(fi) * np.sin(fd) - bu * np.sin(fi)
        refs = {"gz": G("g_z"), "tt": ttt, "tx": by, "ty": bx, "tz": -bu, "gzz": G("g_zz"), "gzx": G("g_nz"), "gzy": G("g_ez")}
        for c in comps:
            perr[c] = float(np.max(np.abs(res[c] - refs[c])) / np.max(np.abs(refs[c])))
        report("3.2", "prism against Harmonica (gravity scaled to the same gravitational constant), largest difference / "
                      "largest value",
               ", ".join(f"{c} {v:.1e}" for c, v in perr.items()))
    except ImportError:
        print("[4] Harmonica not installed: prism comparison skipped")

    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.85, 2.9), gridspec_kw=dict(width_ratios=[1.3, 1]))
    names = list(val)[::-1]
    a.barh(range(len(names)), [val[k] for k in names], color=C_NEW, height=0.6)
    a.set_xscale("log"); a.set_xlim(0.03, 2)
    a.set_yticks(range(len(names))); a.set_yticklabels(names); a.set_xlabel("RMS error against analytic field (%)")
    for i, k in enumerate(names):
        a.text(val[k] * 1.08, i, f"{val[k]:#.2g}", va="center", fontsize=8)
    a.set_title("Fourier operators")
    if perr:
        labels = {"gz": "gz", "gzz": "gzz", "gzx": "gzx", "gzy": "gzy", "tt": "Total field", "tx": "Bx (north)",
                  "ty": "By (east)", "tz": "Bz (down)"}
        cn = list(perr)[::-1]
        b.barh(range(len(cn)), [perr[c] for c in cn], height=0.6,
               color=["#56B4E9" if c in ("tt", "tx", "ty", "tz") else C_NEW for c in cn])
        b.set_xscale("log"); b.set_xlim(1e-17, 1e-8)
        b.set_yticks(range(len(cn))); b.set_yticklabels([labels[c] for c in cn])
        b.set_xlabel("Largest difference / largest value"); b.set_title("Prism model vs Harmonica")
    letter(a, "a", -0.5); letter(b, "b", -0.36)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(out, "fig4_validation.png"))
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- inversion
def inversion_tests(out):
    from potensoft.model2d.data import SurveyLine, finish_line
    from potensoft.model2d.forward import polygon_gz
    from potensoft.model2d.inversion import InversionSettings, invert
    from potensoft.model2d.mesh import MeshSettings, build_mesh
    from potensoft.model2d.model import LineModel
    from potensoft.model3d.data import synthetic_survey
    from potensoft.model3d.forward import prism_gz
    from potensoft.model3d.mesh import MeshSettings3D, build_mesh3d
    from potensoft.model3d.model import Model3D

    s = np.linspace(0, 10000, 51)
    ln = finish_line(SurveyLine("syn", x=s, y=0 * s, z=0 * s, s=None, grav=0 * s, mag=0 * s))
    body = ([4000, 6000, 6000, 4000], [500, 500, 1500, 1500])
    obs = polygon_gz(s, np.zeros_like(s), *body, 0.3) + np.random.default_rng(0).normal(0, 0.05, s.size)
    ln.set_values("grav", obs)
    ln.original = {}
    ln.keep_original()
    ln.obs.dc_grav = 0.0
    mesh = build_mesh(ln, MeshSettings(start_h=100, factor=1.15, n_layers=14, pad_cells=6))
    xc, zc = mesh.centers
    A = mesh.areas
    inb = (xc > 4000) & (xc < 6000) & (zc > 500) & (zc < 1500)
    res = {}
    for key, kw in (("smooth", dict(norm="L2")), ("minimum support", dict(norm="L0", threshold=0.02, iterations=30)),
                    ("minimum support, default threshold 0.05", dict(norm="L0", iterations=30)),
                    ("minimum support, default threshold and 10 iterations", dict(norm="L0"))):
        lm = LineModel.new(mesh)
        st = InversionSettings(kind="grav", uncertainty=0.05, lower=-0.1, upper=0.5, dc="fixed", depth_beta=1.0, **kw)
        t0 = time.perf_counter()
        r = invert(ln, lm, st)
        dt = time.perf_counter() - t0
        v = lm.props["grav"].values.copy()
        pos = v > 0
        res[key] = (v, r)
        report("3.2", f"2D inversion test, {key}",
               f"chi {r.stats['chi']:.2f}; largest contrast {v.max():.2f} g/cm3 at {xc[np.argmax(v)]:.0f} m, "
               f"{zc[np.argmax(v)]:.0f} m deep; excess mass {np.sum(v * A) / (0.3 * 2000 * 1000):.2f} of true; "
               f"centroid of positive contrast {np.sum(v[pos] * A[pos] * zc[pos]) / np.sum(v[pos] * A[pos]):.0f} m (true 1000); "
               f"mean in body {v[inb].mean():.2f} (true 0.30); {dt:.2f} s")

    # the same numbers over 20 noise realisations, for this block and for a narrower and deeper one of negative contrast
    shapes = {"block of Fig. 5": (body, 0.3, (-0.1, 0.5)),
              "block 1 km wide, 1 to 2 km deep, -0.25 g/cm3": (([3000, 4000, 4000, 3000], [1000, 1000, 2000, 2000]), -0.25,
                                                               (-0.5, 0.1))}
    for name, (poly, rho, (lo, hi)) in shapes.items():
        exact = polygon_gz(s, np.zeros_like(s), *poly, rho)
        s0, area = np.mean(poly[0]), np.ptp(poly[0]) * np.ptp(poly[1])
        for key, kw in (("smooth", dict(norm="L2")), ("minimum support", dict(norm="L0", threshold=0.02, iterations=30))):
            rows = []
            for seed in range(20):
                ln.set_values("grav", exact + np.random.default_rng(seed).normal(0, 0.05, s.size))
                lm = LineModel.new(mesh)
                invert(ln, lm, InversionSettings(kind="grav", uncertainty=0.05, lower=lo, upper=hi, dc="fixed",
                                                 depth_beta=1.0, **kw))
                v = lm.props["grav"].values
                q = np.clip(v * np.sign(rho), 0, None) * A
                rows.append((np.sum(q * xc) / q.sum() - s0, np.sum(v * A) / (rho * area), np.sum(q * zc) / q.sum()))
            rows = np.array(rows)
            report("3.2", f"20 noise realisations, {name}, {key}: centroid along the line minus the true one (m); excess mass "
                          f"/ true; centroid depth (m, true {np.mean(poly[1]):.0f})",
                   "; ".join(f"{rows[:, j].min():{f}} to {rows[:, j].max():{f}}" for j, f in ((0, ".0f"), (1, ".2f"), (2, ".0f"))))
    ln.set_values("grav", obs)

    sv = synthetic_survey(0, 2000, 0, 1500, 17, 13, elevation=800.0)
    sv.z = 800 + 30 * np.sin(sv.x / 500)
    b = [np.array([v]) for v in (800., 1200., 600., 900., -650., -350.)]
    sv.grav = prism_gz(sv.x, sv.y, -sv.z, *b, 0.3)[:, 0] + np.random.default_rng(0).normal(0, 0.02, len(sv))
    sv.obs.dc_grav = 0.0
    mesh3 = build_mesh3d(sv, MeshSettings3D(n_layers=10))
    m3 = Model3D.new(mesh3)
    t0 = time.perf_counter()
    r3 = invert(sv, m3, InversionSettings(kind="grav", uncertainty=0.02, depth_beta=2.0, lower=-0.5, upper=0.5, dc="fixed"))
    dt3 = time.perf_counter() - t0
    x3, y3, z3 = mesh3.centers
    e3, n3 = mesh3.to_map(x3, y3)
    v3 = r3.model
    pos = v3 > 0
    i = int(np.argmax(v3))
    m3s = Model3D.new(mesh3)
    t0 = time.perf_counter()
    r3s = invert(sv, m3s, InversionSettings(kind="grav", uncertainty=0.02, depth_beta=2.0, lower=-0.5, upper=0.5, dc="fixed",
                                            norm="L0"))
    inb3 = (e3 > 800) & (e3 < 1200) & (n3 > 600) & (n3 < 900) & (z3 > -650) & (z3 < -350)
    report("3.2", "3D inversion test, mean contrast inside the prism: smooth | minimum support (g/cm3)",
           f"{v3[inb3].mean():.3f} | {r3s.model[inb3].mean():.3f}; minimum support largest contrast {r3s.model.max():.2f}, excess mass "
           f"{np.sum(r3s.model * mesh3.volumes) / (0.3 * 400 * 300 * 300):.2f} of true; {time.perf_counter() - t0:.1f} s")
    report("3.2", "3D inversion test",
           f"chi {r3.stats['chi']:.2f}; largest contrast {v3.max():.2f} g/cm3 at E {e3[i]:.0f}, N {n3[i]:.0f}, elevation {-z3[i]:.0f} m; "
           f"excess mass {np.sum(v3 * mesh3.volumes) / (0.3 * 400 * 300 * 300):.2f} of true; centroid elevation of positive contrast "
           f"{-np.sum(v3[pos] * mesh3.volumes[pos] * z3[pos]) / np.sum(v3[pos] * mesh3.volumes[pos]):.0f} m (true 500); "
           f"{mesh3.n} cells, {len(sv)} stations, {dt3:.2f} s")

    style()
    norm = TwoSlopeNorm(vmin=-0.1, vcenter=0.0, vmax=0.5)
    fig = plt.figure(figsize=(6.85, 6.3))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.055], hspace=0.75, wspace=0.42)
    a, bb, c, d = (fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]))
    cax = fig.add_subplot(gs[2, :])
    a.plot(s / 1000, obs, "o", ms=3, mfc="white", mec="#1a1a1a", mew=0.7, label="observed")
    a.plot(s / 1000, res["smooth"][1].calc, color=C_NEW, lw=1.4, label="smooth")
    a.plot(s / 1000, res["minimum support"][1].calc, color=C_OLD, lw=1.2, ls=(0, (4, 2)), label="minimum support")
    a.set_xlabel("Distance (km)"); a.set_ylabel("Anomaly (mGal)"); a.set_title("2D data; both models fit to χ = 1")
    a.set_ylim(-0.4, obs.max() * 2.1); a.set_yticks(range(0, 13, 2)); a.legend(loc="upper left", borderaxespad=0.2)
    Xe = np.broadcast_to(mesh.xnode / 1000, mesh.znode.shape)
    for ax, key, ttl in ((bb, "smooth", "2D smooth (Occam, β = 1)"), (c, "minimum support", "2D minimum support (β = 1)")):
        im = ax.pcolormesh(Xe, mesh.znode / 1000, res[key][0].reshape(mesh.nl, mesh.nc), cmap="RdBu_r", norm=norm,
                           shading="flat", rasterized=True)
        ax.add_patch(Rectangle((4, 0.5), 2, 1, fill=False, ec="#1a1a1a", lw=1.2, ls=(0, (3, 1.5))))
        ax.set_xlim(1, 9); ax.set_ylim(3.2, 0); ax.set_xlabel("Distance (km)"); ax.set_ylabel("Depth (km)"); ax.set_title(ttl)
    j = int(np.argmin(np.abs(mesh3.yc)))
    e0, _ = mesh3.to_map(np.array([0.0]), np.array([0.0]))
    xe = np.r_[mesh3.xc - np.diff(mesh3.xnode) / 2, mesh3.xc[-1] + np.diff(mesh3.xnode)[-1] / 2] + e0[0]
    Xn = np.broadcast_to(xe[None, :], (mesh3.nl + 1, mesh3.nx + 1)) / 1000
    Zn = -mesh3.znode[:, j, :] / 1000
    Zn = np.concatenate([Zn, Zn[:, -1:]], axis=1)
    d.pcolormesh(Xn, Zn, v3.reshape(mesh3.nl, mesh3.ny, mesh3.nx)[:, j, :], cmap="RdBu_r", norm=norm, shading="flat", rasterized=True)
    d.add_patch(Rectangle((0.8, 0.35), 0.4, 0.3, fill=False, ec="#1a1a1a", lw=1.2, ls=(0, (3, 1.5))))
    d.set_xlabel("Easting (km)"); d.set_ylabel("Elevation a.s.l. (km)"); d.set_title("3D smooth (β = 2), section N 750 m")
    d.set_xlim(Xn.min(), Xn.max()); d.set_ylim(Zn.min(), Zn.max())
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Density contrast (g/cm³); true bodies +0.3 inside the dashed outlines")
    cb.set_ticks([-0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5])
    p = cax.get_position()
    cax.set_position([p.x0 + p.width * 0.2, p.y0, p.width * 0.6, p.height])
    for ax, s_, dx in zip((a, bb, c, d), "abcd", (-0.26, -0.22, -0.26, -0.22)):
        letter(ax, s_, dx)
    fig.savefig(os.path.join(out, "fig5_inversion_tests.png"))
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- Eskisehir settings
# The inversions of Section 3.4 as the paper states them: Occam's method with the smooth stabiliser, the
# target misfit, bounds of +-0.5 g/cm3 and a constant shift inverted with the model; no depth weighting
# in 2D, beta = 2 in 3D. Imposed here so that a project file saved after trying other settings (minimum
# support, focusing, ...) still reproduces the paper; anything replaced is listed.
PAPER_2D = dict(method="occam", norm="L2", tradeoff="target", target_chi=1.0, depth_beta=0.0,
                lower=-0.5, upper=0.5, apply_limits=True, dc="invert")
PAPER_3D = dict(PAPER_2D, depth_beta=2.0)


def paper_settings(saved, pins, label=None):
    changed = {k: getattr(saved, k) for k, v in pins.items() if getattr(saved, k) != v}
    if label:
        report("3.4", f"{label}: saved settings replaced by those of the paper",
               ", ".join(f"{k} {v!r}" for k, v in changed.items()) if changed else "none")
    return dataclasses.replace(saved, **pins)


# ----------------------------------------------------------------------------------------------- run times
def run_times(eskisehir):
    from potensoft.core import gridding as GD
    report("3.2", "computer", f"{platform.processor() or platform.machine()}, {os.cpu_count()} logical cores, "
                            f"Python {platform.python_version()}, {platform.system()}")
    big = Grid(np.random.default_rng(1).normal(size=(1000, 1000)), 0, 99900, 0, 99900)
    t0 = time.perf_counter()
    T.reduction_to_pole(big, 56, 5, detrend=False)
    report("3.2", "run time, reduction to the pole of a 1000 x 1000 grid (s)", f"{time.perf_counter() - t0:.2f}")
    rng = np.random.default_rng(3)
    xs, ys = rng.uniform(0, 20000, 5000), rng.uniform(0, 20000, 5000)
    zs = np.sin(xs / 3000) + np.cos(ys / 2000)
    for meth in ("mincurv", "kriging"):
        t0 = time.perf_counter()
        GD.grid_scattered(xs, ys, zs, 201, 201, method=meth)
        report("3.2", f"run time, gridding 5000 points to 201 x 201 nodes, {meth} (s)", f"{time.perf_counter() - t0:.2f}")
    if eskisehir:
        # The forward kernels are cached between runs (model2d.model and model3d.model), and Section 3.4 has
        # already filled the caches: clear them, so that the first time includes the kernel, as for a user
        # who opens the project; the second time is a repeated run with the kernel kept (changed settings).
        from potensoft.model2d.inversion import invert
        from potensoft.model2d.model import clear_kernel_cache as clear_2d
        from potensoft.model2d.project import Project2D
        from potensoft.model3d.model import clear_kernel_cache as clear_3d
        from potensoft.model3d.project import Project3D
        p2 = Project2D.load(os.path.join(eskisehir, "Eskisehir_L1-L5_2D.p2d"))
        ln = [x for x in p2.survey.lines if x.name == "L2"][0]
        lm = p2.model("L2")
        s2 = paper_settings(p2.inversion["grav"], PAPER_2D)
        tt = []
        clear_2d()
        for _ in range(2):
            t0 = time.perf_counter()
            invert(ln, lm, s2)
            tt.append(time.perf_counter() - t0)
        report("3.2", f"run time, 2D Occam inversion of line L2 ({lm.mesh.n} cells, {len(ln.x)} stations), "
                    f"first run | repeated with the kernel kept (s)", f"{tt[0]:.2f} | {tt[1]:.2f}")
        p3 = Project3D.load(os.path.join(eskisehir, "Eskisehir_L1-L5_3D.p3d"))
        s3 = paper_settings(p3.settings["grav"], PAPER_3D)
        tt = []
        clear_3d()
        for _ in range(2):
            t0 = time.perf_counter()
            invert(p3.survey, p3.model, s3)
            tt.append(time.perf_counter() - t0)
        report("3.2", f"run time, 3D inversion of five lines ({p3.model.mesh.n} cells, {len(p3.survey)} stations), "
                    f"first run | repeated with the kernel kept (s)", f"{tt[0]:.2f} | {tt[1]:.2f}")


# ----------------------------------------------------------------------------------------------- Section 3.4
def reduce_from_readings(st, rd, dem=None):
    """The survey reduced by the program itself, from the 580 gravimeter readings.  The one input taken from outside
    the readings is the value of base L5-B1, from the tie of 2017 to the absolute base; the terrain correction, which
    needs elevation tiles that are not shipped, is taken from the workbook and, when ``dem`` is given (a folder with
    the 20 tiles N38 to N41, E028 to E032, or 'download'), also computed by the program with its default settings."""
    from potensoft.gravred.anomalies import AnomalyInput, compute_anomalies
    from potensoft.gravred.fielddata import FieldData
    from potensoft.gravred.reduction import build_occupations, network_adjustment
    site = rd["Site used"].astype(str).to_numpy(object)
    bases = set(st.loc[st["Type (B/S)"] == "B", "Point"]) | {"X21"}       # X21: a second point read three times
    kind = np.array(["B" if q in bases else "S" for q in site], dtype=object)
    none = np.full(len(rd), np.nan)
    fd = FieldData(station=site, kind=kind, time=rd["Time (UTC)"].to_numpy().astype("datetime64[s]"),
                   reading=rd["Reading at ground mark (mGal)"].to_numpy(float), tide=rd["TIDE (mGal)"].to_numpy(float),
                   sd=rd["SD (mGal)"].to_numpy(float), x=none, y=none, z=none)
    occ = build_occupations(fd, site, kind, max_gap_min=0.0)              # every reading counts by itself
    adj = network_adjustment(occ, {"L5-B1": 979927.4497})
    at_base = np.isin(occ.site, list(bases))
    report("3.4", "readings adjusted by the program", f"{len(rd)} readings: {int((~at_base).sum())} at stations, "
           f"{int(at_base.sum())} at bases, 3 of them at a point without coordinates (X21); {adj.notes[-1]} Largest residual at "
           f"a base {1000 * np.abs(adj.residual[at_base]).max():.1f} microGal")
    value = dict(zip(occ.site, adj.g))
    g = np.array([value[q] for q in st["Point"]])
    at = (st["Type (B/S)"] == "S").to_numpy()
    d = 1000 * (g - st["Observed gravity (mGal)"].to_numpy(float))[at]
    col = compute_anomalies(AnomalyInput(st["Point"].to_numpy(object), st["Longitude"].to_numpy(float),
                                         st["Latitude"].to_numpy(float), st["H orthometric (m)"].to_numpy(float), g)).columns
    cba = col["spherical_bouguer_anomaly"] + st["Terrain correction (mGal)"].to_numpy(float)
    e = 1000 * (cba - st["Complete Bouguer anomaly (mGal)"].to_numpy(float))[at]
    report("3.4", f"the program against the workbook, {at.sum()} stations: largest difference of the observed gravity and of the "
                  "complete Bouguer anomaly (microGal)", f"{np.abs(d).max():.2f} and {np.abs(e).max():.1f}, the latter from "
                  "the second order height correction (workbook: closed form)")
    if dem is None:
        return
    import glob
    from potensoft.gravred.dem import TileSource, build_levels
    from potensoft.gravred.terrain import TerrainSettings, default_zones, estimate_datum_offset, terrain_correction
    lon, lat, h = (st[c].to_numpy(float) for c in ("Longitude", "Latitude", "H orthometric (m)"))
    src = TileSource(download=True) if dem == "download" else TileSource(sorted(glob.glob(os.path.join(dem, "*.hgt*"))))
    lv = build_levels(src, lon, lat)
    ts = TerrainSettings(datum_offset=estimate_datum_offset(lv.fine, lon, lat, h)[0])
    tc = terrain_correction(lon, lat, h, default_zones(lv.fine, lv.medium, lv.coarse, ts), ts)
    d = (tc.tc - st["Terrain correction (mGal)"].to_numpy(float))[at]
    e = (col["spherical_bouguer_anomaly"] + tc.tc - st["Complete Bouguer anomaly (mGal)"].to_numpy(float))[at]
    report("3.4", "the same with the program's own terrain correction: rms and largest difference of the terrain correction, "
                  "and of the complete Bouguer anomaly (mGal)", f"{np.sqrt(np.mean(d ** 2)):.3f}, {np.abs(d).max():.3f}; "
                  f"{np.sqrt(np.mean(e ** 2)):.3f}, {np.abs(e).max():.3f}" + "".join(f" ({n})" for n in tc.notes))


def slice_contrast(model, mesh, values):
    """Largest contrast 1 km below sea level, the median of that slice and the slice."""
    from potensoft.model3d.model import Model3D
    from potensoft.model3d.project import depth_slices
    m = Model3D.new(mesh) if model is None else model
    m.props["grav"].values = values
    sl = depth_slices(m, "grav", [-1000.0])[0]
    return float(np.nanmax(sl.z)), float(np.nanmedian(sl.z)), sl


def field_sensitivity(p3, s3, flagged):
    """The 3D field model under other choices: what stays is the contrast above the median of a slice."""
    import copy
    from potensoft.model2d.inversion import invert
    from potensoft.model3d.mesh import build_mesh3d
    from potensoft.model3d.model import Model3D, station_coords
    sv, mesh = p3.survey, p3.model.mesh

    def go(name, survey=sv, m=mesh, **kw):
        r = invert(survey, Model3D.new(m), dataclasses.replace(s3, **kw))
        top, med, _ = slice_contrast(None, m, r.model)
        w = np.abs(r.model) * np.asarray(m.volumes).ravel() * np.tile(np.asarray(m.core_mask()).ravel(), m.nl)
        depth = np.sum(w * np.asarray(m.depth_below_surface()).ravel()) / w.sum() / 1000
        report("4, S5", f"3D field model, {name}: data; rms misfit (mGal); constant shift (mGal); largest contrast 1 km below "
                        f"sea level; the same above the median of the slice (g/cm3); centroid (km below the surface)",
               f"{r.stats['n']}; {r.stats['rms']:.2f}; {r.dc:.1f}; {top:.2f}; {top - med:.2f}; {depth:.1f}")
    go("as in the paper (beta = 2)")
    go("depth weighting beta = 1", depth_beta=1.0)
    go("depth weighting beta = 3", depth_beta=3.0)
    for dc in (-80.0, -30.0):
        q = copy.deepcopy(sv)
        q.obs.dc_grav = dc
        go(f"constant shift fixed at {dc:g} mGal", survey=q, dc="fixed")
    go("target misfit 0.25 mGal", uncertainty=0.25)
    go("target misfit 0.75 mGal", uncertainty=0.75)
    q = copy.deepcopy(sv)
    q.grav_weight = (~flagged).astype(float)
    go("stations with a quality flag left out", survey=q)
    st = copy.deepcopy(mesh.settings)
    st.cell_x = st.cell_y = 500.0
    go("cells of 500 m instead of 1000 m", m=build_mesh3d(sv, st))
    st = copy.deepcopy(mesh.settings)
    st.tops_below_stations = False
    lifted = build_mesh3d(sv, st)
    up = -station_coords(sv, "grav", lifted)[2] - sv.sensor_elevation("grav")
    go(f"column tops at the cell centres ({int((up > 2e-3).sum())} sensors lifted, at most {up.max():.0f} m)", m=lifted)
    up = -station_coords(sv, "grav", mesh)[2] - sv.sensor_elevation("grav")
    report("3.4", "mesh of the paper: largest upward shift of a sensor (m); columns lowered to a station",
           f"{up.max():.3f}; {int((mesh.surface < lifted.surface - 1e-9).sum())} of {mesh.ncol}")


def eskisehir_numbers(folder, out, dem=None):
    import pandas as pd
    from potensoft.gravred.tide import tide_correction
    from potensoft.model2d.inversion import invert, methods_paragraph as methods_2d
    from potensoft.model2d.project import Project2D, section_grid
    from potensoft.model3d.project import Project3D, methods_paragraph as methods_3d
    xl = os.path.join(folder, "Eskisehir_gravity_reduced.xlsx")
    st = pd.read_excel(xl, "Anomalies")
    rd = pd.read_excel(xl, "Readings")
    pts = st.set_index("Point")
    ok = rd["Site used"].isin(pts.index) & rd["TIDE (mGal)"].notna() & rd["Time (UTC)"].notna()
    r = rd[ok]
    lat = pts.loc[r["Site used"], "Latitude"].to_numpy(float)
    lon = pts.loc[r["Site used"], "Longitude"].to_numpy(float)
    hh = pts.loc[r["Site used"], "H orthometric (m)"].to_numpy(float)
    tc = np.asarray(tide_correction(pd.to_datetime(r["Time (UTC)"]).to_numpy().astype("datetime64[ms]"), lat, lon, hh))
    cg5 = r["TIDE (mGal)"].to_numpy(float)
    dif = 1000 * (tc - cg5)
    report("3.2", f"Longman tide against the CG-5 TIDE column, {len(r)} readings",
           f"rms {np.sqrt(np.mean(dif ** 2)):.1f} microGal, largest {np.abs(dif).max():.1f} microGal, "
           f"correlation {np.corrcoef(tc, cg5)[0, 1]:.4f}, CG-5 range {1000 * cg5.min():.0f} to {1000 * cg5.max():.0f} microGal")
    reduce_from_readings(st, rd, dem)
    s_ = st[st["Type (B/S)"] == "S"]
    cba = s_["Complete Bouguer anomaly (mGal)"]
    report("3.4", "stations and bases; readings; complete Bouguer anomaly range (mGal)",
           f"{len(s_)} stations, {int((st['Type (B/S)'] == 'B').sum())} bases; {len(rd)} readings; "
           f"{cba.min():.1f} to {cba.max():.1f}")
    dr = pd.read_excel(xl, "Drift")
    day = dr[dr["Drift rate (mGal/h)"].notna()]
    report("3.4", "base network", f"{dr['Field day'].dropna().iloc[-1]}; drift {day['Drift rate (mGal/h)'].min():.3f} to "
                                  f"{day['Drift rate (mGal/h)'].max():.3f} mGal/h; largest residual {day['max |residual| (microGal)'].max():.1f} microGal")
    tc_, pub = s_["Terrain correction (mGal)"], s_["Published grid at station (applsci-2142081)"]
    k1, k0 = np.polyfit(tc_, pub - s_["Complete Bouguer anomaly (mGal)"], 1)
    res = pub - s_["Complete Bouguer anomaly (mGal)"] - k0 - k1 * tc_
    off = pub - s_["Complete Bouguer anomaly (mGal)"]
    report("3.4", "published map minus complete Bouguer anomaly, a constant alone: residual standard deviation (mGal); with the "
                  "terrain term, mean residual of each line (mGal)", f"{(off - off.mean()).std(ddof=1):.2f}; " + ", ".join(
                      f"{k} {v:+.2f}" for k, v in res.groupby(s_["Point"].str.split("-").str[0]).mean().items()))
    flag = s_["QC flag"].fillna("")
    report("3.4", "stations with a quality flag", ", ".join(f"{k}: {v}" for k, v in flag[flag != ""].value_counts().items()))
    curv, hs = s_["Bullard B, cap minus plate (mGal)"], s_["H orthometric (m)"]
    report("3.4", "published map minus complete Bouguer anomaly (mGal)",
           f"{k0:.1f} {k1:+.2f} x terrain correction, residual standard deviation {res.std(ddof=2):.2f}; correlation of terrain "
           f"correction and height {np.corrcoef(tc_, hs)[0, 1]:.2f}, terrain correction and curvature term "
           f"{np.corrcoef(tc_, curv)[0, 1]:.2f}, curvature term and height {np.corrcoef(curv, hs)[0, 1]:.2f}")
    report("3.4", "terrain corrections (mGal); heights (m)",
           f"{s_['Terrain correction (mGal)'].min():.2f} to {s_['Terrain correction (mGal)'].max():.2f}; "
           f"{s_['H orthometric (m)'].min():.0f} to {s_['H orthometric (m)'].max():.0f}")
    p2 = Project2D.load(os.path.join(folder, "Eskisehir_L1-L5_2D.p2d"))
    ln = [x for x in p2.survey.lines if x.name == "L2"][0]
    lm = p2.model("L2")
    leg = [np.hypot(np.diff(x.x), np.diff(x.y)) for x in p2.survey.lines]
    report("3.4", "line lengths from station to station (km); median spacing (m)",
           f"{min(q.sum() for q in leg) / 1000:.0f} to {max(q.sum() for q in leg) / 1000:.0f}; "
           f"{min(np.median(q) for q in leg):.0f} to {max(np.median(q) for q in leg):.0f}")
    s2 = paper_settings(p2.inversion["grav"], PAPER_2D, "line L2")
    report("3.4", "2D Occam inversion of each line: rms misfit (mGal)", ", ".join(
        f"{x.name} {np.sqrt(np.mean((invert(x, p2.model(x.name), s2).calc - x.grav) ** 2)):.2f}" for x in p2.survey.lines))
    r2 = invert(ln, lm, s2)
    report("3.4", "line L2 Occam inversion: rms misfit (mGal)", f"{np.sqrt(np.mean((r2.calc - ln.grav) ** 2)):.2f}")
    report("3.4", "line L2 inversion, methods text", methods_2d(ln, lm, r2))
    p3 = Project3D.load(os.path.join(folder, "Eskisehir_L1-L5_3D.p3d"))
    s3 = paper_settings(p3.settings["grav"], PAPER_3D, "3D model")
    r3 = invert(p3.survey, p3.model, s3)
    report("3.4", "3D inversion, methods text", methods_3d(p3.survey, p3.model, r3))
    top, med3, sl = slice_contrast(p3.model, p3.model.mesh, r3.model)
    report("3.4", "3D model, 1 km below sea level: rms misfit (mGal); largest contrast, median of the slice, and largest "
                  "contrast above the median (g/cm3)",
           f"{np.sqrt(np.mean((r3.calc - p3.survey.grav) ** 2)):.2f}; {top:.2f}, {med3:.2f}, {top - med3:.2f}")
    field_sensitivity(p3, s3, s_.set_index("Point").loc[p3.survey.station, "QC flag"].notna().to_numpy())
    sec = section_grid(ln, lm, "grav")
    med2 = float(np.nanmedian(sec.z))
    report("3.4", "2D section of line L2: median contrast subtracted in Fig. 6d (g/cm3)", f"{med2:.2f}")

    style()
    e0, n0 = 290.0, 4400.0
    fig = plt.figure(figsize=(6.85, 6.6))
    gs = fig.add_gridspec(3, 2, width_ratios=[0.8, 1.2], height_ratios=[1, 1, 0.05], hspace=0.62, wspace=0.62)
    a, b, c, d = (fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]))
    cax = fig.add_subplot(gs[2, :])
    E = st["Easting UTM36N (m)"] / 1000 - e0
    Nn = st["Northing UTM36N (m)"] / 1000 - n0
    isb = st["Type (B/S)"] == "B"
    sc = a.scatter(E[~isb], Nn[~isb], c=cba, s=5, cmap="viridis", lw=0)
    a.scatter(E[isb], Nn[isb], marker="^", s=22, facecolor="white", edgecolor="#1a1a1a", lw=0.8, zorder=3)
    a.set_aspect("equal"); a.set_xlabel("Easting − 290 km (km)"); a.set_ylabel("Northing − 4400 km (km)")
    a.set_title("Bouguer anomaly")
    line_of = st["Point"].str.split("-").str[0]
    for k in sorted(line_of.unique()):
        q = line_of == k
        a.text(E[q][Nn[q].idxmax()], Nn[q].max() + 0.6, k, ha="center", va="bottom", fontsize=7)
    a.set_ylim(top=Nn.max() + 3.2)
    fig.colorbar(sc, ax=a, shrink=0.85, pad=0.04).set_label("mGal")
    sk = ln.s / 1000
    b.plot(sk, ln.grav, "o", ms=3, mfc="white", mec="#1a1a1a", mew=0.7, label="observed")
    b.plot(sk, r2.calc, color=C_NEW, lw=1.4, label="calculated")
    b.set_xlabel("Distance along L2 (km)"); b.set_ylabel("Bouguer anomaly (mGal)"); b.set_title("Line L2")
    b.legend(loc="lower left")
    lim = 0.25
    c.imshow(sl.z - med3, origin="lower", extent=(sl.xmin / 1000 - e0, sl.xmax / 1000 - e0, sl.ymin / 1000 - n0, sl.ymax / 1000 - n0),
             cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    c.scatter(E[~isb], Nn[~isb], s=0.8, color="#1a1a1a", lw=0)
    c.set_aspect("equal"); c.set_xlabel("Easting − 290 km (km)"); c.set_ylabel("Northing − 4400 km (km)")
    c.set_title("3D model, 1 km b.s.l.")
    im = d.imshow(sec.z - med2, origin="lower", extent=(sec.xmin / 1000, sec.xmax / 1000, sec.ymin / 1000, sec.ymax / 1000),
                  cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto", interpolation="nearest")
    d.set_xlabel("Distance along L2 (km)"); d.set_ylabel("Elevation a.s.l. (km)"); d.set_title("L2 density section")
    fig.colorbar(im, cax=cax, orientation="horizontal", extend="both").set_label("Density contrast above the median of the panel (g/cm³), panels c and d")
    for ax, s_ in zip((a, b, c, d), "abcd"):
        letter(ax, s_, -0.42 if s_ in "ac" else -0.2)
    fig.savefig(os.path.join(out, "fig6_eskisehir.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results")
    ap.add_argument("--eskisehir", default=None, help="folder with the Eskisehir survey files")
    ap.add_argument("--dem", default=None, help="with --eskisehir: compute the terrain correction too, from a folder of "
                    "SRTM tiles (N38E028.hgt.gz ... N41E032.hgt.gz), or 'download' to fetch them")
    ap.add_argument("--skip-times", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    section3(args.out)
    section4(args.out)
    inversion_tests(args.out)
    if args.eskisehir:
        eskisehir_numbers(args.eskisehir, args.out, args.dem)
    if not args.skip_times:
        run_times(args.eskisehir)
    with open(os.path.join(args.out, "paper_numbers.txt"), "w", encoding="utf-8") as f:
        for where, what, value in NUMBERS:
            f.write(f"[{where}] {what}: {value}\n")
    print("written to", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
