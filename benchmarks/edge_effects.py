"""Edge effect benchmark for derivative operators (reproduces docs/EDGE_EFFECTS.md).

Ground truth: seven right rectangular prisms (a deep regional body, a basin and
blocks crossing the window edges, a shallow body just outside the window, a long
rotated fault block).  Their gz and exact gzz (the first vertical derivative of
gz) are computed in closed form on a 40 x 30 km window, 0.25 km spacing.

Error measure: RMS of (estimate minus truth) in bands of distance to the data
boundary, divided by the RMS of the true derivative more than 20 cells inside.
The best fitting plane of the error is removed first, because the planar part
of a vertical derivative cannot be recovered from a finite window by any method.

Section E uses another truth, random sets of magnetised spheres, for the operators that divide by the
direction factor of the field (reduction to the pole and equator, component conversions, pseudo gravity).

Run:  python benchmarks/edge_effects.py
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from potensoft.core import legacy as LG                      # noqa: E402
from potensoft.core import synthetic as SY                   # noqa: E402
from potensoft.core import transforms as TR                  # noqa: E402
from potensoft.core.fft import DEFAULT_PADDING, DIRECTION_PADDING, PAD_METHODS, Padding          # noqa: E402
from potensoft.core.grid import Grid                         # noqa: E402
from potensoft.core.gridops import data_boundary_distance    # noqa: E402
from potensoft.core.prism import Prism, prism_fields         # noqa: E402
from potensoft.core.transforms import derivative_z           # noqa: E402

D = 0.25
X = np.arange(0.0, 40.0 + 1e-9, D)
Y = np.arange(0.0, 30.0 + 1e-9, D)
PRISMS = [
    Prism(east=55, north=-15, size_east=70, size_north=70, top=12, bottom=30, density=0.15),
    Prism(east=4, north=16, size_east=16, size_north=14, top=0.2, bottom=2.5, density=-0.35),
    Prism(east=24, north=30, size_east=8, size_north=10, top=0.5, bottom=3.0, density=0.25),
    Prism(east=41, north=10, size_east=6, size_north=7, top=0.4, bottom=2.0, density=0.3),
    Prism(east=18, north=-1.2, size_east=3, size_north=1.5, top=0.3, bottom=1.0, density=0.4),
    Prism(east=26, north=15, size_east=5, size_north=4, top=0.6, bottom=2.5, density=0.3),
    Prism(east=20, north=12, size_east=3, size_north=60, top=0.8, bottom=4.0, density=0.2, rotation=55),
]
BANDS = ("0-2", "3-8", "9-20", ">20")


def survey_mask(shape):
    ny, nx = shape
    iy, ix = np.mgrid[0:ny, 0:nx]
    valid = ~((ix / nx + iy / ny) > 1.55)
    valid &= ~((ix < nx * 0.18) & (np.abs(iy - ny * 0.35) < ny * 0.12))
    valid &= ~(((ix - nx * 0.62) ** 2 + (iy - ny * 0.12) ** 2) < (nx * 0.06) ** 2)
    return valid


def fields(x, y):
    E, N = np.meshgrid(x, y)
    f = prism_fields(E, N, 0.0, PRISMS, components=("gz", "gzz"))
    return f["gz"], f["gzz"] * 0.1         # Eotvos -> mGal/km


def scores(est, ref, valid):
    e = est - ref
    ny, nx = e.shape
    iy, ix = np.mgrid[0:ny, 0:nx]
    m = valid & np.isfinite(e)
    A = np.c_[np.ones(m.sum()), ix[m], iy[m]]
    c = np.linalg.lstsq(A, e[m], rcond=None)[0]
    e = e - (c[0] + c[1] * ix + c[2] * iy)
    d = data_boundary_distance(valid)
    sel = [valid & (d <= 2), valid & (d > 2) & (d <= 8), valid & (d > 8) & (d <= 20), valid & (d > 20)]
    scale = ref[sel[3]].std()
    return [np.sqrt(np.mean(e[s] ** 2)) / scale for s in sel] + [np.abs(e[valid]).max() / scale]


def line(name, s):
    return f"| {name:50s} | " + " | ".join(f"{v:6.3f}" for v in s) + " |"


def header():
    return (f"| {'method':50s} | " + " | ".join(f"{b:>6s}" for b in BANDS + ("max",)) + " |\n"
            "|" + "-" * 52 + "|" + "|".join(["-------:"] * 5) + "|")


# ------------------------------------------------------------------------------------------------ section E
SURVEY_KINDS = (("inside", 0.6, 0.0), ("inside, 2 % noise", 0.6, 0.02), ("crossing the edges", 1.4, 0.0),
                ("crossing the edges, 2 % noise", 1.4, 0.02))


def random_magnetic_surveys(reach, count=24, seed=7, half=5000.0):
    """``count`` sets of 5 to 12 spheres, 0.5 to 3 km deep, of both signs, with centres within ``reach`` times the
    half width of the grid, each with a declination between -90 and 90 degrees."""
    r = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        src = []
        for _ in range(r.integers(5, 13)):
            e, n = r.uniform(-reach * half, reach * half, 2)
            z = np.exp(r.uniform(np.log(500), np.log(3000)))
            src.append((e, n, z, 0.3 * z * r.uniform(0.6, 1), r.choice([-1, 1]) * r.uniform(0.3, 1)))
        out.append((src, r.uniform(-90, 90)))
    return out


def direction_operator_errors(inc, reach, noise, plane=0.0, detrend=False, paddings=(DIRECTION_PADDING,),
                              operators=("RTP",), original=False):
    """Median RMS error (%) over the random surveys on a 100 x 100 grid of 100 m, both means removed: one row per
    operator, one column per padding.  ``noise`` is in standard deviations of the anomaly, ``plane`` the peak to
    peak height of an added regional plane in the same unit; ``original`` adds a first column with the port of
    Potensoft's own reduction to the pole."""
    x = (np.arange(100) - 49.5) * 100.0
    E, N = np.meshgrid(x, x)

    def field(src, i, d):
        return sum(SY.sphere_tmi(E, N, a, b, z, r, m, i, d) for a, b, z, r, m in src)

    def rel(a, b):
        a, b = a - a.mean(), b - b.mean()
        return 100 * np.sqrt(np.mean((a - b) ** 2) / np.mean(b ** 2))
    rows = {op: [] for op in operators}
    for k, (src, dec) in enumerate(random_magnetic_surveys(reach)):
        rng = np.random.default_rng(k)
        tmi = field(src, inc, dec)
        az = rng.uniform(0, 2 * np.pi)
        tilt = np.cos(az) * E + np.sin(az) * N
        z = tmi + rng.normal(0, 1, tmi.shape) * noise * tmi.std() + tilt / np.ptp(tilt) * plane * tmi.std()
        g = Grid(z, x[0], x[-1], x[0], x[-1])
        for op in operators:
            if op == "RTP":
                truth, run = field(src, 90, 0), lambda p: TR.reduction_to_pole(g, inc, dec, detrend=detrend, padding=p)
            elif op == "RTE":
                truth, run = field(src, 0, dec), lambda p: TR.reduction_to_equator(g, inc, dec, detrend=detrend, padding=p)
            elif op == "T to Z":        # total field anomaly of the same spheres and their vertical field
                truth = sum(SY.dipole_field(E, N, a, b, h, 4 / 3 * np.pi * r ** 3 * m, inc, dec)[2]
                            for a, b, h, r, m in src)
                run = lambda p: TR.component_transform(g, "T", "Z", inc, dec, detrend=detrend, padding=p)
            elif op == "Pseudo gravity":
                truth = sum(SY.sphere_gravity(E, N, a, b, h, r, m * 0.3) for a, b, h, r, m in src)
                run = lambda p: TR.pseudo_gravity(g, inc, dec, 0.3, 0.001, detrend=detrend, padding=p)
            row = [rel(LG.rtp(z, inc, dec, 100.0, 100.0, "potensoft"), truth)] if original else []
            rows[op].append(row + [rel(run(p).z, truth) for p in paddings])
    return {op: np.median(v, axis=0) for op, v in rows.items()}


def section_e():
    print("\nE. Operators that divide by a direction factor: median error (%) over 24 random surveys, I = 56 deg\n")
    opts = [("50 %, plain slopes", DEFAULT_PADDING)] + [
        (f"{100 * f:.0f} %, {'smoothed' if s else 'plain'} slopes", Padding(fraction=f, slope_smoothing=s))
        for f, s in ((0.25, 0.0), (0.15, 4.0), (0.25, 4.0), (0.5, 4.0))]
    print("| operator | sources | " + " | ".join(o[0] for o in opts) + " |")
    print("|---|---|" + "---:|" * len(opts))
    for name, reach, noise in SURVEY_KINDS:
        res = direction_operator_errors(56, reach, noise, paddings=[o[1] for o in opts],
                                        operators=("RTP", "RTE", "T to Z", "Pseudo gravity"))
        for op, v in res.items():
            print(f"| {op} | {name} | " + " | ".join(f"{q:.1f}" for q in v) + " |")
    print("\nReduction to the pole with the default margin against the port of Potensoft 1.0\n")
    print("| sources | program | " + " | ".join(f"I = {i}°" for i in (20, 30, 45, 56, 70)) + " |")
    print("|---|---|" + "---:|" * 5)
    for name, reach, noise in SURVEY_KINDS:
        t = np.array([direction_operator_errors(i, reach, noise, original=True)["RTP"] for i in (20, 30, 45, 56, 70)])
        for j, prog in enumerate(("Potensoft 1.0", "PotensoftPy")):
            print(f"| {name} | {prog} | " + " | ".join(f"{q:.1f}" for q in t[:, j]) + " |")
    print("\nPlane removal (sources inside, I = 56 deg)\n")
    planes = (0.0, 0.5, 1.0, 2.0, 5.0)
    print("| regional plane, peak to peak in standard deviations of the anomaly | " +
          " | ".join(f"{p:g}" for p in planes) + " |")
    print("|---|" + "---:|" * len(planes))
    for on in (False, True):
        v = [direction_operator_errors(56, 0.6, 0.0, plane=p, detrend=on)["RTP"][0] for p in planes]
        print(f"| plane removal {'on' if on else 'off'} | " + " | ".join(f"{q:.1f}" for q in v) + " |")


def main():
    t0 = time.time()
    gz, dz = fields(X, Y)
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.03, gz.shape)
    full = np.ones(gz.shape, bool)
    irregular = survey_mask(gz.shape)

    print("\nA. Rectangular grid, padding methods (first vertical derivative)\n")
    for sigma in (0.0, 0.03):
        g = Grid(gz + (noise if sigma else 0), X[0], X[-1], Y[0], Y[-1])
        print(f"noise {sigma} mGal\n")
        print(header())
        for m in PAD_METHODS:
            print(line(m, scores(derivative_z(g, 1, padding=Padding(m)).z, dz, full)))
        print(line("cubic + first order detrend", scores(derivative_z(g, 1, detrend=True).z, dz, full)))
        print()

    print("B. Irregular survey outline, blank filling (cubic padding)\n")
    for sigma in (0.0, 0.03):
        g = Grid(np.where(irregular, gz + (noise if sigma else 0), np.nan), X[0], X[-1], Y[0], Y[-1])
        print(f"noise {sigma} mGal\n")
        print(header())
        for fill in ("nearest", "polyharmonic"):
            est = derivative_z(g, 1, padding=Padding(blank_fill=fill)).z
            print(line(f"blank fill {fill}", scores(est, dz, irregular)))
        print()

    print("C. Measured data beyond the edge (10 km buffer, cropped after the derivative)\n")
    B = 40
    xb = np.arange(X[0] - B * D, X[-1] + B * D + 1e-9, D)
    yb = np.arange(Y[0] - B * D, Y[-1] + B * D + 1e-9, D)
    gb, _ = fields(xb, yb)
    ny, nx = gz.shape
    inside = np.zeros(gb.shape, bool)
    inside[B:B + ny, B:B + nx] = True
    dist, (iy, ix) = ndimage.distance_transform_edt(~inside, return_indices=True)
    data = gz + noise
    print(header())
    print(line("no buffer (cubic padding)", scores(derivative_z(Grid(data, X[0], X[-1], Y[0], Y[-1]), 1).z, dz, full)))
    for res_km, err, label in ((0.0, 0.0, "buffer of equal quality"),
                               (1.0, 0.5, "buffer 1 km resolution, 0.5 mGal error"),
                               (2.0, 1.0, "buffer 2 km resolution, 1 mGal error"),
                               (4.0, 2.0, "buffer 4 km resolution, 2 mGal error")):
        if res_km:
            other = ndimage.gaussian_filter(gb, res_km / D)
            ce = ndimage.gaussian_filter(rng.normal(0, 1, gb.shape), 3.0 / D)
            other = other + err * ce / ce.std() + 3.0          # resolution loss, correlated error, datum bias
        else:
            other = gb + rng.normal(0, 0.03, gb.shape)
        full_b = np.zeros(gb.shape)
        full_b[inside] = data.ravel()
        mis = (full_b - other)[iy, ix]                         # stitch: decay the seam misfit over 2 km
        merged = np.where(inside, full_b, other + mis * np.exp(-dist * D / 2.0))
        est = derivative_z(Grid(merged, xb[0], xb[-1], yb[0], yb[-1]), 1).z[B:B + ny, B:B + nx]
        print(line(label + (", stitched" if res_km else ""), scores(est, dz, full)))

    print("\nD. Error by distance to the boundary / interior error, irregular outline\n")
    E, N = np.meshgrid(X, Y)
    h = 1e-3

    def gzz(height):
        return prism_fields(E, N, height, PRISMS, components=("gzz",))["gzz"] * 0.1
    dz2 = (gzz(-h) - gzz(h)) / (2 * h)            # second vertical derivative, z down
    dist = data_boundary_distance(irregular)
    iy, ix = np.mgrid[0:gz.shape[0], 0:gz.shape[1]]
    for order, truth in ((1, dz), (2, dz2)):
        for sigma in (0.0, 0.03):
            g = Grid(np.where(irregular, gz + (noise if sigma else 0), np.nan), X[0], X[-1], Y[0], Y[-1])
            e = derivative_z(g, order).z - truth
            m = irregular
            c = np.linalg.lstsq(np.c_[np.ones(m.sum()), ix[m], iy[m]], e[m], rcond=None)[0]
            e = e - (c[0] + c[1] * ix + c[2] * iy)
            inner = np.sqrt(np.mean(e[m & (dist > 20)] ** 2))
            ratio = [np.sqrt(np.mean(e[m & (dist == k)] ** 2)) / inner for k in range(8)]
            rel = inner / truth[m & (dist > 20)].std()
            print(f"dz order {order}, noise {sigma}: interior error {100 * rel:.1f} % of signal; by cell 0..7: "
                  + " ".join(f"{r:.1f}" for r in ratio))
    section_e()
    print(f"\n({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
