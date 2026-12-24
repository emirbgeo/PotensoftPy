"""Raw gravity to complete Bouguer anomaly: every step against an independent reference."""
import datetime as dt
import functools
import gzip
import http.server
import math
import os
import threading

import numpy as np
import pytest
from scipy import integrate

from potensoft.gravred import anomalies as AN
from potensoft.gravred import dem as D
from potensoft.gravred import geodesy as G
from potensoft.gravred import terrain as T
from potensoft.gravred.fielddata import read_cg5, read_field_data, read_table
from potensoft.gravred.reduction import (assign_sites, build_occupations, classic_drift, detect_bases,
                                          network_adjustment, reduce_field_data)
from potensoft.gravred.tide import tide_correction

MG = G.MGAL


# ------------------------------------------------------------------------------- tide
# Scintrex CG-5 firmware tide (TIDE column) for a survey at 9.7 N, 1.6 E, GMT difference 0, from the
# public domain GSadjust test data (USGS). Longman (1959) must reproduce it to the printed 0.001 mGal.
CG5_TIDE = [("2013-09-15T05:57:01", 0.054), ("2013-09-15T06:08:01", 0.063), ("2013-09-15T05:59:13", 0.056),
            ("2013-09-15T06:04:43", 0.060)]


def test_longman_reproduces_cg5_firmware():
    t = np.array([np.datetime64(a) for a, _ in CG5_TIDE])
    ref = np.array([b for _, b in CG5_TIDE])
    got = tide_correction(t, 9.7, 1.6)
    assert np.abs(got - ref).max() <= 0.0011


def test_tide_amplitude_is_physical():
    t = np.arange(np.datetime64("2024-03-01T00:00"), np.datetime64("2024-03-31T00:00"), np.timedelta64(10, "m"))
    tide = tide_correction(t, 40.0, 30.0)
    assert 0.15 < np.ptp(tide) < 0.35          # mGal, mid latitude, one month


# ---------------------------------------------------------------------------- geodesy
def test_normal_gravity_grs80():
    g = G.normal_gravity([0.0, 90.0])
    assert g[0] == pytest.approx(978032.67715, abs=1e-6)
    assert g[1] == pytest.approx(983218.63685, abs=1e-6)


def test_height_correction_gradient():
    assert -G.height_correction(45.0, 1.0) == pytest.approx(0.3086, abs=2e-4)


def test_transverse_mercator_against_meridian_arc_and_round_trip():
    f = lambda p: G.A * (1 - G.E2) / (1 - G.E2 * math.sin(p) ** 2) ** 1.5
    arc = integrate.quad(f, 0, math.radians(40.0), epsabs=1e-9)[0]
    e, n = G.tm_forward(27.0, 40.0, 27.0, k0=1.0, false_e=0.0)
    assert n == pytest.approx(arc, abs=1e-3) and e == pytest.approx(0.0, abs=1e-6)
    rng = np.random.default_rng(1)
    lon, lat = rng.uniform(24, 30, 200), rng.uniform(36, 42, 200)
    x, y = G.CRS.utm(35).from_geographic(lon, lat)
    lo2, la2 = G.CRS.utm(35).to_geographic(x, y)
    assert np.abs(lo2 - lon).max() < 1e-8 and np.abs(la2 - lat).max() < 1e-8


# ------------------------------------------------------------------------ plate and cap
def test_spherical_cap_flat_limit_is_a_disk():
    S = G.HAYFORD_RADIUS
    for h in (100.0, 1500.0):
        flat = T.spherical_cap(h, 2.67, radius=S, R=G.R_MEAN * 1e5)[0]
        disk = 2 * np.pi * G.G_NEWTON * 2670 * (h + S - math.hypot(S, h)) * MG
        assert flat == pytest.approx(disk, rel=1e-5)


def test_spherical_cap_regression_against_brute_force_integration():
    # values from a two dimensional numerical integration of the cap (see docs/GRAVITY_REDUCTION.md)
    assert T.spherical_cap(1000.0, 2.67)[0] == pytest.approx(113.080455, abs=2e-6)
    assert T.spherical_cap(100.0, 2.67)[0] == pytest.approx(11.339853, abs=2e-6)
    assert T.spherical_cap(-200.0, 2.67)[0] == pytest.approx(-22.087991, abs=2e-6)


# ---------------------------------------------------------------------------- kernels
def test_prism_kernel_matches_harmonica():
    hm = pytest.importorskip("harmonica")
    rng = np.random.default_rng(0)
    for _ in range(100):
        x1, y1 = rng.uniform(-200, 200, 2)
        x2, y2 = x1 + rng.uniform(5, 40), y1 + rng.uniform(5, 40)
        z1 = rng.uniform(-150, 150)
        z2 = z1 + rng.uniform(1, 80)
        if x1 < 0 < x2 and y1 < 0 < y2 and z1 < 0 < z2:
            continue
        mine = T.prism_gz(*[np.array([v], float) for v in (x1, x2, y1, y2, z1, z2)])[0] * G.G_NEWTON * 2670 * MG
        ref = hm.prism_gravity((0, 0, 0), (x1, x2, y1, y2, z1, z2), 2670, field="g_z")
        assert mine == pytest.approx(ref, abs=1e-12)


def test_prism_kernel_station_on_a_face():
    below = T.prism_gz(*[np.array([v], float) for v in (-10, 10, -10, 10, -5, 0)])[0]
    above = T.prism_gz(*[np.array([v], float) for v in (-10, 10, -10, 10, 0, 5)])[0]
    assert below > 0 and above == pytest.approx(-below)


def test_spherical_column_closed_form_matches_quadrature():
    R, hs = G.R_MEAN, 300.0
    for s_km, ht in ((3, 800.0), (60, 1500.0), (160, 20.0)):
        psi = s_km * 1000 / R
        rs = R + hs
        f = lambda r: (rs - r * math.cos(psi)) / (rs * rs + r * r - 2 * rs * r * math.cos(psi)) ** 1.5
        q = integrate.quad(f, R + hs, R + ht, epsrel=1e-12)[0]
        got = T.column_gz_spherical(np.array([psi]), np.array([1.0]), hs, np.array([ht]), np.array([hs]), R)[0]
        got /= ((R + 0.5 * (hs + ht)) / R) ** 2
        assert got == pytest.approx(q, rel=1e-6)


# ------------------------------------------------------------------- terrain correction
def _grid_around(lon0, lat0, half=0.05, step=1.0):
    d = step / 3600.0
    lon = np.arange(lon0 - half, lon0 + half + d / 2, d)
    lat = np.arange(lat0 - half * 0.8, lat0 + half * 0.8 + d / 2, d)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    p1, p2 = math.radians(lat0), np.radians(LA)
    a = np.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(np.radians(LO - lon0) / 2) ** 2
    return lon, lat, LO, LA, G.R_MEAN * 2 * np.arcsin(np.sqrt(a))


def test_terrain_correction_of_a_raised_ring_flat_earth():
    lon0, lat0, h0 = 29.0, 40.0, 300.0
    lon, lat, LO, LA, s = _grid_around(lon0, lat0)
    r1, r2, dh = 300.0, 1500.0, 100.0
    z = np.full(s.shape, h0)
    z[(s >= r1) & (s < r2)] += dh
    st = T.TerrainSettings(radius=3500.0, curvature=False, adjust_radius=0.0)
    tc = T.terrain_correction([lon0], [lat0], [h0], [T.Zone(T.GeoGrid(lon, lat, z), 0, 3500.0, 250.0)], st).tc[0]
    ring = 2 * np.pi * G.G_NEWTON * 2670 * ((r2 - r1) + math.hypot(r1, dh) - math.hypot(r2, dh)) * MG
    assert tc == pytest.approx(ring, rel=0.01)          # the digital ring has staircase edges
    st.density = 2.0
    tc2 = T.terrain_correction([lon0], [lat0], [h0], [T.Zone(T.GeoGrid(lon, lat, z), 0, 3500.0, 250.0)], st).tc[0]
    assert tc2 == pytest.approx(tc * 2.0 / 2.67, rel=1e-12)


def test_terrain_correction_matches_exact_prisms_on_rough_terrain():
    lon0, lat0 = 29.0, 40.0
    lon, lat, LO, LA, s = _grid_around(lon0, lat0)
    rng = np.random.default_rng(3)
    z = (300 + 150 * np.sin(LO * 300) * np.cos(LA * 250)
         + 400 * np.exp(-((LO - lon0 - 0.01) ** 2 + (LA - lat0) ** 2) / 0.0002) + rng.normal(0, 5, s.shape))
    g = T.GeoGrid(lon, lat, z)
    hs = float(g.sample(lon0, lat0))
    st = T.TerrainSettings(radius=3500.0, curvature=False, adjust_radius=0.0)
    tc = T.terrain_correction([lon0], [lat0], [hs], [T.Zone(g, 0, 3500.0, 250.0)], st).tc[0]
    Mr, Nr = G.radii_of_curvature(lat0)
    sel = s < 3500.0
    x = np.radians(LO[sel] - lon0) * Nr * math.cos(math.radians(lat0))
    y = np.radians(LA[sel] - lat0) * Mr
    hx = 0.5 * math.radians(1 / 3600) * Nr * math.cos(math.radians(lat0))
    hy = 0.5 * math.radians(1 / 3600) * Mr
    dh = z[sel] - hs
    ref = -np.sum(T.prism_gz(x - hx, x + hx, y - hy, y + hy, np.minimum(0, dh), np.maximum(0, dh))
                  * np.sign(dh)) * G.G_NEWTON * 2670 * MG
    assert tc == pytest.approx(ref, abs=0.01)
    assert tc > 1.0


def test_flat_terrain_at_station_height_has_no_correction():
    lon, lat, LO, LA, s = _grid_around(29.0, 40.0, half=0.02, step=3.0)
    st = T.TerrainSettings(radius=1500.0, curvature=True)
    tc = T.terrain_correction([29.0], [40.0], [250.0], [T.Zone(T.GeoGrid(lon, lat, np.full(s.shape, 250.0)),
                                                                0, 1500.0, 200.0)], st).tc[0]
    assert abs(tc) < 1e-9


def test_dem_adjustment_removes_a_datum_mismatch_at_the_station():
    lon, lat, LO, LA, s = _grid_around(29.0, 40.0, half=0.02)
    z = np.full(s.shape, 250.0)
    st = T.TerrainSettings(radius=1500.0, curvature=False, adjust_radius=0.0)
    zone = [T.Zone(T.GeoGrid(lon, lat, z), 0, 1500.0, 200.0)]
    raw = T.terrain_correction([29.0], [40.0], [253.0], zone, st).tc[0]     # station 3 m above the DEM
    st.adjust_radius = 100.0
    adj = T.terrain_correction([29.0], [40.0], [253.0], zone, st).tc[0]
    assert raw > 0.01 and adj < raw / 3


# ------------------------------------------------------------------------- field data
CG5_TEXT = """/\tCG-5 SURVEY
/\tSurvey name:   \ttest
/\tInstrument S/N:\t9999
/\tLONG:        \t30.5000000 E
/\tLAT:         \t39.8000000 N
/\tGMT DIFF.:   \t0.0
/\tTide Correction:    YES
Line\t   0.000S
/------LINE-----STATION-----ALT.------GRAV.---SD.--TILTX--TILTY-TEMP---TIDE---DUR-REJ-----TIME----DEC.TIME+DATE--TERRAIN---DATE
 1.0000000   1.0000000    0.0000   3000.000 0.007    0.2    1.7 -2.33 0.054  60   6 06:00:00     41500.24753    0.0000  2024/05/10
 1.0000000   1.0000000    0.0000   3000.002 0.007    0.2    1.7 -2.33 0.054  60   6 06:01:00     41500.24753    0.0000  2024/05/10
 1.0000000   2.0000000    0.0000   3005.000 0.007    0.2    1.7 -2.33 0.054  60   6 08:00:00     41500.24753    0.0000  2024/05/10
 1.0000000   1.0000000    0.0000   3000.101 0.007    0.2    1.7 -2.33 0.054  60   6 10:00:00     41500.24753    0.0000  2024/05/10
"""


def test_cg5_dump_reader(tmp_path):
    p = tmp_path / "dump.txt"
    p.write_text(CG5_TEXT)
    fd = read_field_data(str(p))
    assert len(fd) == 4 and fd.meta["tide_applied"] is True
    assert fd.meta["lat"] == 39.8 and fd.meta["lon"] == 30.5
    assert list(fd.station) == ["1", "1", "2", "1"]
    res = reduce_field_data(fd, {"1": 980000.0}, bases=["1"])
    occ = res.occ
    assert len(occ) == 3 and occ.count[0] == 2
    # drift: base from 3000.001 (06:00:30) to 3000.101 (10:00) -> station at 08:00 gets offset interpolation
    off = np.interp(8.0, [6.0 + 30 / 3600, 10.0], [980000.0 - 3000.001, 980000.0 - 3000.101])
    assert res.g[1] == pytest.approx(3005.0 + off, abs=1e-9)


def _synthetic_survey(drift_per_hour=0.01, tare=0.0):
    """Two bases (B1 known, B2 tied), stations, one repeat; returns rows and the true values."""
    rng = np.random.default_rng(5)
    true = {"BAZ-1": 980100.000, "BAZ-2": 980012.345}
    names = []
    rows = []
    t0 = dt.datetime(2024, 5, 10, 6, 0)
    seq_day1 = ["BAZ-1-1", "A1", "A2", "A3", "BAZ-1-2", "BAZ-2-1", "BAZ-1-3", "BAZ-2-2"]
    seq_day2 = ["BAZ-2-3", "A4", "A5", "A1-2", "BAZ-2-4"]
    for k in range(1, 6):
        true[f"A{k}"] = 980050.0 + 10 * rng.normal()
    coords = {"BAZ-1": (650000.0, 4450000.0, 120.0), "BAZ-2": (660000.0, 4455000.0, 300.0)}
    for k in range(1, 6):
        coords[f"A{k}"] = (650000.0 + 1000 * k, 4450500.0 + 300 * k, 150.0 + 20 * k)
    for day, seq, offset in ((0, seq_day1, 2000.0), (1, seq_day2, 2003.0)):
        t = t0 + dt.timedelta(days=day)
        for j, nm in enumerate(seq):
            site = nm.rsplit("-", 1)[0] if nm.startswith("BAZ") or nm.endswith("-2") and nm != "BAZ-2" else nm
            if nm.startswith("BAZ"):
                site = "-".join(nm.split("-")[:2])
            elif nm.endswith("-2"):
                site = nm[:-2]
            hours = j * 1.0
            reading = true[site] - 978000.0 + offset + drift_per_hour * hours + (tare if day == 1 and j >= 2 else 0.0)
            x, y, z = coords[site]
            rows.append([nm, reading, t + dt.timedelta(hours=hours), x, y, z])
    return rows, true


def _write_xlsx(path, rows, placeholder=True, temps=None):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["NORTHING", "EASTING", "ALT", "GRAV", "SD", "TIDE", "TIME", "DATE", "POINT",
               "LATITUDE", "LONGITUDE", "ELEVATION", "TEMP"])
    temps = temps or {}
    for k, (nm, r, t, x, y, z) in enumerate(rows):
        ws.append(["1.0000000N", "1.0000000E", 33.1, r, 0.01, 0.05, t.time(),
                   dt.datetime(t.year, t.month, t.day), nm, y, x, z, temps.get(nm, -3.4 + 0.05 * (k % 3))])
    wb.save(path)


def test_quality_check_finds_cold_sensor_and_rejection_repairs_the_day(tmp_path):
    """A base reading taken before the sensor reached its temperature (CG-5 TEMP far off) biases a
    whole day through the drift correction; the check flags it and rejecting it repairs the day."""
    from potensoft.gravred.reduction import quality_flags
    rows, true = _synthetic_survey(drift_per_hour=0.0)
    rows = [[nm, r + (0.9 if nm == "BAZ-2-3" else 0.0), t, x, y, z] for nm, r, t, x, y, z in rows]
    p = tmp_path / "survey.xlsx"
    _write_xlsx(p, rows, temps={"BAZ-2-3": -161.9})
    fd = read_table(str(p))
    assert "temp" in fd.extra
    qc = quality_flags(fd)
    assert [(fd.station[i], sev) for i, _, sev in qc] == [("BAZ-2-3", "reject")]
    bad = reduce_field_data(fd, {"BAZ-1": true["BAZ-1"]}, method="network")
    g_bad = {s["site"]: s["g"] for s in bad.sites}
    assert abs(g_bad["A4"] - true["A4"]) > 0.2
    good_fd = fd.subset(fd.station != "BAZ-2-3")
    assert len(good_fd) == len(fd) - 1 and len(good_fd.extra["temp"]) == len(good_fd)
    for method in ("classic", "network"):
        res = reduce_field_data(good_fd, {"BAZ-1": true["BAZ-1"]}, method=method)
        for s in res.sites:
            assert s["g"] == pytest.approx(true[s["site"]], abs=1e-6), (method, s["site"])
        if method == "network":
            assert any("only 1 base occupation" in n for n in res.notes)
            assert any(l.get("no_drift") for l in res.loops)


def test_excel_like_bursa_layout_columns_bases_and_tie(tmp_path):
    rows, true = _synthetic_survey(drift_per_hour=0.01)
    p = tmp_path / "survey.xlsx"
    _write_xlsx(p, rows)
    fd = read_table(str(p))
    cols = fd.meta["columns"]
    assert cols["station"] == "POINT" and cols["reading"] == "GRAV" and cols["z"] == "ELEVATION"
    assert cols["x"] == "LONGITUDE" and cols["y"] == "LATITUDE"       # placeholders skipped
    assert detect_bases(fd.station) == ["BAZ-1", "BAZ-2"]
    for method in ("classic", "network"):
        res = reduce_field_data(fd, {"BAZ-1": true["BAZ-1"]}, method=method)
        assert res.base_values["BAZ-2"] == pytest.approx(true["BAZ-2"], abs=1e-6)
        for s in res.sites:
            assert s["g"] == pytest.approx(true[s["site"]], abs=1e-6), (method, s["site"])
        a1 = [s for s in res.sites if s["site"] == "A1"][0]
        assert a1["n"] == 2 and "A1-2" in a1["names"]


def test_large_drift_is_flagged(tmp_path):
    rows, true = _synthetic_survey(drift_per_hour=0.2)
    p = tmp_path / "s.xlsx"
    _write_xlsx(p, rows)
    res = reduce_field_data(read_table(str(p)), {"BAZ-1": true["BAZ-1"]})
    assert any(l.get("warning") for l in res.loops)
    assert any("tare" in n for n in res.notes)


def test_repeat_far_away_is_not_merged(tmp_path):
    rows, true = _synthetic_survey()
    rows = [list(r) for r in rows]
    for r in rows:
        if r[0] == "A1-2":
            r[3] += 60.0                         # 60 m away: a different point
    p = tmp_path / "s.xlsx"
    _write_xlsx(p, rows)
    res = reduce_field_data(read_table(str(p)), {"BAZ-1": true["BAZ-1"]})
    assert "A1-2" in [s["site"] for s in res.sites]
    assert any("not a repeat" in n for n in res.notes)


# ---------------------------------------------------------------------------- anomalies
def test_free_air_anomaly_at_sea_level():
    inp = AN.AnomalyInput(np.array(["s"]), np.array([30.0]), np.array([40.0]), np.array([0.0]),
                          np.array([980300.0]))
    c = AN.compute_anomalies(inp, 2.67, "plate").columns
    assert c["free_air_anomaly"][0] == pytest.approx(980300.0 + 0.874 - G.normal_gravity(40.0), abs=1e-9)
    assert c["simple_bouguer_anomaly"][0] == pytest.approx(c["free_air_anomaly"][0])


def test_density_methods_recover_a_known_density():
    rng = np.random.default_rng(2)
    n = 300
    h = rng.uniform(100, 900, n)
    lat = np.full(n, 40.0)
    lon = np.full(n, 30.0)
    tc1 = rng.uniform(0.0, 1.0, n)
    rho = 2.38
    gamma = G.normal_gravity(lat) + G.height_correction(lat, h)
    cba = 5.0 + rng.normal(0, 0.3, n)                        # uncorrelated with height
    b1 = T.spherical_cap(h, 1.0)
    faa = cba + rho * (b1 - tc1)
    g = faa - G.atmospheric_correction(h) + gamma
    inp = AN.AnomalyInput(np.arange(n).astype(str), lon, lat, h, g, tc_rock_unit=tc1)
    assert AN.nettleton(inp).density == pytest.approx(rho, abs=0.03)
    p = AN.parasnis(inp)
    assert p.density == pytest.approx(rho, abs=0.03) and p.sigma < 0.02
    cba_final = AN.compute_anomalies(inp, rho, "cap").columns["complete_bouguer_anomaly"]
    assert np.std(cba_final - cba) < 1e-9


# ------------------------------------------------------------------------------- DEM
def _make_tiles(folder, lats=(40,), lons=(29, 30), n=1201, surf=None):
    os.makedirs(folder, exist_ok=True)
    surf = surf or (lambda lo, la: 200 + 600 * np.exp(-((lo - 29.6) ** 2 + (la - 40.15) ** 2) / 0.02))
    paths = []
    for la in lats:
        for lo in lons:
            ax = np.linspace(0, 1, n)
            LO, LA = np.meshgrid(lo + ax, la + ax)
            z = np.round(surf(LO, LA)).astype(">i2")[::-1]
            name = D.tile_name(la, lo)
            sub = os.path.join(folder, "skadi", name[:3])
            os.makedirs(sub, exist_ok=True)
            p = os.path.join(sub, name + ".hgt.gz")
            with gzip.open(p, "wb") as f:
                f.write(z.tobytes())
            paths.append(p)
    return paths, surf


def test_hgt_tiles_levels_are_seamless(tmp_path):
    paths, surf = _make_tiles(str(tmp_path))
    src = D.TileSource(paths)
    lev = D.build_levels(src, [29.55, 29.7], [40.1, 40.2], 2000, 20000, 60000)
    for g in (lev.fine, lev.medium, lev.coarse):
        LO, LA = np.meshgrid(g.lon, g.lat)
        inside = (LA >= 40.0) & (LA <= 40.999) & (LO >= 29.0) & (LO <= 30.999)
        assert np.isfinite(g.z[inside]).all()
        assert np.nanmax(np.abs(g.z[inside] - surf(LO[inside], LA[inside]))) < 2.0


def test_tile_download_and_cache(tmp_path):
    root = str(tmp_path / "server")
    _make_tiles(root)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=root)
    handler.log_message = lambda *a, **k: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    old = D.SKADI_URL
    try:
        D.SKADI_URL = f"http://127.0.0.1:{srv.server_address[1]}/skadi/{{ns}}/{{name}}.hgt.gz"
        cache = str(tmp_path / "cache")
        os.makedirs(cache)
        got = D.download_tiles(["N40E029", "N40E030", "N39E029"], folder=cache)
        assert len(got) == 2 and sorted(os.listdir(cache)) == ["N40E029.hgt.gz", "N40E030.hgt.gz"]
        g = D.read_hgt(got[0])
        assert g.z.shape == (1201, 1201) and g.lat[0] == 40.0
    finally:
        D.SKADI_URL = old
        srv.shutdown()


def test_geotiff_reader_geographic_and_utm(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    z = np.arange(12, dtype=np.float32).reshape(3, 4)
    p = tmp_path / "dem.tif"
    geokeys = [1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326]
    tifffile.imwrite(p, z, extratags=[(33550, "d", 3, (0.5, 0.25, 0.0), True),
                                      (33922, "d", 6, (0, 0, 0, 29.0, 41.0, 0), True),
                                      (34735, "H", len(geokeys), geokeys, True)])
    zz, x, y, crs = D.read_geotiff(str(p))
    assert crs.kind == "geographic"
    assert x[0] == pytest.approx(29.25) and y[-1] == pytest.approx(41.0 - 0.125)
    assert zz[-1, 0] == 0.0 and zz[0, 0] == 8.0          # flipped south to north
    p2 = tmp_path / "utm.tif"
    geokeys = [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32635]
    tifffile.imwrite(p2, z, extratags=[(33550, "d", 3, (30.0, 30.0, 0.0), True),
                                       (33922, "d", 6, (0, 0, 0, 650000.0, 4450000.0, 0), True),
                                       (34735, "H", len(geokeys), geokeys, True)])
    _, _, _, crs2 = D.read_geotiff(str(p2))
    assert crs2.kind == "utm" and crs2.zone == 35


def test_ggm_gdf_reader_and_band_limited_terrain_correction(tmp_path):
    from potensoft.gravred.ggm import ggm_terrain_correction, read_gdf, smoothing_sigma_m
    assert smoothing_sigma_m(2190) == pytest.approx(3.43e3, rel=0.01)
    lines = ["generating_institute gfz", "functional gravity_anomaly_bg", "unit mgal", "max_used_degree 2190",
             "  long  lat  gravity_anomaly_bg", "end_of_head ======"]
    for la in np.arange(40.0, 40.21, 0.05):
        for lo in np.arange(29.5, 29.71, 0.05):
            lines.append(f"{lo:.4f} {la:.4f} {10 + lo - la:.4f}")
    p = tmp_path / "eigen.gdf"
    p.write_text("\n".join(lines))
    gdf = read_gdf(str(p))
    assert gdf.value.shape == (5, 5) and gdf.functional == "gravity_anomaly_bg"
    lo = np.arange(28.5, 30.7, 30 / 3600)
    la = np.arange(39.6, 40.6, 30 / 3600)
    LO, LA = np.meshgrid(lo, la)
    z = 300 + 700 * np.exp(-((LO - 29.6) ** 2 + (LA - 40.1) ** 2) / 0.01)
    src = D.ArraySource(z, lo, la, G.CRS("geographic"), "synthetic")
    res = ggm_terrain_correction(gdf, src, n_max=2190, radius=30000.0)
    assert np.isfinite(res.tc).all() and (res.tc > 0).all()
    assert np.allclose(res.complete, gdf.value + res.bullard_b + res.tc)
    sharp = ggm_terrain_correction(gdf, src, n_max=0, radius=30000.0)
    assert np.nanmax(res.tc) < np.nanmax(sharp.tc)          # smoothing lowers the correction


def _write_turkish_xlsx(path, rows):
    import openpyxl
    wb = openpyxl.Workbook()
    wb.active.title = "Notlar"
    wb.active.append(["Bu sayfada not var"])
    ws = wb.create_sheet("Olcumler")
    ws.append(["Bursa gravite ölçümleri"])
    ws.append(["Alet: CG-5", None, "Operatör: E.B."])
    ws.append(["Tarih", "Saat", "Nokta No", "Doğu (m)", "Kuzey (m)", "Kot (m)", "Okuma (mGal)", "Açıklama"])
    for nm, r, t, x, y, z in rows:
        ws.append([t.strftime("%d.%m.%Y"), t.strftime("%H.%M.%S"), nm, x, y, z, r, "yol kenarı"])
    wb.save(path)


def test_table_with_title_rows_turkish_headers_and_second_sheet(tmp_path):
    """Headers are not always the same: title rows above the header, Turkish names with units,
    another column order, dotted times, and the data on the second sheet."""
    from potensoft.gravred.fielddata import detect_header_row, read_raw_rows, sheet_names
    rows, true = _synthetic_survey(drift_per_hour=0.0)
    p = tmp_path / "olcum.xlsx"
    _write_turkish_xlsx(p, rows)
    assert sheet_names(str(p)) == ["Notlar", "Olcumler"]
    assert detect_header_row(read_raw_rows(str(p), "Olcumler")) == 2
    fd = read_table(str(p))                      # the sheet with the table is found
    assert fd.meta["columns"]["reading"] == "Okuma (mGal)"
    fd = read_table(str(p), sheet="Olcumler")
    assert fd.meta["columns"] == {"date": "Tarih", "time": "Saat", "station": "Nokta No", "x": "Doğu (m)",
                                  "y": "Kuzey (m)", "z": "Kot (m)", "reading": "Okuma (mGal)"}
    assert len(fd) == len(rows)
    assert str(fd.time[0]) == rows[0][2].strftime("%Y-%m-%dT%H:%M:%S")
    res = reduce_field_data(fd, {"BAZ-1": true["BAZ-1"]}, method="network")
    for s in res.sites:
        assert s["g"] == pytest.approx(true[s["site"]], abs=1e-6)
    # explicit columns override the names
    fd2 = read_table(str(p), {"station": 2, "reading": 6, "date": 0, "time": 1}, sheet="Olcumler")
    assert np.allclose(fd2.reading, fd.reading) and not np.isfinite(fd2.x).any()


def test_check_heights_flags_a_survey_in_the_wrong_place():
    from potensoft.gravred.terrain import check_heights
    assert check_heights(0.4, 2.0) is None              # orthometric heights on SRTM
    assert check_heights(36.5, 3.0) is None             # ellipsoidal heights: geoid undulation
    assert "UTM zone" in check_heights(-778.7, 287.2)   # Bursa read in zone 36 (a real case)
    assert check_heights(-5.0, 45.0) is not None        # heights scattered by tens of metres
    assert check_heights(np.nan, np.nan) is not None


def test_height_checks_against_the_dem():
    from potensoft.gravred.terrain import height_outliers, height_type_hint
    # Bursa, heights declared above sea level but 38.5 m above SRTM with a 2.4 m spread: ellipsoidal
    assert "ellipsoidal" in height_type_hint(38.5, 2.4, "orthometric")
    assert height_type_hint(0.6, 2.4, "orthometric") is None
    assert height_type_hint(38.5, 2.4, "ellipsoidal") is None
    assert height_type_hint(38.5, 25.0, "orthometric") is None    # scattered: no clear offset
    rng = np.random.default_rng(1)
    diffs = 38.5 + rng.normal(0, 2.0, 300)
    diffs[[17, 140]] += [50.4, -31.8]                              # two typing errors (E42, E9)
    bad, dev = height_outliers(diffs, 38.5, 2.4)
    assert sorted(bad.tolist()) == [17, 140] and dev[17] > 45
