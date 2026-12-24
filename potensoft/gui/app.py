"""Application entry point."""
from __future__ import annotations

import os
import sys


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    if "--apply-update" in argv:          # the new version replacing the old one (no window)
        from ..update import apply_main
        return apply_main(argv)
    import matplotlib
    matplotlib.use("QtAgg")
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from .. import APP_NAME
    from .icons import icon
    from .main_window import MainWindow
    from .theme import PALETTES, stylesheet

    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName("PotensoftPy")
    from .widgets.windows import install_window_fitter
    install_window_fitter(app)
    win = MainWindow()
    app.setStyleSheet(stylesheet(win.theme))
    res = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources", "icon.png")
    app.setWindowIcon(QIcon(res) if os.path.exists(res) else icon("contour", PALETTES["light"]["accent"], 128))
    win.show()
    if "--selftest" in argv:
        return _selftest(app, win)
    _after_update_cleanup()
    from PySide6.QtCore import QTimer
    from .dialogs.update_dialog import startup_check
    from .. import update as _up
    if _up.is_frozen():
        QTimer.singleShot(4000, lambda: startup_check(win))
    # files given on the command line (or dropped on the .exe)
    for a in argv[1:]:
        if os.path.isfile(a):
            ext = os.path.splitext(a)[1].lower()
            if ext in (".prj", ".pspy"):
                win.open_project(a)
            elif ext in (".pmod", ".mod"):
                win.state.add_model(a)
                win.open_item("model", a)
            else:
                win.state.add_grid_file(a)
                win.open_item("grid", a)
    return app.exec()


def _after_update_cleanup():
    """Remove the staging folder and the previous version left by an update (in the background)."""
    from .. import update as UP
    paths = UP.pending_cleanup(UP.install_dir())
    if paths:
        import threading
        threading.Thread(target=UP.cleanup, args=(paths,), daemon=True).start()


def _selftest(app, win) -> int:
    """Smoke test used after building the .exe: open demo data, render maps, run filters, exit."""
    import tempfile
    import time
    from PySide6.QtCore import QThreadPool
    from .operations import OPERATIONS
    try:
        win.state.new_project(os.path.join(tempfile.mkdtemp(prefix="pspy_selftest_"), "selftest.pspy"))
        win.load_demo()
        v = win.current_view()
        for t in ("image", "contour", "filled", "shaded", "surface"):
            v.set_map_type(t)
            app.processEvents()
        g = win.state.grid(win.state.grid_paths()[1])
        for op_id in ("gm_rtp", "ff_butter_lp", "der_dz", "edge_tilt", "sf_lp_gaussian", "wav"):
            op = OPERATIONS[op_id]
            res = op.run(g, **op.default_params(g))
            assert res.outputs
        # blank filling (sparse solver) and edge band on a grid with a hole
        import numpy as np
        holed = g.copy(z=g.z.copy())
        ny, nx = holed.shape
        holed.z[ny // 3:ny // 2, nx // 3:nx // 2] = np.nan
        res = OPERATIONS["der_dz"].run(holed, **OPERATIONS["der_dz"].default_params(holed))
        assert np.isfinite(res.outputs[0][0].z).any()
        assert np.isfinite(OPERATIONS["grid_fill"].run(holed).outputs[0][0].z).all()
        assert OPERATIONS["grid_trim"].run(holed, cells=2).outputs
        d = win.run_op("mod_grav")
        t0 = time.time()
        while time.time() - t0 < 2:
            QThreadPool.globalInstance().waitForDone(50)
            app.processEvents()
        d.close()
        _selftest_gravred(win, app)
        _selftest_model2d(win, app)
        _selftest_model3d(win, app)
        _selftest_v26(win, app)
        _selftest_v27(win, app)
        win.state.dirty = False
        _selftest_log("PotensoftPy selftest: OK")
        return 0
    except Exception as exc:   # report and fail
        import traceback
        _selftest_log(f"PotensoftPy selftest: FAILED ({exc})\n{traceback.format_exc()}")
        return 1


def _selftest_v26(win, app):
    """Added tools: separation, edges, gridding methods, profile tools and the updater."""
    import tempfile
    import time
    import zipfile
    import numpy as np
    from PIL import Image  # noqa: F401  (map digitising)
    from PySide6.QtCore import QThreadPool
    from .. import update as UP
    from ..core import gridding as GD
    from .operations import OPERATIONS
    from .profile_ops import PROFILE_TOOLS
    g = win.state.grid(win.state.grid_paths()[0])
    for op_id in ("sep_fem", "edge_maxspot", "der_svd_ops", "edge_canny", "edge_nstd", "an_autocorr", "gm_tensor"):
        op = OPERATIONS[op_id]
        kw = op.default_params(g)
        if op_id == "der_svd_ops" and abs(g.dx - g.dy) > 1e-9 * g.dx:
            continue
        assert op.run(g, **kw).outputs, op_id
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 10, 80), rng.uniform(0, 10, 80)
    z = np.sin(x) + y
    for m in ("kriging", "mincurv", "shepard", "idw"):
        assert np.isfinite(GD.grid_scattered(x, y, z, 21, 21, 0, 10, 0, 10, method=m).z).all(), m
    s = np.arange(0, 1000.0, 10.0)
    v = 200.0 / ((s - 500.0) ** 2 + 200.0 ** 2) * 1e4
    r = PROFILE_TOOLS["nfg"].run(s, v, 10.0, "cubic", **PROFILE_TOOLS["nfg"].defaults())
    assert r.section is not None and abs(r.section.max_x - 500.0) < 30
    assert PROFILE_TOOLS["dz1"].run(s, v, 10.0, "cubic", method="hilbert").series
    tmp = tempfile.mkdtemp(prefix="pspy_upd_")
    zp = os.path.join(tmp, "PotensoftPy_9.9.9_Windows_x64.zip")
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("PotensoftPy/PotensoftPy.exe", b"x")
    assert UP.safe_extract(zp, os.path.join(tmp, "out")).endswith("PotensoftPy")
    assert UP.is_newer("v9.9.9")
    info = UP.ReleaseInfo("v9.9.9", "9.9.9", "PotensoftPy 9.9.9", "Self test.", "https://example.invalid")
    from .dialogs.update_dialog import UpdateDialog
    for d in (win.run_op("prof_tools"), win.run_op("grid_digitize"), UpdateDialog(win.state, win, info)):
        d.show()
        t0 = time.time()
        while time.time() - t0 < 0.5:
            QThreadPool.globalInstance().waitForDone(50)
            app.processEvents()
        d.close()


def _selftest_v27(win, app):
    """Local stress from geoid heights: an Excel file of projected points, gridding, stress, dialog."""
    import tempfile
    import time
    import numpy as np
    import openpyxl
    from PySide6.QtCore import QThreadPool
    from ..core import geoid_stress as GS
    from ..gravred.geodesy import tm_forward
    lon, lat = np.meshgrid(np.arange(26.0, 27.0001, 0.05), np.arange(37.5, 38.2001, 0.05))
    E, N = tm_forward(lon.ravel(), lat.ravel(), 27.0)
    geo = 38.0 + np.exp(-((E - E.mean()) ** 2 + (N - N.mean()) ** 2) / (2 * 25e3 ** 2))
    path = os.path.join(tempfile.mkdtemp(prefix="pspy_geoid_"), "geoid.xlsx")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["X", "Y", "Geoid"])
    for a, b, c in zip(E, N, geo):
        ws.append([float(a), float(b), float(c)])
    wb.save(path)
    x, y, n, _labels, cols = GS.read_points(path)
    assert cols == (0, 1, 2) and len(x) == E.size
    g, _desc = GS.grid_points(x, y, n)
    r = GS.geoid_stress(g)
    i, j = np.unravel_index(np.nanargmax(g.z), g.z.shape)
    assert r.divergence[i, j] > 0 and r.regime[i, j] == 1, "a geoid high must be under extension"
    d = win.run_op("geoid_stress")
    d.load(path)
    d.compute()
    t0 = time.time()
    while d.res is None and time.time() - t0 < 60:
        QThreadPool.globalInstance().waitForDone(50)
        app.processEvents()
    assert d.res is not None
    d.close()


def _selftest_gravred(win, app):
    """Gravity reduction chain on a tiny survey: spreadsheet reader (openpyxl), drift, tide,
    terrain correction, anomalies, and both dialogs (tifffile must be bundled too)."""
    import datetime as dt
    import numpy as np
    import openpyxl
    import tifffile  # noqa: F401  (GeoTIFF elevation models)
    from ..gravred import anomalies as AN
    from ..gravred import dem as DM
    from ..gravred import terrain as TR
    from ..gravred.fielddata import read_table
    from ..gravred.geodesy import CRS
    from ..gravred.reduction import reduce_field_data
    from ..gravred.tide import tidal_acceleration
    folder = os.path.dirname(os.path.abspath(win.state.project_file))
    path = os.path.join(folder, "survey.xlsx")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["POINT", "GRAV", "DATE", "TIME", "LONGITUDE", "LATITUDE", "ELEVATION", "TIDE"])
    t0 = dt.datetime(2024, 5, 10, 8, 0)
    rows = [("BAZ-1-1", 2000.000, 30.50, 39.80, 800.0), ("S1", 1990.000, 30.51, 39.81, 850.0),
            ("S2", 1985.000, 30.52, 39.80, 870.0), ("BAZ-1-2", 2000.020, 30.50, 39.80, 800.0)]
    for k, (nm, r, x, y, z) in enumerate(rows):
        t = t0 + dt.timedelta(hours=k)
        ws.append([nm, r, dt.datetime(t.year, t.month, t.day), t.time(), x, y, z, 0.0])
    wb.save(path)
    fd = read_table(path)
    res = reduce_field_data(fd, {"BAZ-1": 980000.0}, method="classic")
    g = {s["site"]: s["g"] for s in res.sites}
    assert abs(g["S1"] - (980000.0 - 10.0 - 0.020 / 3)) < 1e-6, g
    assert abs(float(tidal_acceleration(np.datetime64("2024-05-10T08:00:00"), 39.8, 30.5))) < 0.4
    lo = np.arange(30.30, 30.70, 8 / 3600)
    la = np.arange(39.60, 40.00, 8 / 3600)
    LO, LA = np.meshgrid(lo, la)
    z = 800 + 300 * np.exp(-((LO - 30.55) ** 2 + (LA - 39.85) ** 2) / 0.002)
    src = DM.ArraySource(z, lo, la, CRS("geographic"), "synthetic")
    lon = np.array([30.51, 30.52]); lat = np.array([39.81, 39.80]); h = np.array([850.0, 870.0])
    lev = DM.build_levels(src, lon, lat, 1000.0, 3000.0, 5000.0)
    st = TR.TerrainSettings(density=1.0, radius=5000.0)
    tcr = TR.terrain_correction(lon, lat, h, TR.default_zones(lev.fine, lev.medium, lev.coarse, st, 1000.0, 3000.0), st)
    inp = AN.AnomalyInput(np.array(["S1", "S2"], dtype=object), lon, lat, h, np.array([g["S1"], g["S2"]]),
                          tc_rock_unit=tcr.rock_unit, tc_fill_unit=tcr.fill_unit)
    cba = AN.compute_anomalies(inp, 2.67).columns["complete_bouguer_anomaly"]
    assert np.all(np.isfinite(cba)) and np.all(tcr.rock_unit >= 0)
    from ..core.reproject import GeographicGrid, project_grid
    lo = np.arange(28.0, 30.0 + 1e-9, 0.05)
    la = np.arange(40.0, 41.5 + 1e-9, 0.05)
    LO, LA = np.meshgrid(lo, la)
    pg = project_grid(GeographicGrid(lo, la, LO + 2 * LA, "check"), CRS.utm(35, True), 5000.0)
    X, Y = pg.meshgrid()
    lon_c, lat_c = CRS.utm(35, True).to_geographic(X, Y)
    assert np.nanmax(np.abs(pg.z - (lon_c + 2 * lat_c))) < 1e-6, "projection of a global model grid"
    for op_id in ("gravred", "ggm_tc", "import_global"):
        d = win.run_op(op_id)
        app.processEvents()
        d.close()


def _selftest_model2d(win, app):
    """2-D modelling: three synthetic lines, inversion (sparse solver), Parker bounds (HiGHS linear
    programme), polygon forward, the window, the 3-D fence diagram and a horizontal slice."""
    import time
    import numpy as np
    from PySide6.QtCore import QThreadPool
    from ..model2d.data import Survey, SurveyLine, finish_line
    from ..model2d.forward import polygon_gz
    from ..model2d.inversion import smallest_bound
    from .model2d.views import FenceWindow, SlicesWindow
    sv = Survey()
    for j in range(3):
        s = np.linspace(0, 4000, 31)
        ln = finish_line(SurveyLine(f"L{j + 1}", x=s, y=np.full(s.size, 600.0 * j), z=np.full(s.size, 900.0), s=None,
                                    grav=0 * s))
        ln.grav = polygon_gz(ln.s, -ln.z, [1500, 2500, 2500, 1500], [-800, -800, -200, -200], 0.3) - 20.0
        ln.original = {}
        ln.keep_original()
        sv.lines.append(ln)
    w = win.run_op("model2d")
    w._take_survey(sv, False)
    st = w.settings
    st.uncertainty, st.lower, st.upper = 0.05, -0.1, 0.4
    w._load_settings()
    w.run_all()
    t0 = time.time()
    while w.busy and time.time() - t0 < 120:
        QThreadPool.globalInstance().waitForDone(50)
        app.processEvents()
    assert not w.busy and len(w.project.models) == 3, "batch inversion did not finish"
    r = w.last_result[("L1", "grav")]
    assert abs(r.stats["chi"] - 1.0) < 0.05, r.stats
    lm = w.project.models["L1"]
    b2 = smallest_bound(sv.lines[0], lm, "grav", 0.05)
    bp = smallest_bound(sv.lines[0], lm, "grav", 0.05, pointwise=True)
    assert 0 < b2 <= bp <= 0.31, (b2, bp)
    f = FenceWindow(w.project, "grav", w)
    f.plane.setChecked(True)
    f.draw()
    sl = SlicesWindow(w.project, "grav", w)
    assert sl.grid is not None and np.isfinite(sl.grid.z).any()
    app.processEvents()
    for d in (f, sl, w):
        d.close()


def _selftest_model3d(win, app):
    """3-D modelling: synthetic areal survey, prism sensitivities, inversion with limits (solver), the
    equivalent layer, Euler 3-D, the window and the 3-D view."""
    import time
    import numpy as np
    from PySide6.QtCore import QThreadPool
    from ..model3d import processing as PR3
    from ..model3d.data import synthetic_survey
    from ..model3d.forward import prism_gz
    from .model3d.views import View3DWindow
    sv = synthetic_survey(0, 2000, 0, 2000, 13, 13, elevation=900.0)
    sv.grav = prism_gz(sv.x, sv.y, -sv.z, *[np.array([v]) for v in (800.0, 1200.0, 800.0, 1200.0, -750.0, -400.0)],
                       0.3)[:, 0] - 8.0
    sv.original = {"grav": sv.grav.copy()}
    w = win.run_op("model3d")
    w._new_project(sv)
    st = w.settings
    st.uncertainty, st.lower, st.upper = 0.05, 0.0, 0.4
    w._load_settings()
    w.run_inversion()
    t0 = time.time()
    while w.busy and time.time() - t0 < 180:
        QThreadPool.globalInstance().waitForDone(50)
        app.processEvents()
    assert not w.busy and "grav" in w.last_result, "3-D inversion did not finish"
    r = w.last_result["grav"]
    assert abs(r.stats["chi"] - 1.0) < 0.05 and r.model.min() >= -1e-9, r.stats
    L = PR3.equivalent_layer3d(sv, "grav")
    assert L.rms_error < 5.0
    sol = PR3.euler_3d(sv, "grav", (2.0,), layer=L)
    assert sol.x.size > 0
    v = View3DWindow(sv, w.model, "grav", w)
    v.draw()
    app.processEvents()
    for d in (v, w):
        d.close()


def _selftest_log(text):
    import tempfile
    print(text)
    try:
        with open(os.path.join(tempfile.gettempdir(), "potensoftpy_selftest.log"), "w") as f:
            f.write(text + "\n")
    except OSError:
        pass


if __name__ == "__main__":
    sys.exit(main())
