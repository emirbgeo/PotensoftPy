"""Screenshots of the current program for docs/HOW_TO_USE.md and the README.

    python packaging/make_doc_images.py            (any platform; runs without a screen)

Writes docs/images/01_welcome.png, 02_main_image.png, 04_butterworth.png, 17_edge_treatment.png, 22_import_table.png,
23_mesh2d.png, 24_fem.png, 25_nfg.png and 26_geoid_stress.png from synthetic data. The data shown are made up for the
pictures.

    python packaging/make_doc_images.py 24 25      (only the pictures whose names start so)
"""
from __future__ import annotations

import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["POTENSOFTPY_SETTINGS"] = os.path.join(tempfile.mkdtemp(prefix="pspy_doc_"), "settings.ini")

import matplotlib  # noqa: E402
matplotlib.use("QtAgg")
matplotlib.rcParams["figure.dpi"] = 100.0     # matplotlib's standard, whatever a local matplotlibrc says
import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

OUT = os.path.join(ROOT, "docs", "images")


ONLY = [a for a in sys.argv[1:] if a.isdigit()]


def _pump(seconds):
    """Let background previews finish and deliver their results (as the GUI tests do)."""
    import time
    from PySide6.QtCore import QThreadPool
    t0 = time.time()
    while time.time() - t0 < seconds:
        QThreadPool.globalInstance().waitForDone(50)
        QApplication.processEvents()


def _grab(widget, name, size=None, ready=None):
    if ONLY and not any(name.startswith(o) for o in ONLY):
        return
    if size:
        widget.resize(*size)
    widget.show()
    QTest.qWait(1500)
    for _ in range(100):                   # wait for previews computed in the background
        if ready is None or ready():
            break
        QTest.qWait(200)
    QTest.qWait(300)
    QApplication.processEvents()
    widget.grab().save(os.path.join(OUT, name))
    print("wrote", name)


def _profile_table(folder):
    """Three made-up east-west lines over a buried dense block and a magnetic dyke."""
    rng = np.random.default_rng(7)
    rows = ["Line,Station,Easting,Northing,Elevation,Bouguer,TMI"]
    for k, north in enumerate((4402000.0, 4403000.0, 4404000.0), start=1):
        x = 410000.0 + np.arange(41) * 150.0
        s = x - x[0]
        z = 790 + 25 * np.sin(s / 1300.0) + 4 * k
        g = -31 + 2.6 * np.exp(-((s - 3000 - 120 * k) / 900.0) ** 2) + rng.normal(0, 0.03, s.size)
        t = 55 * np.exp(-((s - 2100) / 350.0) ** 2) - 18 * np.exp(-((s - 1700) / 420.0) ** 2) + rng.normal(0, 1.5, s.size)
        for i in range(s.size):
            rows.append(f"L{k},L{k}-P{i + 1},{x[i]:.1f},{north + 6 * np.sin(i / 7):.1f},{z[i]:.1f},{g[i]:.3f},{t[i]:.1f}")
    p = os.path.join(folder, "profiles.csv")
    with open(p, "w") as f:
        f.write("\n".join(rows) + "\n")
    return p


def run():
    app = QApplication.instance() or QApplication(sys.argv)
    from potensoft.gui.theme import stylesheet
    app.setStyleSheet(stylesheet("light"))     # no window fitter: the offscreen screen is small
    from potensoft.gui.main_window import MainWindow

    win = MainWindow(theme="light")
    _grab(win, "01_welcome.png", (1980, 1040))

    folder = os.path.join(tempfile.mkdtemp(prefix="pspy_"), "demo")
    os.makedirs(folder)
    win.state.new_project(os.path.join(folder, "demo.pspy"))
    win.load_demo()
    QTest.qWait(500)
    _grab(win, "02_main_image.png", (1980, 1040))

    dlg = win.run_op("ff_butter_lp")
    _grab(dlg, "04_butterworth.png", (1400, 860), ready=lambda: len(dlg.canvas.figure.axes) >= 3)
    dlg.close()

    # edge treatment of a derivative on a grid with a blank corner and a hole (section 4.4)
    from potensoft.core.synthetic import demo_gravity_grid
    from potensoft.gui.widgets.common import Collapsible
    from potensoft.io.grids import write_grid
    g = demo_gravity_grid(101, 100.0)
    iy, ix = np.mgrid[0:101, 0:101]
    z = np.where((ix + iy > 150) | ((ix - 25) ** 2 + (iy - 70) ** 2 < 30), np.nan, g.z)
    holed = os.path.join(folder, "holed.grd")
    write_grid(holed, g.copy(z=z))
    dlg = win.run_op("der_dz", grid_path=holed)
    dlg.trim_cells.setValue(2)
    for box in dlg.findChildren(Collapsible):
        box.btn.setChecked(True)
    _pump(3)
    _grab(dlg, "17_edge_treatment.png", (1300, 860), ready=lambda: len(dlg.canvas.figure.axes) >= 3)
    dlg.close()

    from potensoft.gui.model2d import dialogs as DG
    table = _profile_table(folder)
    imp = DG.ImportTableDialog(None, table)
    _grab(imp, "22_import_table.png", (1150, 640))
    imp.accept()
    sv = imp.survey
    from potensoft.model2d.mesh import MeshSettings
    mesh = DG.MeshDialog(sv.lines[0], MeshSettings(), None, None, "grav")
    _grab(mesh, "23_mesh2d.png", (720, 860))
    mesh.close()

    # finite element regional with one node moved off an anomaly (section 5.18)
    from potensoft.core.separation import format_nodes
    fem = win.run_op("sep_fem")
    fem.resize(1400, 860)
    _pump(3)
    nodes = np.array(fem._last_res.extra["nodes"])
    nodes[2] += (-600.0, 500.0)
    fem.form.set_value("nodes", format_nodes(nodes))
    fem.form.set_value("mode", "plane")
    fem.form.set_value("window", 5)
    fem._changed()
    _pump(3)
    _grab(fem, "24_fem.png", (1400, 860))
    fem.close()

    # profile tools: NFG section of a made-up line over a buried cylinder (section 5.15)
    s = np.arange(0.0, 4000.0, 25.0)
    v = 2.0e5 * 450.0 / ((s - 2100.0) ** 2 + 450.0 ** 2) / 100.0 + 0.0008 * s
    line = os.path.join(folder, "line.dat")
    np.savetxt(line, np.column_stack([s, v]), fmt="%.6f")
    from potensoft.gui.dialogs import profile_tools as PTD
    pt = PTD.ProfileToolsDialog(win.state, win)
    orig = PTD.QFileDialog.getOpenFileName
    PTD.QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (line, ""))
    try:
        pt.open_file()
    finally:
        PTD.QFileDialog.getOpenFileName = orig
    pt.resize(1400, 860)
    pt.show()
    pt.tool.setCurrentIndex(pt.tool.findData("nfg"))
    _pump(1)
    pt.form.set_value("zmax", 1500.0)
    pt.preview()
    _pump(1)
    _grab(pt, "25_nfg.png", (1400, 860))
    pt.close()

    # local stress from geoid heights: a made-up geographic grid projected to UTM (section 5.22)
    if not ONLY or "26" in ONLY:
        from potensoft.gravred.geodesy import tm_forward
        lon, lat = np.meshgrid(np.arange(26.0, 27.5001, 0.025), np.arange(37.5, 38.5001, 0.025))
        E, N = tm_forward(lon.ravel(), lat.ravel(), 27.0)
        u, w = E - E.mean(), N - N.mean()
        geo = (38.0 + 1.2e-5 * u - 1.6e-5 * w
               + 0.9 * np.exp(-((u + 25e3) ** 2 / (2 * 35e3 ** 2) + (w + 20e3) ** 2 / (2 * 14e3 ** 2)))
               - 0.6 * np.exp(-((u - 40e3) ** 2 + (w - 25e3) ** 2) / (2 * 20e3 ** 2)))
        pts = os.path.join(folder, "geoid_utm.dat")
        np.savetxt(pts, np.column_stack([E, N, geo]), fmt="%.3f %.3f %.4f", header="X Y GEOID", comments="")
        gs = win.run_op("geoid_stress")
        gs.load(pts)
        gs.compute()
        for _ in range(240):
            if gs.res is not None:
                break
            _pump(0.25)
        _grab(gs, "26_geoid_stress.png", (1400, 860))
        gs.close()
    win.state.dirty = False     # no save question at exit
    win.close()


if __name__ == "__main__":
    run()
    sys.stdout.flush()
    os._exit(0)                           # skip Qt's teardown of the offscreen windows
