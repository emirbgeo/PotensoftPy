"""GUI: Grid > Import Global Model Grid."""
import os
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

from PySide6.QtCore import QThreadPool  # noqa: E402

from test_gui import win  # noqa: E402,F401  (fixture)
from test_reproject import field, marmara  # noqa: E402


def test_import_icgem_grid_to_utm(win, qtbot, tmp_path):  # noqa: F811
    src = marmara(0.05)
    p = tmp_path / "XGM2019e_bouguer.gdf"
    with open(p, "w") as f:
        f.write("modelname XGM2019e_2159\nfunctional gravity_anomaly_bg\nunit mgal\nend_of_head ====\n")
        for i in range(len(src.lat) - 1, -1, -1):
            for j, lo in enumerate(src.lon):
                f.write(f"{lo:.4f} {src.lat[i]:.4f} {src.z[i, j]:.6f}\n")
    dlg = win.run_op("import_global")
    assert dlg is not None
    dlg.load(str(p))
    assert dlg.src is not None and "XGM2019e_2159" in dlg.info.text()
    assert dlg.crsbox.crs().describe().startswith("UTM zone 35")
    assert dlg.spacing.value() == 5000.0                      # 0.05 degree = 5.56 km -> 5000 m
    dlg.spacing.setValue(2500.0)
    dlg.run()
    t = time.time()
    while dlg.result is None:
        QThreadPool.globalInstance().waitForDone(50)
        qtbot.wait(20)
        assert time.time() - t < 30
    g = dlg.result
    out = str(tmp_path / "XGM2019e_bouguer_utm35N.grd")
    assert os.path.exists(out) and os.path.abspath(out) in win.state.grids
    assert g.dx == pytest.approx(2500.0) and not np.isnan(g.z).any()
    X, Y = g.meshgrid()
    assert np.abs(g.z - field(X, Y))[4:-4, 4:-4].max() < 0.02
    assert "Saved" in dlg.status.text()
    # a text grid with an extra column: the value column list appears and is used
    LO, LA = np.meshgrid(src.lon, src.lat)
    q = tmp_path / "wgm.xyz"
    np.savetxt(q, np.column_stack([LO.ravel(), LA.ravel(), np.zeros(LO.size), src.z.ravel()]), fmt="%.6f")
    dlg.load(str(q))
    assert dlg.column.isVisible() and dlg.column.value() == 4
    dlg.column.setValue(3)
    assert np.allclose(dlg.src.z, 0.0)
    dlg.close()
