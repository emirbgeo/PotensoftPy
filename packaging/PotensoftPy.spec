# PyInstaller spec for PotensoftPy.  Build from the repository root:
#     pyinstaller packaging/PotensoftPy.spec --noconfirm
# Result: dist/PotensoftPy/PotensoftPy.exe (one-folder build, starts fast).
# For a single-file exe set ONEFILE = True below (slower start, same features).
import glob
import os
from PyInstaller.utils.hooks import collect_submodules

ONEFILE = False
ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))

hidden = (collect_submodules("pywt") + collect_submodules("scipy.signal") + collect_submodules("scipy.interpolate")
          + collect_submodules("scipy.sparse.linalg") + collect_submodules("scipy.spatial")
          + ["matplotlib.backends.backend_qtagg", "mpl_toolkits.mplot3d", "PySide6.QtSvg", "PySide6.QtPrintSupport",
             "openpyxl", "tifffile", "potensoft.gui.dialogs.gravred",
             "potensoft.gui.dialogs.globalgrid", "potensoft.core.reproject"])

a = Analysis(
    [os.path.join(ROOT, "packaging", "launcher.py")],
    pathex=[ROOT],
    binaries=[],
    datas=[(p, "docs") for p in sorted(glob.glob(os.path.join(ROOT, "docs", "*.md")))]
          + [(os.path.join(ROOT, "docs", "images"), os.path.join("docs", "images")),
             (os.path.join(ROOT, "potensoft", "gui", "resources"), os.path.join("potensoft", "gui", "resources"))],
    hiddenimports=hidden,
    hookspath=[],
    runtime_hooks=[],
    excludes=["tkinter", "harmonica", "verde", "numba", "xarray", "pandas", "pytest", "IPython", "jupyter",
              "PyQt5", "PyQt6", "PySide2", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets",
              "PySide6.Qt3DCore", "PySide6.QtQuick", "PySide6.QtQml", "PySide6.QtMultimedia"],
    noarchive=False,
)
pyz = PYZ(a.pure)
icon = os.path.join(ROOT, "packaging", "potensoftpy.ico")
if ONEFILE:
    exe = EXE(pyz, a.scripts, a.binaries, a.datas, [], name="PotensoftPy", console=False, icon=icon,
              upx=False, debug=False)
else:
    exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="PotensoftPy", console=False, icon=icon,
              upx=False, debug=False)
    coll = COLLECT(exe, a.binaries, a.datas, name="PotensoftPy", upx=False)
