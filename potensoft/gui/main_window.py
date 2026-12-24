"""PotensoftPy main window (potensoft.m, start.m and the window-level MATLAB files)."""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np

from PySide6.QtCore import QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (QApplication, QDockWidget, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QMainWindow,
                               QMenu, QMessageBox, QPushButton, QStatusBar, QTabWidget, QToolBar, QVBoxLayout,
                               QWidget)

from .. import APP_NAME, __version__
from ..core import synthetic
from .dialogs.modeling import ModelingDialog
from .dialogs.operation_dialog import OperationDialog
from .dialogs.profile import ProfileDialog
from .dialogs.tools import (AboutDialog, CommandPalette, ConvertDialog, EulerDialog, ExtractDialog, GriddingDialog,
                            InfoDialog, MathDialog, SpectrumDialog)
from .icons import icon
from .operations import MENU_ORDER, OPERATIONS, menu_tree
from .state import AppState
from .theme import PALETTES, stylesheet
from .widgets.mapview import COLORMAPS, MapView
from .widgets.panels import ProjectPanel, PropertiesPanel
from .widgets.fit import WrappingMenus
from .widgets.windows import install_window_fitter

MENU_ICONS = {"Gravity Reduction": "moon", "3-D Modeling": "model", "2-D Modeling": "profile", "Grid": "grid", "Profile": "profile", "Spatial Domain Filters": "filter",
              "Frequency Domain Filters": "wave", "Gravity & Magnetic Tools": "magnet", "Derivatives": "derivative",
              "Edge Detection Tools": "edge", "Euler Decon & Wavelet Trans.": "sigma", "Analysis": "spectrum"}


class WelcomePage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        lay = QVBoxLayout(self)
        lay.setContentsMargins(60, 40, 60, 40)
        h = QLabel(APP_NAME)
        h.setObjectName("Hero")
        lay.addWidget(h)
        sub = QLabel("Gravity and Magnetic Data Mapping, Processing, Modeling and Filtering")
        sub.setObjectName("Subtitle")
        lay.addWidget(sub)
        from .. import AUTHOR_LINE, CREDIT
        cr = QLabel(f"{CREDIT}\n{AUTHOR_LINE}")
        cr.setObjectName("Muted")
        cr.setWordWrap(True)
        lay.addWidget(cr)
        lay.addSpacing(24)
        grid = QGridLayout()
        grid.setSpacing(14)
        cards = [("new", "New project", "Start an empty project", win.new_project),
                 ("open", "Open project", "Potensoft .prj or .pspy", win.open_project),
                 ("addgrid", "Open grid", "Surfer, Geosoft or XYZ", win.add_grid_files),
                 ("demo", "Load demo data", "Synthetic test grids", win.load_demo),
                 ("model", "Prism modelling", "3D forward models", lambda: win.run_op("mod_grav")),
                 ("search", "Find a tool", "Search all tools (Ctrl+K)", win.command_palette)]
        for i, (ic, title, text, fn) in enumerate(cards):
            b = QPushButton(f"  {title}\n  {text}")
            b.setObjectName("Card")
            b.setIcon(icon(ic, PALETTES[win.theme]["accent"]))
            b.setIconSize(QSize(34, 34))
            b.setMinimumHeight(74)
            b.clicked.connect(fn)
            grid.addWidget(b, i // 3, i % 3)
        lay.addLayout(grid)
        lay.addSpacing(18)
        self.recent_box = QVBoxLayout()
        lab = QLabel("Recent projects")
        lab.setObjectName("Subtitle")
        lay.addWidget(lab)
        lay.addLayout(self.recent_box)
        lay.addStretch(1)
        self.refresh()

    def refresh(self):
        while self.recent_box.count():
            w = self.recent_box.takeAt(0).widget()
            if w:
                w.setParent(None)
                w.deleteLater()
        rec = self.win.state.recent()
        if not rec:
            l = QLabel("No recent projects yet.")
            l.setObjectName("Muted")
            self.recent_box.addWidget(l)
        for p in rec[:6]:
            b = QPushButton(p)
            b.setObjectName("Link")
            b.clicked.connect(lambda _=False, path=p: self.win.open_project(path))
            self.recent_box.addWidget(b)


class MainWindow(WrappingMenus, QMainWindow):
    def __init__(self, theme: str = None):
        super().__init__()
        self.state = AppState()
        self.theme = theme or self.state.settings.value("theme", "light")
        if self.theme not in PALETTES:
            self.theme = "light"
        self._dialogs = []
        self.setWindowTitle(APP_NAME)
        self.resize(1500, 920)
        self.setMinimumSize(QSize(900, 600))
        self._build()
        self.state.projectChanged.connect(self._update_title)
        self.state.itemsChanged.connect(self._update_title)
        self.state.message.connect(lambda m: self.status.showMessage(m, 8000))
        self._update_title()

    # ------------------------------------------------------------------ UI
    def _ic(self, name):
        return icon(name, PALETTES[self.theme]["text"])

    def _build(self):
        self.tabs = QTabWidget()
        self.tabs.setTabsClosable(True)
        self.tabs.setMovable(True)
        self.tabs.setDocumentMode(True)
        self.tabs.tabCloseRequested.connect(self.close_tab)
        self.tabs.currentChanged.connect(self._tab_changed)
        self.welcome = WelcomePage(self)
        self.tabs.addTab(self.welcome, self._ic("home"), "Start")
        self.tabs.tabBar().setTabButton(0, self.tabs.tabBar().ButtonPosition.RightSide, None)
        self.setCentralWidget(self.tabs)

        self.project_panel = ProjectPanel(self.state)
        self.project_panel.icon_color = PALETTES[self.theme]["text"]
        self.project_panel.refresh()
        self.project_panel.openRequested.connect(self.open_item)
        self.project_panel.actionRequested.connect(self._item_action)
        d1 = QDockWidget("Project", self)
        d1.setObjectName("ProjectDock")
        d1.setWidget(self.project_panel)
        d1.setMinimumWidth(240)
        self.addDockWidget(Qt.LeftDockWidgetArea, d1)
        self.props = PropertiesPanel()
        d2 = QDockWidget("Map properties", self)
        d2.setObjectName("PropsDock")
        d2.setWidget(self.props)
        d2.setMinimumWidth(300)
        self.addDockWidget(Qt.RightDockWidgetArea, d2)
        self.dock_project, self.dock_props = d1, d2

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.coord_label = QLabel("")
        self.status.addPermanentWidget(self.coord_label)
        install_window_fitter()
        self._build_menus()
        self._refresh_menu_bar()
        self._build_toolbar()

    def _act(self, text, fn, shortcut=None, ic=None, tip=None):
        a = QAction(text, self)
        if ic:
            a.setIcon(self._ic(ic))
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        if tip:
            a.setStatusTip(tip)
        a.triggered.connect(lambda checked=False: fn())
        return a

    def _build_menus(self):
        mb = self.menuBar()
        mb.clear()
        m = mb.addMenu("&File")
        m.addAction(self._act("New Project...", self.new_project, "Ctrl+N", "new"))
        m.addAction(self._act("Open Project...", self.open_project, "Ctrl+O", "open"))
        m.addAction(self._act("Save Project", self.save_project, "Ctrl+S", "save"))
        m.addAction(self._act("Save Project As...", lambda: self.save_project(ask=True)))
        m.addSeparator()
        m.addAction(self._act("Open Grid...", self.add_grid_files, "Ctrl+G", "addgrid"))
        m.addAction(self._act("Import Forward Model File (2dMan, g3dfor, m3dfor)...", self.import_forward_model, None, "model"))
        m.addAction(self._act("Load Demo Data", self.load_demo, None, "demo"))
        m.addSeparator()
        m.addAction(self._act("Export Figure As...", self.export_figure, "Ctrl+E", "export"))
        m.addAction(self._act("Print...", self.print_figure, "Ctrl+P", "print"))
        m.addSeparator()
        m.addAction(self._act("Exit PotensoftPy", self.close, "Ctrl+Q"))
        e = mb.addMenu("&Edit")
        e.addAction(self._act("Copy Figure", self.copy_figure, "Ctrl+Shift+C", "copy"))
        e.addAction(self._act("Clear Window", self.clear_window, None, "close"))
        a = mb.addMenu("&Add Files to Project")
        a.addAction(self._act("Add Grid Files...", self.add_grid_files, None, "grid"))
        a.addAction(self._act("Add Model Files...", self.add_model_files, None, "model"))
        a.addAction(self._act("Add Profile Files...", self.add_profile_files, None, "profile"))
        tree = menu_tree()
        for top in MENU_ORDER:
            if top not in tree:
                continue
            menu = mb.addMenu(top.replace("&", "&&"))
            menu.setObjectName(top)
            self._fill_menu(menu, tree[top])
        v = mb.addMenu("&View")
        v.addAction(self._act("Search all tools...", self.command_palette, "Ctrl+K", "search"))
        v.addSeparator()
        v.addAction(self.dock_project.toggleViewAction())
        v.addAction(self.dock_props.toggleViewAction())
        v.addSeparator()
        v.addAction(self._act("Light theme", lambda: self.set_theme("light")))
        v.addAction(self._act("Dark theme", lambda: self.set_theme("dark"), None, "moon"))
        h = mb.addMenu("&Help")
        h.addAction(self._act("How to Use PotensoftPy", lambda: self._open_doc("HOW_TO_USE.md"), "F1", "help"))
        h.addSeparator()
        for title, name in (("Corrections against Potensoft 1.0", "BUG_REPORT.md"),
                            ("Edge effects of FFT tools", "EDGE_EFFECTS.md"),
                            ("2-D modelling: methods and validation", "MODELLING_2D.md"),
                            ("3-D modelling: methods and validation", "MODELLING_3D.md"),
                            ("Gravity reduction: methods", "GRAVITY_REDUCTION.md"),
                            ("Global model grids", "GLOBAL_MODELS.md"),
                            ("Density interface: methods and validation", "INTERFACE_INVERSION.md"),
                            ("Added tools: methods and references", "ADDED_TOOLS.md")):
            h.addAction(self._act(title, lambda n=name: self._open_doc(n), None, "info"))
        h.addSeparator()
        h.addAction(self._act("Check for Updates...", self.check_updates, None, "download"))
        h.addAction(self._act("About PotensoftPy", lambda: AboutDialog(self).exec(), None, "info"))

    def _fill_menu(self, menu: QMenu, node: dict):
        for key, child in node.items():
            if key == "__ops__":
                continue
            sub = menu.addMenu(key.replace("&", "&&"))
            sub.setObjectName(key)
            self._fill_menu(sub, child)
        for op_id in node.get("__ops__", []):
            op = OPERATIONS[op_id]
            act = QAction(op.menu[-1].replace("&", "&&"), self)
            if op.help:
                act.setStatusTip(op.help[:160])
            act.triggered.connect(lambda checked=False, i=op_id: self.run_op(i))
            menu.addAction(act)
        parent = menu.parent()
        if menu.objectName() in MENU_ICONS and not isinstance(parent, type(self.menuBar())):
            menu.setIcon(self._ic(MENU_ICONS[menu.objectName()]))

    def _build_toolbar(self):
        for tb in self.findChildren(QToolBar):
            self.removeToolBar(tb)
        tb = QToolBar("Main")
        tb.setObjectName("MainToolbar")
        tb.setIconSize(QSize(20, 20))
        tb.setMovable(False)
        self.addToolBar(tb)
        for text, fn, ic in (("New project", self.new_project, "new"), ("Open project", self.open_project, "open"),
                             ("Save project", self.save_project, "save"), (None, None, None),
                             ("Open grid", self.add_grid_files, "addgrid"), ("Grid info", lambda: self.run_op("grid_info"), "info"),
                             (None, None, None),
                             ("Search all tools (Ctrl+K)", self.command_palette, "search"),
                             ("Reduction to the pole", lambda: self.run_op("gm_rtp"), "magnet"),
                             ("Upward / downward continuation", lambda: self.run_op("gm_cont"), "wave"),
                             ("Butterworth low pass", lambda: self.run_op("ff_butter_lp"), "filter"),
                             ("Vertical derivative", lambda: self.run_op("der_dz"), "derivative"),
                             ("Tilt angle", lambda: self.run_op("edge_tilt"), "edge"),
                             ("Grid profile", lambda: self.run_op("prof_single"), "profile"),
                             ("3-D gravity modelling", lambda: self.run_op("mod_grav"), "model"),
                             ("Power spectrum", lambda: self.run_op("an_spectrum"), "spectrum"),
                             (None, None, None),
                             ("Export figure", self.export_figure, "export"), ("Copy figure", self.copy_figure, "copy"),
                             ("Toggle dark theme", lambda: self.set_theme("dark" if self.theme == "light" else "light"), "moon")):
            if text is None:
                tb.addSeparator()
                continue
            a = QAction(self._ic(ic), text, self)
            a.triggered.connect(lambda checked=False, f=fn: f())
            tb.addAction(a)

    def set_theme(self, name):
        self.theme = name
        self.state.settings.setValue("theme", name)
        QApplication.instance().setStyleSheet(stylesheet(name))
        self._build_menus()
        self._refresh_menu_bar()
        self._build_toolbar()
        for i in range(self.tabs.count()):
            w = self.tabs.widget(i)
            if isinstance(w, MapView):
                w.set_theme(name)
                self.tabs.setTabIcon(i, self._ic({"grid": "grid", "model": "model", "profile": "profile"}[w.kind]))
            else:
                self.tabs.setTabIcon(i, self._ic("home"))
        self.project_panel.icon_color = PALETTES[name]["text"]
        self.project_panel.refresh()
        self.props.bind(self.current_view())

    def _update_title(self):
        p = self.state.project
        name = f"{p.name}{' *' if self.state.dirty else ''}  —  " if p else ""
        self.setWindowTitle(f"{name}{APP_NAME} {__version__}")
        self.welcome.refresh()

    # ------------------------------------------------------------------ project actions
    def new_project(self):
        if not self._maybe_save():
            return
        path, flt = QFileDialog.getSaveFileName(self, "New Project", os.path.join(self.state.folder, "project.pspy"),
                                                "PotensoftPy project (*.pspy);;Potensoft 1.0 project (*.prj)")
        if path:
            self.clear_window()
            self.state.new_project(path)
            self.status.showMessage(f"New project created: {path}", 5000)

    def open_project(self, path=None):
        if not self._maybe_save():
            return
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open Project", self.state.folder,
                                                  "Projects (*.pspy *.prj);;All files (*)")
        if path:
            try:
                self.clear_window()
                self.state.open_project(path)
            except Exception as exc:
                QMessageBox.critical(self, APP_NAME, f"Cannot open the project:\n{exc}")
                return
            self.status.showMessage(f"Project opened: {path}", 5000)
            paths = self.state.grid_paths()
            if paths and os.path.exists(paths[0]):
                self.open_item("grid", paths[0])

    def save_project(self, ask=False):
        if self.state.project is None:
            QMessageBox.information(self, APP_NAME, "There is no project to save. Create one with File > New Project.")
            return False
        path = self.state.project_file
        if ask or not path:
            path, _ = QFileDialog.getSaveFileName(self, "Save Project", os.path.join(self.state.folder, (self.state.project.name or "project") + ".pspy"),
                                                  "PotensoftPy project (*.pspy);;Potensoft 1.0 project (*.prj)")
            if not path:
                return False
        self.state.save_project(path)
        self.status.showMessage(f"Project saved: {path}", 5000)
        return True

    def _maybe_save(self):
        if self.state.project is None or not self.state.dirty:
            return True
        r = QMessageBox.question(self, "Save Project", "The project has unsaved changes. Save them?",
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        if r == QMessageBox.Cancel:
            return False
        if r == QMessageBox.Save:
            return self.save_project()
        return True

    def closeEvent(self, ev):
        if self._maybe_save():
            ev.accept()
        else:
            ev.ignore()

    def add_grid_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Select Grid Files", self.state.folder,
                                                "Grid files (*.grd *.npz *.dat *.xyz *.txt);;All files (*)")
        last = None
        for p in paths:
            try:
                self.state.add_grid_file(p)
                last = p
            except Exception as exc:
                QMessageBox.critical(self, APP_NAME, f"{os.path.basename(p)}:\n{exc}")
        if last:
            self.open_item("grid", last)

    def add_model_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Select Model Files", self.state.folder, "Models (*.pmod *.mod)")
        for p in paths:
            try:
                self.state.model(p)
                self.state.add_model(p)
                self.open_item("model", p)
            except Exception as exc:
                QMessageBox.critical(self, APP_NAME, f"{os.path.basename(p)}:\n{exc}")

    def add_profile_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Select Profile Files", self.state.folder, "Profiles (*.xy *.csv)")
        for p in paths:
            try:
                self.state.profile_set(p)
                self.state.add_profile(p)
                self.open_item("profile", p)
            except Exception as exc:
                QMessageBox.critical(self, APP_NAME, f"{os.path.basename(p)}:\n{exc}")

    def load_demo(self):
        import tempfile
        from ..io.grids import write_grid
        folder = self.state.project.path if self.state.project else tempfile.mkdtemp(prefix="potensoftpy_demo_")
        self.state.ensure_project(folder)
        paths = []
        for g in (synthetic.demo_gravity_grid(), synthetic.demo_magnetic_grid()):
            p = self.state.unique_path(folder, g.name, ".grd")
            write_grid(p, g)
            self.state.add_grid_file(p)
            paths.append(p)
        for p in paths:
            self.open_item("grid", p)
        self.status.showMessage(f"Demo grids written to {folder}", 6000)

    # ------------------------------------------------------------------ documents
    def open_item(self, kind, path):
        path = os.path.abspath(path)
        for i in range(self.tabs.count()):
            w = self.tabs.widget(i)
            if isinstance(w, MapView) and getattr(w, "path", None) == path:
                self.tabs.setCurrentIndex(i)
                return w
        try:
            if kind == "grid":
                item = self.state.grid(path)
            elif kind == "model":
                item = self.state.model(path)
            else:
                item = self.state.profile_set(path)
        except Exception as exc:
            QMessageBox.critical(self, APP_NAME, f"Cannot open {os.path.basename(path)}:\n{exc}")
            return None
        view = MapView(item, kind, os.path.basename(path), theme=self.theme)
        view.path = path
        view.cursorMoved.connect(self.coord_label.setText)
        view.info.connect(lambda m: self.status.showMessage(m, 10000))
        view.settingsChanged.connect(lambda v=view: self.props.bind(v) if self.tabs.currentWidget() is v else None)
        ic = {"grid": "grid", "model": "model", "profile": "profile"}[kind]
        idx = self.tabs.addTab(view, self._ic(ic), os.path.basename(path))
        self.tabs.setTabToolTip(idx, path)
        self.tabs.setCurrentIndex(idx)
        return view

    def close_tab(self, i):
        if self.tabs.widget(i) is self.welcome:
            return
        w = self.tabs.widget(i)
        self.tabs.removeTab(i)
        w.deleteLater()

    def clear_window(self):
        for i in reversed(range(self.tabs.count())):
            if self.tabs.widget(i) is not self.welcome:
                self.close_tab(i)

    def _tab_changed(self, i):
        if not hasattr(self, "props"):
            return
        w = self.tabs.widget(i)
        self.props.bind(w if isinstance(w, MapView) else None)

    def current_view(self):
        w = self.tabs.currentWidget()
        return w if isinstance(w, MapView) else None

    def current_grid_path(self):
        v = self.current_view()
        if v is not None and v.kind == "grid":
            return v.path
        paths = self.state.grid_paths()
        return paths[0] if paths else None

    def export_figure(self):
        v = self.current_view()
        if v:
            v.export_dialog()
        else:
            QMessageBox.information(self, APP_NAME, "Open a map first.")

    def print_figure(self):
        v = self.current_view()
        if v:
            v.print_map()

    def copy_figure(self):
        v = self.current_view()
        if v:
            v.copy_to_clipboard()
            self.status.showMessage("Figure has been copied to clipboard", 4000)

    def _item_action(self, action, kind, path):
        if action == "remove":
            self.state.remove(kind, path)
        elif action == "info":
            self.run_op("grid_info", path)
        elif action == "convert":
            self.run_op("grid_convert", path)
        elif action == "reveal":
            folder = os.path.dirname(path)
            QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

    def _open_doc(self, name, section=None):
        from .widgets.docviewer import show_doc
        show_doc(name, self, section)

    # ------------------------------------------------------------------ operations
    def command_palette(self):
        extra = [("new", "New project", "file"), ("open", "Open project", "file"), ("grid", "Open grid", "file add"),
                 ("demo", "Load demo data", "synthetic example"), ("theme", "Toggle dark theme", "dark light")]
        dlg = CommandPalette(extra, self)

        def chosen(key):
            if key.startswith("cmd:"):
                {"new": self.new_project, "open": self.open_project, "grid": self.add_grid_files,
                 "demo": self.load_demo,
                 "theme": lambda: self.set_theme("dark" if self.theme == "light" else "light")}[key[4:]]()
            else:
                QTimer.singleShot(0, lambda: self.run_op(key))
        dlg.chosen.connect(chosen)
        dlg.exec()

    def _need_grid(self):
        if not self.state.grid_paths() and self.current_grid_path() is None:
            r = QMessageBox.question(self, APP_NAME, "This tool needs an input grid. Open a grid now?\n"
                                     "(Choose 'No' to load the demo grids.)",
                                     QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
            if r == QMessageBox.Yes:
                self.add_grid_files()
            elif r == QMessageBox.No:
                self.load_demo()
            else:
                return False
        return True

    def run_op(self, op_id, grid_path=None):
        op = OPERATIONS[op_id]
        gp = grid_path or self.current_grid_path()
        kind = op.dialog
        dlg = None
        if kind in ("generic", "pick_point", "pick_nodes"):
            if not self._need_grid():
                return
            dlg = OperationDialog(op, self.state, grid_path or self.current_grid_path(), self, self.theme)
            dlg.pointsReady.connect(self._points_overlay)
        elif kind == "gridding":
            dlg = GriddingDialog(self.state, self, self.theme)
        elif kind == "math":
            if not self._need_grid():
                return
            dlg = MathDialog(self.state, grid_path or self.current_grid_path(), self, self.theme)
        elif kind == "extract":
            if not self._need_grid():
                return
            dlg = ExtractDialog(self.state, grid_path or self.current_grid_path(), self, self.theme)
        elif kind in ("convert", "grid2data"):
            if not self._need_grid():
                return
            dlg = ConvertDialog(self.state, grid_path or self.current_grid_path(), self, self.theme, xyz=(kind == "grid2data"))
        elif kind == "info":
            if not self._need_grid():
                return
            dlg = InfoDialog(self.state, grid_path or self.current_grid_path(), self, self.theme)
        elif kind == "spectrum":
            if not self._need_grid():
                return
            dlg = SpectrumDialog(self.state, grid_path or self.current_grid_path(), self, self.theme)
        elif kind in ("profile", "profile_multi"):
            if not self._need_grid():
                return
            dlg = ProfileDialog(self.state, grid_path or self.current_grid_path(), multi=(kind == "profile_multi"),
                                parent=self, theme=self.theme)
        elif kind in ("model_grav", "model_mag"):
            v = self.current_view()
            model = v.item if v is not None and v.kind == "model" else None
            dlg = ModelingDialog(self.state, magnetic=(kind == "model_mag"), model=model, parent=self, theme=self.theme)
        elif kind == "euler":
            if not self._need_grid():
                return
            dlg = EulerDialog(self.state, grid_path or self.current_grid_path(), self, self.theme)
            dlg.solutionsReady.connect(self._euler_overlay)
        elif kind == "gravred":
            from .dialogs.gravred import GravityReductionDialog
            dlg = GravityReductionDialog(self.state, self, self.theme)
        elif kind == "ggm_tc":
            from .dialogs.gravred import GGMTerrainDialog
            dlg = GGMTerrainDialog(self.state, self, self.theme)
        elif kind == "model2d":
            from .model2d.window import Model2DWindow
            dlg = Model2DWindow(self.state, self, self.theme)
        elif kind == "model3d":
            from .model3d.window import Model3DWindow
            dlg = Model3DWindow(self.state, self, self.theme)
        elif kind == "profile_tools":
            from .dialogs.profile_tools import ProfileToolsDialog
            dlg = ProfileToolsDialog(self.state, self, self.theme)
        elif kind == "digitize":
            from .dialogs.added_tools import DigitizeDialog
            dlg = DigitizeDialog(self.state, self, self.theme)
            dlg.gridRequested.connect(self._grid_points_file)
        elif kind == "matrix":
            from .dialogs.added_tools import MatrixDialog
            dlg = MatrixDialog(self.state, grid_path or self.current_grid_path(), self, self.theme)
        elif kind == "geoid_stress":
            from .dialogs.geoid_stress import GeoidStressDialog
            dlg = GeoidStressDialog(self.state, self, self.theme, grid_path=gp)
            dlg.overlayReady.connect(self._stress_overlay)
        elif kind == "import_global":
            from .dialogs.globalgrid import ImportGlobalGridDialog
            dlg = ImportGlobalGridDialog(self.state, self, self.theme)
        if dlg is None:
            return
        if hasattr(dlg, "resultsReady"):
            dlg.resultsReady.connect(self._open_results)
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        self._dialogs.append(dlg)
        dlg.destroyed.connect(lambda *_: self._dialogs.remove(dlg) if dlg in self._dialogs else None)
        dlg.show()
        return dlg

    def _open_results(self, paths):
        for p in paths:
            ext = os.path.splitext(p)[1].lower()
            kind = "model" if ext in (".pmod", ".mod") else "profile" if ext in (".xy", ".csv") else "grid"
            self.open_item(kind, p)

    def _stress_overlay(self, path, data):
        """Arrows and a suitable colour scale on the map just opened by the geoid stress tool."""
        v = self.open_item("grid", path)
        if v is None:
            return
        from .dialogs.geoid_stress import map_style
        key = data.get("key", "divergence")
        cmap, lo, hi = map_style(key, v.item.z)
        st = v.settings
        rev = cmap.endswith("_r") and cmap not in COLORMAPS
        st.cmap, st.reverse_cmap = (cmap[:-2] if rev else cmap), rev
        st.auto_limits, st.vmin, st.vmax = False, lo, hi
        st.colorbar_label = v.item.units or st.colorbar_label
        v.overlay_stress = data
        v.redraw()
        if self.tabs.currentWidget() is v:
            self.props.bind(v)

    def _grid_points_file(self, path):
        d = self.run_op("grid_data")
        if d is not None and hasattr(d, "load"):
            d.load(path)

    def check_updates(self):
        from .dialogs.update_dialog import UpdateDialog
        dlg = UpdateDialog(self.state, self, None, self.theme)
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        dlg.show()
        return dlg

    def import_forward_model(self):
        """Text files of forward models: 3-D prisms become a prism model, a 2-D mesh a section grid and a profile."""
        from ..io import forward_files as FWD
        from ..io import projects as PJ
        p, _ = QFileDialog.getOpenFileName(self, "Forward model file (2dMan, g3dfor or m3dfor)", self.state.folder,
                                           "Text (*.txt *.dat);;All files (*)")
        if not p:
            return
        try:
            kind = FWD.detect(p)
            base = os.path.splitext(p)[0]
            if kind in ("g3dfor", "m3dfor"):
                if kind == "g3dfor":
                    model, note = FWD.read_g3dfor(p), "Lengths in km, densities converted from kg/m3 to g/cm3."
                else:
                    model, cr = FWD.read_m3dfor(p)
                    note = ("Magnetisation EI / 100 A/m, so that the field comes out in nT."
                            + (f" The constant CR = {cr:g} nT of the file is not part of the model." if cr else ""))
                out = base + ".pmod"
                self.state.add_model(out, model)
                self.open_item("model", out)
                QMessageBox.information(self, APP_NAME, f"Imported {len(model.prisms)} prisms into "
                                                        f"{os.path.basename(out)}.\n{note}")
                return
            mesh = FWD.read_2dman(p)
            xs, gz = FWD.forward_2dman(mesh)
            sec = FWD.section_grid_2dman(mesh)
            gpath = base + "_section.grd"
            self.state.save_result(sec, gpath, "surfer_ascii", add=True)
            from ..core.profiles import Profile
            prof = Profile(xs, np.zeros_like(xs), {"gravity_mGal": gz}, os.path.basename(base))
            ppath = base + "_gravity.csv"
            PJ.write_profiles_csv(ppath, prof)
            self.state.add_profile(ppath, [prof])
            self.open_item("grid", gpath)
            self.open_item("profile", ppath)
            QMessageBox.information(self, APP_NAME, "The 2-D mesh is shown as a section grid (y = minus depth) and its "
                                                    "gravity (lengths in km, densities in kg/m3, stations at the "
                                                    "cell centres), as a profile. For modelling and inversion open "
                                                    "2-D Modeling.")
        except Exception as exc:
            QMessageBox.critical(self, APP_NAME, f"Cannot import the file:\n{exc}")

    def _points_overlay(self, grid_path, pts):
        v = self.open_item("grid", grid_path)
        if v is not None and pts is not None and len(pts[0]):
            v.overlay_points = (np.asarray(pts[0]), np.asarray(pts[1]), np.asarray(pts[2]))
            v.overlay_label = pts[3] if len(pts) > 3 else "value"
            v.redraw()

    def _euler_overlay(self, grid_path, sol):
        v = self.open_item("grid", grid_path)
        if v is not None and len(sol):
            v.overlay_points = (sol.x, sol.y, sol.depth)
            v.overlay_label = "Euler depth"
            v.redraw()
