"""The How to Use guide, the credit lines, menu labels and the files the program may mention."""
import os
import re
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUIDE = os.path.join(ROOT, "docs", "HOW_TO_USE.md")

CREDIT = ("This application was migrated and created by Assist. Prof. Dr. Emir Balkan with the help of "
          "Claude AI Opus 5.5.")
AUTHOR_LINE = ("Assist. Prof. Dr. Emir Balkan, Eskişehir Technical University, Institute of Earth and Space "
               "Sciences, Eskişehir/Türkiye")


def _guide():
    with open(GUIDE, encoding="utf-8") as f:
        return f.read()


def test_credit_lines_are_the_agreed_text():
    import potensoft
    assert potensoft.CREDIT == CREDIT
    assert potensoft.AUTHOR_LINE == AUTHOR_LINE
    text = _guide()
    assert CREDIT in text and AUTHOR_LINE in text
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
        readme = f.read()
    assert CREDIT in readme and AUTHOR_LINE in readme


def test_tool_reference_is_up_to_date():
    import importlib.util
    spec = importlib.util.spec_from_file_location("mtr", os.path.join(ROOT, "packaging", "make_tool_reference.py"))
    mtr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mtr)
    text = _guide()
    block = text[text.index(mtr.START):text.index(mtr.END) + len(mtr.END)]
    assert block == mtr.tool_reference(), "run: python packaging/make_tool_reference.py"


def test_every_tool_is_in_the_guide():
    from potensoft.gui.operations import OPERATIONS
    text = _guide()
    missing = [op.id for op in OPERATIONS.values() if op.menu[-1] not in text]
    assert not missing
    assert all(op.help for op in OPERATIONS.values())


def test_guide_chapters_the_windows_jump_to():
    from potensoft.gui.widgets.docviewer import headings
    titles = [t for _, t in headings(_guide())]
    for start in ("7. 2-D Profile Modelling", "8. 3-D Mesh Modelling"):
        assert any(t.startswith(start) for t in titles)
    for n in range(1, 12):
        assert any(t.startswith(f"{n}. ") for t in titles), n


def test_guide_pictures_exist():
    for name in re.findall(r"\]\((images/[^)]+)\)", _guide()):
        assert os.path.exists(os.path.join(ROOT, "docs", name)), name


def test_no_new_markers_in_menu_labels():
    from potensoft.gui.operations import OPERATIONS
    assert not [op.id for op in OPERATIONS.values() if any("(new" in part.lower() for part in op.menu)]
    pat = re.compile(r"""["'][^"'\n]*\(new\)["']""", re.I)
    hits = []
    for folder, _, files in os.walk(os.path.join(ROOT, "potensoft", "gui")):
        for fn in files:
            if fn.endswith(".py"):
                with open(os.path.join(folder, fn), encoding="utf-8") as f:
                    hits += [f"{fn}: {m}" for m in pat.findall(f.read())]
    assert not hits


def _tracked_text_files():
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        files = out.split()
    except Exception:
        files = []
        for folder, dirs, names in os.walk(ROOT):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("build", "dist", "__pycache__")]
            files += [os.path.relpath(os.path.join(folder, n), ROOT) for n in names]
    keep = (".py", ".md", ".txt", ".toml", ".yml", ".yaml", ".spec", ".bat", ".cfg", ".ini", ".csv", ".json")
    return [f for f in files if f.endswith(keep) and not f.startswith("tests" + os.sep) and not f.startswith("tests/")]


def test_no_commercial_program_is_named():
    """PotensoftPy names the scientists whose equations it uses, never a commercial program."""
    banned = bytes([122, 111, 110, 100]).decode()      # the name is kept out of the repository, even here
    hits = []
    for rel in _tracked_text_files():
        path = os.path.join(ROOT, rel)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8", errors="ignore") as f:
            if banned in f.read().lower():
                hits.append(rel)
    assert not hits


def test_old_modelling_formats_are_gone():
    from potensoft.model2d import data as d2
    from potensoft.model3d import data as d3
    z = bytes([122, 111, 110, 100]).decode()
    for mod, names in ((d2, (f"read_{z}_gm", f"write_{z}_gm", "GM_ALIASES")), (d3, ("read_gm3", "write_gm3"))):
        for n in names:
            assert not hasattr(mod, n), n


def test_doc_viewer_jumps_to_the_modelling_chapters(qtbot):
    pytest.importorskip("PySide6")
    from potensoft.gui.widgets.docviewer import DocViewer
    v = DocViewer("HOW_TO_USE.md", None, "7. 2-D Profile Modelling")
    qtbot.addWidget(v)
    assert v.toc.count() > 100
    assert v.view.textCursor().block().text().startswith("7. 2-D Profile Modelling")
    assert v.goto("8. 3-D Mesh Modelling")
    assert v.view.textCursor().block().text().startswith("8. 3-D Mesh Modelling")
    assert v.goto("Grid Info")
    assert v.view.textCursor().block().text() == "Grid Info"
    assert not v.goto("no such heading")


def test_about_dialog_and_start_page_show_the_credits(qtbot):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QLabel, QTextBrowser
    from potensoft.gui.dialogs.tools import AboutDialog
    from potensoft.gui.main_window import MainWindow
    a = AboutDialog()
    qtbot.addWidget(a)
    shown = " ".join(w.toPlainText() for w in a.findChildren(QTextBrowser)) + " ".join(
        w.text() for w in a.findChildren(QLabel))
    shown = re.sub(r"<[^>]+>", "", shown)
    assert CREDIT in shown and AUTHOR_LINE in shown
    w = MainWindow()
    qtbot.addWidget(w)
    labels = " ".join(l.text() for l in w.welcome.findChildren(QLabel))
    assert CREDIT in labels and AUTHOR_LINE in labels


def test_added_tools_are_marked_and_documented():
    from potensoft.gui.operations import ADDED_TOOLS, OPERATIONS
    assert ADDED_TOOLS <= set(OPERATIONS) and len(OPERATIONS) - len(ADDED_TOOLS) == 99
    assert not [i for i in ADDED_TOOLS if OPERATIONS[i].legacy]        # a tool is from Potensoft or added, not both
    assert _guide().count("added to Potensoft 1.0") >= len(ADDED_TOOLS)


def test_help_menu_documents_exist():
    import inspect
    from potensoft.gui.main_window import MainWindow
    names = re.findall(r'"([A-Z0-9_]+\.md)"', inspect.getsource(MainWindow._build_menus))
    assert len(names) >= 9 and all(os.path.exists(os.path.join(ROOT, "docs", n)) for n in names)
    assert set(names) == {n for n in os.listdir(os.path.join(ROOT, "docs")) if n.endswith(".md")}
