"""The release packaging scripts run on a Windows console (cp1252), where a first tag push once failed."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_collect_licenses_on_a_cp1252_console(tmp_path):
    env = dict(os.environ, PYTHONIOENCODING="cp1252", PYTHONUTF8="0")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "packaging", "collect_licenses.py"), str(tmp_path)],
                       cwd=ROOT, env=env, capture_output=True, timeout=300)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")[-2000:]
    import potensoft
    notices = (tmp_path / "THIRD_PARTY_NOTICES.txt").read_text(encoding="utf-8")
    assert potensoft.CREDIT in notices and potensoft.AUTHOR_LINE in notices
    for name in ("LICENSE", "NOTICE"):          # PotensoftPy's own terms go next to the program
        assert (tmp_path / name).read_bytes() == open(os.path.join(ROOT, name), "rb").read()


def test_licence_files_agree():
    import hashlib
    read = lambda name: open(os.path.join(ROOT, name), encoding="utf-8").read()
    text = read("LICENSE")
    assert "GNU GENERAL PUBLIC LICENSE" in text and "Version 3, 29 June 2007" in text
    # the verbatim text (line endings aside): the licence may be copied but not changed
    assert hashlib.sha256(text.replace("\r\n", "\n").encode()).hexdigest() == \
        "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986"
    assert 'license = "GPL-3.0-only"' in read("pyproject.toml")
    notice = read("NOTICE")
    assert "SPDX-License-Identifier: GPL-3.0-only" in notice and "Dikmen" in notice
    for path in ("potensoft/core/gridding.py", "packaging/licenses/gridfit_license.txt", "paper/data/eskisehir/"):
        assert path in notice and os.path.exists(os.path.join(ROOT, path)), path


def test_release_notes_exist_for_this_version():
    import potensoft
    assert os.path.exists(os.path.join(ROOT, "docs", "release_notes", f"v{potensoft.__version__}.md"))
