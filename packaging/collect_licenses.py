"""Collect the licence files of every runtime dependency for a binary release.

Usage:  python packaging/collect_licenses.py DEST_FOLDER

Walks the dependency tree of the packages in requirements.txt (extras are
ignored), copies each distribution's licence, copying and notice files into
DEST_FOLDER/licenses/<distribution>/ and writes DEST_FOLDER/THIRD_PARTY_NOTICES.txt
with name, version and licence of each component.  Files that must be added by
hand (packaging/licenses/*) are copied too.  Exits with status 1 when a required
hand added file is missing, so a public release cannot go out without it.
"""
from __future__ import annotations

import importlib.metadata as md
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("LICEN", "COPYING", "NOTICE", "AUTHORS")
REQUIRED_MANUAL = {
    "gridfit_license.txt": "BSD licence of John D'Errico's gridfit (copy license.txt from the "
                           "MATLAB File Exchange download of 'Surface Fitting using gridfit', id 8998)",
    "qt/LGPL-3.0.txt": "GNU LGPL version 3 text (Qt for Python is used under it)",
    "qt/GPL-3.0.txt": "GNU GPL version 3 text (the LGPL version 3 refers to it)",
}


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _requirement_names(lines):
    out = []
    for line in lines:
        line = line.split("#", 1)[0].strip()
        if not line or ";" in line and "extra" in line.split(";", 1)[1]:
            continue
        m = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", line)
        if m:
            out.append(m.group(0))
    return out


def runtime_distributions():
    todo = _requirement_names((ROOT / "requirements.txt").read_text().splitlines())
    seen = {}
    while todo:
        name = todo.pop()
        key = _norm(name)
        if key in seen:
            continue
        try:
            dist = md.distribution(name)
        except md.PackageNotFoundError:
            continue
        seen[key] = dist
        todo.extend(_requirement_names(dist.requires or []))
    return [seen[k] for k in sorted(seen)]


def licence_text(dist) -> str:
    meta = dist.metadata
    expr = meta.get("License-Expression")
    if expr:
        return expr
    classifiers = [c.split("::")[-1].strip() for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
    if classifiers:
        return "; ".join(classifiers)
    lic = (meta.get("License") or "").strip().splitlines()
    if lic and len(lic[0]) < 60 and not re.match(r"(copyright|=|license agreement)", lic[0], re.I):
        return lic[0]
    return "see licence files"


def main(dest: str) -> int:
    dest = Path(dest)
    lic_root = dest / "licenses"
    lic_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for dist in runtime_distributions():
        name = dist.metadata["Name"]
        copied = 0
        for f in dist.files or []:
            if any(k in f.name.upper() for k in KEYS) and not f.name.endswith((".py", ".pyc")):
                src = Path(dist.locate_file(f))
                if src.is_file():
                    target = lic_root / name / f.name
                    n = 1
                    while target.exists():
                        n += 1
                        target = lic_root / name / f"{f.stem}_{n}{f.suffix}"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, target)
                    copied += 1
        rows.append((name, dist.version, licence_text(dist), copied))

    missing = []
    for fname in ("LICENSE", "NOTICE"):                    # PotensoftPy's own terms, next to the program
        if (ROOT / fname).is_file():
            shutil.copy2(ROOT / fname, dest / fname)
        else:
            missing.append(f"{fname} in the repository root")
    manual = ROOT / "packaging" / "licenses"
    for fname, what in REQUIRED_MANUAL.items():
        src = manual / fname
        if src.is_file():
            (lic_root / fname).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, lic_root / fname)
        else:
            missing.append(f"{fname}: {what}")
    for extra in sorted(manual.glob("*.txt")):
        if extra.name not in REQUIRED_MANUAL and extra.name.lower() != "readme.txt":
            shutil.copy2(extra, lic_root / extra.name)

    sys.path.insert(0, str(ROOT))
    from potensoft import AUTHOR_LINE, CREDIT
    lines = [
        "PotensoftPy third party notices",
        "",
        CREDIT,
        AUTHOR_LINE,
        "",
        "PotensoftPy is a Python migration of Potensoft 1.0, (c) 2009 M. Ozgu Arisoy and Unal Dikmen,",
        "Ankara University (Computers & Geosciences 37 (2011) 935 to 942, doi:10.1016/j.cageo.2011.02.008).",
        "PotensoftPy itself is released under the GNU GPL version 3 (files LICENSE and NOTICE).",
        "gridfit port after John D'Errico (2006), BSD licence (licenses/gridfit_license.txt).",
        "Elevation tiles downloaded at run time (not bundled): Terrain Tiles on AWS; SRTM data courtesy",
        "of the U.S. Geological Survey, ETOPO1 courtesy of NOAA.",
        "",
        "Bundled Python components (name, version, licence; texts in licenses/<name>/):",
        "",
    ]
    for name, ver, lic, n in rows:
        lines.append(f"  {name} {ver}: {lic}" + ("" if n else "   (no licence file shipped in the wheel)"))
    lines += [
        "",
        "Qt for Python (PySide6, shiboken6) and the Qt libraries are used under the GNU LGPL version 3",
        "(texts in licenses/qt/). They are kept as separate, replaceable files inside the program",
        "folder. Qt source code: https://download.qt.io/official_releases/ and",
        "https://code.qt.io/cgit/pyside/pyside-setup.git/",
    ]
    (dest / "THIRD_PARTY_NOTICES.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if missing:
        print("\nMISSING required licence files (packaging/licenses/ unless stated):", *missing, sep="\n  ", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    # The notices hold non-ASCII text (the credit line); a Windows console may use cp1252.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
