"""Every one of the 209 MATLAB files of Potensoft 1.0 maps to an existing Python object."""
import csv
import importlib
import os
import re

import pytest

DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")


def _rows():
    with open(os.path.join(DOCS, "migration_map.csv"), newline="") as f:
        return list(csv.DictReader(f))


def test_every_matlab_file_is_mapped():
    names = {l.strip() for l in open(os.path.join(DOCS, "matlab_files.txt")) if l.strip()}
    mapped = {r["matlab_file"] for r in _rows() if r["python_target"]}
    assert len(names) == 209
    assert names == mapped


def _resolve(target):
    mod, _, attr = target.partition(":")
    obj = importlib.import_module(mod)
    m = re.match(r"(\w+)\['([^']+)'\]$", attr)
    if m:
        return getattr(obj, m.group(1))[m.group(2)]
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


@pytest.mark.parametrize("row", _rows(), ids=lambda r: r["matlab_file"])
def test_target_exists(row):
    assert _resolve(row["python_target"]) is not None


def test_every_test_named_in_the_bug_report_exists():
    """Traceability: 33 issues, each with a test that exists, except the retired one."""
    here = os.path.dirname(os.path.abspath(__file__))
    source = "".join(open(os.path.join(here, f), encoding="utf-8").read()
                     for f in os.listdir(here) if f.startswith("test_") and f.endswith(".py"))
    files = {f[:-3] for f in os.listdir(here)}
    rows = {}
    with open(os.path.join(DOCS, "BUG_REPORT.md"), encoding="utf-8") as f:
        for line in f:
            m = re.match(r"\|\s*(\d+)\s*\|\s*[ABC]\s*\|", line)
            if m:
                rows[int(m.group(1))] = re.split(r"(?<!\\)\|", line)[-2].strip()
    assert sorted(rows) == list(range(1, 34))
    for n, cell in rows.items():
        if n == 31:
            assert cell.startswith("none")
            continue
        for name in cell.split(","):
            name = name.strip()
            stem = "test_" + name if name.startswith("bug") else name.rstrip("*")
            assert stem in files or f"def {stem}" in source, (n, name)
