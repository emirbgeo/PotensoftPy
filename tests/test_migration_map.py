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
