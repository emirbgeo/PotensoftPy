import os

import numpy as np
import pytest

from potensoft.core.grid import Grid
from potensoft.core.prism import Prism, PrismModel
from potensoft.core.profiles import Profile
from potensoft.io import grids as GI
from potensoft.io import projects as PJ


@pytest.fixture
def g():
    rng = np.random.default_rng(5)
    z = rng.normal(size=(23, 31)) * 50 + 1234.5
    z[4, 7] = np.nan
    return Grid(z, 412345.5, 418345.5, 4400100.25, 4404500.25, name="t.grd")


@pytest.mark.parametrize("fmt,tol", [("surfer_ascii", 1e-9), ("surfer6", 1e-4), ("geosoft4", 1e-4),
                                     ("npz", 0.0), ("xyz", 1e-9)])
def test_round_trips(tmp_path, g, fmt, tol):
    p = str(tmp_path / f"a_{fmt}.grd")
    if fmt == "npz":
        p = str(tmp_path / "a.npz")
    if fmt == "xyz":
        p = str(tmp_path / "a.dat")
    GI.write_grid(p, g, fmt)
    h = GI.read_grid(p)
    assert h.shape == g.shape
    assert np.allclose([h.xmin, h.xmax, h.ymin, h.ymax], [g.xmin, g.xmax, g.ymin, g.ymax], rtol=1e-12)
    m = np.isfinite(g.z)
    assert np.array_equal(np.isfinite(h.z), m)
    assert np.allclose(h.z[m], g.z[m], rtol=tol, atol=0)


def test_geosoft_2byte_quantisation(tmp_path, g):
    p = str(tmp_path / "s.grd")
    GI.write_geosoft(p, g, 2)
    h = GI.read_grid(p)
    rng = np.nanmax(g.z) - np.nanmin(g.z)
    m = np.isfinite(g.z)
    assert np.max(np.abs(h.z[m] - g.z[m])) <= rng / 29490 * 0.51 + 1e-9
    assert np.isnan(h.z[4, 7])


def test_geosoft_kx_minus_one(tmp_path):
    """A column-oriented Geosoft grid (kx = -1), as Potensoft wrote."""
    z = np.arange(12.0).reshape(3, 4)   # ny=3, nx=4
    import struct
    head = bytearray(512)
    struct.pack_into("<5i7d", head, 0, 4, 1, 3, 4, -1, 10.0, 20.0, 100.0, 200.0, 0.0, 0.0, 1.0)
    p = str(tmp_path / "k.grd")
    with open(p, "wb") as f:
        f.write(bytes(head))
        f.write(z.T.astype("<f4").tobytes())   # columns one after the other
    h = GI.read_grid(p)
    assert h.shape == (3, 4) and np.allclose(h.z, z)
    assert np.isclose(h.dx, 20.0) and np.isclose(h.dy, 10.0)


def test_surfer_blanks_and_header(tmp_path, g):
    p = str(tmp_path / "b.grd")
    GI.write_surfer_ascii(p, g)
    with open(p) as f:
        lines = f.read().split("\n")
    assert lines[0] == "DSAA" and lines[1] == "31 23"
    assert "412345.5" in lines[2]            # not rounded with %i
    assert "1.70141e+38" in open(p).read()


def test_detect_format_errors(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"\x99\x99\x99\x99")
    with pytest.raises(ValueError):
        GI.detect_format(str(p))


def test_read_surfer_rejects_bad_file(tmp_path):
    p = tmp_path / "bad.grd"
    p.write_text("DSAA\n3 3\n0 1\n0 1\n0 1\n1 2 3\n")
    with pytest.raises(ValueError):
        GI.read_surfer_ascii(str(p))


def test_legacy_project_round_trip(tmp_path):
    proj = PJ.Project(name="p", path=str(tmp_path), grids=["a.grd", "b.grd"], models=["m.mod"], profiles=["x.xy"])
    path = str(tmp_path / "p.prj")
    PJ.write_legacy_project(path, proj)
    text = open(path).read().splitlines()
    assert text[0] == "Potensoft Project" and text[6].startswith("-----") and text[7].split() == ["2", "1", "1"]
    back = PJ.read_project(path)
    assert back.grids == ["a.grd", "b.grd"] and back.models == ["m.mod"] and back.profiles == ["x.xy"]


def test_json_project_round_trip(tmp_path):
    proj = PJ.Project(name="p", grids=["a.grd"], settings={"cmap": "viridis"})
    path = str(tmp_path / "p.pspy")
    PJ.write_project(path, proj)
    back = PJ.read_project(path)
    assert back.grids == ["a.grd"] and back.settings["cmap"] == "viridis"
    assert back.path == str(tmp_path)


def test_model_files_round_trip(tmp_path):
    m = PrismModel(prisms=[Prism(2.5, 3.25, 1.5, 0.5, 0.25, 1.75, density=0.3, magnetization=1.2, name="A"),
                           Prism(6.0, 7.0, 2.0, 1.0, 0.5, 2.5, density=-0.2, name="B")],
                   xmin=0, xmax=10, ymin=0, ymax=12, nx=41, ny=49, field_inc=55, field_dec=4)
    pj = str(tmp_path / "m.pmod")
    PJ.write_model(pj, m)
    back = PJ.read_model(pj)
    assert back.prisms[0].density == 0.3 and back.prisms[1].name == "B" and back.nx == 41
    pl = str(tmp_path / "m.mod")
    PJ.write_legacy_model(pl, m)
    leg = PJ.read_model(pl)
    assert len(leg.prisms) == 2
    for a, b in zip(m.prisms, leg.prisms):
        assert np.allclose([a.east, a.north, a.size_east, a.size_north, a.top, a.bottom],
                           [b.east, b.north, b.size_east, b.size_north, b.top, b.bottom])
    assert (leg.nx, leg.ny, leg.xmin, leg.xmax, leg.ymin, leg.ymax) == (41, 49, 0, 10, 0, 12)


def test_read_original_potensoft_model_text(tmp_path):
    # written exactly the way write_mod.m formats it (integers)
    txt = ("Number of Prisms: 2\nNumber of Field Points in X Direction: 30\n"
           "Number of Field Points in Y Direction: 40\nInitial and Final Coordinates along X-axis: 0 30\n"
           "Initial and Final Coordinates along Y-axis: 0 40\nPrisms Depths: 1 2 3 5\n"
           "Prisms X Locations: 5 10 8 20\nPrisms Y Locations: 4 12 9 30")
    p = tmp_path / "o.mod"
    p.write_text(txt)
    m = PJ.read_model(str(p))
    a, b = m.prisms
    assert (a.top, a.bottom, b.top, b.bottom) == (1, 3, 2, 5)
    assert (a.north, a.size_north, a.east, a.size_east) == (6.5, 3, 6.5, 5)


def test_profiles_round_trip(tmp_path):
    p1 = Profile(np.array([0.0, 1, 2]), np.array([0.0, 0, 0]), {"a": np.array([1.0, 2, 3])})
    p2 = Profile(np.array([0.0, 1]), np.array([5.0, 5]), {"b": np.array([7.0, 8])})
    path = str(tmp_path / "p.xy")
    PJ.write_profiles(path, [p1, p2])
    back = PJ.read_profiles(path)
    assert len(back) == 2 and len(back[1]) == 2
    assert np.allclose(back[0].values["profile 1"], [1, 2, 3])


def test_legacy_zero_padded_profiles_are_trimmed(tmp_path):
    data = np.array([[0, 1, 2, 0], [0, 0, 0, 0], [5, 6, 7, 0],
                     [0, 1, 2, 3], [1, 1, 1, 1], [9, 9, 9, 9]], dtype=float)
    path = tmp_path / "l.xy"
    np.savetxt(path, data)
    back = PJ.read_profiles(str(path))
    assert len(back[0]) == 3 and len(back[1]) == 4
