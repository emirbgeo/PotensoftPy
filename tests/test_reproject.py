"""Global model grids in longitude/latitude to grids in metres (potensoft.core.reproject)."""
import numpy as np
import pytest

from potensoft.core import reproject as RP
from potensoft.gravred.geodesy import CRS

L = 150e3


def field(x, y):
    return 30 * np.sin(2 * np.pi * x / L) * np.cos(2 * np.pi * y / L) + 1e-4 * x


def marmara(step=0.02):
    """The Istanbul study area (25.5 to 30.1 E, 39.1 to 42.5 N) with a field known in UTM 35N."""
    lon = np.arange(25.5, 30.1 + 1e-9, step)
    lat = np.arange(39.1, 42.5 + 1e-9, step)
    LO, LA = np.meshgrid(lon, lat)
    X, Y = CRS.utm(35, True).from_geographic(LO, LA)
    return RP.GeographicGrid(lon, lat, field(X, Y), "synthetic", "mGal")


def test_zone_and_spacing():
    assert RP.utm_zone_for(27.75, 40.8) == (35, True)       # study area centre
    assert RP.utm_zone_for(29.0, 41.0) == (35, True)        # Istanbul
    assert RP.utm_zone_for(30.5, 39.8) == (36, True)        # Eskisehir
    assert RP.utm_zone_for(-3.0, -10.0) == (30, False)
    assert RP.nice_spacing(2224.0) == 2000.0                 # 0.02 degree
    assert RP.nice_spacing(3706.0) == 2500.0                 # 2 arc minutes (WGM2012)
    assert RP.nice_spacing(1853.0) == 1000.0
    assert RP.nice_spacing(5000.0) == 5000.0


@pytest.mark.parametrize("order,interior,overall", [(3, 1e-3, 0.02), (1, 0.1, 0.1)])
def test_projected_values_match_the_field(order, interior, overall):
    g = RP.project_grid(marmara(), CRS.utm(35, True), order=order)
    assert g.dx == pytest.approx(2000.0) and g.dy == pytest.approx(2000.0)
    assert not np.isnan(g.z).any()
    X, Y = g.meshgrid()
    err = np.abs(g.z - field(X, Y))
    assert err[5:-5, 5:-5].max() < interior and err.max() < overall
    assert "UTM zone 35" in g.meta["crs"] and g.name == "synthetic_utm35N"


def test_extent_inside_and_all():
    src = marmara()
    crs = CRS.utm(35, True)
    outer, inner = RP.footprint(src, crs)
    gi = RP.project_grid(src, crs, extent="inside")
    ga = RP.project_grid(src, crs, extent="all")
    assert inner[0] <= gi.xmin and gi.xmax <= inner[1] and inner[2] <= gi.ymin and gi.ymax <= inner[3]
    assert ga.xmin <= outer[0] and ga.xmax >= outer[1] and ga.ymin <= outer[2] and ga.ymax >= outer[3]
    frac = np.isnan(ga.z).mean()
    assert 0 < frac < 0.15                                   # blank corners only
    assert np.isfinite(ga.z[ga.ny // 2, ga.nx // 2])


def test_blanks_stay_blank_and_do_not_spread():
    src = marmara()
    src.z[50:60, 80:90] = np.nan
    g = RP.project_grid(src, CRS.utm(35, True), order=3)
    n = int(np.isnan(g.z).sum())
    assert 0 < n < 200


def test_read_icgem_gdf_with_height_column(tmp_path):
    src = marmara(0.1)
    p = tmp_path / "eigen.gdf"
    with open(p, "w") as f:
        f.write("generating_institute gfz\nmodelname EIGEN-6C4\nfunctional gravity_disturbance\nunit mgal\n"
                "max_used_degree 2190\n\n long lat h_over_ell gravity_disturbance\n end_of_head =============\n")
        for i in range(len(src.lat) - 1, -1, -1):
            for j, lo in enumerate(src.lon):
                f.write(f"{lo:10.4f} {src.lat[i]:10.4f} 0.000 {src.z[i, j]:14.6f}\n")
    g = RP.read_geographic(str(p))
    assert g.meta["modelname"] == "EIGEN-6C4" and g.units == "mgal"
    assert g.z.shape == src.z.shape and np.allclose(g.z, src.z, atol=1e-6)


def test_read_text_grid_value_column_and_degrees_check(tmp_path):
    src = marmara(0.1)
    LO, LA = np.meshgrid(src.lon, src.lat)
    p = tmp_path / "wgm2012.xyz"
    np.savetxt(p, np.column_stack([LO.ravel(), LA.ravel(), 2 * src.z.ravel(), src.z.ravel()]), fmt="%.6f",
               header="lon lat bouguer_x2 bouguer")
    assert np.allclose(RP.read_geographic(str(p)).z, src.z, atol=1e-5)          # last column by default
    assert np.allclose(RP.read_geographic(str(p), 2).z, 2 * src.z, atol=1e-5)   # third column
    with pytest.raises(ValueError):
        RP.read_geographic(str(p), 7)
    from potensoft.core.grid import Grid
    from potensoft.io import grids as GI
    deg = tmp_path / "deg.grd"
    GI.write_grid(str(deg), Grid(src.z, src.lon[0], src.lon[-1], src.lat[0], src.lat[-1]), "surfer6")
    assert np.allclose(RP.read_geographic(str(deg)).z, src.z, atol=1e-4)
    metres = tmp_path / "m.grd"
    GI.write_grid(str(metres), Grid(src.z, 400000, 700000, 4300000, 4700000), "surfer6")
    with pytest.raises(ValueError, match="not degrees"):
        RP.read_geographic(str(metres))
    scattered = tmp_path / "scattered.xyz"
    rng = np.random.default_rng(0)
    np.savetxt(scattered, np.column_stack([rng.uniform(26, 29, 300), rng.uniform(40, 41, 300), rng.normal(size=300)]))
    with pytest.raises(ValueError, match="Grid Data"):
        RP.read_geographic(str(scattered))


def test_transverse_mercator_target_and_geographic_refused():
    src = marmara(0.05)
    g = RP.project_grid(src, CRS.tm3(27.0), 2500.0)
    assert g.dx == pytest.approx(2500.0) and not np.isnan(g.z).any()
    with pytest.raises(ValueError):
        RP.project_grid(src, CRS("geographic"))
