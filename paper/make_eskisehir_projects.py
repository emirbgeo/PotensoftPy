"""Build the 2D and 3D projects of the Eskisehir example from the data workbook, as the import windows of the program do.

    python paper/make_eskisehir_projects.py [--folder paper/data/eskisehir] [--out paper/data/eskisehir]

The models use the 445 stations (type S in the sheet Anomalies).  The 12 bases (type B) serve the drift and the tie to
the absolute datum only, so they are not data of a model.  Every setting that is not named here is the default.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from potensoft.model2d.data import read_table_rows, survey_from_rows
from potensoft.model2d.inversion import InversionSettings, invert
from potensoft.model2d.project import Project2D
from potensoft.model3d.data import from_survey2d
from potensoft.model3d.mesh import MeshSettings3D, build_mesh3d
from potensoft.model3d.model import Model3D
from potensoft.model3d.project import Project3D

WORKBOOK = "Eskisehir_gravity_reduced.xlsx"
COLUMNS = dict(station="Point", x="Easting UTM36N (m)", y="Northing UTM36N (m)", z="H orthometric (m)",
               grav="Complete Bouguer anomaly (mGal)")
SETTINGS = dict(kind="grav", method="occam", norm="L2", uncertainty=0.5, lower=-0.5, upper=0.5)


def stations(folder, types=("S",)):
    """The lines L1 to L5 from the workbook, with the points of the given types."""
    header, rows = read_table_rows(os.path.join(folder, WORKBOOK), sheet="Anomalies")
    kind = header.index("Type (B/S)")
    return survey_from_rows(header, [r for r in rows if r[kind] in types], {k: header.index(v) for k, v in COLUMNS.items()},
                            line_from_station=True, source=WORKBOOK)


def project_2d(survey):
    p = Project2D(survey=survey)
    p.inversion["grav"] = InversionSettings(**SETTINGS)
    for ln in survey.lines:
        invert(ln, p.model(ln.name), p.inversion["grav"])
    return p


def project_3d(survey):
    sv = from_survey2d(survey)
    sv.name = "Eskisehir_L1-L5"
    m = Model3D.new(build_mesh3d(sv, MeshSettings3D(cell_x=1000.0, cell_y=1000.0, start_h=500.0)))
    s = InversionSettings(**SETTINGS, depth_beta=2.0)
    m.set_limits("grav", s.lower, s.upper)
    invert(sv, m, s)
    return Project3D(survey=sv, model=m, settings={"grav": s})


def main():
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "eskisehir")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--folder", default=here, help="folder with the data workbook")
    ap.add_argument("--out", default=here, help="folder for the two project files")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sv = stations(a.folder)
    p2 = project_2d(sv)
    p2.save(os.path.join(a.out, "Eskisehir_L1-L5_2D.p2d"))
    p3 = project_3d(sv)
    p3.save(os.path.join(a.out, "Eskisehir_L1-L5_3D.p3d"))
    for ln in sv.lines:
        r = p2.models[ln.name].results["grav"]
        print(f"{ln.name}: {len(ln)} stations, {p2.models[ln.name].mesh.n} cells, rms misfit {r['stats']['rms']:.2f} mGal")
    r = p3.model.results["grav"]
    print(f"3D: {len(p3.survey)} stations, {p3.model.mesh.n} cells, rms misfit {r['stats']['rms']:.2f} mGal, shift {r['dc']:.2f} mGal")


if __name__ == "__main__":
    main()
