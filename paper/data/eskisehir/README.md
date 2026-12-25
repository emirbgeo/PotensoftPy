# Eskişehir gravity survey (2015)

Land gravity data across the Eskişehir Basin (NW Anatolia, Türkiye), used for Section 3.4 and Fig. 6 of
the PotensoftPy paper. Five roughly north–south lines (L1 to L5), 445 stations and 12 bases, measured
with a Scintrex CG-5 gravimeter between August and September 2015 (580 readings). Coordinates are
WGS84 UTM zone 36N; heights are orthometric, from RTK GNSS. The base network was tied in 2017 to the
absolute base of the General Directorate of Mineral Research and Exploration (MTA), g = 979943.599 mGal,
through base L5-B1.

| File | Content |
|---|---|
| `Eskisehir_gravity_reduced.xlsx` | The reduction from readings to the complete Bouguer anomaly. **Settings**: absolute datum, every reduction step and its parameters, comparisons and density estimates. **Anomalies**: one row per station and base with coordinates, heights, observed gravity, normal gravity, every correction, the terrain correction in three zones and the anomalies; the column *Published grid at station (applsci-2142081)* holds the Bouguer grid of Balkan and Tün (2023) sampled at the stations. **Bases**, **Drift**: the least squares base network and the daily drift. **Readings**: all 580 gravimeter readings. |
| `Eskisehir_L1-L5_2D.p2d` | PotensoftPy 2D project: the stations of the five lines, their meshes and their models, inverted with the settings of the paper. |
| `Eskisehir_L1-L5_3D.p3d` | PotensoftPy 3D project: the 445 stations, the prism mesh and the model, inverted with the settings of the paper. |

How the counts fit together: 580 readings are 445 at stations, 132 at the 12 bases and 3 at a point without coordinates
(X21, field name L2-B1-10 on 21 August 2015), which only helps to fix the drift of that day. The anomaly values, the
2D and the 3D models use the 445 stations. The bases serve the drift and the tie to the absolute datum only; four of
them stand at points of the lines (column *Also station*) and count as bases, not as stations. Two points of line L4
(P84 and P85) were read but have no recorded position, so they are not part of the data.

Where the numbers come from: the workbook was computed with Python scripts (normal gravity at the station height in
closed form, from Boule 0.7.0; terrain correction from SRTM tiles of 1", which are not included). The program's own gravity
reduction, started from the 580 readings in the column *Reading at ground mark (mGal)* (the CG-5 reading after the
gravimeter's own tide correction, plus 0.3086 mGal per metre of instrument height), the value of base L5-B1 and the terrain corrections of the workbook, gives the
same observed gravity to 0.03 µGal and the same complete Bouguer anomaly to 7.3 µGal at most; the latter difference is
that of its second order height correction. With its own terrain correction from the same tiles the complete Bouguer
anomaly agrees to 0.015 mGal rms and 0.06 mGal at most. The first lines printed by the command below show these
comparisons; the last one needs `--dem download`, which fetches 20 elevation tiles, or `--dem <folder>`. The tie
to the absolute base (18 readings in 2017) enters as one value; its readings are not included.

Regenerate every number of Section 3.4 and Fig. 6 with

    python paper/reproduce_figures.py --out results --eskisehir paper/data/eskisehir

and build the two project files again from the workbook with

    python paper/make_eskisehir_projects.py

The data are released under the Creative Commons Attribution 4.0 International licence
(https://creativecommons.org/licenses/by/4.0/). When you use them, please cite the PotensoftPy paper and

Balkan E, Tün M (2023) Use of land gravity data in small areas to support structural geology, a case
study in Eskişehir Basin, Turkey. Applied Sciences 13(4):2286. https://doi.org/10.3390/app13042286
