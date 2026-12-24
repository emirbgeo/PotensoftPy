# Eskişehir gravity survey (2015)

Land gravity data across the Eskişehir Basin (NW Anatolia, Türkiye), used for Section 3.4 and Fig. 6 of
the PotensoftPy paper. Five roughly north–south lines (L1 to L5), 445 stations and 28 bases, measured
with a Scintrex CG-5 gravimeter between August and September 2015 (580 readings). Coordinates are
WGS84 UTM zone 36N; heights are orthometric, from RTK GNSS. The base network was tied in 2017 to the
absolute base of the General Directorate of Mineral Research and Exploration (MTA), g = 979943.599 mGal,
through base L5-B1.

| File | Content |
|---|---|
| `Eskisehir_gravity_reduced.xlsx` | The reduction from readings to the complete Bouguer anomaly. **Settings**: absolute datum, every reduction step and its parameters, comparisons and density estimates. **Anomalies**: one row per station and base with coordinates, heights, observed gravity, normal gravity, every correction, the terrain correction in three zones and the anomalies; the column *Published grid at station (applsci-2142081)* holds the Bouguer grid of Balkan and Tün (2023) sampled at the stations. **Bases**, **Drift**: the least squares base network and the daily drift. **Readings**: all 580 gravimeter readings. |
| `Eskisehir_L1-L5_2D.p2d` | PotensoftPy 2D project: the five lines, their meshes and their models, inverted with the settings of the paper. |
| `Eskisehir_L1-L5_3D.p3d` | PotensoftPy 3D project: all stations, the prism mesh and the model, inverted with the settings of the paper. |

Regenerate every number of Section 3.4 and Fig. 6 with

    python paper/reproduce_figures.py --out results --eskisehir paper/data/eskisehir

The data are released under the Creative Commons Attribution 4.0 International licence
(https://creativecommons.org/licenses/by/4.0/). When you use them, please cite the PotensoftPy paper and

Balkan E, Tün M (2023) Use of land gravity data in small areas to support structural geology, a case
study in Eskişehir Basin, Turkey. Applied Sciences 13(4):2286. https://doi.org/10.3390/app13042286
