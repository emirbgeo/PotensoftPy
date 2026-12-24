# Gravity reduction: raw readings to the complete Bouguer anomaly

Menu **Gravity Reduction**:

* **Raw Gravity to Complete Bouguer**: relative gravimeter readings (Scintrex CG-5 dump or a
  spreadsheet) to observed gravity, free air, simple, spherical and complete Bouguer anomalies.
* **Terrain Correction of a GGM Grid**: terrain correction of an ICGEM `gravity_anomaly_bg` grid.

The library behind both is `potensoft.gravred` and can be used from Python without the interface.
Every formula below is implemented as written and covered by `tests/test_gravred.py` and
`tests/test_gui_gravred.py`.

## 1. Input: one chronological file

Give the readings **in the order they were measured, base occupations included**, in one file:

```
BAZ-1-1   station   station   ...   BAZ-1-2   BAZ-2-1   station ...   BAZ-2-2
```

This is better than splitting the survey into base to base pieces by hand, for three reasons:

1. Loops, days and ties are inferred from the times, so a loop cannot be cut at the wrong place.
2. A secondary base (BAZ-2) is tied automatically wherever it is occupied between two occupations
   of a base with a known value, and the tie is checked by every further common occupation.
3. The least squares network adjustment needs the whole survey at once: repeated stations on
   different days link the days to each other.

Accepted files:

| Source | What is read |
|---|---|
| Scintrex CG-5 dump (`.txt`) | `/` header (GMT DIFF, LAT, LONG, Tide Correction), the columns LINE STATION ALT GRAV SD TILTX TILTY TEMP TIDE DUR REJ TIME DEC.TIME+DATE TERRAIN DATE |
| Spreadsheet (`.xlsx`) or text (`.csv`, `.txt`, `.dat`; comma, tab, semicolon or space separated) | columns found by name: POINT or STATION, GRAV or READING, DATE and TIME (or one date and time column), X/EASTING/LONGITUDE, Y/NORTHING/LATITUDE, ELEVATION, TIDE, SD |

Headers do not have to be the same every time:

* **Columns** are matched by name, also Turkish names and names with units (`Nokta No`, `Okuma (mGal)`,
  `Doğu (m)`, `Kuzey (m)`, `Kot (m)`, `Tarih`, `Saat`), first exactly, then by the start of the name.
  Every item has a list showing each column's letter, name and first value; pick the right one and
  press *Read with these columns*. The choice is remembered for files with the same headers.
* **Title rows** above the header are skipped: the header is the first row of mostly text followed by
  a row with numbers. The *Header row* list lets you correct the guess.
* **Workbooks with several sheets**: the first sheet that holds such a table is used; the *Sheet* list
  lets you choose another.

Placeholder columns that are not numbers (the CG-5 writes `1.0000000N` when no GPS is attached) are
skipped. Excel dates, `31.12.2024` (day first, switchable) and ISO dates, and times like `06:03:28` or
`06.03.28` are understood. The old `.xls` format is not; save it as `.xlsx`.

The dialog remembers its settings (tide, drift method, coordinate system and zone, height type,
terrain and density options) between sessions, and the absolute base values, rejected readings and
coordinate system used for each readings file. Base values are never carried over to another file, because names like BAZ-1 repeat between
campaigns.

**Names.** A base is recognised by its prefix (BAZ, BASE, BS; editable). Occupation counters are
removed: `BAZ-1-12` is base `BAZ-1`. A repeat suffix (`A21-2`) is treated as a repeat of `A21` only
when the coordinates agree within 5 m; otherwise it stays a separate station and the report says so.
Consecutive readings of the same name within 20 minutes form one occupation (mean or median of all
or of the last N readings).

**Absolute gravity.** Type the absolute value of at least one base. All other bases are tied.

**Quality check.** When the file has the CG-5 columns TEMP and SD, readings far from the usual
values are listed in the report. A TEMP far outside its usual range means the sensor was not at its
operating temperature (typically after the battery ran out overnight): such a reading is marked
REJECT. A large SD means a noisy reading (wind, traffic, ground unrest) and is only listed. Readings
are rejected by name in the *Reject* field (add the date when a name occurs on several days);
**Reject flagged** fills in the unusable ones.

## 2. Tide

* **As applied by the gravimeter** (default): the CG-5 TIDE column is already in GRAV.
* **Recompute (Longman 1959)**: the instrument tide is removed and the Longman tide added, with the
  gravimetric factor 1 + h2 − 1.5 k2 (h2 = 0.612, k2 = 0.303). This needs the offset of the instrument
  clock from UTC. Validated against CG-5 firmware tides: 0.5 µGal RMS over 2096 readings (USGS
  GSadjust test data).
* **Remove**: for readings that should carry no tide correction.

## 3. Drift and datum

**Base to base (classic).** Between two consecutive base occupations the offset (absolute minus
reading) is interpolated linearly in time. Stations outside a bracket get the nearest offset and are
flagged.

**Least squares network (default).** Every occupation gives one equation

    reading = g(site) − offset(day) − rate(day) · (t − t_day)

with g of the known bases fixed. The solution gives g of every station and secondary base with its
standard deviation, a posteriori σ0, residuals (flagged above 3σ0) and the drift rate of every day.
With one occupation per station and two base occupations per day the network has few degrees of
freedom; repeated stations are what make σ0 meaningful. A day with a single base occupation (for
example after rejecting a bad one) gets an offset but no drift term, and the report says so.

**Warnings.** A loop is flagged when its drift exceeds 0.03 mGal/h or 0.10 mGal in total. Such a jump
is usually a tare (the instrument was knocked or transported badly). A linear drift correction spreads
a tare over the whole loop and is then wrong for every station in it. Check the quality report
first: a bad base reading (cold sensor) produces exactly the same warning and is cured by rejecting
that reading. A real tare cannot be located from stations read only once; re-occupy a few stations
of that loop, or reject it.

## 4. Positions and heights

Coordinates may be geographic, UTM (any zone, north or south) or transverse Mercator (the Turkish TM3
system with central meridians 27, 30, 33 ... and scale 1). The projection is computed with the Krüger
series; it reproduces the meridian arc to 0.04 mm and round trips to 0.2 mm. The datum must be WGS84,
ITRF or GRS80 (TUREF): **ED50 coordinates must be converted first**, the two differ by about 100 m in
Turkey.

Heights:

* **Ellipsoidal (GNSS)**: the reduction gives ellipsoidal (geophysical) anomalies as recommended by
  Hinze et al. (2005).
* **Orthometric (above sea level)**: the classical (geodetic) anomalies. They differ from the
  ellipsoidal ones by the geoid effect, about 0.31 mGal (free air) or 0.20 mGal (Bouguer) per metre
  of geoid undulation; across a small survey only the change of the geoid matters.

The sensor height above the surveyed point is added to the elevation.

## 5. Corrections (mGal)

GRS80 (Moritz 2000), latitude φ, height h (m), a = 6378137 m, f, m, γe, γp as defined there.

| Quantity | Formula |
|---|---|
| Normal gravity on the ellipsoid (Somigliana) | γ0 = (a γe cos²φ + b γp sin²φ) / sqrt(a² cos²φ + b² sin²φ) |
| Height (free air) correction | −(γh − γ0) = 2γ0/a (1 + f + m − 2f sin²φ) h − 3γ0 h²/a² |
| Atmospheric correction, added to g | 0.874 − 9.9·10⁻⁵ h + 3.56·10⁻⁹ h² |
| Free air anomaly | FAA = g + atm − γ0 + 2γ0/a (...) h − 3γ0h²/a² |
| Bouguer plate | 2πGρh (G = 6.67430·10⁻¹¹) |
| Spherical cap to 166.735 km (Bullard A + B) | exact closed angular integral, Gauss Legendre radial integral |
| Bullard B | −(cap − plate) |
| Simple Bouguer anomaly | FAA − plate |
| Spherical Bouguer anomaly | FAA − cap |
| Complete Bouguer anomaly | FAA − cap + TC |

The cap was checked against a brute force double integral: 113.080455 mGal for h = 1000 m and
2.67 g/cm³ (plate 111.969, so Bullard B is −1.11 mGal).

## 6. Terrain correction

**Elevation data.** Either automatic download of 1" tiles (AWS Terrain Tiles, skadi layer: SRTM
format 1 × 1 degree tiles stitched from open sources, mainly SRTM; attribution: SRTM data courtesy of
the U.S. Geological Survey, ETOPO1 courtesy of NOAA), cached in `%LOCALAPPDATA%\PotensoftPy\dem`
(set `POTENSOFTPY_DEM_CACHE` to change it); or your own files: SRTM `.hgt`, `.hgt.gz` or `.zip`
tiles (1" or 3"), a GeoTIFF (geographic, UTM or ETRS89 UTM; uncompressed or deflate, LZW needs the
optional `imagecodecs` package) or any grid PotensoftPy reads, with its coordinate system.

A full 166.7 km radius touches about 30 tiles of 5 to 25 MB each. The dialog tells you how many are
missing before it downloads. SRTM30 (30") alone is not enough: the inner zone needs the native 1"
cells. The coarse level is computed from the same tiles.

**Geometry.** Spherical earth of radius 6371 km. TC = cap effect − effect of the real topography
out to the outer radius (166.735 km by default). Near the station it is positive for valleys and hills
alike; on a sphere the far zones can contribute small negative values.

| Zone | Cells | Method |
|---|---|---|
| 0 to 2 km | native DEM (30 m) | exact prisms (Nagy 1966) within about 250 m, with the curvature drop s²/2R; spherical line columns beyond |
| 2 to 20 km | 8" (about 250 m) block means | spherical line columns |
| 20 to 166.735 km | 30" (about 1 km) block means | spherical line columns |

The block means tile every degree exactly, so the levels have no seams.

**Datum and the station.** DEM heights are above sea level. The automatic datum offset is the median
of station height minus DEM height; with GNSS ellipsoidal heights it is close to the geoid undulation
(about 35 m in western Anatolia). Its robust spread is reported: more than about 5 m means wrong
heights, a wrong coordinate system (ED50!) or a poor DEM.

**Wrong place guard.** If the median exceeds 100 m or the robust spread 30 m, the stations cannot be
where the coordinates put them, and the terrain correction stops with a warning (you may still go on;
the report then says so). The typical cause is the wrong UTM zone: easting and northing are valid in
every zone, so Bursa data read in zone 36 land 500 km east, near 35°E, and nothing else in the
reduction notices. Shifting the DEM by such a median would make the terrain corrections look
plausible while being meaningless. Step 2 therefore also shows the centre of the survey in degrees,
and the coordinate system is remembered for each readings file.

**Height checks.** Two more checks are reported (they do not stop the computation):

* *Height type.* Heights declared above sea level should give a median near zero. A constant offset
  of 10 m or more with a small spread is what ellipsoidal GNSS heights give: the offset is the geoid
  height (37 to 39 m around Bursa; Soycan 2014). The anomalies are then ellipsoidal anomalies (gravity
  disturbances), to be compared with ICGEM `gravity_disturbance`, not `gravity_anomaly`.
* *Single stations.* A station more than max(15 m, 5 × spread) from the station minus DEM trend is
  listed: usually a typing error or a bad GNSS fix (each metre moves the Bouguer anomaly by about
  0.2 mGal), sometimes a poor DEM cell on a steep slope. A spike of about 0.2 mGal per metre in the
  simple Bouguer anomaly at the same station confirms a height error. Within 100 m of each station the DEM is
tilted smoothly onto the measured station height, so a DEM cell that disagrees with the station does
not create a large false correction.

**Sea.** Cells below sea level are reduced as rock below the sea surface with density
ρ − 1.03 g/cm³, if the DEM carries bathymetry.

**Density.** TC is computed once per unit density and scaled, so changing the density never needs a
recomputation.

**Validation.** Prisms agree with Harmonica to 10⁻¹⁴; columns against prisms and quadrature;
ring and flat terrain tests (1 %); full corrections against exact prism sums within 0.005 mGal.

## 7. Density from the data

* **Nettleton (1939)**: the density at which the complete Bouguer anomaly has zero covariance with
  height, in closed form, with a bootstrap standard deviation, and the correlation curve.
* **Parasnis (1952)**: regression FAA − c0 = ρ X + regional, X = cap − TC per unit density.
  Regional: a constant, or a plane in x and y (needs projected coordinates).

Both assume that density and topography are uncorrelated. Where hills are made of denser rock than
the plains, or a basin of light sediments forms the lowland, both overestimate or underestimate the
density, and the plane regional can change the answer by more than the stated σ. Use them as a
check of a density chosen from geology and samples, not as the answer.

## 8. Output

Table (CSV or Excel) with station, x, y, longitude, latitude, height, g_observed, normal_gravity,
free_air_corr, atmospheric_corr, free_air_anomaly, bouguer_plate, simple_bouguer_anomaly, bullard_b,
spherical_bouguer_anomaly, terrain_corr and complete_bouguer_anomaly, all in mGal; a text report of
every check (bases, ties, loops, repeats, datum offset, densities); and **Grid the anomaly**, which
opens Grid Data with an x y anomaly file.

## 9. Terrain correction of a GGM grid

ICGEM's `gravity_anomaly_bg` is a simple Bouguer anomaly: the plate of a topography expanded only to
the maximum degree of the model. Adding a full resolution terrain correction would add detail that
the model cannot contain. The tool therefore smooths the DEM with a Gaussian whose half power lies at
the model's shortest wavelength 2πR/n_max (σ = 3.43 km for n_max = 2190), computes the terrain
correction and Bullard B of that smoothed topography at every land node, and saves three grids:
`_tc`, `_cba` (bg + Bullard B + TC) and `_H` (the smoothed height used). Sea nodes are left blank.

ICGEM now computes **complete spherical Bouguer anomalies** itself, by subtracting a topographic
gravity model from the gravity field model in spherical harmonics (Uz and Ince 2025). Where that
functional is available for your model, prefer it: it is consistent in the spectral domain. Use this
tool to cross-check it, or for models and functionals ICGEM does not cover.

## 10. From Python

```python
from potensoft.gravred.fielddata import read_field_data
from potensoft.gravred.reduction import reduce_field_data
from potensoft.gravred.geodesy import CRS
from potensoft.gravred import dem, terrain, anomalies

fd = read_field_data("Bursa_Gravite.xlsx")
res = reduce_field_data(fd, {"BAZ-1": 980190.123}, method="network")
crs = CRS.utm(35, north=True)
x = [s["x"] for s in res.sites]; y = [s["y"] for s in res.sites]
lon, lat = crs.to_geographic(x, y)
```

## References

* Farr, T. G., et al. (2007). The Shuttle Radar Topography Mission. *Reviews of Geophysics* 45,
  RG2004. doi:10.1029/2005RG000183
* Förste, C., et al. (2014). EIGEN-6C4: the latest combined global gravity field model including
  GOCE data up to degree and order 2190 of GFZ Potsdam and GRGS Toulouse. GFZ Data Services.
  doi:10.5880/icgem.2015.1
* Hinze, W. J., et al. (2005). New standards for reducing gravity data: The North American gravity
  database. *Geophysics* 70(4), J25 to J32. doi:10.1190/1.1988183
* Ince, E. S., Barthelmes, F., Reißland, S., Elger, K., Förste, C., Flechtner, F., and Schuh, H.
  (2019). ICGEM: 15 years of successful collection and distribution of global gravitational models,
  associated services, and future plans. *Earth System Science Data* 11, 647 to 674.
  doi:10.5194/essd-11-647-2019
* Longman, I. M. (1959). Formulas for computing the tidal accelerations due to the moon and the sun.
  *Journal of Geophysical Research* 64(12), 2351 to 2355. doi:10.1029/JZ064i012p02351
* Moritz, H. (2000). Geodetic Reference System 1980. *Journal of Geodesy* 74, 128 to 133.
  doi:10.1007/s001900050278
* Nagy, D. (1966). The gravitational attraction of a right rectangular prism. *Geophysics* 31(2),
  362 to 371. doi:10.1190/1.1439779
* Nettleton, L. L. (1939). Determination of density for reduction of gravimeter observations.
  *Geophysics* 4(3), 176 to 183. doi:10.1190/1.0403176
* Parasnis, D. S. (1952). A study of rock densities in the English Midlands. *Geophysical
  Supplements to the Monthly Notices of the Royal Astronomical Society* 6(5), 252 to 271.
  doi:10.1111/j.1365-246X.1952.tb03013.x
* Soycan, M. (2014). Improving EGM2008 by GPS and leveling data at local scale. *Boletim de Ciências
  Geodésicas* 20(1), 3 to 18. doi:10.5380/bcg.v20i1.35905
* Uz, M., and Ince, E. S. (2025). Retrieving complete spherical Bouguer and isostatic gravity
  anomalies using global gravity forward models. *Geophysical Journal International* 244(2), ggaf473.
  doi:10.1093/gji/ggaf473
* Terrain Tiles on AWS: https://registry.opendata.aws/terrain-tiles (attribution:
  https://github.com/tilezen/joerd/blob/master/docs/attribution.md)
