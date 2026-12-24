# Working with global gravity model grids

How to bring a global model product (ICGEM, WGM2012, XGM2019e, EIGEN-6C4,
EGM2008) into PotensoftPy and what to keep in mind when interpreting it.

## 1. Import: Grid > Import Global Model Grid

Global model products come on a regular longitude/latitude grid. Filters, derivatives,
continuation and Euler deconvolution need equal units on both axes and spacings in metres, so the
grid is projected and resampled first.

* **Input**: ICGEM calculation service grids (`.gdf`, with or without a height column), text grids
  (longitude, latitude, ..., value; choose the value column), or Surfer and Geosoft grids whose
  coordinates are degrees. netCDF is not read: save text (xyz) instead.
* **Coordinate system**: UTM, chosen from the centre of the grid (change it if your other data use
  another zone), or any transverse Mercator system (Turkish TM3: central meridian 27, 30, 33 ...,
  scale 1, false easting 500000).
* **Spacing**: the source latitude step rounded down to 1, 2, 2.5 or 5 × 10ⁿ m (0.02° gives
  2000 m, 2′ gives 2500 m). A finer spacing adds no information but keeps derivatives smooth.
* **Area**: the largest rectangle inside the data (no blank nodes, best for FFT tools) or the
  rectangle around all data (corners blank).
* **Interpolation**: cubic spline (default) or bilinear. Every node of the new grid is projected back
  to longitude and latitude and interpolated in the source grid. On a 30 mGal synthetic field the
  cubic spline reproduces the projected field within 0.001 mGal inside the grid and 0.01 mGal at the
  edges (tests/test_reproject.py).

The new grid is saved next to the source as a Surfer grid (`name_utm35N.grd`) and opened.

## 2. Which product

* **Resolution.** EIGEN-6C4 and EGM2008 based products reach degree 2190: nothing smaller than about
  9 km (half wavelength) is in them. XGM2019e goes further, but beyond the resolution of its ground
  gravity data the detail over land comes from topography (Zingerle et al. 2020); a Bouguer
  reduction removes most of it again.
* **Land and sea.** Prefer a complete Bouguer anomaly computed for land and sea in one consistent
  way: ICGEM's complete spherical Bouguer functional (Uz and Ince 2025) or WGM2012 (Balmino et al.
  2012). Gravity Reduction > Terrain Correction of a GGM Grid works on `gravity_anomaly_bg` but leaves
  sea nodes blank; use it on land, as a check.
* **Topography free check.** Download `gravity_disturbance` as well: it carries no assumption about
  topography or bathymetry, which matters where the Bouguer anomaly at sea depends on the bathymetry
  model.
* **Agreement between models.** Subtract two products (Grid > Math Expression). Where they differ by
  more than a few mGal, their short wavelengths cannot be trusted.

## 3. A processing sequence

1. Import each product to the same UTM zone and spacing.
2. Analysis > Radially Averaged Power Spectrum: where the signal ends; rough depth levels.
3. Gravity & Magnetic Tools > Trend Remove, then regional and residual by upward continuation
   (several heights) or a smooth band pass chosen from the spectrum (Tanh Filters > Band Pass, or a
   Butterworth high pass followed by a Butterworth low pass; the circularly symmetric band pass has
   sharp edges and rings). Keep only structures that survive more than one choice.
4. Edge Detection Tools (Horizontal Gradient Magnitude, Tilt Derivative, Theta Map, Hyperbolic
   Tangent) on a field upward continued by a few kilometres, with Grid > Blank Edge Band.
5. 3D Euler Deconvolution on the residual: windows of at least twice the resolution limit, a few
   structural indices, clustered solutions only, no depths shallower than the data can resolve.
6. Profiles across the structures and 3-D Gravity Modeling, constrained by independent depths.

## References

* Balmino, G., Vales, N., Bonvalot, S., and Briais, A. (2012). Spherical harmonic modelling to
  ultra-high degree of Bouguer and isostatic anomalies. *Journal of Geodesy* 86(7), 499 to 520.
  doi:10.1007/s00190-011-0533-4
* Ince, E. S., et al. (2019). ICGEM: 15 years of successful collection and distribution of global
  gravitational models, associated services, and future plans. *Earth System Science Data* 11,
  647 to 674. doi:10.5194/essd-11-647-2019
* Uz, M., and Ince, E. S. (2025). Retrieving complete spherical Bouguer and isostatic gravity
  anomalies using global gravity forward models. *Geophysical Journal International* 244(2), ggaf473.
  doi:10.1093/gji/ggaf473
* Zingerle, P., Pail, R., Gruber, T., and Oikonomidou, X. (2020). The combined global gravity field
  model XGM2019e. *Journal of Geodesy* 94, 66. doi:10.1007/s00190-020-01398-0
