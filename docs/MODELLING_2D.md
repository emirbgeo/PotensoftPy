# 2-D profile modelling and inversion

Menu **2-D Modeling > 2-D Profile Modelling and Inversion** opens the profile workbench:
gravity and magnetic profiles, cell models on a mesh that follows the topography, five inversion
algorithms, polygon and layered models, profile operations, 2-D Euler deconvolution, batch inversion
of every line, a 3-D fence diagram and horizontal slices between lines.

![2-D modelling window](images/18_model2d.png)

This document gives the methods, conventions, limits and validation. Step by step instructions for
every dialog and mouse tool are in [HOW_TO_USE.md](HOW_TO_USE.md), chapter 7.

## Workflow

1. **File > Import profile data**: any text or Excel table. Give each column its role: line number,
   station, distance along the line (optional), X, Y (or longitude and latitude, converted to UTM),
   elevation, gravity, magnetic field and their uncertainties. Without a line column the line is taken
   from the station name (`L3-P12` is line `L3`). Columns of sensor heights make borehole lines (see
   below). PotensoftPy data files (`.pspyd`) open directly.
   Stations are projected on a straight line fitted through each line; the largest distance of a
   station from its line is reported, because a 2-D model assumes the stations lie on the line.
   **Options > Set survey lines** draws new lines on the map of all stations and takes the stations
   within a band around them.
2. **Options > Observation settings**: normal field, inclination, declination, profile azimuth (from
   the line by default), sensor heights, data type (field or vertical gradient with its sensor base)
   and the DC shift.
3. **Options > Mesh constructor**: nodes at the stations (with optional subdivisions) or uniform,
   padding columns, infinite borders (outer columns lengthened, 300 km by default), first layer
   thickness, growth factor and number of layers (or the base depth directly), cells that follow the
   topography with a topography coefficient (0 keeps every boundary parallel to the relief, 1 flattens
   it to a flat base). A table gives the smallest contrast limit that can fit the data for several base
   depths before you choose the mesh. The default mesh is built automatically: nodes at the stations,
   first layer half the station spacing, 13 layers to a base at a quarter of the line length, 10
   padding columns each side.
4. **Program setup** (left panel): algorithm, stabiliser, trade-off, uncertainty, limits, smoothing
   weights, depth weighting, reference model, DC shift handling, stop criteria. **Invert line** (F5) or
   **Invert all lines** (Shift+F5).
5. Check the result box: misfit in mGal or nT (RMS and the largest difference with its station),
   normalised misfit, cells at a limit with their depth range, and warnings.
6. **View > 3-D fence diagram** and **View > Horizontal slices**. A slice can be opened as a grid in
   the main window, so every PotensoftPy filter and map works on it.

## Algorithms

All cell inversions minimise ‖W(Jm + c − d)‖² + λΨ(m) with the limits l ≤ m ≤ u honoured exactly by a
projected Newton solver (Bertsekas, 1982), with the primal-dual active set method (Hintermüller et
al., 2002) tried first on large problems. J comes from the polygon line integrals of every cell
(Talwani et al., 1959, for gravity; the same edge integrals for magnetics, compare Won and Bevis,
1987). W holds 1/uncertainty (0 for a rejected point), c is the DC shift.

| Choice | What it does |
|---|---|
| Smoothness constrained (`smooth`) | the smoothing acts on the change of the model in each iteration; the fit improves with every iteration and the iteration count (or the RMS stop) is the regularisation |
| Occam (`occam`) | the smoothing acts on the model (relative to the reference model); λ from the target misfit (Constable et al., 1987), fixed, or the L-curve corner (Hansen and O'Leary, 1993) |
| Marquardt (`marquardt`) | damped steps (Marquardt, 1963) |
| Focused (`focused`) | difference weights e²/(e² + r²) recomputed each iteration (minimum gradient support, Portniaguine and Zhdanov, 1999) |
| Blocks (`blocks`) | one value per block of cells; blocks from Cell summarisation or the current model |
| Stabiliser L0, L1, L2 | L1 by reweighting the differences, L0 as minimum support on the values |
| Robust | Huber weights of the residuals |
| Smallness c_p | weight of the model values themselves |
| Horizontal and vertical smoothing weights | below 1 for the vertical weight favours layered models |
| Grouping along x and z | neighbouring cells share one value |
| Layered term | rows m_i − mean of the same layer within a window |
| Boundaries | lines drawn on the section cut the smoothing across them |
| Reference model | 0, the start model, the previous iteration, or the median of the start model |
| Limits, cell setup, fixed cells | limits for all free cells, per-cell limits and fixing in the model editor |
| DC shift | fitted with the model, set automatically from the median, or fixed; one common value for all lines in batch runs |
| Polygon inversion P, Z, X, ZX, PZ, PZX | damped Gauss-Newton on polygon properties and shared node coordinates; gravity, magnetics or both together |
| Layered media | layers are polygons with shared boundary nodes |
| Operations | free air and simple Bouguer, subtract median, value or moving background, reduce to a level, horizontal and vertical derivative, reduction to the pole (equivalent sources), smoothing (local quadratic fit, Gaussian weights), spike removal, calculated to observed, return to original |
| Downward continuation | pseudo-section of the continued field or vertical derivative |
| Euler deconvolution | 2-D Euler (Thompson, 1982) in moving windows, fixed or fitted structural index, automatic window |

Gravity and magnetic cell models of one line are inverted separately; polygon models can be fitted to
both data sets together.

## Borehole lines, remanence and joint fitting

* **Borehole lines**: readings at one position whose sensor heights differ (negative heights are below
  the ground; give them in the gravity or magnetic sensor height column of the table) form a borehole
  line. Its data are plotted against the sensor elevation, its default mesh is as wide as the hole is
  deep around it, and its sensors may lie inside cells. A magnetometer inside a magnetised cell
  measures B = μ0(H + M), so μ0M (χF along the field) is added for that cell; inside a wide slab this
  gives T = χF cos²I, as it must for a 2-D slab, and zero outside (tested).
* **Flat mesh**: with *Use topography* off the mesh top is flat at the median station elevation and the
  sensors keep their height above it.
* **Remanent magnetisation** on polygons (intensity, inclination, declination), added to the induced
  field and kept fixed by the polygon inversion.
* **Joint gravity and magnetic polygon fitting**: densities fit the gravity, susceptibilities the
  magnetic data, every vertex move both, each data set weighted by its own uncertainty, with one DC
  shift per kind.
* **Target misfit search**: bracketed from the strongest smoothing downwards and refined by safeguarded
  regula falsi, so the weakest smoothing, the slowest problem, is solved only when the target needs it.

## What the numbers mean

* **RMS** is always √(mean of (observed − calculated)²) in mGal or nT, printed with the largest
  difference and its station. The mean relative difference, 100 × mean |difference/observed|, is also
  given; it is dominated by stations where the anomaly is near zero.
* **Target misfit**: the normalised misfit √(mean((difference/uncertainty)²)) reaches the target
  (1 by default). The uncertainty is yours to state; a fit far below it fits noise, and the result box
  says so.
* **Smallest feasible limit** (Parker, 1974): the smallest symmetric contrast limit with which any
  model on the mesh fits the data to the given RMS. Limits below it cannot work; a deeper base lowers
  it. Compute it before choosing limits.
* **DC shift**: a constant shift and a uniform background contrast trade off almost completely (a wide,
  deep layer acts nearly as a constant). When the shift is fitted, the absolute level of the model is set by the
  smallness term and the limits, not by the data, and the result box says so. Lines on one datum need
  one shift: batch runs fix the same shift on every line (the median of all lines by default).
  On the Eskişehir lines L1 to L5 a shift fitted per line came out between −8.4 and −84.2 mGal and
  turned whole sections negative or positive; one shift for all removed that artefact.
* **L-curve**: the corner is found by curvature in the log misfit and log model norm plane. When the
  data can be fitted almost exactly the curve has no clear corner; prefer the target misfit.
* **Depth weighting** (Li and Oldenburg, 1998): exponent β of (z + z0)^(−β/2). β = 1 matches the 1/z
  decay of 2-D gravity kernels, β = 2 that of 2-D magnetic kernels; it is off by default and recorded
  with the result when used.

## Limits that travel with every picture

* Potential field data do not resolve depth. Slices of one model at different depths are strongly
  alike: on the Eskişehir lines, slices at 500, −500 and −2000 m a.s.l. correlate at 0.95 to 0.99. The
  Slices window computes these correlations next to the map.
* Each line is a 2-D model: bodies are taken as infinitely long across the line. A compact body needs
  more contrast in 3-D than a line by line model gives it. Between lines a slice is interpolation.
* Station positions are projected on the line; a station far from the line (the result box reports
  the largest distance) is modelled at the wrong place.

## Validation (tests/test_model2d.py, tests/test_model2d_v25.py)

* Polygon gravity equals the closed form of a 2-D rectangle (10⁻⁹ mGal) and the slab 2πGρt
  (41.934 mGal for 1 km and 1 g/cm³).
* Gravity and total field anomaly of a 2-D body equal those of a 4000 km long prism of the independent
  3-D code (`potensoft.core.prism`) to 10⁻⁴ mGal and 10⁻³ nT, for two profile azimuths.
* Mesh kernels with topography equal the sum of the cells' polygons.
* The reference results of the project's test notes (line 42, 100 stations) are reproduced: fixed
  trade-off λ = 348 with limits ±0.25, ±0.30 and ±0.35 g/cm³ gives RMS 0.821, 0.471 and 0.397 mGal and
  misses at the minimum of −4.14, −2.21 and −1.59 mGal; the smoothest model at 1.5 mGal RMS reaches
  ±0.300 with a largest difference of 5.5 mGal; the smallest feasible limits are 0.177 (RMS), 0.212
  (every point) and 0.243 (the old 12.3 km mesh).
* Synthetic bodies are recovered in position; fixed cells and per-cell limits hold; robust weighting
  fits a spike far less than plain weighting; polygon inversion recovers a density and a buried top; equivalent sources
  reproduce upward continuation and vertical derivatives of a line mass; 2-D Euler finds an 800 m deep
  line mass at 797 m (index 1) and 800 m with a fitted index of 1.0.

## References

* Bertsekas, D. P. (1982). Projected Newton methods for optimization problems with simple constraints.
  SIAM Journal on Control and Optimization 20(2), 221 to 246. https://doi.org/10.1137/0320018
* Constable, S. C., Parker, R. L., Constable, C. G. (1987). Occam's inversion: a practical algorithm
  for generating smooth models from electromagnetic sounding data. Geophysics 52(3), 289 to 300.
  https://doi.org/10.1190/1.1442303
* Hansen, P. C., O'Leary, D. P. (1993). The use of the L-curve in the regularization of discrete
  ill-posed problems. SIAM Journal on Scientific Computing 14(6), 1487 to 1503.
  https://doi.org/10.1137/0914086
* Hintermüller, M., Ito, K., Kunisch, K. (2002). The primal-dual active set strategy as a semismooth
  Newton method. SIAM Journal on Optimization 13(3), 865 to 888. https://doi.org/10.1137/S1052623401383558
* Li, Y., Oldenburg, D. W. (1998). 3-D inversion of gravity data. Geophysics 63(1), 109 to 119.
  https://doi.org/10.1190/1.1444302
* Marquardt, D. W. (1963). An algorithm for least-squares estimation of nonlinear parameters. Journal
  of the Society for Industrial and Applied Mathematics 11(2), 431 to 441.
  https://doi.org/10.1137/0111030
* Parker, R. L. (1974). Best bounds on density and depth from gravity data. Geophysics 39(5), 644 to
  649. https://doi.org/10.1190/1.1440454
* Portniaguine, O., Zhdanov, M. S. (1999). Focusing geophysical inversion images. Geophysics 64(3),
  874 to 887. https://doi.org/10.1190/1.1444596
* Talwani, M., Worzel, J. L., Landisman, M. (1959). Rapid gravity computations for two-dimensional
  bodies with application to the Mendocino submarine fracture zone. Journal of Geophysical Research
  64(1), 49 to 59. https://doi.org/10.1029/JZ064i001p00049
* Thompson, D. T. (1982). EULDPH: a new technique for making computer-assisted depth estimates from
  magnetic data. Geophysics 47(1), 31 to 37. https://doi.org/10.1190/1.1441278
* Won, I. J., Bevis, M. (1987). Computing the gravitational and magnetic anomalies due to a polygon:
  algorithms and Fortran subroutines. Geophysics 52(2), 232 to 238. https://doi.org/10.1190/1.1442298

Every reference above was checked against Crossref and OpenAlex (title, authors, year, journal,
volume, pages) on 10 December 2026.
