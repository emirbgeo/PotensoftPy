# 3-D mesh modelling and inversion

Menu **3-D Modeling > 3-D Mesh Modelling and Inversion** opens the areal workbench:
areal gravity and magnetic data at scattered stations, a prism mesh with rotated axes that follows
the topography, the inversion family of the 2-D workbench with exact limits, an equivalent layer
with derivatives, reduction to the pole and upward continuation, 3-D Euler deconvolution, editable
slices, a 3-D view and exports to ParaView and to PotensoftPy grids.

![3-D modelling window](images/20_model3d.png)

This document gives the methods, conventions, limits and validation. Step by step instructions for
every dialog and mouse tool are in [HOW_TO_USE.md](HOW_TO_USE.md), chapter 8.

## Workflow

1. **File**: *Import areal data* (any text or Excel table: X and Y or longitude and latitude,
   elevation, gravity, magnetics, their uncertainties, per-station sensor heights and a line number
   for profile plots), *Open data file* (`.pspyd`, PotensoftPy's own data file; a file of profile
   lines becomes one areal survey) or *Create synthetic survey*. A default mesh is built at once and the size of the
   sensitivity matrix is reported.
2. **Options > Observation settings**: normal field, inclination, declination, magnetic data type
   (total field T, east, north or vertical component, vertical gradient of T), gravity data type
   (Gz or its vertical gradient), sensor heights above the ground or as absolute elevations, gradient
   bases, DC shifts.
3. **Options > Mesh constructor**: azimuth of the mesh y axis (automatic: the smallest box around the
   stations, north kept when nearly as good), cell size (automatic from the station density, grown to
   stay under a number of core columns), padding cells and their growth, margin, infinite borders,
   number of layers, first layer thickness, base depth, topography and its
   coefficient. *Preview* prints the mesh and the memory of the sensitivity matrix.
4. **Program setup** (left panel): the same settings as the 2-D workbench, with grouping along x, y
   and z and a grouping table by layer. **Invert** (F5).
5. Check the result box (misfit in mGal or nT, its largest value with station and line, normalised
   misfit, cells at a limit with their depth range, warnings), the plan of observed, calculated or
   their difference, and the curves of any survey line.
6. Look at the model with the slice bar: plan at a layer, or vertical sections along a mesh row or
   column. Click the plan map to move a section; double click a cell to cross it. **3-D view** shows
   cross-planes or the cells beyond a threshold; **File > Export** writes cells (XYZV), VTK for
   ParaView, plan slices as grids that open in the main window, Excel tables and `.pspyd` data files.

The slices are editable with the mouse as in 2-D: paint cells (Shift + click scales by a percentage),
select with a rectangle, a free form or the magic wand (connected in 3-D), set values, fix cells, give
them their own limits. **Options > Set a body by coordinates** fills a box given in map coordinates
and depths. **File > Import 2-D line models** fills the start model from a `.pspy2d` project, layer by
layer between the lines.

## Forward model

Each cell is a right rectangular prism (vertical sides along the rotated mesh axes, top and bottom
hung from the relief). Gravity and the magnetic tensor come from the closed forms for the prism
(Nagy et al., 2000; Plouff, 1976), evaluated once per column corner and layer boundary and
differenced, which gives the exact prism values at half the cost. Gravity is in mGal per g/cm³,
magnetic fields in nT per SI unit of susceptibility (induced magnetisation along the normal field;
demagnetisation neglected). A sensor must not lie inside a cell, or the mass above it would pull it up. The surface of
a column is interpolated at its centre and then lowered to the lowest station standing on the column, so every sensor
keeps its surveyed height (*Keep every sensor at its surveyed height* in the mesh constructor). Without that, and in
projects made before 2.8.2, stations below the top of their cell are lifted to it. Coordinates: x and y along the
mesh axes, z down and equal to minus the elevation.

The sensitivity matrix is dense: stations × cells × 8 bytes. 2000 stations on 30 000 cells is 480 MB
and the inversion needs several copies; the mesh constructor and the Invert button warn above
1.5 GB. Coarser cells, fewer layers, grouping or decimated data make it smaller.

## Inversion

The algorithms, stabilisers, trade-off choices, limits, DC handling and statistics are those of the
2-D workbench (MODELLING_2D.md), applied to the 3-D mesh: first differences along x, y and z, a
layered term over neighbouring columns and rows, grouping by blocks of cells. Two things differ in
practice:

* **Depth weighting is on by default**: (z + z0)^(−β/2) with β = 2 for gravity and β = 3 for
  magnetics, the forms of Li and Oldenburg (1998, gravity, who report 1.5 to 2 working; 1996,
  magnetics). Without it a smooth 3-D model puts its sources just under the stations. z0 is half the
  first layer thickness here, not the value Li and Oldenburg derive from the cell size and the
  observation height.
* **The solver**: every change of the set of cells at a limit costs one sparse solve per datum. Above
  4000 unknowns the primal-dual active set method (Hintermüller et al., 2002) is tried first, then the
  projected Newton method finishes from its point; both reach the same minimiser (tested). The target
  misfit is bracketed from the strongest smoothing downwards, so the weakest smoothing, the slowest
  problem, is solved only when the target needs it. A positivity constrained magnetic inversion of
  336 stations on 7728 cells went from 127 s to 30 s with these two changes.

## Equivalent layer, derivatives, reduction to the pole, Euler

Point masses or dipoles magnetised along the normal field sit at a depth below the topography, one
per square block of stations (block size from the median distance to the nearest station, grown to
at most 4000 blocks), fitted by damped CGLS with a constant (Dampney, 1969, for the technique). The
fit error is reported as the rms misfit in percent of the rms data spread and as the mean absolute
misfit in percent of the data range (the rms measure is the stricter of the two). Automatic depth: six
depths from h/2 to the larger of 2h and three spacings, the deepest within max(1.5 e_min,
e_min + 1 %); the error held out on every fifth station is also reported. Derivatives are central
differences of the layer field with a step of 1 % of the block size. RTP is the same layer with
vertical magnetisation and field, at the stations, without gridding or FFT. Upward continuation
evaluates the layer above the sensors; observed minus continued field is a residual.

Euler deconvolution (Reid et al., 1990) solves (x − x0)Tx + (y − y0)Ty + (z − z0)Tz = N(B − T) in a
window around every station with the layer field and its derivatives, optionally with Huber
reweighting; with *Auto* the radius grows by 1.1 up to ten times and the window with the smallest
error is kept. A solution is kept within 0.95 of three window radii of the centre, below the ground
and not deeper than 1.5 model base depths; its error is the mean absolute residual over the mean
absolute deviation of the right-hand side, in percent.

## Limits that travel with every picture

* Potential field data do not fix depth. The vertical distribution of a 3-D model comes from the depth
  weighting, the regularisation and the limits; change β and the bodies move up or down while the
  misfit stays the same. The methods paragraph says so. On the Eskişehir lines L1 to L5 (445
  stations, default mesh, limits ±0.5 g/cm³) β = 1, 2 and 3 all fit to 0.50 mGal RMS, while the
  volume weighted centroid of the contrast moved from 3.9 to 4.8 km below the surface.
* The level of a model is not data. A constant shift fitted with the model and a uniform density
  trade off strongly: on a finite mesh under topography a uniform density gives a nearly constant field, which the
  shift absorbs. So read differences of density within a layer, not its level. On the Eskişehir lines the
  shift can be fixed anywhere from −80 to −30 mGal with the same misfit: the largest contrast 1 km below sea
  level then goes from 0.37 to 0.20 g/cm³, while its height above the median of that slice stays at 0.28.
  Report contrasts against a background, not against zero.
* A 3-D model between survey lines is shaped by the smoothing, not by data: on lines several
  kilometres apart (the Eskişehir lines L1 to L5 are about 3 to 5 km apart, with stations about 250 m
  apart along them), structure between the lines is interpolation.
* The mesh is a set of prisms with flat tops: a cell's top is the surface at its column centre, or its lowest
  station if that is lower. Steep relief under a coarse mesh is a staircase.

## Validation (tests/test_model3d.py, tests/test_gui_model3d.py)

* Prism gravity and total field equal the independent prism code of `potensoft.core.prism` (another
  closed form, Potensoft's) to 10⁻⁹ relative; east, north and vertical components on a mesh rotated
  by 30° match it to 10⁻⁸.
* A 10 m cube 1 km deep equals a point mass; a small magnetised cube equals a dipole (10⁻⁵ relative);
  the tensor trace is zero outside the prism (Laplace).
* The column kernel equals the sum of prisms cell by cell.
* PotensoftPy data files are written and read back with their weights and settings, in both layouts; a
  weight of 0 removes a station, a weight of 0.5 doubles its uncertainty.
* The mesh angle of a survey rotated by 25° is found within 1°; frames invert; the difference
  operator annihilates constants.
* The primal-dual active set solution equals the projected Newton solution.
* On a slope every sensor keeps its height above the mesh; a shift fixed at two values moves the level of the
  model and not its contrasts.
* A buried block is found at its place with the target misfit reached; a positivity constrained
  magnetic inversion keeps every cell within its limits.
* Layer derivatives and RTP correlate above 0.999 and 0.995 with the true fields of a prism; Euler with
  N = 2 finds a point mass at 400 m depth within 30 m; the local quadratic smoother reproduces a
  quadratic surface and its gradient exactly.
* Projects round trip; VTK, XYZV, grids and `.pspyd` exports are written; 2-D line models fill the 3-D
  start model with the line values and intermediate values between lines.

## References

* Dampney, C. N. G. (1969). The equivalent source technique. Geophysics 34(1), 39 to 53.
  https://doi.org/10.1190/1.1439996
* Hintermüller, M., Ito, K., Kunisch, K. (2002). The primal-dual active set strategy as a semismooth
  Newton method. SIAM Journal on Optimization 13(3), 865 to 888. https://doi.org/10.1137/S1052623401383558
* Li, Y., Oldenburg, D. W. (1996). 3-D inversion of magnetic data. Geophysics 61(2), 394 to 408.
  https://doi.org/10.1190/1.1443968
* Li, Y., Oldenburg, D. W. (1998). 3-D inversion of gravity data. Geophysics 63(1), 109 to 119.
  https://doi.org/10.1190/1.1444302
* Nagy, D., Papp, G., Benedek, J. (2000). The gravitational potential and its derivatives for the
  prism. Journal of Geodesy 74(7 to 8), 552 to 560. https://doi.org/10.1007/s001900000116
* Plouff, D. (1976). Gravity and magnetic fields of polygonal prisms and application to magnetic
  terrain corrections. Geophysics 41(4), 727 to 741. https://doi.org/10.1190/1.1440645
* Reid, A. B., Allsop, J. M., Granser, H., Millett, A. J., Somerton, I. W. (1990). Magnetic
  interpretation in three dimensions using Euler deconvolution. Geophysics 55(1), 80 to 91.
  https://doi.org/10.1190/1.1442774

Each reference was checked against its Crossref and OpenAlex records (title, authors, journal,
volume, pages, year). The inversion references shared with the 2-D workbench are listed in
MODELLING_2D.md.
