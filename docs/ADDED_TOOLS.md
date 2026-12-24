# Tools added to Potensoft 1.0: methods, conventions and references

PotensoftPy began as a port of Potensoft 1.0 (Arısoy and Dikmen, 2011). This document describes the grid,
profile and file tools that were added to it: the published method each one follows, the conventions, and
how it is tested. The larger additions have documents of their own: 2-D modelling (`MODELLING_2D.md`),
3-D modelling (`MODELLING_3D.md`), gravity reduction (`GRAVITY_REDUCTION.md`), global model grids
(`GLOBAL_MODELS.md`) and the density interface (`INTERFACE_INVERSION.md`). Local stress from geoid heights
is described in section 5.22 of the How to Use guide. In the program, the line under the title of each
added tool says "added to Potensoft 1.0".

## 1. Summary

| Tool | Menu | Method |
| --- | --- | --- |
| Finite element regional | Gravity & Magnetic Tools > Regional-Residual Separation | Mallick and Sharma (1999) |
| Polynomial fitting, orders 4 to 6 with statistics | Gravity & Magnetic Tools > Trend Remove | least squares |
| Hilbert transforms | Gravity & Magnetic Tools > Hilbert Transforms | Nabighian (1984) |
| Gravity gradient tensor | Gravity & Magnetic Tools > Gravity Gradient Tensor | wavenumber domain |
| Second vertical derivative operators | Derivatives > Second Vertical Derivative (operators) | Elkins (1951) and others |
| Local wavenumber | Edge Detection Tools | Thurston and Smith (1997) |
| Normalised standard deviation | Edge Detection Tools | Cooper and Cowan (2008) |
| Balanced horizontal derivative (TDX) | Edge Detection Tools | Cooper and Cowan (2006) |
| Profile curvature; balanced curvature and analytic signal | Edge Detection Tools | Roberts (2001); Cooper (2009) |
| Normalised full gradient, map and section | Edge Detection Tools; Profile Processing Tools | Berezkin's method (Aydın, 2007) |
| Maxspot | Edge Detection Tools | Blakely and Simpson (1986) |
| Sobel, multi level Sobel, Laplacian of Gaussian, Canny | Edge Detection Tools > Image Edge Detectors | Marr and Hildreth (1980); Canny (1986) |
| Spectrum maps, autocorrelation map | Analysis | discrete Fourier transform |
| Gridding methods | Grid > Grid Data | How to Use guide, section 5.1 |
| Profile Processing Tools | Profile | section 4 |
| Digitize Map Image, Matrix Text, Extend Grid, Blank Edge Band | Grid | section 3.5 |
| Forward model files (2dMan, g3dfor, m3dfor) | File | section 5 |

## 2. Regional and residual separation

### 2.1 Finite element method

The regional field inside one serendipity element is g(ξ, η) = Σ Nᵢ(ξ, η) gᵢ, with gᵢ the field at the
nodes and Nᵢ the shape functions of the element (Mallick and Sharma, 1999). Kaftan et al. (2005)
compared the method with trend analysis, filtering and analytical continuation on a theoretical model
and on gravity data from western Turkey.

By default the eight nodes are the corners of the grid and the mid points of its edges, with the value of
the field at the node. Options:

* any grid size (node values are interpolated at the node positions);
* a cubic **12 node element** besides the quadratic 8 node one;
* **node values from a window**: mean, median or a local plane fit around the node. The plane fit is
  recommended for noisy data; a window mean is biased at the corners, where the window is one sided
  and the regional slopes (`test_fem_node_windows_resist_noise_and_blanks`);
* **movable nodes**: click on the input preview to move the nearest node, or type the coordinates.
  Mallick and Sharma (1999) recommend shifting nodes away from anomalies and note that square,
  rectangular or quadrilateral elements can be used; their Harris County element was placed at an
  angle. The element is isoparametric: map points are mapped to (ξ, η) by Newton iteration, and an
  element that folds over itself is refused;
* blank nodes are handled, and grid nodes outside the element are blanked or extrapolated;
* the node table is saved with the grids, and the correlation coefficient between data and regional is
  reported.

Tests: the shape functions are 1 at their own node, 0 at the others and add up to 1; quadratic (8 nodes)
and cubic (12 nodes) fields are reproduced exactly; on random data the regional equals the one polynomial
of the element that passes through the eight node values, computed by solving for its coefficients.

*Note on the published example.* Mallick and Sharma (1999, step 2) give the weights at the element
centre as −0.25 for the corners and 0.50 for the edge nodes, which the shape functions reproduce. With
the nodal values printed in the paper (0.6, 0.2, 0.0, 1.6, 3.0, 3.2, 3.4 and 2.4 mGal) these weights
give 1.95 mGal, while the paper prints 2.04 mGal: one of the printed numbers must be a misprint. The
test uses the weights and the arithmetic, not the printed sum.

### 2.2 Polynomial fitting

*Gravity & Magnetic Tools > Trend Remove* fits orders 0 to 6 (Potensoft 1.0: 0 to 3) by least squares on
centred and scaled coordinates. The report gives R², the F statistic of the regression with its p value,
and the correlation between the data and the regional. Up to order 3 the equation is written in map
coordinates; above that it is written in the scaled coordinates, because expanding it into map
coordinates loses all precision.

## 3. Grid tools

### 3.1 Second vertical derivative operators

d²g/dz² = −(g_xx + g_yy) estimated from ring means around each node: c₁ at distance s, c₂ at s√2 and
c₅ at s√5 (s the node spacing):

| Operator | Formula |
| --- | --- |
| 5-point Laplace | 4 (g₀ − c₁) / s² |
| Haalck | (12 g₀ − 8 c₁ − 4 c₂) / (4 s²) |
| Baranov | (144 g₀ − 185 c₁ + 40 c₂ + c₅) / (25 s²) |
| Elkins | (44 g₀ + 16 c₁ − 12 c₂ − 48 c₅) / (62 s²) |

Elkins (1951) introduced the computation of the second vertical derivative from values in a horizontal
plane with numerical coefficients. Each set returns exactly −4 for g = x² + y² and 0 for the harmonic
g = x² − y², which the tests check. The operators need square cells; the border band is blank. The FFT
derivative (*dz Derivative*, order 2) remains the accurate one; the operators are there to compare with
maps made with them.

### 3.2 Hilbert transforms and the gradient tensor

The two generalised Hilbert transforms of Nabighian (1984), H_x and H_y, have the multipliers −i k_x/|k|
and −i k_y/|k|; with this sign the vertical derivative equals H_x(∂g/∂x) + H_y(∂g/∂y), which the tests
check.

The gradient tensor gives all six gradients of a gravity anomaly in the wavenumber domain
(T_xx = −k_x²/|k| G, T_xy = −k_x k_y/|k| G, T_xz = i k_x G, T_yy = −k_y²/|k| G, T_yz = i k_y G,
T_zz = |k| G, z down), in Eötvös for lengths in metres or kilometres. The trace is zero to rounding.

### 3.3 Edge enhancement

* **Local wavenumber** k = (f_xz f_x + f_yz f_y + f_zz f_z) / (f_x² + f_y² + f_z²), the vertical
  derivative of ln |A| (A the analytic signal). Over a contact its maximum is 1/h, over a sphere 3/h
  (checked in the tests), h the depth. Depth estimates from derivatives of the analytic signal are the
  idea of the source parameter imaging method of Thurston and Smith (1997).
* **Normalised standard deviation**, std(f_z) / (std(f_x) + std(f_y) + std(f_z)) in a moving window
  (Cooper and Cowan, 2008); the window size is a parameter.
* **Balanced horizontal derivative** TDX = atan(THDR / |f_z|) (Cooper and Cowan, 2006), between 0 and π/2.
* **Profile curvature** (f_xx f_x² + 2 f_xy f_x f_y + f_yy f_y²) / (p (1 + p)^1.5) with p = f_x² + f_y²
  (Roberts, 2001). The **balanced analytic signal** and **balanced profile curvature** divide by the local
  amplitude from the orthogonal Hilbert transforms, as proposed by Cooper (2009).
* **Normalised full gradient map** AS(z)/mean(AS(z)): the field is continued to the depth z, with the
  stabilisation of the continuation tool, and its analytic signal AS is divided by the mean over the map.
* **Sobel** magnitude in data units per length unit; **Laplacian of Gaussian** (Marr and Hildreth, 1980)
  and **Canny** (1986) with the default thresholds of MATLAB's `edge`. The **multi level Sobel** filter
  smooths the Sobel responses level by level with a binomial filter and keeps the weaker response at each
  node, so that edges present at every scale stay strong. Boundaries are handled by edge replication, so
  that no false edges appear along the border.

### 3.4 Maxspot

Blakely and Simpson (1986) automated the picking of the maxima of the horizontal gradient magnitude.
Every interior node is compared with its neighbours along the row, the column and both diagonals; the
number of directions in which it is the larger value is its significance (1 to 4), and a parabola through
the three values gives the position and height of the maximum; the direction with the highest parabola is
kept. The search runs on the horizontal gradient of the grid or on the grid itself, and maxima lower than
a fraction of the highest one can be dropped. The defaults are significance 2 and more, above 5 % of the
highest maximum. On the demo grid the horizontal gradient has 367 maxima of significance 1 and more: 291
of significance 1, which form spokes across the flanks of the anomalies, and 76 of significance 2 and
more, which outline the sources.

### 3.5 Spectra and grid utilities

The amplitude and power spectrum maps are log₁₀(|F|/N + 1) and log₁₀(|F|²/N + 1) on frequency axes in
cycles per unit. The autocorrelation map is computed with zero padding, so lags do not wrap around the
grid. *Smooth / Resample* has a mode for a given spacing; *Extend (Pad) Grid* writes the grid with the
padding the FFT tools use. The padding method *Linear ramps* continues every row and column with a straight
line back to its first value, up to a square grid with a power of two of nodes; the default cubic merge
also matches the slopes and is the better choice. *Digitize Map Image* turns a scanned map into points,
tied to map coordinates by control points; *Matrix Text* reads and writes the bare node values.

## 4. Profiles

*Profile > Profile Processing Tools*: reduction to the pole and to the equator, pseudo gravity and pseudo
magnetic, continuation, first and second horizontal derivatives (finite differences and Fourier), first
vertical derivative (Fourier and Hilbert), second vertical derivative, vertical integral, analytic signal,
Hilbert transform, polynomial fitting, a 1-D finite element regional, running average, interpolation,
extension, cropping, flipping, statistics, the power spectrum with a depth fit (Spector and Grant, 1970)
and the normalised full gradient section.

Conventions: finite difference first derivatives are (f₊ − f₋) / (2 dx); the running average is centred, so
nothing is shifted; the magnetic reductions use cos(D − azimuth), the azimuth taken from the profile
ends, because a two dimensional source sees only that part of the field direction; the zero wavenumber
term of every derivative is 0. The tests compare them with closed form fields of a horizontal cylinder and
with the grid operators.

**Normalised full gradient (NFG).** Berezkin's method: the profile is expanded in a finite sine series of
N harmonics, the horizontal and vertical gradients are continued downward with Lanczos smoothing
(sin(πn/N)/(πn/N))^m, and |∇g| is divided by its mean over the profile at each depth (Aydın, 2007, applied
the method with Filon's integration for the coefficients). Options: the number of harmonics, depth range
and step, the smoothing exponent m, removing the line through the end values (the sine series forces zero
at both ends), a scan over N, and the coefficient formula: the trapezoidal sine sum, or the plain sum
multiplied by Filon's β factor with the series evaluated one sample to the right of the data. The second
exists for comparison with sections made that way; the default has no shift.

## 5. Forward model files

*File > Import Forward Model File (2dMan, g3dfor, m3dfor)* reads three text formats, recognised from the
first line:

* `2dMan` 2-D mesh: shown as a section grid (y = minus depth) and as its gravity profile (km, kg/m³,
  stations at the cell centres);
* `g3dfor` 3-D gravity prisms: a prism model (km, densities converted to g/cm³);
* `m3dfor` 3-D magnetic prisms: a prism model with the magnetisation set to EI/100 A/m, because the
  intensity EI of the file already holds the factor μ₀/4π × 10⁹ = 100 nT per A/m. The constant CR of the
  file is reported, not added.

## 6. References

* Arısoy, M. Ö., and Dikmen, Ü. (2011). Potensoft: MATLAB-based software for potential field data
  processing, modeling and mapping. *Computers & Geosciences*, 37(7), 935–942.
  https://doi.org/10.1016/j.cageo.2011.02.008
* Aydın, A. (2007). Interpretation of gravity anomalies with the normalized full gradient (NFG) method
  and an example. *Pure and Applied Geophysics*, 164(11), 2329–2344.
  https://doi.org/10.1007/s00024-007-0271-y
* Blakely, R. J., and Simpson, R. W. (1986). Approximating edges of source bodies from magnetic or
  gravity anomalies. *Geophysics*, 51(7), 1494–1498. https://doi.org/10.1190/1.1442197
* Canny, J. (1986). A computational approach to edge detection. *IEEE Transactions on Pattern Analysis
  and Machine Intelligence*, PAMI-8(6), 679–698. https://doi.org/10.1109/TPAMI.1986.4767851
* Cooper, G. R. J. (2009). Balancing images of potential-field data. *Geophysics*, 74(3), L17–L20.
  https://doi.org/10.1190/1.3096615
* Cooper, G. R. J., and Cowan, D. R. (2006). Enhancing potential field data using filters based on the
  local phase. *Computers & Geosciences*, 32(10), 1585–1591. https://doi.org/10.1016/j.cageo.2006.02.016
* Cooper, G. R. J., and Cowan, D. R. (2008). Edge enhancement of potential-field data using normalized
  statistics. *Geophysics*, 73(3), H1–H4. https://doi.org/10.1190/1.2837309
* Elkins, T. A. (1951). The second derivative method of gravity interpretation. *Geophysics*, 16(1),
  29–50. https://doi.org/10.1190/1.1437648
* Kaftan, I., Salk, M., and Sari, C. (2005). Application of the finite element method to gravity data
  case study: Western Turkey. *Journal of Geodynamics*, 39(5), 431–443.
  https://doi.org/10.1016/j.jog.2005.04.003
* Mallick, K., and Sharma, K. K. (1999). A finite element method for computation of the regional gravity
  anomaly. *Geophysics*, 64(2), 461–469. https://doi.org/10.1190/1.1444551
* Marr, D., and Hildreth, E. (1980). Theory of edge detection. *Proceedings of the Royal Society of
  London. Series B*, 207(1167), 187–217. https://doi.org/10.1098/rspb.1980.0020
* Nabighian, M. N. (1984). Toward a three-dimensional automatic interpretation of potential field data
  via generalized Hilbert transforms: Fundamental relations. *Geophysics*, 49(6), 780–786.
  https://doi.org/10.1190/1.1441706
* Roberts, A. (2001). Curvature attributes and their application to 3D interpreted horizons. *First
  Break*, 19(2), 85–100. https://doi.org/10.1046/j.0263-5046.2001.00142.x
* Spector, A., and Grant, F. S. (1970). Statistical models for interpreting aeromagnetic data.
  *Geophysics*, 35(2), 293–302. https://doi.org/10.1190/1.1440092
* Thurston, J. B., and Smith, R. S. (1997). Automatic conversion of magnetic data to depth, dip, and
  susceptibility contrast using the SPI(TM) method. *Geophysics*, 62(3), 807–813.
  https://doi.org/10.1190/1.1444190

The gridding methods are referenced in section 5.1 of the How to Use guide.
