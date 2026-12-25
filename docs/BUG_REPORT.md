# Corrections against Potensoft 1.0 (MATLAB)

Every one of the 209 MATLAB files was read and mapped to a Python function. The defects below were found
in that reading and in tests of the new functions against known answers. What stands behind each one
depends on its class:

* **A**, eight defects that change results on ordinary input. Each was measured on the original MATLAB code
  by a script in `paper/matlab_checks`, whose README lists the results. Six of them (1, 2, 4, 5, 20, 21)
  also have a line by line Python port of the original routine in `potensoft/core/legacy.py`, so the tests
  can run old and new side by side without MATLAB; the other two are a set of kernels (15), read from the
  original files, and a call to a toolbox function (24).
* **B**, fifteen defects found by reading the code that affect particular input or settings, or show the
  user something misleading. They were not measured on the original program, except 8 and 9, whose routine
  `taper2d.m` is ported as well.
* **C**, ten points of robustness, usability or portability.

There are no line by line ports of the other routines: a new function was tested against an analytic field,
independent code or a property it must have, not against its MATLAB counterpart. The last column names the
regression tests; 31 has none because the code it concerns has no counterpart in PotensoftPy. Numbers come
from analytic test fields (100 x 100 grid, 100 m spacing, plane removal off) and can be reproduced with
`python paper/reproduce_figures.py --out results`.

## Frequency domain core

| # | Sev | MATLAB files | Defect | Measured effect in Potensoft 1.0 | PotensoftPy | Test |
|---|-----|--------------|--------|-----------------------------------|-------------|------|
| 1 | A | RTP.m, RTE.m, pseudo_gravity.m, pseudo_magnetic.m and all 22 filters: cs_*_filter.m, tanh_*_filter.m, gaussian_*_filter.m, butterworth_*_filter.m, cosroll_*_filter.m, dircos_*_filter.m, directional_pass_filter.m, directional_reject_filter.m, laplacian_lp_filter.m, strike.m | Wavenumber axis built with `linspace(-nyq, nyq, npts)`: no zero sample, spacing N/(N-1) too large, every bin about half a bin away from the FFT grid. Operator loses Hermitian symmetry; `real()` silently drops the rest. | RTP of an induced sphere vs analytic RTP: 6.6 % RMS error at I = 56°, 19.7 % at I = 30°. Gaussian low pass differs from the correct filter by 0.8 % (σ = 6 bins), 3.4 % (2.6 bins), 11 % (1.3 bins). | One wavenumber function (`fft.wavenumbers`, from `numpy.fft.fftfreq`) used by every routine. RTP error 0.11 % (I = 56°), 0.91 % (I = 30°). With only the wavenumbers corrected and Potensoft's own padding kept, the original gives 0.24 % and 1.2 %: the axis was the error, the padding is a refinement. | bug01, bug03, test_transforms |
| 2 | A | dzder.m, dz_vert.m, gravity_earth_filter.m, all 12 transformation_*.m | Index scheme gives \|k\| = 4 3 2 1 0 0 1 2 instead of 4 3 2 1 0 1 2 3 on an 8 point axis: half of the spectrum one bin too low, zero frequency duplicated. Feeds tilt, analytic signal, theta, HTA, tilt derivative, pseudo magnetic and vertical integration. | First vertical derivative of a point mass vs analytic: 7.2 % (300 m depth), 20.3 % (1 km), 38.1 % (3 km) RMS error. | 0.025 %, 0.076 %, 0.80 %. | bug02, test_vertical_derivative_against_analytic |
| 3 | B | strike_filter.m | Zero frequency placed at index N/2 instead of N/2 + 1 (one bin shift of the whole operator). | Directional smoothing applied about the wrong centre. | Correct grid; strike convention documented. | test_strike_filter_keeps_features_along_strike |
| 4 | A | transformation_*_to_*.m (TMI_Trans.m) | `abs()` taken of the complex operator (phase discarded) and wavenumbers unsigned (direction lost); `gfilt(I,J)=0` with vector indices zeroed whole blocks of the spectrum. | Total field to vertical field: 45 % RMS error (44.9 %). | Phase-correct operators R_X = i k_y/\|k\|, R_Y = i k_x/\|k\|, R_T = Θ_f; T to Z error 0.10 %. Conversions *from* X or Y are inherently approximate (the perpendicular spectral line carries no information) and say so in the GUI. | bug05, test_component_transforms |
| 5 | A | RTE.m | Missing minus sign of i²: H = (k·d)² / (\|k\|² Θ²) instead of −(k·d)² / (\|k\|² Θ²). | At the equator (I = 0, where RTE must be the identity) the output is the negated input (correlation −1.000). | At I = 0 the grid comes back unchanged at every declination; RTE from I = 56° to the equator: 0.41 % error. | bug04, test_rte_returns_a_grid_already_at_the_equator_unchanged |
| 6 | B | laplacian_lp_filter.m | `del2` applied to the Gaussian *spectrum* (a Laplacian in the wavenumber domain), which is not a Laplacian-of-Gaussian filter. | Band shape and gain unrelated to the stated filter. | H = q e^(1−q), q = f²/(2σ²), peak gain 1 at f = √2 σ. | test_log_peak_is_one |
| 7 | B | tanh_*_filter.m, cosroll_*_filter.m | Product of two 1D windows (square pass band), although the dialog asks for one cut-off frequency. | The cut-off holds along x and y only: diagonal features pass up to √2 times the frequency asked for. | Radial by default; the separable form is kept as an option. | test_lowpass_highpass_complementary |
| 8 | B | taper2d.m | A row and a column of zeros left in the padding when the padding is odd; corners copied rather than bridged; grids whose size is already a power of two get no padding at all (most routines). | Edge discontinuities in the FFT input. | Every padded node filled; padding always applied. | bug08, test_cubic_bridge_fills_every_node_and_is_periodic |
| 9 | B | taper2d.m | The cubic edge merge matches the end slopes over the whole gap; with noisy or oscillating edges the padding reaches 5 to 6 times the data amplitude. | Spurious long wavelength energy after filtering noisy grids. | Default padding: cubic merge over 50 % padding, with an overshoot-controlled (damped Hermite) bridge on rows where the cubic would overshoot. Stays within the data range. The operators that divide by a field direction use a narrower margin (25 %) with slopes smoothed along the edge (EDGE_EFFECTS.md, section E). | bug09, test_direction_operators_stand_noise_and_cut_anomalies |
| 10 | C | butterworth_ellip*_filter.m | Minor semi-axis fixed at 0.05 cycles per sample. | No control of the ellipse shape. | Minor axis is a parameter (default 0.05/dx as before). | test_elliptic_butterworth_orientation |
| 11 | C | the filters of issue 1 | The "filtered power spectrum" preview was log(P) multiplied by the filter (divided where log P < 0), not a spectrum. | Misleading preview. | Preview shows the radial spectrum of the actually filtered grid. | test_preview_spectrum_is_that_of_the_filtered_grid |
| 12 | C | calcrad2.m, pergram2.m | Drew an image on the current axes and printed the array size to the console as side effects; binned by integer index on non-square grids. | GUI glitches; distorted spectrum for rectangular grids. | `spectrum.radial_spectrum` bins on the true radial frequency; Spector and Grant depth tool added. | test_radial_spectrum_depth_estimate |
| 13 | B | dzder.m and other FFT routines | Row spacing paired with dx and column spacing with dy. | Wrong when dx ≠ dy. | Axis 0 always uses dy, axis 1 dx. | test_fft_core |
| 14 | C | downward_continuation.m | No stabilisation. | Unusable beyond about one grid spacing on real data. | Optional Tikhonov-type stabilisation α. | test_regularised_downward_continuation_is_stable_with_noise |

## Spatial convolution filters

| # | Sev | MATLAB files | Defect | PotensoftPy | Test |
|---|-----|--------------|--------|-------------|------|
| 15 | A | spatial_lp_*.m | Low-pass kernels not normalised: output multiplied by 16 (Gaussian), 5 (averaging), 10, 12, 20 (LP1 to LP3). | Normalised by the kernel sum (option). | test_lowpass_presets_preserve_constant_and_highpass_kills_it |
| 16 | B | spatial_hp_hp1.m, spatial_hp_hp2.m, spatial_hp_mean.m | The preview used one kernel (centre 4 or 8), the saved grid another (centre 5 or 9). | One kernel, shown and editable, used for preview and output. | test_preview_and_saved_grid_use_the_same_kernel |
| 17 | B | spatial_hp_hp2.m, spatial_or2_laplacian3.m | Typos `[1 -1 1; ...]` and `[...; 1 -2 -1]` broke the symmetry. | Fixed. | test_fixed_typo_kernels_are_symmetric |
| 18 | B | spatial_grad_north.m, spatial_grad_northeast.m, spatial_grad_northwest.m, spatial_grad_east.m | These compass kernels did not sum to zero (East had +2 at the centre). | Replaced by the 180° rotations of the correct South, Southwest, Southeast and West kernels. | test_compass_kernels_sum_to_zero_and_are_rotations |
| 19 | C | all spatial filters: spatial_*.m | `imfilter` zero boundary pulled the edges of any grid with a non-zero mean towards zero. | Default boundary 'replicate' (zero, symmetric and circular still available). | test_imfilter_* |

## Grid tools, modelling and files

| # | Sev | MATLAB files | Defect | Measured effect | PotensoftPy | Test |
|---|-----|--------------|--------|-----------------|-------------|------|
| 20 | A | remove_trend.m (trendrem.m, RTP, earth filter, edge tools) | Cubic trend: element (4,4) of the normal matrix was Σx²y instead of Σx²y². | Cubic trend not a least squares fit: residual of an exact cubic up to 2.5 % of the data. | Least squares on scaled coordinates; coefficients reported in map units. | bug06, test_trend_recovers_polynomial_exactly |
| 21 | A | export_geogrd.m | Stored `z*zmult + zbase` instead of `(z − zbase)*zmult` (the reader does `z/zmult + zbase`); int16 saturation; the 48 byte label field written as one byte. | A total field grid of 40000 to 40100 nT came back with errors above 100 nT. | Correct 2-byte writer plus a lossless 4-byte float option. | bug07, test_geosoft_2byte_quantisation |
| 22 | B | read_ASCII_grid.m, getgrd2.m | Surfer blanking value 1.70141e38 and Geosoft dummies read as data. | Blanked areas destroyed every filter. | Blanks become NaN, are filled before FFTs and restored afterwards (smooth polyharmonic fill, see EDGE_EFFECTS.md; the nearest value is an option). | test_surfer_blanks_and_header, test_apply_filter_restores_blanks |
| 23 | B | write_ASCII_grid.m, extract_grid.m, write_mod.m | Header coordinates, model coordinates and depths written with `%i`. | Non-integer values written in exponent form or truncated; `.mod` files with fractional depths could not be read back. | Full precision. | test_model_files_round_trip, test_surfer_blanks_and_header |
| 24 | A | Noise_generator.m | `imnoise` treats double data as an image in [0, 1]: Gaussian and speckle output clipped to [0, 1], Poisson counts scaled by 1e12. | Any gravity or magnetic grid replaced by values in [0, 1]. | Noise in data units, no clipping, optional seed. | test_noise_has_no_clipping_and_right_statistics |
| 25 | B | gridfit.m (shipped copy) | 'Nearest' interpolation selected the farthest corner of each cell (`round(1−t)`). | Wrong nearest-neighbour fits. | Nearest corner. | test_gridfit_nearest_uses_nearest_node |
| 26 | B | open_profile.m, plot_xy.m, grid_profile.m | Profiles after the first were plotted against the first profile's coordinates; files padded with zeros (plotted as data); y limits `c + 0.1c` wrong for positive minima. | Wrong multi-profile plots. | Per-profile coordinates, NaN padding, legacy zero padding trimmed on reading. | test_profiles_round_trip, test_legacy_zero_padded_profiles_are_trimmed |
| 27 | B | euler_decon.m | No background term; `dy = xin(2) − xin(1)`; the "Mode 0\|1" popup was off by one (choosing 0 enabled vertical-derivative mode). | Biased depths, wrong for dx ≠ dy, confusing mode. | Reid et al. (1990) with background, explicit vertical-derivative option, uncertainty filter. Sphere depth recovered within 8 %. | test_euler_recovers_sphere_depth |
| 28 | B | one_prism.m | `log(0)` for stations exactly above a prism corner (NaN or −Inf in total field and X, Y components). | Holes in modelled grids. | Cancellation-free formulation; verified against Harmonica to 5e-10 for all eight components. | test_nodes_exactly_above_corners_are_finite, test_prism_matches_harmonica |
| 29 | C | transform_grid.m | `rot90` on south-first arrays rotates clockwise on the map; coordinates not rotated with the data. | Mislabelled rotation. | Counter-clockwise in map view with the extent rotated. | test_rotate_and_flip_in_map_view |
| 30 | C | math_grid.m | Expression executed with `eval` (any MATLAB code). | Security and error handling. | Sandboxed expression evaluator; MATLAB syntax such as `C = A .* B;` accepted. | test_math_expression_is_sandboxed |
| 31 | C | potensoft.m, start.m | Figure toolbar buttons deleted by fixed index (crashes since MATLAB R2018b removed buttons); `warning('off','all')` hid every warning. | Program no longer starts in current MATLAB. | The interface was replaced (Qt); this code has no counterpart. | none, retired |
| 32 | C | copy_figure.m, context_*.m | `print -f2 -dmeta`: Windows-only and hard-coded figure number 2. | Copy fails elsewhere or copies the wrong figure. | PNG to the clipboard on every platform. | test_saved_and_copied_maps_are_readable_in_the_dark_theme |
| 33 | C | wiener.m | The tool blurs the input with a 10 x 10 box divided by 16 before deconvolving it, i.e. it demonstrates restoration rather than filtering the data. | Surprising output. | Kept as an option and documented; an adaptive Wiener noise filter is added. | test_wiener_restores_blurred_data |

## Conventions made explicit

* Grids: rows from south to north, columns from west to east (Surfer convention), x = easting, y = northing.
* Magnetic directions: inclination positive down, declination clockwise from north; X = north, Y = east, Z = down.
* Vertical derivative: z positive down (|k|^n), as in Potensoft.
* Directional filters: angles are geological strikes (clockwise from north) of the features to pass or reject.
* Continuation dialog keeps Potensoft's sign convention: negative distance = upward, positive = downward.
* Prism modelling: lengths in km (or m), density contrast in g/cm³ (gz in mGal), gradients in Eötvös (Potensoft printed mGal/km = 10 E), magnetisation in A/m (fields in nT).
* Pseudo-gravity: grid in nT with lengths in metres, density in g/cm³, magnetisation in emu/cm³ (gauss); verified against the analytic gravity of a uniformly magnetised sphere (1.0 % RMS error).
