# Density interface: depth from gravity and gravity of an interface

Two tools under *3-D Modeling > Density Interface*:

* **Interface Depth Inversion (Parker-Oldenburg)**: the depth of one density interface (Moho, basement)
  from a gravity anomaly grid.
* **Interface Gravity (Parker)**: the gravity anomaly of an interface given as a depth grid, for example
  to compute the effect of a Moho or basement model and strip it from a Bouguer anomaly.

The code is in `potensoft/core/interface.py`, the tests in `tests/test_interface.py`. Neither tool is a
port of an earlier program: both were written from the equations of Parker (1973) and Oldenburg (1974).
Section 5 lists what differs from 3DINVER.M (Gómez-Ortiz and Agarwal, 2005) and from MATLAB scripts
built on it.

## 1. Conventions

* Observations lie on the plane z = 0; z and depths are positive **down**.
* The interface lies at depth z0 + h(x, y): z0 is its mean (reference) depth, h its relief, positive
  where the interface is deeper.
* Δρ is the density **below** the interface minus the density **above** it, in g/cm³: about 0.3 to 0.5
  for lower crust over mantle, 0.2 to 0.6 for sediments over basement. With Δρ > 0 a positive anomaly
  means a shallower interface.
* Gravity in mGal. Lengths (coordinates, z0, depths) in the grid's unit, metres or kilometres; the unit
  only scales the Bouguer factor 2πGΔρ, with G = 6.67430 × 10⁻¹¹ m³ kg⁻¹ s⁻² (CODATA 2018).
* Frequencies in cycles per grid unit, as in every other filter of PotensoftPy; wavenumber k = 2π f.

## 2. Equations

**Forward** (Parker, 1973), with h positive down:

    F[Δg](k) = −2πGΔρ e^(−|k| z0) Σ_{n≥1} (−1)^(n+1) |k|^(n−1) / n! F[h^n]

The series alternates. It is often printed with every term positive; that form holds for a relief
measured **upward**. Used with h added to z0 as a depth, it gives the even terms the wrong sign, which
Gao and Sun (2019) showed for 3DINVER.M. The second order term is then wrong in sign, and every root and
every high of the interface comes out too shallow (section 5).

**Inversion** (Oldenburg, 1974): the same relation solved for F[h] and iterated,

    F[h_(i+1)] = H(k) [ −F[Δg] e^(|k| z0) / (2πGΔρ) − Σ_{n≥2} (−1)^(n+1) |k|^(n−1) / n! F[h_i^n] ]

H is a half cosine low pass: 1 below `f_pass`, 0 above `f_cut`, ½(1 + cos(π (f − f_pass) / (f_cut −
f_pass))) between. It is needed: e^(|k| z0) amplifies the short wavelengths without bound.

## 3. How the tools compute

1. Blank nodes are filled (smooth polyharmonic surface) for the FFT and blanked again in every output.
2. The mean anomaly is removed and attributed to the reference depth: the interface has mean depth z0
   over the padded grid. A constant added to the anomaly does not change the depths.
3. The anomaly is **padded** (default: smooth cubic merge, 50 % on each side), not tapered inside the
   grid, so no part of the data is forced to zero. The edge band of the dialog can blank the outer cells
   of the results afterwards.
4. Every iteration sums the whole series, term by term, until the largest term is below 10⁻⁸ of the
   first (Oldenburg's criterion, applied over the wavenumbers that H passes). The number of terms is not
   tied to the iteration count, and it is reported.
5. The iteration stops when a full update T(h) would change the depth by less than the tolerance, RMS
   over the data area (default z0 / 10 000), or after the maximum number of iterations.
6. When the relief is large compared with z0 the plain iteration can diverge (the updates grow three
   times in a row, or the relief passes 50 z0). It is then restarted from the linear solution with the
   under-relaxed step h ← h + ω (T(h) − h), ω = 0.5 and then 0.25. The solution is the same fixed point
   T(h) = h; the step used and the total number of iterations are reported. Only if ω = 0.25 also
   diverges is the iteration abandoned, with a warning, keeping the iterate with the smallest residual.
7. The forward anomaly of the result is computed with the full series on the same padded grid. Every
   forward sum (here and in Interface Gravity) is expanded about the middle of the depth range, not about
   z0: the relief about that level is always smaller than its depth, whereas about z0 the terms grow like
   e^(|k| (h − z0)) before they cancel and lose every digit at short wavelengths once the interface is
   deeper than 2 z0 (on the Eskişehir grid this turned a 0.4 mGal misfit into 86 mGal). The two
   expansions differ by the slab between the levels, which is added back.

**Outputs of the inversion**: the depth grid; the forward anomaly of that depth; the anomaly that was
inverted (band passed, mean restored); their difference (misfit); and a table, for each iteration, of the
RMS change a full update would make and of the number of series terms (`*_convergence.csv`). The message gives the depth
range, the band as wavelengths, the gain of the downward continuation at the cut-off, e^(2π z0 f_cut),
and the misfit.

**Warnings** are given when the iteration diverges, when the series does not converge (relief too large
for z0 at the wavelengths passed), when the interface reaches the observation plane, and when the cut-off
wavelength is longer than the grid.

The misfit is not zero even for a perfect inversion: the interface's own gravity contains wavelengths
shorter than the cut-off (made by the higher powers of h), which the band passed anomaly does not have.
It is small when the band and z0 suit the data (0.4 % of the inverted anomaly in the tests below); a large
misfit means strong nonlinearity, usually a cut-off too high for the relief.

## 4. Choosing the parameters

* **z0.** The dialog starts from the Spector and Grant depth of the lowest wavenumbers of the radial
  spectrum. It is a statistical depth to the deepest sources: check it with the Radially Averaged Power
  Spectrum tool and with seismic or borehole depths where there are any.
* **Band.** The starting cut-off is where e^(2π z0 f) reaches 5 (wavelength 3.9 z0), the full pass ends
  at 0.6 of that frequency (wavelength 6.5 z0). For a 30 km Moho that is about 94 and 156 km. Drag the
  two lines on the spectrum. A higher cut-off resolves more detail but amplifies noise and shallow
  sources by the reported gain and makes the iteration more nonlinear.
* **Data coverage.** The cut-off wavelength must also exceed what the data resolve: for data along
  profiles, at least about twice the line spacing; between the lines a grid holds only interpolation.
* **Δρ.** The depths scale roughly as 1 / Δρ: a 25 % error in the contrast is a 25 % error in the relief.
* **Before inverting**, remove what is not the interface: the effect of sediments (compute it with the
  forward tool from a sediment thickness model), long wavelength fields from deeper sources, and the
  regional trend. The method assigns all of the passed anomaly to one interface with one contrast.
* **Limits.** One interface, a constant density contrast, a flat observation surface (fine for data
  reduced to a common level; terrain is not modelled), and periodic FFT geometry behind the padding.

## 5. What differs from 3DINVER.M and from scripts built on it

A MATLAB script built on 3DINVER.M (`Gravimetrik_Moho.m`, with an XYZ reader and file output around the
3DINVER.M core) was run in Octave 8.4 on a synthetic basement and its algorithm copied into the tests,
where it reproduces the Octave run to 10⁻⁸ km (`test_old_script_matches_the_octave_run`). Its defects
and their effect:

| # | Earlier script | Effect | Here |
|---|---|---|---|
| 1 | Data lengths `longx = longy = 666` km fixed in the code (3DINVER.M's example value) | On a grid L km wide every wavenumber is scaled by L / 666; the downward continuation acts as if z0 were z0 L / 666 and the inversion degenerates into a filtered slab formula. Basement test (64 km grid): relief recovered at half its size, depths 2.06 to 3.03 km for a true 1.70 to 3.70 km | Wavenumbers from the grid spacing |
| 2 | All series terms positive while h is added to z0 as a depth (also in 3DINVER.M; Gao and Sun, 2019) | Roots and highs both too shallow. Exact Moho test: 2.7 km maximum error with the wavenumber axis corrected | Alternating series |
| 3 | The forward check uses the same series | A good fit of the computed to the observed anomaly does not test the formula | Forward series checked against exact integrals |
| 4 | Rows (y) divided by `longx`, columns by `longy` | Wrong for grids that are not square | Spacing per axis |
| 5 | Output coordinates rebuilt from zero with spacing max(x) / (n − 1) | Wrong position and spacing for UTM grids | Grid geometry kept |
| 6 | RMS change divided by 2N | Stops at √2 times the stated tolerance | RMS over the data area |
| 7 | Forward loop tests a variable that never changes (`sumas`) | One extra series term when the inversion stops at iteration 2 | Series to convergence |
| 8 | One series term more per iteration, at most 10 | Truncation and convergence mixed | Full series every iteration |
| 9 | Grids with one odd and one even size stop with an error; Tukey taper sets the outer 5 % of the data to the reference depth | Lost margins | Any size; padding |

Exact, non periodic Moho test (64 × 64 nodes, 7.5 km spacing, z0 30 km, Δρ 0.4 g/cm³, roots of 9 km,
highs of 7 km, band 90 to 60 km): maximum depth error inside the outer eight nodes 3.96 km for the
earlier script as written, 2.67 km with its wavenumber axis corrected, **0.45 km** for this tool
(`test_old_script_defects_stay_measured`).

## 6. Validation

| Test | Reference | Result |
|---|---|---|
| Forward, 2-D | Exact line integral, G ln((x² + (z0+h)²) / (x² + z0²)), 158 mGal anomaly | max 0.0002 mGal |
| Forward, 3-D | Exact vertical line elements, non periodic, 87 mGal anomaly | max 0.009 mGal |
| Forward, cosine interface | Analytic first and second harmonics | 0.03 % and 0.08 % (second harmonic positive) |
| Forward, interface down to 2.8 z0 | Exact line integral, 250 m nodes, 48 mGal anomaly | max 0.0004 mGal (about z0: 249 mGal wrong) |
| Inversion, Moho (km) | Exact non periodic data, 16 km of relief | max error 0.45 km, RMS 0.07 km, 5 iterations |
| Inversion, basin (m) | 120 × 80 UTM grid, dx 500 m, dy 600 m, 2000 m of relief | max error 45 m, RMS 9 m |
| Units | The same data in m and in km | identical depths (10⁻¹¹ m) |
| Mean, blanks, bad settings | Constant added, a blank block, divergent band | unchanged depths, blanks kept, warnings and finite results |

## 7. References

* Gao, X., and Sun, S. (2019). Comment on "3DINVER.M: A MATLAB program to invert the gravity anomaly
  over a 3D horizontal density interface by Parker-Oldenburg's algorithm". *Computers & Geosciences*,
  127, 133–137. https://doi.org/10.1016/j.cageo.2019.01.013
* Gómez-Ortiz, D., and Agarwal, B. N. P. (2005). 3DINVER.M: a MATLAB program to invert the gravity
  anomaly over a 3D horizontal density interface by Parker-Oldenburg's algorithm. *Computers &
  Geosciences*, 31(4), 513–520. https://doi.org/10.1016/j.cageo.2004.11.004
* Oldenburg, D. W. (1974). The inversion and interpretation of gravity anomalies. *Geophysics*, 39(4),
  526–536. https://doi.org/10.1190/1.1440444
* Parker, R. L. (1973). The rapid calculation of potential anomalies. *Geophysical Journal of the Royal
  Astronomical Society*, 31(4), 447–455. https://doi.org/10.1111/j.1365-246X.1973.tb06513.x
* Spector and Grant (1970), for the starting depth: see the references of docs/HOW_TO_USE.md.
