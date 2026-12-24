# Edge effects in derivatives and other FFT products

Numbers in this note come from `benchmarks/edge_effects.py`
and can be reproduced with `python benchmarks/edge_effects.py` (about two seconds).

## Why there is an edge effect at all

The first vertical derivative is the operator |k| in the wavenumber domain. In
the space domain it is a weighted sum of differences between the value at a node
and the values around it, with weights falling off as 1/r^3. At a node close to
the edge of the data, part of that sum lies outside the data, where the field is
unknown. Every FFT method has to invent those values (the padding), and the
derivative inherits the error of the invention. Higher derivatives (|k|^2 and up),
tilt, theta and the analytic signal inherit it as well. No processing trick can
recover information that was never measured; the options are to invent the
outside field as plausibly as possible, to measure it, or to stop trusting the
results nearest to the boundary.

## Benchmark

Ground truth is a set of seven prisms with closed form gz and gzz: a deep regional
body, a sedimentary basin crossing the west edge, blocks crossing the north and
east edges, a shallow body 1.2 km outside the south edge, a body inside and a long
rotated fault block. Window 40 x 30 km, spacing 0.25 km (161 x 121 nodes).
Numbers are RMS errors of the first vertical derivative in bands of distance to
the data boundary (cells), divided by the RMS of the true derivative in the
interior (more than 20 cells inside). The best fitting plane of the error is
removed first: the planar part of a vertical derivative cannot be recovered from
a finite window by any method. "max" is the largest error, same normalisation.
"noise 0.03 mGal" adds white noise of 0.03 mGal to gz.

### A. Rectangular grid: padding methods

noise 0.0 mGal

| method                                             |    0-2 |    3-8 |   9-20 |    >20 |    max |
|----------------------------------------------------|-------:|-------:|-------:|-------:|-------:|
| cubic                                              |  0.118 |  0.068 |  0.036 |  0.015 |  0.402 |
| legacy                                             |  0.131 |  0.077 |  0.042 |  0.024 |  0.445 |
| taper                                              |  0.358 |  0.138 |  0.072 |  0.044 |  1.254 |
| mirror                                             |  0.347 |  0.139 |  0.070 |  0.032 |  1.231 |
| edge                                               |  0.249 |  0.097 |  0.048 |  0.023 |  1.088 |
| zero                                               | 10.160 |  0.742 |  1.079 |  0.846 | 45.739 |
| none                                               | 18.128 |  1.427 |  1.668 |  1.294 | 62.848 |
| cubic + first order detrend                        |  0.150 |  0.083 |  0.044 |  0.032 |  0.450 |

noise 0.03 mGal

| method                                             |    0-2 |    3-8 |   9-20 |    >20 |    max |
|----------------------------------------------------|-------:|-------:|-------:|-------:|-------:|
| cubic                                              |  0.141 |  0.111 |  0.096 |  0.092 |  0.452 |
| legacy                                             |  0.153 |  0.117 |  0.099 |  0.094 |  0.533 |
| taper                                              |  0.367 |  0.165 |  0.116 |  0.101 |  1.313 |
| mirror                                             |  0.357 |  0.165 |  0.114 |  0.097 |  1.288 |
| edge                                               |  0.264 |  0.132 |  0.103 |  0.094 |  1.140 |
| zero                                               | 10.159 |  0.748 |  1.082 |  0.851 | 45.823 |
| none                                               | 18.124 |  1.430 |  1.670 |  1.297 | 62.898 |
| cubic + first order detrend                        |  0.170 |  0.120 |  0.100 |  0.097 |  0.536 |

The default smooth cubic edge merge is the best of the padding methods. Mirror
padding and the cosine taper, which many programs use, are two to three times
worse within two cells of the edge; zero padding and no padding are unusable for
derivatives. Removing a first order trend first does not help a derivative.

### B. Irregular survey outline: filling the blank nodes

The survey outline has a corner cut off, a notch and an interior hole.

noise 0.0 mGal

| method                                             |    0-2 |    3-8 |   9-20 |    >20 |    max |
|----------------------------------------------------|-------:|-------:|-------:|-------:|-------:|
| blank fill nearest                                 |  0.231 |  0.082 |  0.038 |  0.033 |  1.550 |
| blank fill polyharmonic                            |  0.109 |  0.062 |  0.031 |  0.020 |  0.398 |

noise 0.03 mGal

| method                                             |    0-2 |    3-8 |   9-20 |    >20 |    max |
|----------------------------------------------------|-------:|-------:|-------:|-------:|-------:|
| blank fill nearest                                 |  0.246 |  0.121 |  0.099 |  0.101 |  1.452 |
| blank fill polyharmonic                            |  0.150 |  0.111 |  0.097 |  0.098 |  0.546 |

Potensoft 1.0 did not recognise blank nodes at all: the Surfer blank value
1.70141e38 entered the FFT as a number (bug 22 in BUG_REPORT.md). The simplest
remedy fills blank nodes with the nearest valid value. That surface is continuous
but its slope jumps at the data boundary and between neighbouring fill cells, and
derivatives amplify exactly those jumps: the largest error was 1.5 times the RMS of
the true signal. PotensoftPy fills blank nodes with a polyharmonic surface of order 3,
which honours every data node and keeps slope and curvature continuous across the
boundary (order 2 would be the minimum curvature surface of Briggs, 1974). The edge band error halves and the
largest error drops by a factor of three to four. This is the default for every
FFT operation (Edge treatment, Blank filling) and is available as Grid, Fill Blanks.

### C. Measured data beyond the edge

| method                                             |    0-2 |    3-8 |   9-20 |    >20 |    max |
|----------------------------------------------------|-------:|-------:|-------:|-------:|-------:|
| no buffer (cubic padding)                          |  0.141 |  0.111 |  0.096 |  0.092 |  0.452 |
| buffer of equal quality                            |  0.087 |  0.092 |  0.091 |  0.091 |  0.350 |
| buffer 1 km resolution, 0.5 mGal error, stitched   |  0.320 |  0.107 |  0.094 |  0.105 |  1.005 |
| buffer 2 km resolution, 1 mGal error, stitched     |  0.330 |  0.107 |  0.094 |  0.103 |  1.184 |
| buffer 4 km resolution, 2 mGal error, stitched     |  0.482 |  0.121 |  0.097 |  0.106 |  2.224 |

Data of the same quality beyond the edge removes the edge effect completely: the
first band is no worse than the interior. Data of lower resolution and accuracy,
as a global gravity model provides, does not: even with the seam misfit decayed
over 2 km, the first two cells get worse than with the cubic padding, because the
buffer lacks exactly the short wavelengths a derivative needs at the seam. Merge
other surveys only if they resolve the same wavelengths and share the same
reductions (datum, density, terrain correction).

### How far the edge effect reaches

Ratio of the error at a given distance from the boundary (cells) to the interior
error, first and second vertical derivative, irregular outline (section D of the script):

| case | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|------|---:|---:|---:|---:|---:|---:|---:|---:|
| dz, no noise (interior error 2.0 % of the signal) | 6.5 | 4.9 | 4.3 | 3.8 | 3.4 | 3.1 | 2.8 | 2.5 |
| dz, 0.03 mGal noise (interior error 9.8 %) | 1.8 | 1.4 | 1.4 | 1.2 | 1.2 | 1.2 | 1.1 | 1.1 |
| dz2, no noise (interior error 3.7 %) | 8.8 | 1.4 | 0.7 | 0.6 | 0.6 | 0.6 | 0.6 | 0.6 |
| dz2, 0.03 mGal noise (interior error 131 %) | 0.7 | 0.9 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

With realistic noise the first derivative is back to the interior error level
within two to three cells. The second vertical derivative of noisy data is
dominated by amplified noise everywhere (131 % of the signal at 0.25 km spacing
with only 0.03 mGal of noise): what looks like an edge problem in a second
derivative map is usually a noise problem, and the cure is a low pass filter or a
small upward continuation before differentiating, not padding.

## What did not help

Tried during this study and rejected because it was not better than the cubic
merge at the rectangular border:

* triharmonic or minimum curvature continuation over the whole padding
  (about equal, several times slower);
* end slopes estimated by least squares over 3, 5 or 8 nodes instead of 2
  (worse: the two node slope follows the field best);
* an equivalent layer of point sources (damped, with a source margin) used to
  extrapolate the field: five to ten times worse in the first two cells, because
  the layer field dies out within a few source depths of the data edge;
* integrating a space domain second vertical derivative to obtain the first:
  large long wavelength errors in this implementation.

## Recommendations

1. Keep the default edge treatment (cubic merge, polyharmonic blank filling).
2. Blank the data instead of letting a gridding program extrapolate it: grid
   nodes far from stations are not data, and derivatives show it. Grid Data has
   "Blank nodes outside the data hull"; Grid, Blank Edge Band removes a margin.
3. Before interpreting derivative maps, blank a band of 2 to 3 cells along the
   data boundary (Edge treatment, "Blank result near data edges", or Grid, Blank
   Edge Band). Do not draw contacts or Euler solutions inside that band.
4. For second derivatives, tilt derivative and similar high order products,
   reduce noise first (Gaussian or Butterworth low pass, or upward continuation by
   one to two grid spacings).
5. Where an adjacent survey of similar quality exists, merge it before
   differentiating and crop afterwards; that is the only remedy that removes the
   edge effect instead of reducing it.

## Reference

Briggs, I. C., 1974. Machine contouring using minimum curvature. Geophysics,
39(1), 39 to 48. https://doi.org/10.1190/1.1440410
