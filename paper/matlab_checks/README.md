# Checks against the original MATLAB code

The scripts in this folder measure every class A defect of Potensoft 1.0 (`docs/BUG_REPORT.md`) on the
**original MATLAB code**, so that no number in the paper rests on Python ports alone. Checks 01, 02, 03, 04, 06 and
07 call the original routines. The routines behind 05 and 08 are dialogs that cannot be called from a script: check05
reads the kernels from the original files and applies them with the function the dialogs use (`imfilter`), and check08
repeats the three calls to `imnoise` that the original dialog makes. They were run in MATLAB R2026b on Windows in
December 2026, and their output agreed with the ports to every printed digit. All but check08 were
also run beforehand in GNU Octave 8.4 (check08 needs `imnoise`, which Octave has only in its image package).

The original source is not part of this repository. `SOURCE_SHA256.txt` lists the checksums of the files these checks
read, so that anyone who has a copy of Potensoft 1.0 can see whether it is the same version. Inputs are generated inside
the scripts, and the table below holds the reference outputs.

## What you need

* The original source of Potensoft 1.0 (`C:\potensoft\src` in the scripts). If yours is elsewhere, change
  the `addpath` line of check01 to check07 and `src` in check05.
* The Image Processing Toolbox for check05 (`imfilter`; it falls back to `conv2`) and check08 (`imnoise`).

Put all files of this folder in one folder that is not inside the original source, make it the
current folder, and run a check by its name, e.g. `check01_rtp`.

## The checks and their results (MATLAB R2026b)

| Script | Defect | Original code run | Result |
|---|---|---|---|
| check01_rtp.m | Potensoft 1, RTP wavenumber axis | RTP.m | 19.67 % rms error; axis step 128/127 too large, no zero wavenumber |
| check02_dzder.m | Potensoft 2, vertical derivative wavenumbers | dzder.m | wavenumber index [4 3 2 1 0 0 1 2] instead of [4 3 2 1 0 1 2 3]; dz(50,50) 1.894e-4 against 2.203e-4 exact; 7.2 to 38.1 % rms error for spheres 0.3 to 3 km deep |
| check03_tz.m | Potensoft 4, total field to vertical field | transformation_T_to_z.m | 44.90 % rms error; peak 14.14 against 19.02 nT |
| check04_rte.m | Potensoft 5, reduction to the equator | RTE.m | at I = 0 the output is the negated input (correlation −1.0000) |
| check05_lowpass.m | Potensoft 15, spatial low pass kernels | spatial_lp_*.m | kernels sum to 5, 16, 10, 12 and 20: a −50 mGal grid becomes about −249 to −996 |
| check06_trend.m | Potensoft 20, cubic trend | remove_trend.m | residual 0.727 (2.48 % of the data) on an exact cubic; element (4,4) of the normal matrix is Σx²y, not Σx²y² |
| check07_geogrd.m | Potensoft 21, Geosoft grid export | export_geogrd.m, getgrd2.m | constant offset 1.0002 to 1.0005 (= zbase); 400 of 400 values clipped and errors of 5.6 to 105.6 nT on a 40000 nT grid; NVPTS written at byte 94 instead of 156 |
| check08_noise.m | Potensoft 24, noise generator | imnoise as called in Noise_generator.m | every output between 0 and 1 (Poisson and speckle all 0 on a −60 to −20 mGal grid) |
