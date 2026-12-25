# PotensoftPy

[![DOI](https://zenodo.org/badge/github/1510392182.svg)](https://doi.org/10.5281/zenodo.25610318)

Gravity and magnetic data mapping, processing, modelling and inversion in Python, with a modern Qt
interface. PotensoftPy is the Python successor of **Potensoft 1.0** (MATLAB; Arısoy and Dikmen, 2011,
*Computers & Geosciences* 37, 935 to 942, doi:10.1016/j.cageo.2011.02.008): every one of its
209 files was read and mapped to Python, the new functions are tested against known answers, 33 defects of the
original were corrected, and then the program was extended with 2-D and 3-D modelling and inversion and with new tools.

**This application was migrated and created by Assist. Prof. Dr. Emir Balkan with the help of Claude AI Opus 5.5.**

Assist. Prof. Dr. Emir Balkan, Eskişehir Technical University, Institute of Earth and Space Sciences, Eskişehir/Türkiye

**How to use it:** [docs/HOW_TO_USE.md](docs/HOW_TO_USE.md) explains every tool step by step (also inside
the program: Help > How to Use PotensoftPy, F1).

![Main window](docs/images/02_main_image.png)

## What is in it

### 1. Potensoft 1.0, ported from MATLAB to Python

* **All 209 MATLAB files mapped** to Python (`docs/migration_map.csv`, checked by a test).
* **99 tools** in the original menu structure: 36 spatial convolution filters, 22 frequency-domain
  filters, RTP, RTE, pseudo-gravity, pseudo-magnetic, continuation, earth (layer) filter, vertical
  integration, TMI component transformations, radial sun shading, trend removal, derivatives, six edge
  detectors, Euler deconvolution, wavelet decomposition, gridding, grid math and utilities, profiles
  and 3D prism modelling of gravity, gravity gradients and magnetic fields.
* Reads and writes Potensoft projects, models and profiles, Surfer and Geosoft grids.

### 2. A new interface

* **Live previews** for every tool, an interactive power spectrum with draggable cut-offs, a tool search
  (Ctrl+K), a map property panel, light and dark themes, export to PNG/PDF/SVG/EPS/TIFF/BMP.
* **Automatic updates**: *Help > Check for Updates* finds a newer GitHub release, verifies its SHA-256
  checksum and replaces the program folder, keeping the old one until the new one has started.

### 3. Corrections

* **33 defects of Potensoft 1.0 corrected**, several of them quantitative (RTP errors up to 20 %,
  vertical derivatives up to 38 %, component transformations 45 %, RTE sign, cubic trend, Geosoft
  export, noise generator, kernels). See [docs/BUG_REPORT.md](docs/BUG_REPORT.md).

### 4. 2-D modelling and inversion

* **2-D profile modelling and inversion**: lines from any table (line number, X, Y, Z, gravity,
  magnetics, uncertainties, sensor heights, borehole lines), a mesh that follows the topography, Occam,
  smoothness constrained, Marquardt, focused and block inversion with exact limits, L0/L1/L2, robust
  weighting, target misfit or L-curve, boundaries, fixed cells, polygon and layered models with
  remanence and joint gravity and magnetic fitting, profile operations, 2-D Euler, batch inversion of
  all lines, a 3-D fence diagram and horizontal slices that open as grids. Misfits are reported in mGal
  or nT, with the smallest feasible contrast limit and the cells at a limit. See
  [docs/MODELLING_2D.md](docs/MODELLING_2D.md).

### 5. 3-D modelling and inversion

* **3-D mesh modelling and inversion**: areal data from any table, a prism mesh with rotated axes under
  the topography, the 2-D inversion family with depth weighting and exact limits, editable slices,
  equivalent layer derivatives, RTP and upward continuation at the stations, 3-D Euler deconvolution,
  a 3-D view and exports to VTK and grids. See [docs/MODELLING_3D.md](docs/MODELLING_3D.md).
* **PotensoftPy files** for modelling: `.pspyd` data files (a tab separated table with a settings
  header, for profile lines and areal stations), `.pspy2d` and `.pspy3d` projects.

### 6. Added tools

* **Gravity reduction**: Scintrex CG-5 dumps or spreadsheets to the complete Bouguer
  anomaly: base ties, least squares drift network, Longman tide, GRS80 normal gravity, second order
  free air, atmospheric and spherical cap corrections, terrain corrections to 166.7 km from
  automatically downloaded 1" elevation tiles or your own DEM, Nettleton and Parasnis densities, and
  band limited terrain correction of ICGEM grids. See
  [docs/GRAVITY_REDUCTION.md](docs/GRAVITY_REDUCTION.md).
* **Global model grids**: ICGEM `.gdf`, WGM2012 and other longitude/latitude grids are
  projected to UTM or transverse Mercator and resampled in metres, ready for filters, derivatives and
  Euler deconvolution. See [docs/GLOBAL_MODELS.md](docs/GLOBAL_MODELS.md).
* **Density interface** (Moho, basement): depth from a gravity anomaly by Parker's series and
  Oldenburg's iteration, with the even series terms in the corrected sign (Gao and Sun, 2019), the band
  set on the spectrum, padding instead of tapering and convergence, misfit and warnings reported; and the
  gravity of an interface given as depths or elevations. See
  [docs/INTERFACE_INVERSION.md](docs/INTERFACE_INVERSION.md).
* **Local stress from geoid heights** (Camelbeeck et al., 2013): X, Y and geoid heights from Excel or a
  text file, second derivatives, the divergence of the body force (local extension or compression),
  maximum shear, tectonic style and SH azimuth, with principal stress arrows on the map.
* **Regional and residual separation**: finite elements (Mallick and Sharma, 1999) with movable nodes and 8
  or 12 node elements, polynomials to order 6 with statistics.
* **Edges, derivatives and transforms**: local wavenumber, normalised standard deviation, balanced horizontal
  derivative, profile curvature, normalised full gradient maps and sections, Maxspot gradient maxima
  (Blakely and Simpson, 1986), classical second vertical derivative operators, 2-D Hilbert transforms, the
  gravity gradient tensor, Sobel, Canny and Laplacian of Gaussian edges.
* **Spectra, profiles and files**: spectrum and autocorrelation maps, 22 profile processing tools, map
  digitising, matrix text files and forward model files. Methods and references of these tools:
  [docs/ADDED_TOOLS.md](docs/ADDED_TOOLS.md).
* **Gridding** without other software: minimum curvature with tension, ordinary kriging, inverse
  distance, modified Shepard, radial basis functions, local polynomial, moving average and polynomial
  regression, besides gridfit and triangulation.

### 7. Licence

* Free software under the **GNU General Public License, version 3** (see the end of this page).

| Filter dialog with live spectrum | Reduction to the pole |
|---|---|
| ![Butterworth](docs/images/04_butterworth.png) | ![RTP](docs/images/05_rtp.png) |
| **3D prism modelling** | **Multi grid profiles** |
| ![Modelling](docs/images/07_modeling.png) | ![Profiles](docs/images/08_profile.png) |
| **2-D profile inversion** | **Fence diagram of line models** |
| ![2-D modelling](docs/images/18_model2d.png) | ![Fence](docs/images/19_fence.png) |
| **3-D mesh inversion** | **3-D model view** |
| ![3-D modelling](docs/images/20_model3d.png) | ![3-D view](docs/images/21_model3d_view.png) |

## Run from source

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python -m potensoft
```

Python 3.10 to 3.13. Dependencies: NumPy, SciPy, matplotlib, PySide6, PyWavelets, openpyxl, tifffile.

## Build the Windows .exe

On Windows, from the repository folder:

```bat
packaging\build_exe.bat
```

This creates a virtual environment, installs the requirements and PyInstaller, builds
`dist\PotensoftPy\PotensoftPy.exe` and runs its self test. Copy the whole `dist\PotensoftPy` folder to
install it anywhere. For a single-file exe set `ONEFILE = True` in `packaging/PotensoftPy.spec`
(it starts more slowly).

Alternatively, GitHub can build it for you: **Actions > Build Windows exe > Run workflow**; the exe is
attached to the run as an artifact (kept 90 days, visible only to people with access to the repository).
The workflow only runs when started by hand.

## Publish a release

Pushing a version tag builds, tests and self tests the program on a Windows runner, collects the
third party licences and publishes `PotensoftPy_<version>_Windows_x64.zip` as a GitHub Release:

```bash
git tag v2.8.3
git push origin v2.8.3
```

The tag must equal `potensoft.__version__`. Release notes come from `docs/release_notes/<tag>.md`.
The release also carries `PotensoftPy_<version>_Windows_x64.zip.sha256`; *Help > Check for Updates*
verifies downloads against it or against the digest GitHub computes. The update check of a private
repository needs an access token (see section 5.21 of the How to Use guide).
The workflow refuses to publish without `packaging/licenses/gridfit_license.txt` (included; see the
README in that folder). Keep the default folder build for public releases: it leaves the Qt libraries as
separate replaceable files, which the LGPL expects. Releases of a private repository are visible only
to people with access to it.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                      # 900+ tests: analytic checks, legacy bug reproductions, I/O, every GUI tool
```

The tests compare the transformations with analytic fields (sphere, dipole, prism), cross-check the
prism code and three Fourier operators against [Harmonica](https://www.fatiando.org/harmonica) when it is installed,
run line by line ports of the original routines beside the new ones for the quantitative defects, and drive every dialog
of the GUI offscreen. GitHub runs all of them on Linux after every change (`.github/workflows/tests.yml`); the
Windows workflows run them without `tests/test_gui.py` before they build the program.

## Documentation

* [How to use PotensoftPy: every tool step by step](docs/HOW_TO_USE.md)
* [MATLAB file to Python mapping](docs/migration_map.csv)
* [Corrections against Potensoft 1.0](docs/BUG_REPORT.md)
* [Edge effects in derivatives: causes, measured errors, remedies](docs/EDGE_EFFECTS.md)
* [2-D modelling: methods and validation](docs/MODELLING_2D.md)
* [3-D modelling: methods and validation](docs/MODELLING_3D.md)
* [Gravity reduction: methods, formulas, validation, references](docs/GRAVITY_REDUCTION.md)
* [Global gravity model grids: import, choice of product, processing sequence](docs/GLOBAL_MODELS.md)
* [Density interface: Parker-Oldenburg depth inversion and Parker forward](docs/INTERFACE_INVERSION.md)
* [Added tools: methods, conventions and references](docs/ADDED_TOOLS.md)
* [Example data: the 2015 Eskişehir gravity survey (CC BY 4.0)](paper/data/eskisehir/README.md)
* [Checks of the corrections on the original MATLAB code](paper/matlab_checks/README.md)

## How to cite

Balkan E (2026) PotensoftPy: gravity and magnetic data mapping, processing, modelling and inversion, version
2.8.3. Zenodo. https://doi.org/10.5281/zenodo.25610318

That DOI stands for all versions; the Zenodo page lists the DOI of each one, which you should cite when your
work depends on a particular version. *Cite this repository* on GitHub gives the reference in other formats.
Please also cite Arısoy and Dikmen (2011, doi:10.1016/j.cageo.2011.02.008) for the original Potensoft.

## Credits and licence

This application was migrated and created by Assist. Prof. Dr. Emir Balkan with the help of Claude AI Opus 5.5.

Assist. Prof. Dr. Emir Balkan, Eskişehir Technical University, Institute of Earth and Space Sciences, Eskişehir/Türkiye

**PotensoftPy is free software under the [GNU General Public License, version 3](LICENSE).** You may use,
study, change and share it, also at work. Whoever distributes it, changed or not, must pass on the source
code and the same licence, so it cannot become part of a closed program. It comes without any warranty.

The original Potensoft MATLAB code is © 2009 M. Özgü Arısoy and Ünal Dikmen (Ankara University); its Python
port is published with their permission. The gridfit port (BSD licence) and the Eskişehir survey data
(CC BY 4.0) keep their own terms; [NOTICE](NOTICE) lists them.

Algorithms after Mendonça and Meguid (prisms, as in Potensoft), Reid et al. 1990 (Euler), Miller and
Singh 1994 (tilt), Wijns et al. 2005 (theta), Cooper 2009 (hyperbolic tilt), Spector and Grant 1970
(spectral depth), Hinze et al. 2005 and Longman 1959 (gravity reduction) and J. D'Errico's gridfit
(BSD). Downloaded elevation: Terrain Tiles on AWS; SRTM data courtesy of the U.S. Geological Survey,
ETOPO1 courtesy of NOAA.
