# How to Use PotensoftPy

**This application was migrated and created by Assist. Prof. Dr. Emir Balkan with the help of Claude AI Opus 5.5.**

Assist. Prof. Dr. Emir Balkan, Eskişehir Technical University, Institute of Earth and Space Sciences, Eskişehir/Türkiye

PotensoftPy is the Python successor of Potensoft 1.0 (Arısoy and Dikmen, 2011) for mapping,
processing, modelling and inverting gravity and magnetic data: Potensoft was ported from MATLAB to
Python, given a new interface and corrected, and 2-D modelling, 3-D modelling and further tools were
added. This guide explains how to use every
part of the program: how to start, how to bring data in, how to set each tool up and what the
results mean. Press **F1** in any window to open it inside the program; the contents list on the
left jumps to any section and the box at the top finds a word.

Methods, formulas, conventions, limits and validation are described in the companion documents
(Help menu): `BUG_REPORT.md` (corrections against Potensoft 1.0), `EDGE_EFFECTS.md`, `MODELLING_2D.md`,
`MODELLING_3D.md`, `GRAVITY_REDUCTION.md`, `GLOBAL_MODELS.md`, `INTERFACE_INVERSION.md` and
`ADDED_TOOLS.md` (methods and references of the other added tools).

**Contents**

1. Getting started
2. The main window
3. Files and formats
4. The processing dialog
5. Tools with their own window
6. Tool reference (every menu entry)
7. 2-D Profile Modelling and Inversion
8. 3-D Mesh Modelling and Inversion
9. Workflows
10. Troubleshooting
11. Credits, citation and licence

## 1. Getting started

### 1.1 Install and start

**Windows (recommended).** Download `PotensoftPy_<version>_Windows_x64.zip` from the release page,
unzip it into any folder (for example `C:\Programs\PotensoftPy`) and double click
`PotensoftPy\PotensoftPy.exe`. Nothing else has to be installed: Python, MATLAB and the libraries are
inside the folder. Keep the whole folder together; the exe does not run on its own.

The program is not code signed, so Windows SmartScreen may warn on the first start. Choose
**More info**, then **Run anyway**.

You can also drop files on `PotensoftPy.exe` (or give them on the command line): a project
(`.pspy`, `.prj`) is opened, a model (`.pmod`, `.mod`) is added and shown, any other file is read as
a grid.

**From the source code** (Windows, Linux or macOS, Python 3.10 to 3.13):

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m potensoft
```

**Self test.** `PotensoftPy.exe --selftest` (or `python -m potensoft --selftest`) opens the main
window, loads demo data, draws maps, runs a set of filters and the modelling and gravity reduction
windows on synthetic data, writes `potensoftpy_selftest.log` into the temporary folder and closes. Use it when something behaves strangely after an update.

### 1.2 The first five minutes

1. Start the program. The **Start** page offers six cards: *New project*, *Open project*, *Open
   grid*, *Load demo data*, *Prism modelling* and *Find a tool*.
2. Click **Load demo data**. Two synthetic grids (`demo_gravity.grd`, `demo_magnetic.grd`) are written
   into a temporary project folder and open as map tabs.
3. Move the mouse over the map: the status bar at the bottom right shows x, y and the grid value.
4. Click the **Butterworth low pass** button on the toolbar (the funnel). The processing dialog opens
   with the current map as its input. Drag the green line in the power spectrum to change the
   cut-off, watch the preview, then press **Apply**. The result is saved, added to the project and
   opened as a new map tab.
5. Press **Ctrl+K**, type `tilt` and press Enter: the tilt angle dialog opens. Every tool can be found
   this way.
6. **File > Save Project** (Ctrl+S) writes the project file. Next time, the Start page lists it under
   *Recent projects*.

![Start page](images/01_welcome.png)

### 1.3 Units and conventions

| Quantity | Unit or convention |
| --- | --- |
| Coordinates | metres (any projected system); x east, y north. Longitude and latitude must be projected first (sections 5.6 and 7.2). |
| Gravity | mGal; gravity gradients in Eötvös (prism modelling with lengths in km) or mGal/m (2-D and 3-D modelling) |
| Magnetic field | nT |
| Density contrast | g/cm³ (the gravity reduction also accepts kg/m³) |
| Susceptibility | SI |
| Magnetisation | A/m in the prism modelling table; emu/cm³ (gauss) in pseudo-gravity, where 1 emu/cm³ = 1000 A/m |
| Inclination, declination | degrees; inclination positive down, declination clockwise from north |
| Depth | positive down in every model; elevations positive up |
| Frequencies in filters | cycles per length unit of the grid; Nyquist = 1 / (2 dx) |
| Continuation distance | negative = upward, positive = downward (as in Potensoft) |

## 2. The main window

![Main window](images/02_main_image.png)

### 2.1 Layout

* **Menu bar**: File, Edit, Add Files to Project, the twelve tool menus (Gravity Reduction, 3-D
  Modeling, 2-D Modeling, Grid, Profile, Spatial Domain Filters, Frequency Domain Filters, Gravity &
  Magnetic Tools, Derivatives, Edge Detection Tools, Euler Decon & Wavelet Trans., Analysis), View and
  Help. When the window is narrower than the menus, they continue on a second (or third) row, so every
  menu stays in sight. Hovering another title while a menu is open switches to it, the Left and Right
  keys move between menus, and Alt with the underlined letter opens one.
* **Toolbar**: the most used commands as buttons (section 2.4).
* **Project panel** (left): the grid, model and profile files of the project (section 2.5).
* **Map tabs** (centre): one tab per open grid, model or profile file (section 2.6). The *Start* tab
  cannot be closed.
* **Map properties panel** (right): every display setting of the active map (section 2.7).
* **Status bar** (bottom): messages on the left, the cursor position and grid value on the right.

The two side panels can be closed, moved, docked on either side or floated as separate windows.
**View > Project** and **View > Map properties** bring them back.

**Every window can be maximised.** The main window and every window opened from it (processing
dialogs, the modelling workbenches, viewers) have minimise, maximise and close buttons on the title
bar, and can be resized from any edge or corner. A window that would be larger than the screen is
fitted to the screen and centred the first time it opens.

### 2.2 The Start page

| Card | What it does |
| --- | --- |
| New project | asks for a project file name and folder and starts an empty project |
| Open project | opens a PotensoftPy (`.pspy`) or Potensoft 1.0 (`.prj`) project |
| Open grid | adds one or more grid files to the project and opens them |
| Load demo data | writes two synthetic grids and opens them (a temporary project is made if none is open) |
| Prism modelling | opens 3-D Modeling > 3-D Gravity Modeling |
| Find a tool | opens the tool search (Ctrl+K) |

Below the cards, *Recent projects* lists the last six projects; click one to open it. The credit line
of the program is shown under the title.

### 2.3 Menus

**File**

| Entry | Shortcut | What it does |
| --- | --- | --- |
| New Project... | Ctrl+N | new empty project (asks to save the current one first) |
| Open Project... | Ctrl+O | opens `.pspy` or `.prj`; the first grid of the project opens as a map |
| Save Project | Ctrl+S | saves to the current project file (asks for a name the first time) |
| Save Project As... | | saves under a new name; choose `.pspy` or the Potensoft 1.0 `.prj` format |
| Open Grid... | Ctrl+G | adds grid files (`.grd`, `.npz`, `.dat`, `.xyz`, `.txt`) to the project and opens them |
| Import Forward Model File (2dMan, g3dfor, m3dfor)... | | reads a 2-D mesh or 3-D prism text file (section 5.20) |
| Load Demo Data | | two synthetic grids |
| Export Figure As... | Ctrl+E | saves the active map as PNG, JPEG, TIFF, BMP, PDF, SVG or EPS (300 dpi) |
| Print... | Ctrl+P | prints the active map |
| Exit PotensoftPy | Ctrl+Q | closes the program (asks to save unsaved changes) |

**Edit**: *Copy Figure* (Ctrl+Shift+C) copies the active map to the clipboard as a picture; *Clear
Window* closes every map tab.

**Add Files to Project**: *Add Grid Files*, *Add Model Files* (`.pmod`, `.mod`) and *Add Profile Files*
(`.xy`, `.csv`). Added files are listed in the project panel and opened.

**Tool menus**: each entry opens a tool. Chapter 4 explains the common processing dialog, chapter 5
the tools with their own window, chapter 6 lists every entry with its parameters, chapters 7 and 8
cover the modelling workbenches.

**View**: *Search all tools...* (Ctrl+K), show or hide the *Project* and *Map properties* panels,
*Light theme*, *Dark theme*.

**Help**: *How to Use PotensoftPy* (F1, this guide), the method documents (corrections
against Potensoft 1.0, edge effects of FFT tools, 2-D modelling, 3-D modelling, gravity reduction,
global model grids, density interface, added tools), *Check for Updates...* (section 5.21) and *About PotensoftPy*
(version, credits, licences).

### 2.4 Toolbar

From left to right:

| Button | Command |
| --- | --- |
| New project, Open project, Save project | as in the File menu |
| Open grid | File > Open Grid |
| Grid info | Grid > Grid Info for the active grid |
| Search all tools | the tool search (Ctrl+K) |
| Reduction to the pole | Gravity & Magnetic Tools > RTP |
| Upward / downward continuation | Gravity & Magnetic Tools > Downward & Upward Continuation |
| Butterworth low pass | Frequency Domain Filters > Butterworth Filters > Low Pass Filter |
| Vertical derivative | Derivatives > dz Derivative |
| Tilt angle | Edge Detection Tools > Tilt Angle |
| Grid profile | Profile > Grid Profile |
| 3-D gravity modelling | 3-D Modeling > 3-D Gravity Modeling |
| Power spectrum | Analysis > Radially Averaged Power Spectrum |
| Export figure, Copy figure | as in the File and Edit menus |
| Toggle dark theme | switches between the light and the dark theme |

Hover over a button to see its name.

### 2.5 Project panel

A project is a list of files: **Grid Files**, **Model Files** and **Profile Files**, each with the
number of files in brackets. The header shows the project name (with `*` when there are unsaved
changes) and its folder.

* **Double click** a file to open it as a map tab (or to bring its tab to the front).
* **Right click** a file for *Open*, *Grid Info* and *Convert / Save As...* (grids only), *Show in
  folder* and *Remove from project*. Removing does not delete the file from the disk.
* Type in **Filter files...** to show only the files whose name contains the text.
* A file shown in red no longer exists at its path. Hover over a file to see its full path.

Every tool writes its results into the folder you choose in its dialog (by default the project
folder) and, unless you untick *Add results to the project*, adds them to this list.

### 2.6 Map tabs

Each tab shows one file. Above the map is a row of buttons.

**Map types** (the first group of buttons; hover to see the names):

| Kind | Map types |
| --- | --- |
| Grid | Image, Pseudocolor, Contour, Filled contour, Shaded relief, Vector (gradient arrows), Post (the nodes as coloured points), Surface, Surface + contour, Mesh |
| Model | Plan view, Depth projections, Voxel (3D) |
| Profile | Profile plot, with `<` and `>` to step through the profiles of the file |

**Map tools** (the second group):

| Button | Use |
| --- | --- |
| Reset view | back to the full extent |
| Zoom to rectangle | drag a rectangle; press again to stop zooming |
| Pan | drag the map; press again to stop |
| Distance and azimuth | click the first point, then the second: the distance and the azimuth (clockwise from north) are drawn on the map and shown in the status bar |
| Copy map to clipboard | picture of the map |
| Export map as image | as File > Export Figure As |

**Mouse.** Moving the mouse shows `x`, `y` and (for grids shown in 2-D) `z` in the status bar. While
measuring, the running distance and azimuth are shown too.

**Right click on the map** for a quick menu: *Copy to Clipboard*, *Export Figure As...*, *Title...*,
*X-label...*, *Y-label...*, *Box*, *Grid lines*, *Distance and Azimuth*, and for grids *Colormap*
(fourteen colour maps), *Reverse colormap* and *Histogram equalised colours*.

Tabs can be dragged to a new order and closed with the `x` on the tab.

### 2.7 Map properties panel

The panel always edits the map of the active tab; changes are drawn at once and saved with the
project (`.pspy`).

| Tab | Settings |
| --- | --- |
| General | title, colour map and *Reverse*, colour scale (linear or histogram equalised), automatic colour limits or minimum and maximum, colour bar on or off and its label, box, grid lines, equal axis scale, axes border width, background colour. A histogram of the grid values shows the colour limits. |
| Axes | x and y labels, automatic or fixed x and y limits, linear or logarithmic axes, reversed axes, tick direction, minor ticks, tick labels on or off |
| Contour | number of levels or a contour interval, first and last level, line colour (automatic, black, white, the colour map or a colour), line width and style, labels and their size, lines drawn over filled contours |
| Image | interpolation of the image, flat or smooth (Gouraud) shading, sun azimuth, elevation, relief exaggeration and blend mode for shaded relief, arrow spacing, scale and colour for vector maps, marker and size for post maps |
| View | azimuth, elevation, perspective, vertical exaggeration and the largest number of nodes drawn for the 3-D map types |
| Font | font name, size, title size and weight; for profiles the line colour, width, marker and the horizontal axis (distance, x or y) |

### 2.8 Search all tools (Ctrl+K)

Type any words: the list shows every tool whose name, menu, keywords or Potensoft 1.0 file name
contains all of them (for example `upward`, `rtp`, `edge`, `spector`, `icgem`, `euler`, `pspyd`).
Use the arrow keys and press **Enter**, or double click, to open the tool. The list also has the
commands *New project*, *Open project*, *Open grid*, *Load demo data* and *Toggle dark theme*.

### 2.9 Themes and keyboard shortcuts

**View > Light theme / Dark theme** (or the moon button) switches every window. The choice is
remembered. Map tabs, the processing dialogs and the histogram of the Map properties panel draw their
plots in the colours of the theme; the other tool windows and the modelling workbenches draw theirs
on white in both themes, as on paper. Exported pictures always have a white background.

| Shortcut | Main window | 2-D and 3-D modelling windows |
| --- | --- | --- |
| F1 | How to Use PotensoftPy | this guide at the chapter of that window |
| Ctrl+N | New project | |
| Ctrl+O | Open project | Open project (`.pspy2d` or `.pspy3d`) |
| Ctrl+S | Save project | Save project |
| Ctrl+I | | Import data (text or Excel) |
| Ctrl+G | Open grid | |
| Ctrl+E | Export figure | |
| Ctrl+P | Print | |
| Ctrl+Shift+C | Copy figure | |
| Ctrl+K | Search all tools | |
| Ctrl+Q | Exit | |
| Space | | Forward calculation |
| F5 | | Invert (2-D: the current line) |
| Shift+F5 | | Invert all lines (2-D) |
| Ctrl+Z | | Undo the last model change |

## 3. Files and formats

### 3.1 Projects

| Format | Read | Write | Content |
| --- | --- | --- | --- |
| PotensoftPy project `.pspy` | yes | yes | lists of grid, model and profile files (paths relative to the project folder), the display settings of every map |
| Potensoft 1.0 project `.prj` | yes | yes | the Potensoft 1.0 text format: file lists only |

A project file only refers to the data files; keep them in the project folder (or below it) so the
project can be moved or copied as one folder.

### 3.2 Grids

The format of a grid file is recognised from its content, not from its extension.

| Format | Read | Write |
| --- | --- | --- |
| Surfer ASCII (`DSAA`) `.grd` | yes | yes |
| Surfer 6 binary (`DSBB`) `.grd` | yes | yes |
| Surfer 7 binary (`DSRB`) `.grd` | yes | no |
| Geosoft uncompressed `.grd` (1, 2, 4 or 8 byte values) | yes | yes (4 byte float, or 2 byte as Potensoft 1.0) |
| NumPy archive `.npz` | yes | yes |
| XYZ text (x y z columns on a regular grid) `.dat`, `.xyz`, `.txt` | yes | yes |

Blank (missing) nodes are kept as blanks in every format. Use *Surfer ASCII* or *NumPy* when the full
precision matters; the Geosoft 2 byte format rounds the values.

Scattered (not gridded) x, y, z data are gridded with **Grid > Grid Data** (section 5.1).
Longitude and latitude grids are projected with **Grid > Import Global Model Grid** (section 5.6).

### 3.3 Prism models

| Format | Read | Write | Content |
| --- | --- | --- | --- |
| PotensoftPy model `.pmod` (JSON) | yes | yes | prisms with density, magnetisation and its direction, rotation; the observation grid and settings |
| Potensoft 1.0 model `.mod` | yes | yes | prism geometry only (physical properties are 0 when read) |

### 3.4 Profiles

| Format | Read | Write | Content |
| --- | --- | --- | --- |
| Potensoft profile `.xy` | yes | yes | three rows (x, y, value) per profile |
| CSV `.csv` | yes | yes | one profile with columns distance, x, y and the value of every sampled grid |

### 3.5 PotensoftPy data files (`.pspyd`)

`.pspyd` is PotensoftPy's own file for point data (stations) of the 2-D and 3-D modelling
workbenches: observed values, uncertainties, sensor heights and, when saved after modelling, the
calculated values and the differences. It is plain text that any spreadsheet or text editor opens.

* Line 1: `# PotensoftPy data file`.
* Line 2: `# ` followed by a JSON object with the settings: `"format": "potensoftpy-data"`,
  `"version": 1`, `"layout"` (`"lines"` for profile data or `"areal"` for scattered stations),
  the coordinate system, notes, and the observation settings of every line (lines layout) or of the
  survey (areal layout).
* Then a tab separated table with a header row.

Columns of the *lines* layout: `line`, `station`, `x`, `y`, `z`, `distance`, `grav`, `mag`,
`grav_sd`, `mag_sd`, `grav_elev`, `mag_elev`. Columns of the *areal* layout: `line`, `station`, `x`,
`y`, `z`, `grav`, `mag`, `grav_sd`, `mag_sd`, `gheight`, `mheight`, `grav_weight`, `mag_weight`.
Saved files may add `grav_calc`, `grav_residual`, `mag_calc` and `mag_residual`; these are ignored
when the file is read again.

An empty cell is a missing value. An uncertainty of `inf` marks a rejected point: it stays in the
file but has no weight in the inversion.

```
# PotensoftPy data file
# {"format": "potensoftpy-data", "version": 1, "layout": "areal", ...}
line	station	x	y	z	grav	mag	grav_sd	mag_sd	gheight	mheight	grav_weight	mag_weight
1	1	412000	4402000	812.4	-31.27		0.05					
```

The 2-D workbench opens a file of either layout (an areal file is split into lines by its `line`
column); the 3-D workbench opens either layout too (profile lines become one areal survey).

### 3.6 2-D and 3-D projects (`.pspy2d`, `.pspy3d`)

A modelling project keeps everything of one workbench session: the data (with every operation and
the original values), observation settings, meshes, models (values, limits, fixed cells, polygons),
inversion settings, boundaries, buffers and the results. `.pspy2d` belongs to the 2-D workbench,
`.pspy3d` to the 3-D workbench. Project files of earlier versions (`.p2d`, `.p3d`) still open; saving
them writes the new extension.

### 3.7 Exports

| From | Formats |
| --- | --- |
| Any map | PNG, JPEG, TIFF, BMP, PDF, SVG, EPS |
| Processing tools | grids in any format of section 3.2 |
| Prism modelling | the computed components as grids; the model as `.pmod` or `.mod` |
| Grid Profile | `.xy` and `.csv` profiles |
| 3D Euler deconvolution | solutions as a text table |
| Power spectrum | the spectrum as CSV |
| Gravity reduction | the station table (Excel or CSV), the anomaly as a grid, the report |
| 2-D workbench | line cells, data and settings (CSV and JSON), Excel, the section as a grid, DXF, `.pspyd`, pictures, horizontal slices as grids |
| 3-D workbench | cells (XYZV CSV), VTK for ParaView, plan slices as grids, Excel, `.pspyd`, pictures, Euler solutions (CSV) |

## 4. The processing dialog

Most entries of the Grid, Spatial Domain Filters, Frequency Domain Filters, Gravity & Magnetic Tools,
Derivatives, Edge Detection Tools and Euler Decon & Wavelet Trans. menus open the same dialog. Its
left side is the setup, its right side a live preview.

![Processing dialog](images/04_butterworth.png)

### 4.1 Header

The title of the tool, its menu path, the Potensoft 1.0 file it replaces and a short description with
the formula where there is one.

### 4.2 Input grid

The list shows every grid of the project; the active map is chosen when the dialog opens. **Browse...**
reads any other grid file. Below the list: number of nodes, spacing dx and dy, value range and the
Nyquist frequency 1 / (2 dx).

If the project has no grid yet, the program asks whether to open one or to load the demo grids.

### 4.3 Parameters

The parameter form depends on the tool (chapter 6 lists every parameter). Common kinds:

* **Numbers** with their unit. Frequencies are in cycles per length unit of the grid; the dialog shows
  the Nyquist frequency next to them. Lengths are in grid units.
* **Choices** (drop down lists).
* **Tick boxes**, for example *Remove first-order trend* or *Also save the filter grids*.
* **Optional fields** that may be left blank, for example the magnetisation direction in RTP (blank
  means induced magnetisation, along the geomagnetic field).
* **Kernel tables** of the spatial filters: type any weights; *Normalise kernel by its sum* divides
  them by their sum.
* **Map points**: in Radial Sunshading click the input preview to place the light source.

Frequency filter cut-offs start at values scaled to the grid (fractions of the Nyquist frequency);
derivative and continuation distances start at multiples of the grid spacing.

Every change updates the preview after a short pause. An invalid value is reported under the form.

### 4.4 Edge treatment: padding, blanks, edge band

Tools that work in the wavenumber domain (FFT) show the collapsible section **Edge treatment:
padding, blanks, edge band**. The FFT treats the grid as periodic, so the grid is extended before the
transform and the extension is removed afterwards.

| Setting | Choices and meaning |
| --- | --- |
| Edge padding | *Smooth cubic edge merge, overshoot controlled (recommended)*; *Potensoft size (next power of two) with cubic edge merge*; *Mirror + cosine taper to zero*; *Mirror (even reflection)*; *Repeat edge values*; *Zeros (after mean removal)*; *No padding* |
| Padding fraction per side | 0 to 2 times the grid size on each side (default 0.5; 0.25 for the reduction to the pole and to the equator, component conversions and pseudo gravity, see `EDGE_EFFECTS.md`, section E) |
| Smooth the edge slopes | smooths the slopes that the cubic padding continues along the edge (standard deviation in cells; default 0, and 4 for the tools just named, which noise at the edges would streak) |
| Blank filling | how blank nodes of an irregular survey are filled before the FFT: *Smooth polyharmonic surface, continuous curvature (recommended)* or *Nearest valid value* |
| Blank result near data edges | blanks the result within this many cells of the grid border and of blank areas (0 = keep everything). About 2 to 3 cells for first derivatives, more for second derivatives. |

Results next to the data edge depend on the unknown field outside the survey and are the least
reliable part of any derivative map; `EDGE_EFFECTS.md` shows how far the effect reaches.

![Edge treatment](images/17_edge_treatment.png)

### 4.5 Output grid

| Field | Meaning |
| --- | --- |
| Name | file name without extension (proposed from the input name and the tool) |
| Format | Surfer ASCII, Surfer 6 binary, Geosoft float, Geosoft 2 byte, NumPy archive or XYZ ASCII |
| Folder | where the files are written; the folder button chooses another |
| Add results to the project | lists the results in the project panel |
| Open result maps | opens every result as a map tab |

Tools with several results (for example the trend surface besides the residual, the dx, dy and dz
grids of an edge tool, or the filter grids) add a suffix to the name. An existing file is only
replaced after you confirm.

### 4.6 Preview

* Grid tools show **Input**, **Output** and, where it helps, **Input minus output**.
* Frequency domain tools show the **radially averaged power spectrum** of the input (dark line), of
  the output (blue) and the filter gain (red). **Drag the green lines** to set the cut-off
  frequencies; the parameter fields follow. Under the spectrum: Input, Filter |H| and Output. The
  **Frequency domain / Spatial domain** buttons switch the filter view between |H| over the
  wavenumber plane and the spatial impulse response.
* Spatial filters show the kernel.

Large grids are previewed on a decimated copy (the note says so); **Apply** always works on the full
grid.

### 4.7 Apply

**Apply** runs the tool on the full grid, writes the results and reports their names (and any
message, such as the trend equation) under the form. The dialog stays open, so you can change a
parameter and apply again. **Close** closes it.

## 5. Tools with their own window

### 5.1 Grid Data (Grid > Grid Data)

Interpolates scattered points onto a regular grid.

1. **Open...** a text file (`.dat`, `.txt`, `.csv`, `.xyz`; space, comma, semicolon or tab
   separated; header lines are skipped).
2. Choose the **X column (easting)**, **Y column (northing)** and **Z column (data)**. The line under
   them gives the number of points and their ranges; the map on the right posts the points.
3. **Grid geometry**: x and y minimum and maximum (filled from the data) and the number of nodes in x
   and y (proposed from the point spacing). The resulting spacing dx and dy is shown.
4. **Method**; its options appear in the **Method options** box below and change with the method:

   | Method | Kind | Options |
   | --- | --- | --- |
   | Gridfit, triangle / bilinear / nearest | smooth least squares surface (Potensoft) | smoothness (larger is smoother) |
   | Minimum curvature with tension | smoothest surface through the data (Briggs, 1974); tension against overshoot (Smith and Wessel, 1990) | tension 0 to 1 (0.25 is usual for potential fields) |
   | Ordinary kriging | geostatistical estimate (Matheron, 1963) with a variogram fitted to the data | variogram model, neighbours, nugget, range and sill (blank = fitted) |
   | Inverse distance to a power | weighted mean, weights 1 / d^p (Shepard, 1968); passes through the data | power, neighbours, search radius |
   | Modified Shepard | local quadratics blended by distance weights (Franke and Nielson, 1980); passes through the data | neighbours for the quadratics and for the weights |
   | Radial basis function | thin plate spline, multiquadric (Hardy, 1971), inverse multiquadric, Gaussian, linear, cubic, quintic | kernel, smoothing (0 = exact), neighbours |
   | Delaunay linear, Clough-Tocher cubic, nearest neighbour | triangulation based | none |
   | Moving average | mean of the data within a radius | radius, minimum number of points |
   | Local polynomial | weighted plane or quadratic through the nearest data | order, neighbours |
   | Polynomial regression | one polynomial surface for all data (a trend, not an interpolation) | order 0 to 6 |

   Minimum curvature (tension 0.25) and kriging are the usual choices for gravity and magnetic
   stations; inverse distance gives bull's eyes around isolated stations; polynomial regression and
   moving average smooth and do not honour the data.
5. **Blank nodes outside the data hull** leaves the area outside the survey blank instead of
   extrapolating.
6. **Preview** grids without saving; **Grid and save** writes the grid (name, format and folder below)
   and opens it.

Choose a spacing close to the typical station spacing. A much finer grid only adds interpolation.

### 5.2 Math Expression (Grid > Math Expression)

Builds a new grid from up to six grids **A** to **F** of the same size.

* Choose the grids (B to F may stay *not used*). The sizes are shown; grids of different sizes are
  refused.
* Type the **Expression**, for example `C = A - B`, `C = A * 1e5`, `C = (A - mean(A)) / std(A)`,
  `C = where(A > 0, A, 0)` or `C = hypot(A, B)`. The buttons under the field fill in these examples.
* Allowed: the letters A to F, `X` and `Y` (node coordinates), numbers, `+ - * / ^`, comparisons and
  functions such as `sqrt`, `abs`, `exp`, `log`, `log10`, `sin`, `cos`, `atan2`, `hypot`, `where`,
  `mean`, `std`. MATLAB style input such as `C = A .* B;` is accepted.
* **Preview**, then **Apply** to save.

### 5.3 Extract Grid (Grid > Extract Grid)

Cuts a rectangle out of a grid. **Drag a rectangle on the map** or type x min, x max, y min, y max.
The size of the subset is shown. **Extract** saves it.

### 5.4 Convert and Grid2data (Grid > Convert, Grid > Grid2data)

* **Convert** writes the chosen grid in another format (section 3.2). The project panel's right click
  *Convert / Save As...* opens the same dialog.
* **Grid2data** writes x y z columns. Choose the delimiter (space, comma, tab, semicolon) and whether
  blanked nodes are skipped, then **Save...**.

### 5.5 Grid Info (Grid > Grid Info)

A table of the grid's name, file, format, size, x and y limits, dx, dy, minimum, maximum, mean,
median, standard deviation and number of blanked nodes, with a map and a histogram of the values.

### 5.6 Import Global Model Grid (Grid > Import Global Model Grid)

Global gravity and magnetic models come as grids in longitude and latitude. Filters, derivatives,
continuation and Euler deconvolution need a grid in metres, so the grid is projected and resampled.

1. **Open...** an ICGEM calculation service grid (`.gdf`), a WGM2012 grid, any text file with the
   columns longitude, latitude, value, or a Surfer or Geosoft grid in degrees.
2. **Value column**: which column holds the value (1 is longitude, 2 latitude).
3. **New grid**: the coordinate system (UTM with zone and hemisphere, chosen from the grid centre; or
   transverse Mercator with central meridian, scale factor, false easting and northing, which includes
   the Turkish TM3 system), the **node spacing** in metres, the **area** (*largest rectangle inside the
   data*, no blanks, or *rectangle around all data*, blank corners) and the **interpolation** (cubic
   spline, smooth derivatives, or bilinear).
4. **Project and save**. The new grid is added to the project and opened.

`GLOBAL_MODELS.md` explains which product to download and a processing sequence.

### 5.7 Grid Profile and Multi Grid Profile (Profile menu)

1. Tick the grids to sample (Grid Profile samples one grid, Multi Grid Profile any number).
2. **Draw the profile on the map**: left click adds vertices, right click finishes the profile. Or
   type vertices as `x y` pairs, one per line, and press **Use typed vertices**. **Finish profile**
   ends the current one, **Clear** removes all.
3. **Sample spacing** (0 = the grid spacing) and **Map shown** (which grid is drawn under the
   profiles).
4. The profile curves are drawn below the map. **Save profiles...** writes every profile as a `.xy`
   file, or the first profile as a `.csv` table, and opens the result.

![Grid profiles](images/08_profile.png)

### 5.8 3-D Gravity Modeling and 3-D Magnetic Modeling (3-D Modeling menu)

Forward modelling of right rectangular prisms on a regular grid of stations.

1. **Observation grid**: easting from and to, number of stations along easting, the same for
   northing, observation height and the **length unit** (km: gravity in mGal and gradients in Eötvös;
   or m). The magnetic version also asks for the geomagnetic inclination and declination.
2. **Prisms**: one row per prism with name, east and north of the centre, size east and north, top
   and bottom depth, density contrast (gravity) or magnetisation in A/m with its inclination and
   declination (magnetics), and rotation. **Add prism**, **Remove selected**, or **Draw on plan
   view** (drag a rectangle on the *Plan view* tab).
3. **Output**: the components to compute (gravity: gz, gzx, gzy, gzz; magnetics: total field T and
   Tx, Ty, Tz), the grid format and the component shown.
4. The tabs on the right show the **Computed field**, the **Plan view (draw here)**, **Depth
   projections** and a **3D voxel** view. Every change recomputes after a short pause.
5. **Open model...** and **Save model...** read and write `.pmod` and `.mod`; **Save grids...** writes
   the chosen components.

If a model tab is active when the dialog opens, its model is loaded.

![Prism modelling](images/07_modeling.png)

### 5.9 3D Euler Deconvolution (Euler Decon & Wavelet Trans. menu)

Solves Euler's homogeneity equation in moving windows (Reid et al., 1990).

| Setting | Meaning |
| --- | --- |
| Structural index | gravity: 0 contact, 1 sill or dyke, 2 sphere; magnetics: 0 contact, 1 dyke, 2 pipe, 3 sphere |
| Euler window length (nodes) | size of the moving window |
| Window step (nodes) | 1 = every node |
| Maximum depth | solutions deeper than this are dropped (0 = no limit) |
| Max. depth uncertainty (%) | solutions with a larger relative depth error are dropped (0 = keep all) |
| Observation height | height of the data above the depth datum |
| Use the first vertical derivative as base data | uses dz of the grid (structural index + 1) |

**Run** shows the solutions over the grid, coloured by depth, with a depth histogram; they are also
drawn on the map tab of the grid. **Save solutions...** writes them as a text table (`.dat`, `.txt`
or `.csv`).

### 5.10 Radially Averaged Power Spectrum (Analysis menu)

Shows ln(power) against the radial frequency. **Drag across a straight part of the curve**: a line is
fitted and the mean depth of the corresponding source ensemble is estimated as h = −slope / (4π)
(Spector and Grant, 1970), with the slope of ln P against frequency in cycles per unit. Every segment
is listed with its frequency range, slope and depth. **Number of bins** sets the resolution,
**Clear segments** removes the fits, **Export spectrum (CSV)** saves frequency, power and ln power.

The depth estimate assumes a statistical ensemble of sources and a grid much larger than the depth;
treat it as an order of magnitude, not a depth to a particular body.

### 5.11 Wavelet Transform

A processing dialog (chapter 4) with the decomposition level and the wavelet type. Results:
approximation and details at full resolution, the approximation, horizontal, vertical and diagonal
coefficients and a wavelet analytic signal.

### 5.12 Radial Sunshading

A processing dialog with one extra step: **click the input preview** to place the light source. The
light x and y fields follow the click.

### 5.13 Raw Gravity to Complete Bouguer (Gravity Reduction menu)

From relative gravimeter readings to observed gravity and the free air, simple, spherical and complete
Bouguer anomalies. Work through the four tabs from left to right; each step shows its result as a
**Plot**, a **Table** and a **Report** on the right.

**1 Readings**

1. **Open...** the field readings: a Scintrex CG-5 dump (`.txt`) or a table (`.xlsx`, `.csv`, `.txt`,
   `.dat`). Give one file with all readings **in the order they were measured, base occupations
   included**.
2. **Columns**: for a table, pick the sheet, the header row and the column of each item (station,
   reading, date, time, coordinates, elevation, tide, SD). Names are matched automatically, also
   Turkish names and names with units. Tick *Dates written day first* if needed and press **Read with
   these columns**.
3. **Base stations**: **Detect** finds the bases by their prefix (BAZ, BASE, BS). Enter the absolute
   gravity of at least one base; the others are tied automatically.
4. **Reject flagged** rejects readings the quality check marks as unusable (CG-5 temperature out of
   range); names typed in the reject field are rejected too.
5. **Tide, occupations and drift**: the tide correction (as applied by the gravimeter, recomputed, or
   none), the clock offset from UTC (used to recompute the tide), mean or median of several readings
   of one occupation (and *use only the last N readings*), the gap after which a new occupation
   starts, and the drift and datum method (least squares network adjustment with a linear drift per
   day, or base to base). Press **Reduce readings**.

**2 Positions**: open the station coordinates if they are not in the readings file, choose the
coordinate system (UTM zone or transverse Mercator), the **elevation type** (above sea level, giving
the classical anomalies, or ellipsoidal GNSS heights, giving ellipsoidal anomalies) and the **sensor
height above the point**, then **Locate stations**.

**3 Terrain**: add the elevation model (SRTM tiles `.hgt`, `.hgt.gz`, `.zip`, a GeoTIFF or any grid),
set the outer radius, the radius up to which native DEM cells are used and the radius of the 250 m
cells, how close the DEM is tied to the station, *Spherical earth (Bullard B and C)*, *Replace sea
water by rock* and the datum offset (automatic or manual), then **Compute terrain corrections**.

**4 Anomalies**: the **reduction density** (typed, or estimated from the data with *Nettleton*,
*Parasnis* or *Parasnis + plane*; both methods assume the geology is not correlated with the
topography), the Bouguer reduction (spherical cap to 166.7 km, or infinite flat plate) and the
atmospheric correction, then **Compute anomalies**. **Export**: *Save table...*, *Grid the
anomaly...* (writes the anomaly as x y z points and opens Grid Data with them) and *Save report...*.

`GRAVITY_REDUCTION.md` gives every formula and option in detail.

### 5.14 Terrain Correction of a GGM Grid (Gravity Reduction menu)

For `gravity_anomaly_bg` grids (simple Bouguer anomaly) from the ICGEM calculation service. Open the
`.gdf`, give the maximum degree of the model, the density used in the grid and the outer radius, add
the elevation model and press **Compute and save grids**. The elevation model is smoothed to the
resolution of the model first. Three grids are written: the terrain correction (`_tc`), the complete
Bouguer anomaly (`_cba`) and the smoothed height used (`_H`).

### 5.15 Profile Processing Tools (Profile menu)

Processing of one profile at a time, with 22 tools (conventions and references in `ADDED_TOOLS.md`).

1. **Input profile**: a profile of the project (saved from *Grid Profile*), or **Open file...**: a
   PotensoftPy `.csv`, a Potensoft `.xy` file, or a plain text file with the distance in the first column
   and one or more value columns. The line below gives the number of samples,
   the spacing and the azimuth of the line (from its end points). An unevenly spaced profile is resampled
   to its median spacing for the tools.
2. **Tool**, grouped as *Magnetic transformations* (reduction to the pole and equator, pseudo gravity,
   pseudo magnetic; the profile azimuth enters as cos(D − azimuth), the effective direction for a 2-D
   source), *Continuation and derivatives* (continuation, first and second horizontal derivatives by
   differences or FFT, first vertical derivative by FFT or as the Hilbert transform of dx, second vertical
   derivative, vertical integral, analytic signal, Hilbert transform), *Regional and residual* (polynomial
   fitting, finite element regional with 2, 3 or 4 nodes), *Smoothing and sampling* (running average,
   interpolation to a new spacing, extension by padding, crop, flip) and *Analysis* (statistics, power
   spectrum with a depth fit, normalised full gradient section).
3. **FFT padding** for the frequency domain tools: as for grids, plus a *linear ramp*.
4. The plot shows the input (with the regional, when there is one) and the result; the box below the
   output settings shows the messages.
5. **Apply and save** writes each result series as a profile CSV (distance, x, y, value), the NFG section
   as a grid (x = distance, y = minus depth) and tables (harmonic scan, spectrum) as CSV.

**Normalised full gradient (NFG).** Choose the number of harmonics N, the depth range and step, the
Lanczos smoothing exponent m, *Remove the line joining the ends* (recommended:
the sine series forces zero at both ends) and the coefficient formula (trapezoidal sine sum, or
the Filon weighted sum, which is shifted by one sample). Closed maxima of the section mark source centres; the white cross marks the largest value.
Tick *Also scan the number of harmonics* and choose N where the largest NFG stops changing.

![NFG section of a profile](images/25_nfg.png)

### 5.16 Digitize Map Image (Grid menu)

Turns a scanned map into x, y, value points.

1. **Open image...** (PNG, JPEG, BMP, TIFF).
2. **Tie to map coordinates**: either *Image edges are the map limits* (type x and y at the
   edges), or *Control points*: press **Add control point**, click a point of known coordinates (a grid
   cross, a corner of the frame) and type its x and y. Three points fix the tie; a fourth or more give a
   misfit that tells how good the tie is. Control points correct margins around the frame, a slightly
   rotated scan and different x and y scales. Press **Apply the tie**.
3. **Digitise**: set the **value of the next points** (for example the contour value), and click along
   the contour; change the value and continue with the next contour. *Undo last* and *Clear* correct
   mistakes. The magnifier and hand of the toolbar zoom and pan (switch them off to click points).
4. **Save points...** writes `x,y,value`; the program offers to grid them with Grid Data.

### 5.17 Matrix Text Import and Export (Grid menu)

A matrix text file holds only the values, one grid row per line. **Import**:
choose the file, the x and y of the lower left node, the spacings, the row order (first line southern or
northern row) and, optionally, the value meaning *no data*; the grid is saved as a Surfer grid and
opened. **Export** writes any grid this way.

### 5.18 Finite Element Regional (Gravity & Magnetic Tools > Regional-Residual Separation)

A processing dialog (chapter 4) with one extra step: the element is drawn on the input preview and
**clicking near a node moves it** to the clicked point.

* **Element**: 8 nodes (quadratic, Mallick and Sharma, 1999) or 12 nodes (cubic, for a regional
  with more curvature).
* **Node values**: at the node, or from a window around it: mean, median or a local plane
  fit (recommended with noisy data, and unbiased at the corners).
* **Node positions**: blank for the grid corners and edge points; otherwise the
  coordinates, anticlockwise from the south west corner. Move nodes that fall on an anomaly to
  regional ground; the element may be any quadrilateral, also rotated or with curved edges.
* **Grid nodes outside the element**: blank or extrapolate.

The first output is the regional, the second the residual; the node table (x, y, value) is saved as CSV
and the message gives the correlation between data and regional.

![Finite element regional with a moved node](images/24_fem.png)

### 5.19 Maxspot (Edge Detection Tools)

Locates the maxima of the horizontal gradient (Blakely and Simpson, 1986): each node is
compared with its neighbours in four directions; the number of directions in which it is a maximum is
its *significance* (1 to 4), and a parabola gives the position and height of the maximum. Choose whether
to search the horizontal gradient of the grid (default) or the grid itself, the smallest significance,
whether only that level is kept, the largest number of points and the fraction of the highest maximum
below which maxima are ignored. The points are shown on the preview and, after **Apply**, on the map of
the input grid; the CSV table holds x, y, value and significance.

The defaults are significance 2 and more, and maxima above 5 % of the highest. The reason: a row or column that crosses the slope of an anomaly has its own maximum there, so
maxima of significance 1 draw spokes around every anomaly, while from significance 2 on the points
follow the contacts. Set the smallest significance to 1 and the fraction to 0 to list every maximum.

### 5.20 Import Forward Model File (File menu)

Reads text files of forward models (the format is recognised from the first line):

* a **2-D mesh** (`2dMan`): the cell values are shown as a section grid (y = minus depth) and its gravity,
  (km, kg/m³, stations at the cell centres) is saved as a profile. Use the 2-D
  workbench (chapter 7) to model and invert;
* **3-D gravity prisms** (`g3dfor`): a prism model (`.pmod`) for *3-D Gravity Modeling*;
* **3-D magnetic prisms** (`m3dfor`): a prism model with the field and magnetisation directions; the
  magnetisation is EI/100 A/m, because the intensity EI of the file already holds the factor 100 nT per
  A/m (see `ADDED_TOOLS.md`).

### 5.21 Check for Updates (Help menu)

PotensoftPy asks GitHub for the latest release of its repository and compares it with the running
version.

* **Check now** shows the latest version and its release notes.
* **Download and install** (Windows program only) downloads the release zip, verifies it with the SHA-256
  checksum that GitHub publishes for every release file (or the `.sha256` file of the release), unpacks
  it next to the program folder and closes PotensoftPy. The new version then replaces the program folder,
  keeps the previous one as a backup until it has started, and starts. If the program folder needs
  administrator rights, Windows asks for them. Save your project first; the program asks.
* **Skip this version** stops the start-up reminder for that version; **Open release page** opens it in
  the browser.
* **Settings**: *Check for a new version when PotensoftPy starts* (at most once a day, quietly when
  GitHub cannot be reached), the **GitHub repository** (`owner/name`), and an **access token**.

A **private repository** answers anonymous requests with "not found". Then either make the releases
public, or create a fine-grained personal access token on GitHub with read access to *Contents* of that
one repository and paste it here: it is stored encrypted for your Windows user (DPAPI), never as plain
text. Anyone who has the token can read the repository, so do not give PotensoftPy with a saved token to
others.

When PotensoftPy runs from the source code (not the Windows program), the check works but installing is
left to `git pull`.

### 5.22 Local Stress from Geoid Heights (Analysis menu)

Estimates the stress that the lateral variations of the gravitational potential energy (GPE) generate
inside each column of the lithosphere, with the geoid height N as a proxy of the GPE (Camelbeeck et al.,
2013; applied by Oruç and Balkan, 2021).

**Method.** In an isostatically compensated lithosphere the horizontal force per unit length between two
columns is F = −g²/(2πG) ΔN ≈ −2.3 × 10¹¹ ΔN N/m (Turcotte and Schubert, 2002, as Eq. 8 of Camelbeeck et
al., 2013), so the body force density is −K grad N with K = g²/(2πG). The force changes inside a column
with the second derivatives of the geoid; for a column of size Δx by Δy the depth integrated stress is

    S_xx = −K N_xx Δx²,   S_yy = −K N_yy Δy²,   S_xy = −K N_xy Δx Δy        (N/m)

(Camelbeeck et al., 2013, Eqs. 11 to 13). **Positive is extension**: a geoid high (negative curvature) is
a column of high GPE that spreads, a geoid low is compressed (their Fig. 2). From the tensor the tool
computes

* the **divergence** S_xx + S_yy (red extension, blue compression), the map of Oruç and Balkan (2021,
  Fig. 6) and Camelbeeck et al. (2013, Figs. 3 and 5);
* the horizontal **principal stresses** S1 ≥ S2 (eigenvalues) and their axes (eigenvectors), the azimuth
  of **SH**, the most compressive horizontal stress;
* the vertical deviatoric stress S_zz = −(S1 + S2) (zero trace) and from the three the **tectonic
  style**: vertical most compressive is normal faulting, vertical least compressive is thrust faulting,
  otherwise strike-slip; and the **maximum shear stress** (S_max − S_min)/2 (Camelbeeck et al., 2013,
  Fig. 10).

**Input.** An Excel sheet (.xlsx) or a text table (.dat, .txt, .csv, .xyz) with X, Y and the geoid
height in metres, or a geoid grid already in the project. The columns are found by their names (X, E,
Easting, UTM X; Y, N, Northing; Geoid, N, Undulation, Height) and can be changed in the lists.
Coordinates must be projected: UTM metres, or kilometres (choose km); longitude and latitude in degrees
are recognised, and the tool warns before computing. Points that fill a regular grid
are used as they are. Points that do not (a geographic model grid such as EIGEN-6C4 converted to UTM is
no longer regular) are interpolated first:

* **Thin plate spline** (default). On a synthetic geoid sampled on a 0.1° and a 0.025° geographic grid
  projected to UTM, it gave the smallest error of the second derivatives (0.4% and 0.1% of their
  range), against 0.6% and 0.5% for Clough-Tocher cubic and minimum curvature without tension, 1.3% and
  1.8% for linear triangulation and 2% and 5% for kriging. Tension in minimum curvature adds error.
* **Grid spacing**: the median distance between neighbouring points is proposed.
* **Area**: by default the largest rectangle inside the data, so that no node is extrapolated.

**Parameters.**

* **Second derivatives**: finite differences on the 3 × 3 neighbourhood of every node, as Camelbeeck et
  al. (2013) did (default; second order one sided differences on the border), or the Fourier domain
  (Oruç and Balkan, 2021), after removing the least squares quadratic surface, whose exact second
  derivatives are added back. Inside the grid both agree; the FFT is less accurate along the edges.
* **Cutoff wavelength** (off by default, which reproduces the published method). A Gaussian low pass of
  the geoid before the derivatives, done in the Fourier domain after removing the least squares
  quadratic surface (added back unchanged; its curvature is constant). The amplitude is halved at the
  cutoff: a wavelength of twice the cutoff keeps 84% of its amplitude, half the cutoff 6%, a quarter of
  it nothing worth mentioning. The Gaussian sigma is 0.187 times the cutoff. Near the edge the filtered
  grid depends on how the grid is extended: on a synthetic geoid the rms error of the curvature was 13%
  at one sigma from the edge, 2% at two sigmas and 0.2% at three. The nodes within **two sigmas** of the
  edge or of a blank (37.5 km for a 100 km cutoff) are therefore blanked, and the grid must be large
  enough to keep some nodes. Use the flexural wavelength of the area (see *Limits* below): shorter
  wavelengths of the geoid are not compensated isostatically and mostly reflect topography and shallow
  density, not the stress that the method assumes.
* **Extra smoothing** (sigma and window in nodes, off by default): a second, spatial Gaussian after the
  cutoff; Camelbeeck et al. (2013) note that filtering removes columns whose stress only
  reflects small relief or shallow bodies.
* **Column size**: by default the grid spacing (5 km in Camelbeeck et al., 2013). **The stress in N/m
  grows with the square of the column size**, so two maps are comparable only with the same column
  size; the curvature maps (N_xx, N_yy, N_xy in m/km²) do not depend on it.
* **Divide by thickness**: the depth integrated stress divided by a thickness gives an average stress in
  MPa (1 × 10¹⁰ N/m over 10 km is 1 MPa). Camelbeeck et al. (2013) give orders of magnitude only,
  because the thickness is not well defined everywhere.
* **Sign**: Camelbeeck et al. (2013) as above (default). Oruç and Balkan (2021) print Eqs. 2 to 4 without
  the minus sign; with that sign a geoid high comes out as compression. The second choice reproduces the
  printed equations for comparison. The values of their Fig. 6 (about ±5 × 10⁹ N/m) correspond to a 1 km
  column, and its arrows show (S_xx, S_yy) as one vector.

**Map and arrows.** Any output can be shown: divergence, maximum shear, S1, S2, tectonic style, SH
azimuth, the three curvatures and the geoid grid used. Arrows:

* **Principal axes** (default): at each arrow node two perpendicular axes; outward arrows (red) are
  extension, inward arrows (blue) compression, their length in proportion to the stress (the 98th
  percentile is drawn 0.45 arrow spacings long).
* **SH direction** as bars coloured by the tectonic style (normal red, strike-slip green, thrust blue),
  as in Camelbeeck et al. (2013, Figs. 4 and 8).
* **(S_xx, S_yy) as one vector**, as plotted by Oruç and Balkan (2021). These two numbers are not the
  components of a vector: rotating the axes changes the arrows. Use it only for comparison.

*Arrow cell* (nodes) sets the arrow spacing and *Arrow length factor* scales them. **Arrows from the
stress averaged over each cell** (on by default) average S_xx, S_yy and S_xy over the cell's nodes and
draw the principal axes of that mean tensor at the centre of the cell (a cell needs at least half of
its nodes). Off, each arrow is the single node in the middle of its cell. Where the
stress changes within less than the arrow spacing, single nodes are aliased: neighbouring arrows then
point in unrelated directions, however regular the map looks. The averaged tensor does not depend on
the axes. Averaging only removes the aliasing, it does not make a rough field smooth: a cell mean still
passes much of the curvature at wavelengths near the arrow spacing, so coherent arrows need the
cutoff wavelength as well.

**How coherent the arrows are.** After Compute (and on the preview map) the tool reports the mean
difference of the SH direction between neighbouring arrows. Directions that have nothing to do with
each other differ by 45° on average; arrows that follow a field that varies smoothly at the arrow
spacing differ by much less. A value near 45° means the arrows show noise, not a stress pattern.

**What the summary reports.** Besides the divergence, the share of the nodes in extension and the
tectonic styles, the summary gives the share of the variance of the input geoid's curvature (its
Laplacian, from the Hann tapered spectrum) at wavelengths shorter than the cutoff, or shorter than
100 km when no cutoff is set, and with a cutoff the share of the rms curvature that the low pass
keeps. When more than half of the curvature is shorter than 100 km and no cutoff is set, it says so.
Note that extension at about half of the nodes is expected and is not a result: the divergence of a
smooth field averages to nearly zero over an area (the local sources sum to zero).

**Save results** writes the shown map and the main maps (divergence, maximum shear, style, SH azimuth,
curvatures and the geoid grid used; *Save every map* writes all), a node table (`_nodes.csv`: x, y,
geoid, curvatures, S_xx, S_yy, S_xy, S1, S2, azimuths of S1 and SH, S_zz, divergence, maximum shear,
style) and the arrows (`_arrows.csv`: x, y, S1, S2, azimuths of S1 and SH, and the number of nodes
averaged, 1 for single node arrows), and opens the shown map with its arrows and a colour scale
centred on zero. The arrows of an opened map are not kept in the project; the CSV files keep them for
other programs.

**Limits** (Camelbeeck et al., 2013). The method gives only the part of the stress due to the GPE; far
field plate forces and tractions from mantle flow are not in it. It assumes isostatic compensation,
which does not hold below the flexural wavelength (100 to 200 km for an elastic thickness of 10 km), and
constant integration limits, which fails where the topography changes steeply. Patterns of a few columns
deserve caution; patterns wider than the compensation wavelength are the robust part, which the
*Cutoff wavelength* keeps. A global model expanded to a high degree (EIGEN-6C4 to degree 2190) resolves
wavelengths of a few tens of kilometres, so without a cutoff most of its curvature is of this short,
uncompensated kind. The stresses
integrated over a whole plate sum to zero: local sources do not stretch or shorten it as a whole.

![Local stress from geoid heights](images/26_geoid_stress.png)

## 6. Tool reference

Every menu entry of the main window, in menu order, with its parameters as the dialog shows them.
"Set from the grid" means the starting value is computed from the input grid when the dialog opens
(cut-offs as fractions of the Nyquist frequency, distances as multiples of the grid spacing).

<!-- TOOL REFERENCE START (generated by packaging/make_tool_reference.py; do not edit by hand) -->

### 6.1 Gravity Reduction

#### Raw Gravity to Complete Bouguer

**Menu:** Gravity Reduction › Raw Gravity to Complete Bouguer  ·  added to Potensoft 1.0

From gravimeter readings to the complete Bouguer anomaly in four steps: readings (tide, drift, base ties), positions and heights, terrain correction, anomalies.

Opens its own window, described in section 5.13.

#### Terrain Correction of a GGM Grid

**Menu:** Gravity Reduction › Terrain Correction of a GGM Grid  ·  added to Potensoft 1.0

Terrain correction for a simple Bouguer anomaly grid from the ICGEM calculation service, giving the complete Bouguer anomaly.

Opens its own window, described in section 5.14.

### 6.2 3-D Modeling

#### 3-D Gravity Modeling

**Menu:** 3-D Modeling › 3-D Gravity Modeling  ·  **Potensoft 1.0 file:** `gravity_modeling.m, multi_prism.m, one_prism.m`

Gravity and gravity gradients of right rectangular prisms on a grid of stations.

Opens its own window, described in section 5.8.

#### 3-D Magnetic Modeling

**Menu:** 3-D Modeling › 3-D Magnetic Modeling  ·  **Potensoft 1.0 file:** `magnetic_modeling.m, multi_prism.m, one_prism.m`

Total field and its components over magnetised right rectangular prisms on a grid of stations.

Opens its own window, described in section 5.8.

#### 3-D Mesh Modelling and Inversion

**Menu:** 3-D Modeling › 3-D Mesh Modelling and Inversion  ·  added to Potensoft 1.0

Areal gravity and magnetic data: 3-D prism mesh, forward modelling and inversion, equivalent layer, 3-D Euler deconvolution, slices, 3-D view and exports.

Opens its own window, described in chapter 8.

#### Interface Depth Inversion (Parker-Oldenburg)

**Menu:** 3-D Modeling › Density Interface › Interface Depth Inversion (Parker-Oldenburg)  ·  added to Potensoft 1.0

Depth of a density interface (Moho, basement) from a gravity anomaly in mGal: Parker's (1973) series rearranged by Oldenburg (1974) and iterated to a fixed point, with depth positive down and the sign of the even terms as Gao and Sun (2019) corrected it. The anomaly is band passed (drag the two lines on the spectrum); the data are padded, not tapered inside the grid. If the iteration diverges it is restarted with a half and then a quarter step (same solution). Outputs: depth, the forward anomaly of that depth, the anomaly that was inverted and their difference, and the convergence table. Remove the effects of other sources (sediments, regional field) first: the method puts all of the passed anomaly on one interface with one density contrast. Method, conventions and validation: docs/INTERFACE_INVERSION.md.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Mean depth z0 | length (grid units) | from 0 | set from the grid | Mean depth of the interface below the observation plane, in the grid's length unit. The mean anomaly is attributed to it. The starting value is the Spector and Grant depth of the lowest wavenumbers: check it against the Radially Averaged Power Spectrum tool and any seismic depths. |
| Density contrast (g/cm3) | number | -3 to 3 | 0.4 | Density below the interface minus density above it. Mantle minus lower crust about 0.3 to 0.5; basement minus sediments 0.2 to 0.6. Positive when the lower layer is denser: a positive anomaly then means a shallower interface. |
| Full pass up to | frequency (cycles per length unit) | from 0 | set from the grid | Frequency (cycles per unit) up to which the anomaly is inverted unchanged: wavelengths longer than 1 / f. |
| Cut-off at | frequency (cycles per length unit) | from 0 | set from the grid | Frequency (cycles per unit) above which the anomaly is removed: wavelengths shorter than 1 / f (half cosine between the two). The depth is downward continued by exp(2 pi f z0): keep that gain moderate (it is reported), or noise and shallow sources turn into large relief. |
| Length unit | choice | metres (UTM); kilometres | metres (UTM) | Unit of the grid coordinates and depths. It only scales the Bouguer factor 2 pi G drho: with the wrong unit the relief is off by 1000. |
| Stop at RMS change | length (grid units) | from 0 | set from the grid | Stop when a full update would change the depth by less than this, RMS over the data area, in the grid's length unit; blank = z0 / 10000. |
| Maximum iterations | whole number | 1 to 1000 | 100 |  |
| Save forward, inverted and misfit grids | tick box | on or off | on | Also save the forward anomaly of the depth, the band passed anomaly that was inverted, and their difference. |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### Interface Gravity (Parker)

**Menu:** 3-D Modeling › Density Interface › Interface Gravity (Parker)  ·  added to Potensoft 1.0

Gravity anomaly (mGal) on the observation plane of an interface given as a depth grid (positive down) or an elevation grid (positive up), in the grid's length unit, by Parker's (1973) series summed until it converges. Use it to compute the effect of a Moho or basement model, for example to strip it from a Bouguer anomaly. Outside the grid the relief is continued by the padding.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Density contrast (g/cm3) | number | -3 to 3 | 0.4 | Density below the interface minus density above it. Mantle minus lower crust about 0.3 to 0.5; basement minus sediments 0.2 to 0.6. Positive when the lower layer is denser: a positive anomaly then means a shallower interface. |
| The grid holds | choice | Depths (positive down); Elevations (positive up) | Depths (positive down) | Depths below the observation plane, or elevations of the interface. Many Moho and basement models are elevations, negative below sea level. |
| Plane elevation | number | any | set from the grid | Elevation of the observation plane, used only for elevation input: depth = this elevation minus the interface elevation; 0 for data reduced to sea level. |
| Reference depth | length (grid units) | from 0 | blank | The anomaly is relative to a flat interface at this depth; blank = the mean depth. May be left blank. |
| Length unit | choice | metres (UTM); kilometres | metres (UTM) | Unit of the grid coordinates and depths. It only scales the Bouguer factor 2 pi G drho: with the wrong unit the relief is off by 1000. |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

### 6.3 2-D Modeling

#### 2-D Profile Modelling and Inversion

**Menu:** 2-D Modeling › 2-D Profile Modelling and Inversion  ·  added to Potensoft 1.0

Gravity and magnetic profiles: 2-D cell and polygon models, forward modelling and inversion of one line or all lines, 2-D Euler deconvolution, fence diagram and horizontal slices.

Opens its own window, described in chapter 7.

### 6.4 Grid

#### Smooth / Resample

**Menu:** Grid › Smooth  ·  **Potensoft 1.0 file:** `smooth_grid.m`

Refine inserts 2^n - 1 interpolated nodes between neighbouring nodes; Resample sets a new number of columns and rows over the same extent; Gaussian (sigma = window / 3), moving mean and moving median smooth with a window of the given size.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Operation | choice | Refine nodes (interp2); Resample to nx by ny; Resample to a spacing dx, dy; Gaussian smoothing; Moving mean; Moving median | Refine nodes (interp2) |  |
| Refinement levels (2^n - 1 new nodes) | whole number | 0 to 6 | 1 |  |
| Interpolation | choice | nearest; linear; cubic; quintic | linear |  |
| Columns (resample) | whole number | 2 to 20000 | set from the grid | May be left blank. |
| Rows (resample) | whole number | 2 to 20000 | set from the grid | May be left blank. |
| Window size (smoothing) | whole number | 2 to 101 | 3 |  |
| Spacing dx (resample to spacing) | number | from 0 | set from the grid | May be left blank. |
| Spacing dy (blank = dx) | number | from 0 | blank | May be left blank. |

#### Transform

**Menu:** Grid › Transform  ·  **Potensoft 1.0 file:** `transform_grid.m`

Rotates the grid by 90, 180 or 270 degrees counter-clockwise, or flips it along x or y.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Operation | choice | Rotation (counter-clockwise); Flip X; Flip Y | Rotation (counter-clockwise) |  |
| Angle | choice | 90; 180; 270 | 90 |  |

#### Set Coordinates

**Menu:** Grid › Set Coordinates

Gives the grid new corner coordinates. The node values are not changed.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| x min | number | any | set from the grid |  |
| x max | number | any | set from the grid |  |
| y min | number | any | set from the grid |  |
| y max | number | any | set from the grid |  |

#### Fill Blanks

**Menu:** Grid › Fill Blanks

Fills blank nodes. The polyharmonic surface honours every valid node and keeps slope and curvature continuous across the data boundary. Filled areas are interpolations, not data: use them for display or as an FFT input, not for interpretation.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Method | choice | Smooth polyharmonic, continuous curvature (recommended); Minimum curvature; Nearest value + smoothing iterations | Smooth polyharmonic, continuous curvature (recommended) |  |
| Smoothing iterations (nearest only) | whole number | 0 to 10000 | 50 |  |

#### Blank Edge Band

**Menu:** Grid › Blank Edge Band  ·  added to Potensoft 1.0

Blanks the nodes closest to the data boundary. Derivative and other FFT results there depend on the unknown field outside the data and are the least reliable part of the map: about 2 to 3 cells for first derivatives, more for second derivatives (docs/EDGE_EFFECTS.md).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Band width (cells) | whole number | 0 to 500 | 2 |  |
| Along the grid border | tick box | on or off | on |  |
| Around blank areas | tick box | on or off | on |  |

#### Noise Generator

**Menu:** Grid › Noise Generator  ·  **Potensoft 1.0 file:** `Noise_generator.m`

Adds synthetic noise of the chosen type, for testing filters. A seed makes the noise repeatable.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Noise type | choice | Normally distributed random noise; Uniformly distributed random noise; Gaussian white noise (mean, variance); Poisson noise; Multiplicative (speckle) noise | Normally distributed random noise |  |
| Multiplication factor / counts per unit | number | from 0 | 1 |  |
| Mean (Gaussian white noise) | number | any | 0 |  |
| Variance (Gaussian, speckle) | number | from 0 | 0.04 |  |
| Random seed (blank = random) | whole number | 0 to 2147483647 | blank | May be left blank. |
| Also save the noise grid | tick box | on or off | off |  |

#### Grid Data

**Menu:** Grid › Grid Data  ·  **Potensoft 1.0 file:** `grid_data.m, gridfit.m`

Interpolates scattered x, y, z data onto a regular grid (gridfit, Delaunay, Clough-Tocher, nearest neighbour or thin-plate spline).

Opens its own window, described in section 5.1.

#### Math Expression

**Menu:** Grid › Math Expression  ·  **Potensoft 1.0 file:** `math_grid.m`

Builds a new grid from up to six grids of the same size with an expression such as C = A - B.

Opens its own window, described in section 5.2.

#### Extract Grid

**Menu:** Grid › Extract Grid  ·  **Potensoft 1.0 file:** `extract_grid.m`

Cuts a rectangular part out of a grid: drag a rectangle on the map or type the limits.

Opens its own window, described in section 5.3.

#### Convert

**Menu:** Grid › Convert  ·  **Potensoft 1.0 file:** `convert_grid.m`

Writes a grid in another format: Surfer ASCII or binary, Geosoft, NumPy or XYZ.

Opens its own window, described in section 5.4.

#### Grid2data

**Menu:** Grid › Grid2data  ·  **Potensoft 1.0 file:** `grid2dat.m`

Writes the grid nodes as x y z columns in a text file.

Opens its own window, described in section 5.4.

#### Grid Info

**Menu:** Grid › Grid Info  ·  **Potensoft 1.0 file:** `Grid_info.m`

Size, extent, spacing and statistics of a grid, with its map and histogram.

Opens its own window, described in section 5.5.

#### Import Global Model Grid

**Menu:** Grid › Import Global Model Grid  ·  added to Potensoft 1.0

Projects a longitude and latitude grid (ICGEM .gdf, WGM2012, any geographic grid) onto a grid in metres (UTM or transverse Mercator).

Opens its own window, described in section 5.6.

#### Digitize Map Image

**Menu:** Grid › Digitize Map Image  ·  added to Potensoft 1.0

Digitises points from a scanned map: tie the image to map coordinates by its corner limits or by control points, click points with their value (for example along contours) and save them as x, y, value for Grid Data.

Opens its own window, described in section 5.16.

#### Matrix Text Import and Export

**Menu:** Grid › Matrix Text Import and Export  ·  added to Potensoft 1.0

Reads a text file holding only grid values (one row per line, coordinates given separately), or writes a grid that way.

Opens its own window, described in section 5.17.

#### Extend (Pad) Grid

**Menu:** Grid › Extend (Pad) Grid  ·  added to Potensoft 1.0

Writes the grid with the padding that the FFT tools add, for use in other programs or to see what a padding method does.

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

### 6.5 Profile

#### Grid Profile

**Menu:** Profile › Grid Profile  ·  **Potensoft 1.0 file:** `grid_profile.m`

Samples a grid along a profile drawn on the map or typed as vertices.

Opens its own window, described in section 5.7.

#### Multi Grid Profile

**Menu:** Profile › Multi Grid Profile  ·  **Potensoft 1.0 file:** `multi_grid_profile.m`

Samples several grids along the same profiles.

Opens its own window, described in section 5.7.

#### Profile Processing Tools

**Menu:** Profile › Profile Processing Tools  ·  added to Potensoft 1.0

Processing of single profiles: reductions to the pole and equator, pseudo gravity and pseudo magnetic, continuation, derivatives, Hilbert transform, analytic signal, polynomial and finite element regionals, running average, resampling, cropping, spectrum, and the normalised full gradient (NFG) section.

Opens its own window, described in section 5.15.

### 6.6 Spatial Domain Filters

Every filter in this menu is a convolution with a small kernel. They share one dialog: the kernel is shown as an editable table (change any weight before you press Apply), followed by *Normalise kernel by its sum* (its starting state is the last column of the second table) and two settings:

| Setting | Choices | Default | Notes |
| --- | --- | --- | --- |
| Boundary | Default (zero); Replicate; Symmetric; Circular | Replicate |  |
| Operation | Convolution; Correlation | Convolution |  |

| Menu | Kernel | Divided by its sum |
| --- | --- | --- |
| Low Pass Filters › Gaussian | `[1 2 1; 2 4 2; 1 2 1]` | on |
| Low Pass Filters › Averaging | `[0 1 0; 1 1 1; 0 1 0]` | on |
| Low Pass Filters › Low Pass 1 | `[1 1 1; 1 2 1; 1 1 1]` | on |
| Low Pass Filters › Low Pass 2 | `[1 1 1; 1 4 1; 1 1 1]` | on |
| Low Pass Filters › Low Pass 3 | `[1 1 1; 1 12 1; 1 1 1]` | on |
| High Pass Filters › Mean Removal | `[-1 -1 -1; -1 9 -1; -1 -1 -1]` | off |
| High Pass Filters › High Pass 1 | `[0 -1 0; -1 5 -1; 0 -1 0]` | off |
| High Pass Filters › High Pass 2 | `[1 -2 1; -2 5 -2; 1 -2 1]` | off |
| Order1 Derivative Filters › Sobel Row Detector | `[1 0 -1; 2 0 -2; 1 0 -1]` | off |
| Order1 Derivative Filters › Sobel Column Detector | `[-1 -2 -1; 0 0 0; 1 2 1]` | off |
| Order1 Derivative Filters › Prewitt Row Detector | `[1 0 -1; 1 0 -1; 1 0 -1]` | off |
| Order1 Derivative Filters › Prewitt Column Detector | `[-1 -1 -1; 0 0 0; 1 1 1]` | off |
| Order1 Derivative Filters › Roberts Row Detector | `[-1 0 0; 0 1 0; 0 0 0]` | off |
| Order1 Derivative Filters › Roberts Column Detector | `[0 0 -1; 0 1 0; 0 0 0]` | off |
| Order2 Derivative Filters › Laplacian 1 | `[0 -1 0; -1 4 -1; 0 -1 0]` | off |
| Order2 Derivative Filters › Laplacian 2 | `[-1 -1 -1; -1 8 -1; -1 -1 -1]` | off |
| Order2 Derivative Filters › Laplacian 3 | `[1 -2 1; -2 4 -2; 1 -2 1]` | off |
| Order2 Derivative Filters › Laplacian 4 | `[-1 0 -1; 0 4 0; -1 0 -1]` | off |
| Shift and Difference Filters › Horizontal | `[0 -1 0; 0 1 0; 0 0 0]` | off |
| Shift and Difference Filters › Vertical | `[0 0 0; -1 1 0; 0 0 0]` | off |
| Gradient Directional Filters › East | `[-1 1 1; -1 -2 1; -1 1 1]` | off |
| Gradient Directional Filters › SouthEast | `[-1 -1 1; -1 -2 1; 1 1 1]` | off |
| Gradient Directional Filters › South | `[-1 -1 -1; 1 -2 1; 1 1 1]` | off |
| Gradient Directional Filters › Southwest | `[1 -1 -1; 1 -2 -1; 1 1 1]` | off |
| Gradient Directional Filters › West | `[1 1 -1; 1 -2 -1; 1 1 -1]` | off |
| Gradient Directional Filters › Northwest | `[1 1 1; 1 -2 -1; 1 -1 -1]` | off |
| Gradient Directional Filters › North | `[1 1 1; 1 -2 1; -1 -1 -1]` | off |
| Gradient Directional Filters › Northeast | `[1 1 1; -1 -2 1; -1 -1 1]` | off |
| Embossing Filters › East | `[-1 0 1; -1 1 1; -1 0 1]` | off |
| Embossing Filters › SouthEast | `[-1 -1 0; -1 1 1; 0 1 1]` | off |
| Embossing Filters › South | `[-1 -1 -1; 0 1 0; 1 1 1]` | off |
| Embossing Filters › Southwest | `[0 -1 -1; 1 1 -1; 1 1 0]` | off |
| Embossing Filters › West | `[1 0 -1; 1 1 -1; 1 0 -1]` | off |
| Embossing Filters › Northwest | `[1 1 0; 1 1 -1; 0 -1 -1]` | off |
| Embossing Filters › North | `[1 1 1; 0 1 0; -1 -1 -1]` | off |
| Embossing Filters › Northeast | `[0 1 1; -1 1 1; -1 -1 0]` | off |

#### User Defined Filter

**Menu:** Spatial Domain Filters › User Defined Filters  ·  **Potensoft 1.0 file:** `spatial_user_defined.m`

Your own convolution kernel, up to 11 x 11 cells: set the rows and columns, type the weights and choose whether they are divided by their sum.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Kernel (up to 11 x 11) | kernel matrix | up to 11 x 11 | see the kernel |  |
| Normalise kernel by its sum | tick box | on or off | off |  |
| Boundary | choice | Default (zero); Replicate; Symmetric; Circular | Replicate |  |
| Operation | choice | Convolution; Correlation | Convolution |  |

The preview shows the kernel as an image.

### 6.7 Frequency Domain Filters

#### Low Pass Filter (Circularly Symmetric)

**Menu:** Frequency Domain Filters › Circularly Symmetric Filters › Low Pass Filter  ·  **Potensoft 1.0 file:** `cs_lp_filter.m`

Response: H = 1 for f <= fc, else 0.  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Cut-off frequency | frequency (cycles per length unit) | from 0 | set from the grid |  |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### High Pass Filter (Circularly Symmetric)

**Menu:** Frequency Domain Filters › Circularly Symmetric Filters › High Pass Filter  ·  **Potensoft 1.0 file:** `cs_hp_filter.m`

Response: H = 0 for f <= fc, else 1.  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Cut-off frequency | frequency (cycles per length unit) | from 0 | set from the grid |  |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### Band Pass Filter (Circularly Symmetric)

**Menu:** Frequency Domain Filters › Circularly Symmetric Filters › Band Pass Filter  ·  **Potensoft 1.0 file:** `cs_bp_filter.m`

Response: H = 1 for f1 < f <= f2.  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Low cut-off | frequency (cycles per length unit) | from 0 | set from the grid |  |
| High cut-off | frequency (cycles per length unit) | from 0 | set from the grid |  |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### Band Stop Filter (Circularly Symmetric)

**Menu:** Frequency Domain Filters › Circularly Symmetric Filters › Band Stop Filter  ·  **Potensoft 1.0 file:** `cs_bs_filter.m`

Response: H = 0 for f1 < f < f2.  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Low cut-off | frequency (cycles per length unit) | from 0 | set from the grid |  |
| High cut-off | frequency (cycles per length unit) | from 0 | set from the grid |  |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### Low Pass Filter (Tanh)

**Menu:** Frequency Domain Filters › Tanh Filters › Low Pass Filter  ·  **Potensoft 1.0 file:** `tanh_lp_filter.m`

Response: H = 0.5[tanh(2(f+fc)/w) - tanh(2(f-fc)/w)].  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Cut-off frequency | frequency (cycles per length unit) | from 0 | set from the grid |  |
| Transition band slope | frequency (cycles per length unit) | from 0 | set from the grid |  |
| Shape | choice | radial; separable | set from the grid |  |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### High Pass Filter (Tanh)

**Menu:** Frequency Domain Filters › Tanh Filters › High Pass Filter  ·  **Potensoft 1.0 file:** `tanh_hp_filter.m`

Response: H = 1 - tanh low pass.  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Cut-off frequency | frequency (cycles per length unit) | from 0 | set from the grid |  |
| Transition band slope | frequency (cycles per length unit) | from 0 | set from the grid |  |
| Shape | choice | radial; separable | set from the grid |  |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### Band Pass Filter (Tanh)

**Menu:** Frequency Domain Filters › Tanh Filters › Band Pass Filter  ·  **Potensoft 1.0 file:** `tanh_bp_filter.m`

Response: H = LP(f2) - LP(f1).  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Low cut-off | frequency (cycles per length unit) | from 0 | set from the grid |  |
| High cut-off | frequency (cycles per length unit) | from 0 | set from the grid |  |
| Transition band slope | frequency (cycles per length unit) | from 0 | set from the grid |  |
| Shape | choice | radial; separable | set from the grid |  |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### Band Stop Filter (Tanh)

**Menu:** Frequency Domain Filters › Tanh Filters › Band Stop Filter  ·  **Potensoft 1.0 file:** `tanh_bs_filter.m`

Response: H = 1 - band pass.  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Low cut-off | frequency (cycles per length unit) | from 0 | set from the grid |  |
| High cut-off | frequency (cycles per length unit) | from 0 | set from the grid |  |
| Transition band slope | frequency (cycles per length unit) | from 0 | set from the grid |  |
| Shape | choice | radial; separable | set from the grid |  |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### Low Pass Filter (Gaussian)

**Menu:** Frequency Domain Filters › Gaussian Filters › Low Pass Filter  ·  **Potensoft 1.0 file:** `gaussian_lp_filter.m`

Response: H = exp(-f^2 / 2fc^2).  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Cut-off (standard deviation) | frequency (cycles per length unit) | from 0 | set from the grid |  |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### High Pass Filter (Gaussian)

**Menu:** Frequency Domain Filters › Gaussian Filters › High Pass Filter  ·  **Potensoft 1.0 file:** `gaussian_hp_filter.m`

Response: H = 1 - exp(-f^2 / 2fc^2).  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Cut-off (standard deviation) | frequency (cycles per length unit) | from 0 | set from the grid |  |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### Low Pass Filter (Butterworth)

**Menu:** Frequency Domain Filters › Butterworth Filters › Low Pass Filter  ·  **Potensoft 1.0 file:** `butterworth_lp_filter.m`

Response: H = 1 / (1 + (f/fc)^n).  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Cut-off frequency | frequency (cycles per length unit) | from 0 | set from the grid |  |
| Filter degree | whole number | 1 to 15 | set from the grid |  |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### High Pass Filter (Butterworth)

**Menu:** Frequency Domain Filters › Butterworth Filters › High Pass Filter  ·  **Potensoft 1.0 file:** `butterworth_hp_filter.m`

Response: H = 1 - 1 / (1 + (f/fc)^n).  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Cut-off frequency | frequency (cycles per length unit) | from 0 | set from the grid |  |
| Filter degree | whole number | 1 to 15 | set from the grid |  |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### Laplacian of Gaussian Filter

**Menu:** Frequency Domain Filters › Laplacian of Gaussian Filter  ·  **Potensoft 1.0 file:** `laplacian_lp_filter.m`

Response: H = q exp(1 - q),  q = f^2 / 2 sigma^2.  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Gaussian width (sigma) | frequency (cycles per length unit) | from 0 | set from the grid |  |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### Low Pass Filter (Cosine Roll-off)

**Menu:** Frequency Domain Filters › Cosine Roll-off Filters › Low Pass Filter  ·  **Potensoft 1.0 file:** `cosroll_lp_filter.m`

Response: H = cos^n(pi/2 (f-f1)/(f2-f1)) between f1 and f2.  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Low cut-off | frequency (cycles per length unit) | from 0 | set from the grid |  |
| High cut-off | frequency (cycles per length unit) | from 0 | set from the grid |  |
| Filter degree | whole number | 1 to 4 | set from the grid |  |
| Shape | choice | radial; separable | set from the grid |  |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### High Pass Filter (Cosine Roll-off)

**Menu:** Frequency Domain Filters › Cosine Roll-off Filters › High Pass Filter  ·  **Potensoft 1.0 file:** `cosroll_hp_filter.m`

Response: H = 1 - cosine roll-off low pass.  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Low cut-off | frequency (cycles per length unit) | from 0 | set from the grid |  |
| High cut-off | frequency (cycles per length unit) | from 0 | set from the grid |  |
| Filter degree | whole number | 1 to 4 | set from the grid |  |
| Shape | choice | radial; separable | set from the grid |  |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### Reject Direction (Cosine Directional)

**Menu:** Frequency Domain Filters › Cosine Directional Filters › Reject Direction  ·  **Potensoft 1.0 file:** `dircos_reject_filter.m`

Response: H = 1 - |cos(az_k - strike - 90)|^n.  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Strike to reject (deg) | angle (degrees) | -360 to 360 | set from the grid |  |
| Filter degree | whole number | 1 to 3 | set from the grid |  |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### Pass Direction (Cosine Directional)

**Menu:** Frequency Domain Filters › Cosine Directional Filters › Pass Direction  ·  **Potensoft 1.0 file:** `dircos_pass_filter.m`

Response: H = |cos(az_k - strike - 90)|^n.  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Strike to pass (deg) | angle (degrees) | -360 to 360 | set from the grid |  |
| Filter degree | whole number | 1 to 3 | set from the grid |  |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### Pass Direction (Directional)

**Menu:** Frequency Domain Filters › Directional Filters › Pass Direction  ·  **Potensoft 1.0 file:** `directional_pass_filter.m`

Response: H = 1 for wavenumbers perpendicular to strikes between the two limits, 0 elsewhere.  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Low strike (deg) | angle (degrees) | -360 to 360 | set from the grid |  |
| High strike (deg) | angle (degrees) | -360 to 360 | set from the grid |  |
| Edge taper (deg) | angle (degrees) | -360 to 360 | set from the grid |  |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### Reject Direction (Directional)

**Menu:** Frequency Domain Filters › Directional Filters › Reject Direction  ·  **Potensoft 1.0 file:** `directional_reject_filter.m`

Response: H = 0 for wavenumbers perpendicular to strikes between the two limits, 1 elsewhere.  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Low strike (deg) | angle (degrees) | -360 to 360 | set from the grid |  |
| High strike (deg) | angle (degrees) | -360 to 360 | set from the grid |  |
| Edge taper (deg) | angle (degrees) | -360 to 360 | set from the grid |  |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### Low Pass Filter (Butterworth Elliptic)

**Menu:** Frequency Domain Filters › Butterworth Elliptic Filters › Low Pass Filter  ·  **Potensoft 1.0 file:** `butterworth_elliplp_filter.m`

Response: H = 1 / (1 + ((u/a)^2 + (v/b)^2)^n).  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Cut-off along axis | frequency (cycles per length unit) | from 0 | set from the grid |  |
| Axis azimuth (deg) | angle (degrees) | -360 to 360 | set from the grid |  |
| Filter degree | whole number | 1 to 15 | set from the grid |  |
| Minor semi-axis (blank = Potensoft 0.05/dx) | frequency (cycles per length unit) | from 0 | set from the grid | May be left blank. |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### High Pass Filter (Butterworth Elliptic)

**Menu:** Frequency Domain Filters › Butterworth Elliptic Filters › High Pass Filter  ·  **Potensoft 1.0 file:** `butterworth_elliphp_filter.m`

Response: H = 1 - elliptic low pass.  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Cut-off along axis | frequency (cycles per length unit) | from 0 | set from the grid |  |
| Axis azimuth (deg) | angle (degrees) | -360 to 360 | set from the grid |  |
| Filter degree | whole number | 1 to 15 | set from the grid |  |
| Minor semi-axis (blank = Potensoft 0.05/dx) | frequency (cycles per length unit) | from 0 | set from the grid | May be left blank. |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### Strike Filter

**Menu:** Frequency Domain Filters › Strike Filter  ·  **Potensoft 1.0 file:** `strike.m / strike_filter.m`

Response: H = exp(-h |k| |cos(az_k - strike)|).  Frequencies are in cycles per length unit; Nyquist = 1/(2 dx).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Strike to enhance (deg) | angle (degrees) | -360 to 360 | set from the grid |  |
| Upward continuation distance | length (grid units) | from 0 | set from the grid |  |
| Also save the filter grids | tick box | on or off | off | Writes \|H\| in the frequency domain and the spatial impulse response as extra grids (Potensoft auto save option). |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### Wiener Filter

**Menu:** Frequency Domain Filters › Wiener Filter  ·  **Potensoft 1.0 file:** `wiener.m`

Wiener restoration as in Potensoft: a box blur of the given size (divided by 16) is deconvolved.  Untick the first option to deconvolve the input itself.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Sigma (noise level) | number | from 0 | 1 |  |
| Gamma (max. inverse gain) | number | from 1e-06 | 10 |  |
| Alpha (1 = Wiener, 0 = inverse) | number | 0 to 1 | 1 |  |
| Blur kernel size (cells) | whole number | 1 to 50 | 10 |  |
| Blur the input first (Potensoft behaviour) | tick box | on or off | on |  |

#### Adaptive Wiener Smoothing

**Menu:** Frequency Domain Filters › Adaptive Wiener Smoothing

Local-statistics Wiener noise filter (scipy.signal.wiener).  New in PotensoftPy.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Window size (cells) | whole number | 3 to 51 | 5 |  |

### 6.8 Gravity & Magnetic Tools

#### Reduction to the Pole

**Menu:** Gravity & Magnetic Tools › RTP  ·  **Potensoft 1.0 file:** `RTP.m, reduction_pole.m`

H = 1 / (Theta_m Theta_f).  Leave the magnetisation direction blank for induced magnetisation.  Unstable near the magnetic equator: the tool warns for induced sources below an inclination of 18 degrees and refuses below 1.8 degrees; use the reduction to the equator there.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Geomagnetic inclination (deg) | angle (degrees) | -90 to 90 | 55 |  |
| Geomagnetic declination (deg) | angle (degrees) | -360 to 360 | 5 |  |
| Magnetisation inclination (blank = induced) | angle (degrees) | -90 to 90 | blank | May be left blank. |
| Magnetisation declination (blank = induced) | angle (degrees) | -360 to 360 | blank | May be left blank. |
| Remove first-order trend | tick box | on or off | on | Potensoft removed a linear trend before this transformation.  The plane is not added back: untick this for a grid whose regional field was already removed. |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### Reduction to the Equator

**Menu:** Gravity & Magnetic Tools › RTE  ·  **Potensoft 1.0 file:** `RTE.m, reduction_equator.m`

H = Theta_f0 Theta_m0 / (Theta_f Theta_m).  Stable at every inclination.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Geomagnetic inclination (deg) | angle (degrees) | -90 to 90 | 55 |  |
| Geomagnetic declination (deg) | angle (degrees) | -360 to 360 | 5 |  |
| Magnetisation inclination (blank = induced) | angle (degrees) | -90 to 90 | blank | May be left blank. |
| Magnetisation declination (blank = induced) | angle (degrees) | -360 to 360 | blank | May be left blank. |
| Remove first-order trend | tick box | on or off | off |  |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

#### Pseudo-gravity

**Menu:** Gravity & Magnetic Tools › PseudoGravity  ·  **Potensoft 1.0 file:** `pseudo_gravity.m, pse_grav.m`

Poisson relation: g = (G rho / J) * vertical integral of RTP(T).  1 emu/cm3 = 1000 A/m.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Geomagnetic inclination (deg) | angle (degrees) | -90 to 90 | 55 |  |
| Geomagnetic declination (deg) | angle (degrees) | -360 to 360 | 5 |  |
| Density contrast (g/cm3) | number | from 1e-06 | 0.5 |  |
| Magnetisation intensity (emu/cm3 = gauss) | number | from 1e-09 | 0.002 |  |
| Magnetisation inclination (blank = induced) | angle (degrees) | -90 to 90 | blank | May be left blank. |
| Magnetisation declination (blank = induced) | angle (degrees) | -360 to 360 | blank | May be left blank. |
| Remove first-order trend | tick box | on or off | on | Potensoft removed a linear trend before this transformation.  The plane is not added back: untick this for a grid whose regional field was already removed. |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

#### Pseudo-magnetic

**Menu:** Gravity & Magnetic Tools › PseudoMagnetic  ·  **Potensoft 1.0 file:** `pseudo_magnetic.m, pse_mag.m`

Inverse of pseudo-gravity: T = (J / G rho) * Theta_m Theta_f * dg/dz.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Geomagnetic inclination (deg) | angle (degrees) | -90 to 90 | 55 |  |
| Geomagnetic declination (deg) | angle (degrees) | -360 to 360 | 5 |  |
| Density contrast (g/cm3) | number | from 1e-06 | 0.5 |  |
| Magnetisation intensity (emu/cm3 = gauss) | number | from 1e-09 | 0.002 |  |
| Magnetisation inclination (blank = induced) | angle (degrees) | -90 to 90 | blank | May be left blank. |
| Magnetisation declination (blank = induced) | angle (degrees) | -360 to 360 | blank | May be left blank. |
| Remove first-order trend | tick box | on or off | on | Potensoft removed a linear trend before this transformation.  The plane is not added back: untick this for a grid whose regional field was already removed. |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

#### Downward & Upward Continuation

**Menu:** Gravity & Magnetic Tools › Downward & Upward Continuation  ·  **Potensoft 1.0 file:** `cont.m, upward_continuation.m, downward_continuation.m`

H = exp(k h), h the distance. A negative distance continues upward (smoother, as if measured higher); a positive distance continues downward, which amplifies short wavelengths and noise: use the stabilisation alpha.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Distance (ground units): negative = upward, positive = downward | number | any | set from the grid |  |
| Downward stabilisation alpha (0 = none) | number | from 0 | 0 |  |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### Earth Gravity Filter (layer)

**Menu:** Gravity & Magnetic Tools › Earth Gravity Filter  ·  **Potensoft 1.0 file:** `grav_earth.m, gravity_earth_filter.m`

Response of a horizontal layer between two depths, (exp(-k z1) - exp(-k z2)) / k, divided by (z2 - z1) when normalised: it keeps the wavelengths that sources in that depth band produce.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Depth to the top of the layer | length (grid units) | from 0 | set from the grid |  |
| Depth to the bottom of the layer | length (grid units) | from 0 | set from the grid |  |
| Normalise to unit gain at k = 0 | tick box | on or off | on |  |
| Remove first-order trend | tick box | on or off | on | Potensoft removed a linear trend before this transformation.  The plane is not added back: untick this for a grid whose regional field was already removed. |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### Vertical Integration

**Menu:** Gravity & Magnetic Tools › Vertical Integration  ·  **Potensoft 1.0 file:** `vert_integration.m, dz_vert.m`

Vertical integral of order n, H = |k|^-n (the zero wavenumber set to 0). Order 1 turns a vertical gradient back into the field.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Order of integration | number | 0.1 to 5 | 1 |  |
| Remove first-order trend | tick box | on or off | off |  |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

#### TMI Transformations

**Menu:** Gravity & Magnetic Tools › TMI Transformations  ·  **Potensoft 1.0 file:** `TMI_Trans.m, transformation_*_to_*.m`

Conversions from X or Y are approximate: the spectral line perpendicular to that component carries no information.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Conversion from | choice | X (north); Y (east); Z (vertical, down); T (total field) | T (total field) |  |
| Conversion to | choice | X (north); Y (east); Z (vertical, down); T (total field) | Z (vertical, down) |  |
| Geomagnetic inclination (deg) | angle (degrees) | -90 to 90 | 55 |  |
| Geomagnetic declination (deg) | angle (degrees) | -360 to 360 | 5 |  |
| Remove first-order trend | tick box | on or off | on | Potensoft removed a linear trend before this transformation.  The plane is not added back: untick this for a grid whose regional field was already removed. |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

#### Radial Sunshading

**Menu:** Gravity & Magnetic Tools › Radial Sunshading  ·  **Potensoft 1.0 file:** `sun_shading.m, circlesun.m`

Click the input preview to place the light source (Potensoft: left click inside the image).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Sun elevation (deg) | angle (degrees) | 0 to 90 | 45 |  |
| Light centre x (click the preview) | number | any | blank | May be left blank. |
| Light centre y (click the preview) | number | any | blank | May be left blank. |
| Remove first-order trend | tick box | on or off | off |  |

Click the input preview to place the point.

#### Directional Hillshade

**Menu:** Gravity & Magnetic Tools › Directional Hillshade

Standard hillshade (not part of Potensoft 1.0): light from the given azimuth and elevation.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Light azimuth (deg from north) | angle (degrees) | 0 to 360 | 315 |  |
| Light elevation (deg) | angle (degrees) | 0 to 90 | 45 |  |
| Vertical exaggeration | number | from 1e-09 | 1 |  |

#### Trend Remove

**Menu:** Gravity & Magnetic Tools › Trend Remove  ·  **Potensoft 1.0 file:** `trendrem.m, remove_trend.m`

Least-squares polynomial surface (orders 0 to 6); the residual is the first output and the trend (regional) the second. The equation is given in map coordinates up to order 3 and in scaled coordinates above. R^2, the F statistic of the regression and the correlation between data and regional are reported.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Trend order | choice | 0 (mean); 1 (plane); 2; 3; 4; 5; 6 | 1 (plane) |  |
| Save trend surface (the regional) | tick box | on or off | on |  |

#### Finite Element Regional (FEM)

**Menu:** Gravity & Magnetic Tools › Regional-Residual Separation › Finite Element Method  ·  added to Potensoft 1.0

Regional field from the values at the nodes of one serendipity element and its shape functions (Mallick and Sharma, 1999; Kaftan et al., 2005). The regional is the first output, the residual the second; the node table is saved as CSV. Put the nodes where the field is regional, not on anomalies: click on the input map to move the nearest node. A window statistic (local plane fit recommended) keeps one noisy reading from tilting the whole regional.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Element | choice | 8 nodes, quadratic (Mallick and Sharma); 12 nodes, cubic | 8 nodes, quadratic (Mallick and Sharma) |  |
| Node values | choice | Value at the node; Local plane fit in a window (robust, recommended for noisy data); Median of a window; Mean of a window | Value at the node |  |
| Window for node values (cells, odd) | whole number | 1 to 51 | 3 |  |
| Node positions 'x y; x y; ...' (blank = grid corners and edge points) | text | any |  | Anticlockwise from the south west corner. Click near a node on the input preview to move it. |
| Grid nodes outside the element | choice | Blank; Extrapolate | Blank |  |

Click near a node on the input preview to move it (section 5.18).

#### Hilbert Transforms (Hx, Hy)

**Menu:** Gravity & Magnetic Tools › Hilbert Transforms  ·  added to Potensoft 1.0

Generalised Hilbert transforms with multipliers -i kx/|k| and -i ky/|k| (Nabighian, 1984). With this sign the vertical derivative equals Hx(dx) + Hy(dy).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Remove first-order trend | tick box | on or off | off |  |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

#### Gravity Gradient Tensor

**Menu:** Gravity & Magnetic Tools › Gravity Gradient Tensor  ·  added to Potensoft 1.0

All six gradients of a gravity anomaly (mGal) computed in the wavenumber domain: Txx, Txy, Txz, Tyy, Tyz, Tzz, z down.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Grid length unit | choice | metres (output in Eotvos); kilometres (output in Eotvos); other (mGal per unit) | metres (output in Eotvos) |  |
| Remove first-order trend | tick box | on or off | off |  |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

### 6.9 Derivatives

#### dx Derivative

**Menu:** Derivatives › dx Derivative  ·  **Potensoft 1.0 file:** `dx_derivative.m`

Derivative along x (east) of order 1 to 4, by central differences (as Potensoft) or by FFT.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Order of derivative | choice | 1; 2; 3; 4 | 1 |  |
| Method | choice | Central differences (Potensoft); FFT | Central differences (Potensoft) |  |
| Remove first-order trend | tick box | on or off | off |  |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

#### dy Derivative

**Menu:** Derivatives › dy Derivative  ·  **Potensoft 1.0 file:** `dy_derivative.m`

Derivative along y (north) of order 1 to 4, by central differences (as Potensoft) or by FFT.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Order of derivative | choice | 1; 2; 3; 4 | 1 |  |
| Method | choice | Central differences (Potensoft); FFT | Central differences (Potensoft) |  |
| Remove first-order trend | tick box | on or off | off |  |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

#### dz Derivative

**Menu:** Derivatives › dz Derivative  ·  **Potensoft 1.0 file:** `dz_derivative.m, dzder.m`

Vertical derivative H = |k|^n with z positive down; fractional orders are allowed.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Order of derivative (fractional allowed) | number | 0.1 to 4 | 1 |  |
| Remove first-order trend | tick box | on or off | off |  |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply. The preview can show the filter response and the radially averaged power spectrum of the input.

#### Second Vertical Derivative (classical operators)

**Menu:** Derivatives › Second Vertical Derivative (operators)  ·  added to Potensoft 1.0

Grid operators for d2g/dz2 = -(gxx + gyy) from ring means around each node: c1 at distance s, c2 at s sqrt 2, c5 at s sqrt 5 (s the node spacing; square cells needed). They are local and need no FFT; the border band is blank. Each gives exactly -4 for g = x^2 + y^2. The FFT derivative (dz Derivative, order 2) is the accurate one; these are kept for comparison with published maps.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Operator | choice | Elkins: (44 g0 + 16 c1 - 12 c2 - 48 c5) / (62 s^2); Baranov: (144 g0 - 185 c1 + 40 c2 + c5) / (25 s^2); Haalck: (12 g0 - 8 c1 - 4 c2) / (4 s^2); 5-point Laplace: 4 (g0 - c1) / s^2; -(gxx + gyy) by central differences | Elkins: (44 g0 + 16 c1 - 12 c2 - 48 c5) / (62 s^2) |  |
| Remove first-order trend | tick box | on or off | off |  |

### 6.10 Edge Detection Tools

#### Horizontal Gradient Magnitude

**Menu:** Edge Detection Tools › Horizontal Gradient Magnitude  ·  **Potensoft 1.0 file:** `hor_grad.m`

Total horizontal gradient sqrt(dx^2 + dy^2). Its maxima lie over steep source boundaries.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Remove first-order trend | tick box | on or off | off |  |
| Save dx dy dz grids | tick box | on or off | off |  |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

#### Analytic Signal

**Menu:** Edge Detection Tools › Analytic Signal  ·  **Potensoft 1.0 file:** `as.m`

Amplitude of the 3-D analytic signal sqrt(dx^2 + dy^2 + dz^2) (Roest et al., 1992).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Remove first-order trend | tick box | on or off | off |  |
| Save dx dy dz grids | tick box | on or off | off |  |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

#### Tilt Angle

**Menu:** Edge Detection Tools › Tilt Angle  ·  **Potensoft 1.0 file:** `tilt.m`

Tilt angle atan(dz / sqrt(dx^2 + dy^2)) (Miller and Singh, 1994): positive over the source, zero near its edges. Radians unless degrees are chosen.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Remove first-order trend | tick box | on or off | off |  |
| Output in degrees | tick box | on or off | off |  |
| Save dx dy dz grids | tick box | on or off | off |  |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

#### Tilt Derivative

**Menu:** Edge Detection Tools › Tilt Derivative  ·  **Potensoft 1.0 file:** `tilt_der.m`

Total horizontal gradient of the tilt angle (Verduzco et al., 2004).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Remove first-order trend | tick box | on or off | off |  |
| Save dx dy dz grids | tick box | on or off | off |  |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

#### Theta Map

**Menu:** Edge Detection Tools › Theta Map  ·  **Potensoft 1.0 file:** `theta.m`

Theta map: cos(theta) = horizontal gradient / analytic signal (Wijns et al., 2005).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Remove first-order trend | tick box | on or off | off |  |
| Save dx dy dz grids | tick box | on or off | off |  |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

#### Hyperbolic Tangent

**Menu:** Edge Detection Tools › Hyperbolic Tangent  ·  **Potensoft 1.0 file:** `hta.m`

Hyperbolic tilt angle, real part of atanh(dz / sqrt(dx^2 + dy^2)) (Cooper, 2009).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Remove first-order trend | tick box | on or off | off |  |
| Save dx dy dz grids | tick box | on or off | off |  |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

#### Local Wavenumber

**Menu:** Edge Detection Tools › Local Wavenumber  ·  added to Potensoft 1.0

k = (fxz fx + fyz fy + fzz fz) / (fx^2 + fy^2 + fz^2) (Smith et al., 1998). Maxima trace contacts; 1 / k at a maximum estimates the depth of a contact.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Remove first-order trend | tick box | on or off | off |  |
| Horizontal derivatives | choice | Central differences; FFT | Central differences |  |
| Also save 1 / k (depth for a contact) | tick box | on or off | off |  |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

#### Normalized Standard Deviation (NSTD)

**Menu:** Edge Detection Tools › Normalized Standard Deviation  ·  added to Potensoft 1.0

std(dz) / (std(dx) + std(dy) + std(dz)) in a moving window (Cooper and Cowan, 2008). Larger windows smooth more; the border band of half a window is blank.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Window (nodes, odd) | whole number | 3 to 51 | 3 |  |
| Remove first-order trend | tick box | on or off | off |  |
| Horizontal derivatives | choice | Central differences; FFT | Central differences |  |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

#### Balanced Horizontal Derivative (TDX)

**Menu:** Edge Detection Tools › Balanced Horizontal Derivative  ·  added to Potensoft 1.0

TDX = atan(THDR / |dz|) (Cooper and Cowan, 2006): 0 to pi/2, highest over edges whatever the amplitude of the anomaly.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Remove first-order trend | tick box | on or off | off |  |
| Horizontal derivatives | choice | Central differences; FFT | Central differences |  |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

#### Profile Curvature

**Menu:** Edge Detection Tools › Profile Curvature  ·  added to Potensoft 1.0

Curvature of the field surface along the gradient, (fxx fx^2 + 2 fxy fx fy + fyy fy^2) / (p (1 + p)^1.5), p = fx^2 + fy^2. The 1 + p term mixes data and length units, so read the pattern, not the values. The balanced versions divide by the local amplitude from the 2-D Hilbert transforms and equalise weak and strong anomalies.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Remove first-order trend | tick box | on or off | off |  |
| Horizontal derivatives | choice | Central differences; FFT | Central differences |  |
| Also save balanced curvature, balanced and plain analytic signal | tick box | on or off | off |  |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

#### Normalized Full Gradient (map at one depth)

**Menu:** Edge Detection Tools › Normalized Full Gradient  ·  added to Potensoft 1.0

Analytic signal of the field continued down to the depth, divided by its mean over the map. Values well above 1 point to sources near that depth. For profiles, Profile > Profile Processing Tools has the full NFG section (Berezkin's method).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Depth (length units, 0 = the observation level) | length (grid units) | from 0 | 0 |  |
| Downward stabilisation alpha (0 = none) | number | from 0 | 0 |  |
| Remove first-order trend | tick box | on or off | off |  |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

#### Maxspot: Locate Gradient Maxima

**Menu:** Edge Detection Tools › Maxspot (gradient maxima)  ·  added to Potensoft 1.0

Blakely and Simpson (1986): each node is compared with its neighbours along the row, the column and both diagonals; the number of directions in which it is a maximum is its significance (1 to 4), and a parabola gives the position and height of the maximum. Use the horizontal gradient of a pseudo gravity or gravity grid to trace contacts. The points are shown on the map and saved as a CSV table.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Search maxima of | choice | the horizontal gradient magnitude of the grid; the grid itself | the horizontal gradient magnitude of the grid |  |
| Smallest significance (1 to 4) | whole number | 1 to 4 | 2 | Maxima of significance 1 also appear on the flanks of every anomaly (rows or columns crossing its slope); from 2 on they follow the contacts. |
| Only this significance | tick box | on or off | off |  |
| Largest number of maxima (blank = all) | whole number | 1 to 10000000 | blank | May be left blank. |
| Ignore maxima lower than this fraction of the highest (0 = keep all) | number | 0 to 1 | 0.05 |  |

#### Sobel Gradient Magnitude

**Menu:** Edge Detection Tools › Image Edge Detectors › Sobel  ·  added to Potensoft 1.0

Gradient magnitude from the 3 x 3 Sobel kernels, scaled to data units per length unit. The outer ring of nodes is blank.

#### Multi-scale Sobel Edges

**Menu:** Edge Detection Tools › Image Edge Detectors › Multi Edge  ·  added to Potensoft 1.0

Sobel responses smoothed level by level with a binomial kernel, keeping the smaller response at each node, so that only edges present at every scale stay strong.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Levels | whole number | 1 to 10 | 3 |  |

#### Laplacian of Gaussian Edges

**Menu:** Edge Detection Tools › Image Edge Detectors › Laplacian of Gaussian  ·  added to Potensoft 1.0

Zero crossings of the Laplacian of Gaussian (Marr and Hildreth, 1980) with MATLAB's default threshold: 1 on edges, 0 elsewhere.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Gaussian sigma (cells) | number | 0.3 to 50 | 2 |  |

#### Canny Edges

**Menu:** Edge Detection Tools › Image Edge Detectors › Canny  ·  added to Potensoft 1.0

Canny (1986) detector with MATLAB's default thresholds (70 % of nodes below the high threshold, low = 0.4 high): 1 on edges, 0 elsewhere.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Gaussian sigma (cells) | number | 0.3 to 50 | 1.414 |  |

### 6.11 Euler Decon & Wavelet Trans.

#### Wavelet Transform

**Menu:** Euler Decon & Wavelet Trans. › Wavelet Transform  ·  **Potensoft 1.0 file:** `wavelet_decon.m`

2D discrete wavelet decomposition (wavedec2).

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Decomposition level | whole number | 1 to 8 | 1 |  |
| Wavelet type | choice | db1; db2; db3; db4; sym4; coif1 | db1 |  |

#### 3D Euler Deconvolution

**Menu:** Euler Decon & Wavelet Trans. › 3D Euler Deconvolution  ·  **Potensoft 1.0 file:** `euler_decon.m`

Solutions of Euler's homogeneity equation in moving windows (Reid et al., 1990), shown on the map and saved as a table.

Opens its own window, described in section 5.9.

### 6.12 Analysis

#### Radially Averaged Power Spectrum

**Menu:** Analysis › Radially Averaged Power Spectrum

Radial spectrum with Spector and Grant depth estimates from selected slope segments.

Opens its own window, described in section 5.10.

#### Local Stress from Geoid Heights

**Menu:** Analysis › Local Stress from Geoid Heights  ·  added to Potensoft 1.0

Local stress sources from the second derivatives of geoid heights (Camelbeeck et al., 2013): reads X, Y and geoid heights from Excel or a text file (or a grid), grids them, optionally low passes them to a cutoff wavelength, and maps the divergence of the body force (local extension or compression), the maximum shear, the tectonic style, the SH azimuth and the principal axes as arrows averaged over cells.

Opens its own window, described in section 5.22.

#### 2-D Amplitude and Power Spectrum Maps

**Menu:** Analysis › 2-D Spectrum Maps  ·  added to Potensoft 1.0

log10(|F| / N + 1) and log10(|F|^2 / N + 1) of the mean-removed grid. Directional trends show as elongated patterns through the centre.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Edge treatment | choice | Hann window, no padding; Padding as set below | Hann window, no padding |  |

Works in the wavenumber domain: the edge treatment settings of section 4.4 apply.

#### Autocorrelation Map

**Menu:** Analysis › Autocorrelation Map  ·  added to Potensoft 1.0

Normalised linear autocorrelation of the mean-removed grid (zero padded, divided by the number of overlapping nodes). Its shape shows the typical size and the elongation of anomalies.

| Parameter | Type | Range or choices | Default | Notes |
| --- | --- | --- | --- | --- |
| Largest lag (fraction of the grid size) | number | 0.05 to 1 | 0.5 |  |

<!-- TOOL REFERENCE END -->

## 7. 2-D Profile Modelling and Inversion

Menu **2-D Modeling > 2-D Profile Modelling and Inversion**. A workbench for gravity and magnetic
profiles: cell models on a mesh that follows the topography, polygon and layered models, five
inversion algorithms, profile operations, 2-D Euler deconvolution, batch inversion of every line, a
3-D fence diagram and horizontal slices between lines. Methods and validation: `MODELLING_2D.md`.

![2-D modelling window](images/18_model2d.png)

### 7.1 The window

* **Toolbar**: *Line* (the line shown), *Data* (Gravity or Magnetic), then **Forward** (Space),
  **Invert line**, **Invert all lines**, **Stop**, **Undo** (Ctrl+Z), **Fence 3-D**, **Slices** and
  **Euler 2-D**.
* **Program setup** (left): the inversion settings (section 7.6), the **Smallest feasible limit** and
  **Invert** buttons and the result box.
* **Data plot** (top right): observed points and the calculated curve, and below them the difference
  with a grey band of plus or minus one uncertainty. The title gives the RMS misfit, the largest
  difference with its position and the DC shift.
* **Section** (bottom right): the model of the line with the stations on top. Above it, the edit bar:
  *Mouse* mode, *Value*, percentage, **Set**, **Fix**, **Free**, **Cell setup...**, **Clear
  selection**, the display (*Blocks*, *Smooth*, *Contours*), *Whole mesh* (shows the padding
  columns) and *X = Z* (true scale).
* **Status bar**: position, and the cell under the mouse with its value, limits and whether it is
  fixed.

Gravity and magnetic models of a line are kept separately; the *Data* list switches between them.

### 7.2 Bringing data in

**File > Import profile data (text or Excel)...** (Ctrl+I)

1. **Open...** any text table (comma, semicolon, tab or space separated) or Excel workbook with a
   header row. Choose the **Sheet** and the **Header row** (auto by default).
2. **Column roles**: every role has a list of the columns; roles are guessed from the column names
   (English and Turkish names are recognised). Check each one:

| Role | Notes |
| --- | --- |
| Line number | splits the stations into lines |
| Station name | optional |
| Distance along line (ProfPos) | optional; otherwise the distance is computed from x and y |
| X / easting (or longitude), Y / northing (or latitude) | longitude and latitude are converted to UTM |
| Z / elevation (m) | station elevation |
| Gravity (mGal), Magnetic (nT) | either or both |
| Gravity uncertainty (mGal), Magnetic uncertainty (nT) | optional, per station |
| Gravity sensor height above ground, Magnetic sensor height above ground (m) | optional, per station; negative in a borehole |

3. Without a line column, tick **Line names from station names** to take the line from the station
   name (`L3-P12` is line `L3`).
4. **Import**. Stations are projected on a straight line fitted through each line; the largest
   distance of a station from its line is reported, because a 2-D model assumes the stations lie on
   the line. A default mesh is built for every line.

![Import of profile data](images/22_import_table.png)

**Borehole lines.** When the stations of a line share one position and their sensor elevations
(elevation plus sensor height) differ, the line is a borehole: data are plotted against the sensor
elevation, the mesh surrounds the hole, and a magnetometer inside a magnetised cell sees μ0M added.

**File > Add profile data to the project...** imports another table and adds its lines to the lines
already open.

**File > Open data file (.pspyd)...** opens a PotensoftPy data file (section 3.5) with its settings.

**File > Open project...** (Ctrl+O) opens a `.pspy2d` (or older `.p2d`) project.

### 7.3 Survey lines (Options > Set survey lines...)

Shows every station on a map. **Left click** adds points of a new line, **right click** ends it.
Every station within the **half width of the band** around the drawn path is projected on the new
line. Name it and press **Create line from the drawn path**. **Delete selected line**, **Refit
straight path of selected line** and **Clear drawn path** manage the list.

### 7.4 Observation settings (Options > Observation settings...)

Per line:

| Group | Setting |
| --- | --- |
| Magnetic survey | normal field T0 (nT), inclination (down positive), declination (clockwise from north), profile azimuth (from the line geometry or typed), sensor height above the relief, data type (total field anomaly T, or vertical gradient of T with its gradient base) |
| Gravity survey | sensor height above the relief, data type (gz, or vertical gradient of gz with its gradient base), DC shift for gravity and for magnetics |

Vertical gradients are the field at the lower sensor minus the field at the upper sensor divided by
the base (z down). **Apply to every line** copies the settings to all lines (DC shifts stay per line).

### 7.5 Mesh constructor (Options > Mesh constructor...)

| Group | Setting |
| --- | --- |
| X nodes (along the line) | *At the stations* (with a number of cells between stations) or *Uniform* (number of nodes, minimum and maximum); padding columns on each side and their growth factor; *Infinite borders* lengthens the outer columns by the given distance (km) |
| Z nodes (layers) | first layer thickness (StartH), growth factor, number of layers, or the base depth directly (the factor follows); *Cells follow the topography*; topography coefficient (0: every layer boundary parallel to the relief, 1: flat base) |
| Smallest feasible limit against base depth | for a tolerance (RMS in mGal or nT), the smallest symmetric property limit with which some model fits the data, for several base depths (Parker, 1974). A shallow base needs larger contrasts. |

The line under the groups describes the mesh (columns, layers, cells, extent). **Apply to every
line** builds the same kind of mesh on each line (each with its own stations); **Keep the current
model** moves the model to the new mesh. **Build mesh** applies.

The default mesh: nodes at the stations, first layer half the station spacing, 13 layers to a base at
a quarter of the line length, 10 padding columns each side, infinite borders.

![Mesh constructor](images/23_mesh2d.png)

**Options > Topography**: *Smooth topography...* (local quadratic smoothing of the station
elevations), *Remove topography (elevation 0)* and *Restore topography*.

### 7.6 Program setup (left panel)

**Inversion**

| Setting | Meaning |
| --- | --- |
| Algorithm | *Occam* (smoothest model that fits), *Smoothness constrained* (regularised steps), *Marquardt* (damped steps), *Focused* (sharp boundaries), *Blocks* (one value per block of the cell summarisation) |
| Stabiliser | *L2* (smooth), *L1* (blocky, sharp boundaries), *L0* (minimum support, compact bodies) |
| Trade-off | *Target misfit (from the uncertainty)*, *Fixed smoothing factor*, *L-curve corner* |
| Smoothing factor | the factor used with the fixed trade-off |
| Iterations | largest number of iterations |
| Data uncertainty | one standard deviation of the data (mGal or nT) |
| Plus relative uncertainty | a percentage of each value added to it |
| Use uncertainties from the data where given | per station uncertainties of the data file override the value above |
| Target normalised misfit | 1 means the data are fitted to their uncertainty |

**Model**

| Setting | Meaning |
| --- | --- |
| Min value, Max value | limits of the property (g/cm³ or SI), honoured exactly |
| Apply the limits to every free cell when running | copies these limits to every cell that is not fixed |
| Horizontal and vertical smoothing weight | relative weight of roughness across and along depth |
| Smallness (stabiliser cp) | pull towards the reference model |
| Minimum support weight (L0) | weight of the minimum support term relative to the smoothing (default 100); it must dominate the smoothing, or L0 returns the smooth model |
| Depth weighting exponent | counteracts the decay of sensitivity with depth (off, or an exponent) |
| Reference model | 0, the start model, the previous iteration, or the median of the start model |
| Minimum support threshold e (L0) | contrasts well above e count as one cell of support (property units, default 0.05) |
| Edge threshold (L1, focused) | jumps between neighbouring cells well above it become sharp edges; *auto* takes 10 % of the 95th percentile of the jumps of the first, smooth model (jumps between neighbours are far smaller than the contrasts themselves) |
| DC shift | *Fit with the model*, *Automatic (median), then fixed*, or *Fixed value* |
| Layered term weight and window | pulls each cell towards the mean of its layer within a window of cells |
| Group cells along x, along z | cells joined into groups that share one value |

**Stop criteria and robustness**: *RMS stop* (stop when the RMS falls below), *Stop when misfit grows
by* (a percentage), *Robust weighting (Huber) of data with spikes*, *Polygon inversion mode* (P
properties, Z node depths, X node positions, ZX geometry, PZ, PZX) and *Polygons: fit gravity and
magnetic data together*.

**Several lines (Invert all lines)**: *Same DC shift for every line, fixed* (recommended: a DC shift
fitted per line lets each line's background float and shows as level jumps between lines in the
fence diagram and the slices) with its value, and **Median of all lines** to fill it in.

Settings are kept separately for gravity and magnetics and saved with the project.

### 7.7 Running

* **Forward** (Space) calculates the anomaly of the present model and draws it.
* **Invert line** (F5) inverts the current line; **Invert all lines** (Shift+F5) inverts every line
  with the same settings, one after the other. **Stop** ends after the current iteration or line.
* The **result box** reports the misfit (RMS and the largest difference with its station),
  normalised misfit, the number of iterations, cells at a limit with their depth range, the DC shift
  and warnings.
* **Inversion > View iterations...** lists every iteration with its RMS, normalised misfit, trade-off
  and DC shift; **Restore the model of the selected iteration** takes that model back.
* **Inversion > Smallest feasible limit** (or the button) reports the smallest symmetric limit that
  can fit the data on this mesh. Limits below it cannot fit the data.
* **Inversion > Methods paragraph** writes a paragraph describing the run (data, mesh, algorithm,
  settings, misfit) for a report, and copies it to the clipboard.
* **Undo** (Ctrl+Z) takes back the last change of the model (up to 30 steps).

### 7.8 Editing the model with the mouse

Choose the **Mouse** mode above the section:

| Mode | Left click | Right click |
| --- | --- | --- |
| Inspect | (the status bar shows the cell under the mouse) | copies the cell value into *Value* |
| Paint cells | sets the cell (or every selected cell) to *Value*; Shift + left click increases it by the percentage | copies the cell value into *Value*; Shift + right click decreases by the percentage |
| Select: rectangle, ellipse, free form | drag to add cells to the selection | |
| Select: magic wand | adds the connected cells within 5 % of the value range | |
| Draw boundary | adds a point of a boundary line | ends the boundary: smoothing is cut across it in the next inversion |
| Polygon: add | adds a vertex | closes the polygon; its property is *Value* |
| Polygon: move node | drag a node (a move that makes a polygon cross itself is undone) | |
| Polygon: add node on edge | inserts a node on the nearest edge | |
| Polygon: delete node, Polygon: delete | removes the node or the polygon under the mouse | |
| Polygon: properties | opens the polygon dialog (name, density contrast, susceptibility, fixed, limits, remanent magnetisation with inclination and declination) | |

Buttons for the selection: **Set** gives every selected free cell the *Value*; **Fix** and **Free**
fix or free them (fixed cells keep their value in the inversion); **Cell setup...**
sets value, limits and fixed state of the selected cells together; **Clear selection**. Fixed cells
are marked with a small black dot.
**Options > Remove all boundaries** deletes the drawn boundaries.

### 7.9 The data plot and the data editor

**Right click a point** of the data plot for *Bad point* (the point keeps its place but gets no weight:
uncertainty `inf`), *Good point* (restores it) or *Remove point*.

**Options > Data editor...** shows the stations of the line in a table: values, coordinates,
elevations and uncertainties can be edited; an uncertainty of `inf` rejects a point.

### 7.10 Polygon and layered models

**Modeling** menu:

* **Cell model** / **Polygon model**: which model the line uses.
* **Layered media setup...**: a model of horizontal layers: the number of layers, the boundary nodes,
  *Top follows the topography*, and a table of thickness, density and susceptibility per layer (the
  last layer reaches the bottom border). The boundaries are shared polygon nodes, so the *Z: node
  depths* polygon inversion moves the interfaces.
* **Polygons from the cell model**: outlines of the cell model as polygons.
* **Remove all polygons**, **Clear the cell model (zero)**.

The polygon inversion mode (section 7.6) decides what the inversion changes: properties, node depths,
node positions or combinations. With both gravity and magnetic data on the line, *Polygons: fit
gravity and magnetic data together* fits densities to gravity, susceptibilities to magnetics and
moves the nodes for both. Remanent magnetisation adds to the induced field and stays fixed.

**Options > Cell summarisation...** turns a cell model into blocks (neighbouring cells within the
contrast factor join one block, for the *Blocks* algorithm) or smooths it, between a start and an end
layer, in a number of passes.

### 7.11 Operations on the data

**Operations** menu. With **Apply operations to every line** ticked, each operation is applied to all
lines; otherwise to the current line.

| Entry | What it does |
| --- | --- |
| Free air and Bouguer (simple)... | free air and slab Bouguer correction with the slab density (g/cm³; values above 50 are read as kg/m³) |
| Subtract median, Subtract value... | removes a constant |
| Subtract median in window... | removes a moving median (half width in points) |
| Reduce to a level (field from height)... | the field continued to a flat level through an equivalent source layer |
| Horizontal derivative, Vertical derivative | from the equivalent layer |
| Reduce to the pole (magnetic) | from the equivalent layer |
| Smooth data... | local quadratic smoothing with radius R |
| Denoise (remove spikes) | replaces values far from the moving median |
| Calculated to observed | copies the calculated curve into the data (for synthetic tests) |
| Return to original data | undoes every operation |
| Downward continuation pseudo-section... | the field (or its normed vertical derivative) continued down to a series of levels; a transformed field, not a model |
| 2-D Euler deconvolution... | Euler solutions along the line (window, automatic window, structural index, error filter); **Show on the section** draws them on the model |

### 7.12 Buffer

**Buffer > Save model to the buffer...** keeps a copy of the line's model under a name; **Open buffer**
(also *View > Buffer*) shows the buffered models of the line one above the other with one colour scale.

### 7.13 Views

* **View > 3-D fence diagram** (toolbar *Fence 3-D*): the models of all lines in their map positions.
  Property, vertical exaggeration, symmetric shared colour limits or a fixed limit, opacity, a
  horizontal plane at a chosen elevation, *Only below the stations*. **Redraw**, **Save picture...**.
* **View > Horizontal slices** (toolbar *Slices*): the line models interpolated between lines at an
  elevation (m above sea level) or a depth below the surface, with the node spacing, the distance
  beyond which the slice is blanked and the interpolation (linear, cubic, nearest). **Compute slice**,
  **Open the slice as a grid in PotensoftPy...** (every main window tool then works on it), **Save
  slices at several levels...** and **Correlate 4 levels** (the correlation between slices at four
  depths: values close to 1 mean the data do not tell the depths apart).
* **View > Graphics map**: every line on the map with the observed, calculated or difference curve
  drawn across it.

![Fence diagram](images/19_fence.png)

### 7.14 Saving and exporting

**File** menu: *Save project* (Ctrl+S) and *Save project as...* (`.pspy2d`); *Export line: cells, data,
settings (CSV, JSON)...*; *Export all lines...*; *Export line to Excel...*; *Export section as a grid
(opens in PotensoftPy)...*; *Export model to DXF...*; *Save data file (.pspyd, observed and
calculated)...*; *Save picture...*; *Close*.

### 7.15 A session step by step

1. Ctrl+I, open the table, check the column roles, **Import**.
2. Look at the lines (*Line* list). Fix the station projection with *Set survey lines* if a line bends.
3. *Options > Observation settings*: normal field, inclination and declination for magnetics; sensor
   heights; apply to every line.
4. *Options > Mesh constructor*: press **Compute** in the feasible limit table and choose a base depth
   that does not force unrealistic contrasts; **Build mesh** for every line.
5. Program setup: Occam, L2, target misfit, a realistic uncertainty (for example the repeatability of
   the gravity readings), limits from the rock densities you expect, depth weighting on.
6. **Invert line** (F5). Read the result box; check that the normalised misfit is close to 1 and few
   cells sit at a limit.
7. Try Focused or L1 if sharp boundaries are expected; compare in the buffer.
8. Set the same DC shift for every line (**Median of all lines**) and **Invert all lines**.
9. *View > 3-D fence diagram* and *Horizontal slices*; open a slice as a grid for mapping.
10. *Inversion > Methods paragraph* for the report; *File > Save project*.

## 8. 3-D Mesh Modelling and Inversion

Menu **3-D Modeling > 3-D Mesh Modelling and Inversion**. Areal gravity and magnetic data at scattered
stations, a prism mesh with rotated axes that follows the topography, the inversion family of the
2-D workbench, an equivalent layer with derivatives, reduction to the pole and upward continuation,
3-D Euler deconvolution, editable slices, a 3-D view and exports. Methods and validation:
`MODELLING_3D.md`.

![3-D modelling window](images/20_model3d.png)

### 8.1 The window

* **Toolbar**: *Data* (Gravity or Magnetic), **Forward** (Space), **Invert** (F5), **Stop**, **Undo**
  (Ctrl+Z), **Equivalent layer**, **Euler 3-D** and **3-D view**.
* **Program setup** (left): as in 2-D (section 7.6) with *Group cells along y* and **Grouping table by
  layer...**, the buttons **Smallest feasible limit** and **Invert**, and the result box.
* **Plan and curves** (top right): *Plan* shows the observed data, the calculated data or their
  difference at the stations; *Line for the curves* chooses the survey line whose observed and
  calculated curves are drawn beside the plan. The dashed line on the plan is the section shown below.
* **Slices** (bottom right): the edit bar (*Mouse*, *Value*, percentage, **Set**, **Fix**, **Free**,
  **Cell setup...**, **Clear selection**) and the slice bar: *Plan at a layer (XY)*, *Section along x
  (row, XZ)* or *Section along y (column, YZ)*, the slider to move through layers, rows or columns,
  *Blocks* or *Smooth* and *Core only* (hides the padding cells).

### 8.2 Bringing data in

* **File > Import areal data (text or Excel)...** (Ctrl+I): as the 2-D import (section 7.2) with the
  roles line number, station, X and Y (or longitude and latitude), Z, gravity, magnetic, their
  uncertainties and the gravity and magnetic sensor heights. X and Y are needed; a line number column
  is kept for the profile curves.
* **File > Open data file (.pspyd)...**: a PotensoftPy data file of either layout (section 3.5).
* **File > Create synthetic survey...**: a regular grid of stations (east and north range, number of
  stations, elevation). Its data are zero: build a model, press **Forward**, then *Operations >
  Calculated to measured* to make test data.
* **File > Open project...** (Ctrl+O): a `.pspy3d` (or older `.p3d`) project.
* **File > Import 2-D line models as the start model (.pspy2d)...**: fills the start model from the
  line models of a 2-D project, layer by layer between the lines.

A default mesh is built when data are loaded, and the size of the sensitivity matrix is reported.

### 8.3 Observation settings (Options > Observation settings...)

| Group | Setting |
| --- | --- |
| Magnetic | normal field, inclination, declination, data type (total field anomaly T, east component Tx, north component Ty, vertical component down Tz, vertical gradient of T), sensor height, gradient base, DC shift |
| Gravity | data type (vertical gravity Gz or its vertical gradient), sensor height, gradient base, DC shift |

*Sensor heights are absolute elevations* switches the sensor heights from heights above the ground to
elevations above sea level. Per station sensor heights from the data replace these values where given.
The east and north components are along the map axes, whatever the mesh angle.

### 8.4 Mesh constructor (Options > Mesh constructor...)

| Setting | Meaning |
| --- | --- |
| Y axis azimuth | direction of the mesh y axis; *Automatic* takes the smallest box around the stations (north is kept when nearly as good) |
| Cell size x, y | *Automatic* from the station density, grown to stay under the *largest number of core columns* |
| Padding cells, Padding growth | cells added around the core and how fast they grow |
| Margin around the stations | core area beyond the outer stations |
| Infinite borders | lengthens the outer cells by the given distance |
| Number of layers (Div number), First layer thickness | *First layer: half the cell size* sets it automatically |
| Base below the surface | depth of the mesh base |
| Use topography, Topography coefficient | 0: layers parallel to the relief; 1: flat base |
| Keep every sensor at its surveyed height | lowers the top of a column to the lowest station standing on it; without it a station below the surface at the centre of its cell is lifted to the top of the cell |
| Keep the current model | resamples the model onto the new mesh |

**Preview** prints the mesh and the memory of the sensitivity matrix (stations x cells x 8 bytes; the
inversion needs several copies). The program warns above 1.5 GB: use coarser cells, fewer layers,
grouping or fewer stations.

**Options > Cell grouping table...** sets the grouping along x, y and z for each layer (**Coarser with
depth** proposes one). **Options > Cell summarisation...** works as in 2-D. **Options > Set a body by
coordinates...** fills a box (east and north range, top and bottom below the surface) with a value.

### 8.5 Editing the slices

| Mode | Left click | Right click |
| --- | --- | --- |
| Inspect / pick slice | double click a cell: the section through it (plan to row section, row to column section, column to plan) | copies the value into *Value* |
| Paint cells | sets *Value*; Shift + click scales by the percentage | copies the value; Shift + right click scales down |
| Select: rectangle, free form | drag to add cells | |
| Select: magic wand | adds connected cells (connected in 3-D) within 5 % of the value range | |

**Click the plan map** to move the section to that row or column and to choose that station's line for
the curves. **Right click a station** on the plan for *Bad point* and *Good point*.

**Modeling** menu: *Clear the model (zero)*, *Free every cell*, *Save model to the buffer...*, *Open
buffer* (up to four models for comparison, with *Restore the selected model*).

### 8.6 Operations (Operations menu)

| Entry | What it does |
| --- | --- |
| Bouguer and free air... | for gravity, with the intermediate layer density (kg/m³) |
| Subtract incident field | for magnetics: subtracts the normal field |
| Subtract median, Subtract value... | removes a constant |
| Smooth data... | local quadratic smoothing with radius R, from the original data |
| Equivalent layer, derivatives, RTP, upward continuation... | the equivalent layer window (below) |
| Calculated to measured | copies the calculated values into the data |
| Return to original data | undoes every operation |

**Equivalent layer** (toolbar or Operations): sources on a layer below the stations reproduce the data.
Give the **layer depth** (or *Automatic depth*: six depths, the smoothest that fits), the largest
number of sources and the upward continuation height, then **Calculate layer**. **Show** the layer
field, observed minus layer, dT/dx, dT/dy, dT/dz, the reduced to the pole field, the field continued
upward (regional) or observed minus upward (residual). **Replace the observed data with the shown
product** uses it as data.

### 8.7 Inversion and results

**Invert** (F5) inverts the data of the current kind. The result box gives the misfit (largest value
with station and line), the normalised misfit, cells at a limit with their depth range, and warnings.
*Inversion > View iterations...*, *Smallest feasible limit* and *Methods paragraph* work as in 2-D.
Depth weighting is on by default (β = 2 for gravity, 3 for magnetics).

### 8.8 3-D view and Euler deconvolution

* **3-D view**: *Cross-planes* (a plan at a layer, a row section and a column section, each switched
  on or off) or *Cells beyond a threshold* (|value| above the threshold), with the property, vertical
  exaggeration, *Core only* and *Stations*. **Save picture...**.
* **Euler 3-D**: window radius (or *Auto window*), structural indices N (tick any of 0.5, 1, 1.5, 2,
  3, 4), robust iterations and the largest error shown. The field and its derivatives come from the
  equivalent layer at the stations. **Calculate**, **Export solutions (CSV)...**, **Show on the model
  slices**.

![3-D view](images/21_model3d_view.png)

### 8.9 Saving and exporting

**File** menu: *Save project* and *Save project as...* (`.pspy3d`); *Export model cells (XYZV,
CSV)...*; *Export model to VTK (ParaView)...*; *Export plan slices as grids (open in PotensoftPy)...*;
*Export data and model to Excel...*; *Save data file (.pspyd, observed and calculated)...*; *Save
picture...*; *Close*.

### 8.10 A session step by step

1. Ctrl+I, import the stations with their elevations and data. Reject obvious outliers on the plan
   (right click).
2. *Operations*: Bouguer and free air, or subtract the incident field for magnetics; subtract the
   median or a regional (equivalent layer, upward continued).
3. *Options > Observation settings* and *Mesh constructor*: preview the memory before inverting.
4. Program setup: Occam, L2, target misfit, uncertainty, limits, depth weighting on.
5. **Invert** (F5). Check the misfit, the plan of observed minus calculated, and the cells at limits.
6. Inspect the slices and the 3-D view; run Euler 3-D and show the solutions on the slices.
7. Export to VTK for ParaView or plan slices as grids for maps; save the project.

## 9. Workflows

### 9.1 Field readings to a Bouguer anomaly map

1. *Gravity Reduction > Raw Gravity to Complete Bouguer*: the four steps of section 5.13.
2. *Grid the anomaly...* opens Grid Data with the station table: choose the spacing and method,
   **Grid and save**.
3. Open the grid, choose *Filled contour* and a colour map, export the figure.

### 9.2 Regional and residual separation

* Trend: *Gravity & Magnetic Tools > Trend Remove* (orders 0 to 6) gives the residual and the trend
  surface, with R² and the correlation between data and regional.
* Finite elements: *Gravity & Magnetic Tools > Regional-Residual Separation > Finite Element Method*
  (section 5.18). Put the nodes on regional ground; compare the residual with the trend residual.
* Upward continuation: continue upward (negative distance) to get a regional field, then *Grid > Math
  Expression* `C = A - B` for the residual.
* Wavelength filters: a Butterworth or Gaussian low pass gives the regional, the matching high pass the
  residual. Use the power spectrum preview to put the cut-off between the slopes of deep and shallow
  sources.

### 9.3 Edges and lineaments

1. For magnetics, reduce to the pole first (or use pseudo-gravity).
2. *Edge Detection Tools*: horizontal gradient magnitude, analytic signal, tilt angle, tilt
   derivative, theta map, hyperbolic tilt angle. Set *Blank result near data edges* to 2 or 3 cells.
3. Map the maxima of the horizontal gradient with *Maxspot* (section 5.19), or the zero contour of the
   tilt angle; *Normalized Standard Deviation*, *Balanced Horizontal Derivative* and *Profile Curvature*
   bring out weak edges next to strong ones.
4. Add depth with *3D Euler Deconvolution*.

### 9.4 Magnetic data

*RTP* moves anomalies over their sources (unstable at low inclinations: use *RTE* there), *TMI
Transformations* converts between components, *PseudoGravity* turns the magnetic field into the
gravity field of the same bodies.

### 9.5 Depth estimates

*Analysis > Radially Averaged Power Spectrum* for the mean depth of source ensembles; *3D Euler
Deconvolution* for depths of individual sources; the 2-D and 3-D inversions for models that fit the
data within their uncertainty.

### 9.6 From a global model to a model

1. *Grid > Import Global Model Grid*: project the ICGEM grid to metres.
2. *Gravity Reduction > Terrain Correction of a GGM Grid* when the grid is a simple Bouguer anomaly.
3. *Profile > Grid Profile* along a line; save as CSV; import it in the 2-D workbench. Or *Grid >
   Grid2data* and import the points in the 3-D workbench.

### 9.7 From 2-D lines to a 3-D model

Invert all lines in the 2-D workbench and save the `.pspy2d` project. In the 3-D workbench, load the
same stations, then *File > Import 2-D line models as the start model* and invert.

## 10. Troubleshooting

| Problem | What to do |
| --- | --- |
| Windows SmartScreen blocks the exe | More info, Run anyway (the program is not code signed) |
| A window is larger than the screen | it is fitted to the screen when it opens; use the maximise button or drag an edge |
| Text in a settings panel looks cut | long lists shrink with the panel; the open list and the tool tip show the full entry. Drag the divider between the settings and the preview to widen the panel; when even that is not enough, a horizontal scroll bar appears |
| A menu seems to be missing | widen the window or look at the second row of the menu bar; *View > Search all tools* (Ctrl+K) finds every tool by name |
| "This tool needs an input grid" | open a grid (Ctrl+G) or load the demo data |
| Stripes or rims along the edges after a derivative | use the recommended padding and blank filling, and blank the result 2 to 3 cells from the edges (section 4.4) |
| Downward continuation explodes | use a smaller distance and a stabilisation alpha; continue only the wavelengths the data resolve |
| A grid in degrees gives meaningless derivatives | project it first: Grid > Import Global Model Grid |
| Grid Data looks blocky or slow | choose a spacing close to the station spacing; gridfit triangle is the Potensoft default |
| Math Expression refuses the grids | the grids must have the same number of rows and columns |
| Import puts all stations into one line | choose the line column, or tick *Line names from station names* |
| A line in 2-D has a large off-line distance | redraw it with *Options > Set survey lines* |
| The inversion stops with a large misfit | check the uncertainty, the DC shift setting, the limits (Smallest feasible limit) and the mesh base |
| Many cells sit at a limit | widen the limits or deepen the mesh; read the feasible limit table |
| The 3-D inversion needs too much memory | coarser cells, fewer layers, grouping, fewer stations (Preview in the mesh constructor shows the memory) |
| Check for Updates says "No published release found" | the repository is private: enter an access token (section 5.21), or the repository has no published release yet |
| The finite element tool refuses the nodes | a node lies outside the grid or on blank data, or the edges of the element cross: move the node |
| Something behaves strangely after an update | run `PotensoftPy.exe --selftest` and read `potensoftpy_selftest.log` in the temporary folder |

## 11. Credits, citation and licence

**This application was migrated and created by Assist. Prof. Dr. Emir Balkan with the help of Claude AI Opus 5.5.**

Assist. Prof. Dr. Emir Balkan, Eskişehir Technical University, Institute of Earth and Space Sciences, Eskişehir/Türkiye

PotensoftPy is the successor of Potensoft 1.0. When you publish results obtained with it, please cite
the original program:

Arısoy, M. Ö., and Dikmen, Ü. (2011). Potensoft: MATLAB-based software for potential field data
processing, modeling and mapping. *Computers & Geosciences*, 37(7), 935–942.
https://doi.org/10.1016/j.cageo.2011.02.008

The modelling and inversion tools use equations published by the scientists cited in the program and
in the method documents (Help menu), each with its reference.

**References cited in this guide**

* Blakely, R. J. (1995). *Potential Theory in Gravity and Magnetic Applications*. Cambridge University
  Press. https://doi.org/10.1017/CBO9780511549816
* Blakely, R. J., and Simpson, R. W. (1986). Approximating edges of source bodies from magnetic or
  gravity anomalies. *Geophysics*, 51(7), 1494–1498. https://doi.org/10.1190/1.1442197
* Briggs, I. C. (1974). Machine contouring using minimum curvature. *Geophysics*, 39(1), 39–48.
  https://doi.org/10.1190/1.1440410
* Camelbeeck, T., de Viron, O., Van Camp, M., and Kusters, D. (2013). Local stress sources in Western
  Europe lithosphere from geoid anomalies. *Lithosphere*, 5(3), 235–246. https://doi.org/10.1130/L238.1
* Cooper, G. R. J. (2009). Balancing images of potential-field data. *Geophysics*, 74(3), L17–L20.
  https://doi.org/10.1190/1.3096615
* Franke, R., and Nielson, G. (1980). Smooth interpolation of large sets of scattered data.
  *International Journal for Numerical Methods in Engineering*, 15(11), 1691–1704.
  https://doi.org/10.1002/nme.1620151110
* Gao, X., and Sun, S. (2019). Comment on "3DINVER.M: A MATLAB program to invert the gravity anomaly over
  a 3D horizontal density interface by Parker-Oldenburg's algorithm". *Computers & Geosciences*, 127,
  133–137. https://doi.org/10.1016/j.cageo.2019.01.013
* Gómez-Ortiz, D., and Agarwal, B. N. P. (2005). 3DINVER.M: a MATLAB program to invert the gravity anomaly
  over a 3D horizontal density interface by Parker-Oldenburg's algorithm. *Computers & Geosciences*,
  31(4), 513–520. https://doi.org/10.1016/j.cageo.2004.11.004
* Hardy, R. L. (1971). Multiquadric equations of topography and other irregular surfaces. *Journal of
  Geophysical Research*, 76(8), 1905–1915. https://doi.org/10.1029/JB076i008p01905
* Mallick, K., and Sharma, K. K. (1999). A finite element method for computation of the regional gravity
  anomaly. *Geophysics*, 64(2), 461–469. https://doi.org/10.1190/1.1444551
* Matheron, G. (1963). Principles of geostatistics. *Economic Geology*, 58(8), 1246–1266.
  https://doi.org/10.2113/gsecongeo.58.8.1246
* Miller, H. G., and Singh, V. (1994). Potential field tilt: a new concept for location of potential
  field sources. *Journal of Applied Geophysics*, 32(2–3), 213–217.
  https://doi.org/10.1016/0926-9851(94)90022-1
* Oldenburg, D. W. (1974). The inversion and interpretation of gravity anomalies. *Geophysics*, 39(4),
  526–536. https://doi.org/10.1190/1.1440444
* Oruç, B., and Balkan, E. (2021). Stress field estimation by the geoid undulations of the
  Samos-Kuşadası Bay and implications for seismogenic behavior. *Acta Geophysica*, 69(3), 1137–1149.
  https://doi.org/10.1007/s11600-021-00604-7
* Parker, R. L. (1973). The rapid calculation of potential anomalies. *Geophysical Journal of the Royal
  Astronomical Society*, 31(4), 447–455. https://doi.org/10.1111/j.1365-246X.1973.tb06513.x
* Parker, R. L. (1974). Best bounds on density and depth from gravity data. *Geophysics*, 39(5),
  644–649. https://doi.org/10.1190/1.1440454
* Reid, A. B., Allsop, J. M., Granser, H., Millett, A. J., and Somerton, I. W. (1990). Magnetic
  interpretation in three dimensions using Euler deconvolution. *Geophysics*, 55(1), 80–91.
  https://doi.org/10.1190/1.1442774
* Roest, W. R., Verhoef, J., and Pilkington, M. (1992). Magnetic interpretation using the 3-D analytic
  signal. *Geophysics*, 57(1), 116–125. https://doi.org/10.1190/1.1443174
* Shepard, D. (1968). A two-dimensional interpolation function for irregularly-spaced data. In
  *Proceedings of the 1968 23rd ACM National Conference*, 517–524. https://doi.org/10.1145/800186.810616
* Smith, W. H. F., and Wessel, P. (1990). Gridding with continuous curvature splines in tension.
  *Geophysics*, 55(3), 293–305. https://doi.org/10.1190/1.1442837
* Spector, A., and Grant, F. S. (1970). Statistical models for interpreting aeromagnetic data.
  *Geophysics*, 35(2), 293–302. https://doi.org/10.1190/1.1440092
* Turcotte, D. L., and Schubert, G. (2002). *Geodynamics* (2nd ed.). Cambridge University Press.
  https://doi.org/10.1017/CBO9780511807442
* Verduzco, B., Fairhead, J. D., Green, C. M., and MacKenzie, C. (2004). New insights into magnetic
  derivatives for structural mapping. *The Leading Edge*, 23(2), 116–119.
  https://doi.org/10.1190/1.1651454
* Wijns, C., Perez, C., and Kowalczyk, P. (2005). Theta map: Edge detection in magnetic data.
  *Geophysics*, 70(4), L39–L43. https://doi.org/10.1190/1.1988184

**Licence.** Copyright © 2026 Emir Balkan. PotensoftPy is free software under the GNU General Public
License, version 3. You may use, study, change and share it, also at work. Whoever distributes it,
changed or not, must pass on the source code and the same licence. It comes without any warranty. The
text is in the file `LICENSE` next to the program; `NOTICE` names the parts under other terms, and
`THIRD_PARTY_NOTICES.txt` with the `licenses` folder holds the licences of the included libraries.
