"""PotensoftPy: gravity and magnetic data mapping, processing, modelling and filtering.

A Python migration of Potensoft (Arisoy and Dikmen, 2011, Computers &
Geosciences 37, 935-942), with the numerical defects of the MATLAB version
corrected and with 2-D and 3-D modelling, inversion and further tools added.
See README.md and docs/BUG_REPORT.md.

Copyright (C) 2026 Emir Balkan.  Free software under the GNU General Public
License, version 3, without any warranty; see the files LICENSE and NOTICE.
SPDX-License-Identifier: GPL-3.0-only
"""
__version__ = "2.8.2"
APP_NAME = "PotensoftPy"
CREDIT = ("This application was migrated and created by Assist. Prof. Dr. Emir Balkan with the help of "
          "Claude AI Opus 5.5.")
AUTHOR_LINE = ("Assist. Prof. Dr. Emir Balkan, Eskişehir Technical University, Institute of Earth and Space "
               "Sciences, Eskişehir/Türkiye")

from .core.grid import Grid  # noqa: E402,F401
from .io.grids import read_grid, write_grid  # noqa: E402,F401
