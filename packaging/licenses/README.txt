Licence files that cannot be collected automatically go here.  The release
workflow (packaging/collect_licenses.py) refuses to publish without them.

gridfit_license.txt
    PotensoftPy's gridding (potensoft/core/gridding.py) is a port of John D'Errico's
    gridfit, (c) 2006, distributed under a BSD licence that requires its notice in
    source and binary redistributions.  The file is included (taken from the
    reproduction of the notice in pygridfit 0.2.1); if the license.txt of the File
    Exchange download "Surface Fitting using gridfit" (id 8998) differs, replace it.

qt/LGPL-3.0.txt, qt/GPL-3.0.txt
    The GNU LGPL and GPL version 3 texts, under which Qt for Python is used.  Verbatim copies
    (the licences allow verbatim copying); kept in the repository because downloading them from
    gnu.org during the release build timed out and stopped the 2.4.0 release.
