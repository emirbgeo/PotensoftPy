"""2-D profile modelling and inversion of gravity and magnetic data.

Modules
* :mod:`.data`        survey lines, observation settings, table import
* :mod:`.mesh`        mesh constructor with topography
* :mod:`.forward`     polygon line integrals for gravity (Talwani) and magnetics
* :mod:`.model`       cell models, kernels, forward calculation
* :mod:`.solver`      bound constrained regularised least squares, Parker's bound
* :mod:`.inversion`   Occam, smoothness constrained, Marquardt, focused, blocks
* :mod:`.polygons`    polygon and layered models and their inversion
* :mod:`.processing`  line operations, equivalent layer, continuation, 2-D Euler
* :mod:`.cellsum`     cell summarisation, magic wand
* :mod:`.volume`      fence diagram and horizontal slices of line-by-line models
* :mod:`.project`     project files and exports
"""
from .data import ObservationSettings, Survey, SurveyLine, read_survey_table  # noqa: F401
from .inversion import InversionSettings, invert  # noqa: F401
from .mesh import MeshSettings, build_mesh  # noqa: F401
from .model import LineModel, forward  # noqa: F401
from .project import Project2D  # noqa: F401
