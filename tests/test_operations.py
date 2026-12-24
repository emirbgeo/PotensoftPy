"""Every GUI operation runs with its default parameters on a demo grid."""
import numpy as np
import pytest

from potensoft.core.synthetic import demo_gravity_grid, demo_magnetic_grid
from potensoft.gui.operations import OPERATIONS, menu_tree

GENERIC = [k for k, op in OPERATIONS.items() if op.dialog in ("generic", "pick_point")]


@pytest.fixture(scope="module")
def grid():
    g = demo_magnetic_grid(61, 100.0)
    return g


@pytest.mark.parametrize("op_id", GENERIC)
def test_operation_runs_with_defaults(grid, op_id):
    op = OPERATIONS[op_id]
    params = op.default_params(grid)
    if op.id == "gm_pseudomag":
        g = demo_gravity_grid(61, 100.0)
    else:
        g = grid
    res = op.run(g, **params)
    assert res.outputs, op_id
    for out, role in res.outputs:
        assert out.z.ndim == 2
        assert np.isfinite(out.z).any(), (op_id, role)
    if op.preview == "freq":
        H = op.response(g, params)
        from potensoft.core.fft import wavenumbers
        KX, KY, K = wavenumbers((16, 16), g.dx, g.dy)
        with np.errstate(all="ignore"):
            h = np.asarray(H(KX, KY, K))
        assert h.shape == (16, 16)


def test_menu_tree_contains_all_potensoft_menus():
    tree = menu_tree()
    for m in ("3-D Modeling", "Grid", "Profile", "Spatial Domain Filters", "Frequency Domain Filters",
              "Gravity & Magnetic Tools", "Derivatives", "Edge Detection Tools", "Euler Decon & Wavelet Trans."):
        assert m in tree, m
    sp = tree["Spatial Domain Filters"]
    for g in ("Low Pass Filters", "High Pass Filters", "Order1 Derivative Filters", "Order2 Derivative Filters",
              "Shift and Difference Filters", "Gradient Directional Filters", "Embossing Filters"):
        assert g in sp
    ff = tree["Frequency Domain Filters"]
    for g in ("Circularly Symmetric Filters", "Tanh Filters", "Gaussian Filters", "Butterworth Filters",
              "Cosine Roll-off Filters", "Cosine Directional Filters", "Directional Filters",
              "Butterworth Elliptic Filters"):
        assert g in ff
