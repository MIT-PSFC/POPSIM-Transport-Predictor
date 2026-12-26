"""Tests of the density laws of the Bohm-gyroBohm TORAX transport predictor"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from transport_study.config import RHO_GRID
from transport_study.modules.torax_common import (
    build_geometry,
    geometry_shape_coefficients,
)
from transport_study.modules.transport_predictor.gyrobohm_density_laws import (
    density_coefficients,
    law_values,
    settled_log_density,
)
from transport_study.modules.transport_predictor.module import Inputs
from transport_study.tests.modules.transport_predictor.synthetic_plasma import (
    known_case_laws,
    make_inputs,
)

RHO = np.asarray(RHO_GRID)
CASE_LAWS = known_case_laws()


def _settled_density_1e20(inputs: Inputs, share_h_mode: jax.Array, rho: np.ndarray = RHO) -> jax.Array:
    """Return the density [1e20 m^-3] of the known laws on rho"""
    values = law_values(CASE_LAWS.density_laws, inputs, share_h_mode)
    log_density = settled_log_density(jnp.asarray(rho), values, share_h_mode, CASE_LAWS.mean_to_line_average)
    return jnp.exp(log_density) * inputs.n_e_line_average_1e20


@pytest.mark.parametrize("share_h_mode", [0.0, 0.5, 1.0])
def test_settled_density_holds_line_average_and_falls_to_lcfs(share_h_mode):
    """Check the mean over rho on the grid of the study and the pedestal of an H-mode, a density that stays high out to rho 0.9"""
    inputs = make_inputs(geometric_axis_r=1.7, minor_radius=0.6)
    density = np.asarray(_settled_density_1e20(inputs, jnp.asarray(share_h_mode)))
    density_mean = np.trapezoid(density, RHO)
    density_mean_expected = float(CASE_LAWS.mean_to_line_average) * inputs.n_e_line_average_1e20
    assert density_mean == pytest.approx(density_mean_expected, rel=5e-3)
    assert np.all(np.diff(density) < 0)
    density_l_mode = np.asarray(_settled_density_1e20(inputs, jnp.asarray(0.0)))
    if share_h_mode > 0:
        assert density[45] / density[25] > 1.1 * density_l_mode[45] / density_l_mode[25]


@pytest.mark.parametrize("geometry_builder", ["circular", "miller"])
@pytest.mark.parametrize("share_h_mode", [0.0, 1.0])
def test_pinch_balances_diffusion_at_settled_density(share_h_mode, geometry_builder):
    """Add up the pinch over the TORAX cells from the LCFS inward and compare the density it holds there with that of the laws"""
    rho_face = np.linspace(0.0, 1.0, 51)
    rho_cells = 0.5 * (rho_face[1:] + rho_face[:-1])
    rho_hires = np.linspace(0.0, 1.0, 201)
    inputs = make_inputs(geometric_axis_r=1.7, minor_radius=0.6, b_geo=2.0, elongation_volumetric=1.7)
    shape_coefficients = geometry_shape_coefficients(geometry_builder, inputs, 0.5)
    geometry = build_geometry(geometry_builder, inputs, shape_coefficients, tuple(rho_face), tuple(rho_hires), 2.0)
    share = jnp.asarray(share_h_mode)
    nn_changes = {name: jnp.zeros(()) for name in ("diffusivity", "gradient_core", "gradient_outer", "edge_density")}
    coeffs = density_coefficients(CASE_LAWS.density_laws, CASE_LAWS.mean_to_line_average, inputs, geometry, share, 0.1, nn_changes)

    # The particle flux of TORAX is g0 V n - g1 / V' D dn/drho.
    # Its exponential scheme holds this log ratio of the density on the two sides of every face at zero flux,
    # and the last cell center is half a cell from the LCFS
    spacing = np.append(np.full(49, 0.02), 0.01)
    convection = np.asarray(geometry.g0_face * coeffs["density_V"])[1:]
    diffusion = np.asarray(geometry.g1_over_vpr_face * coeffs["density_D"])[1:]
    log_ratio = -convection / diffusion * spacing
    log_rise_from_lcfs = np.cumsum(log_ratio[::-1])[::-1]
    density_lcfs = np.asarray(coeffs["n_e_right_bc"])
    log_density_cells = np.log(density_lcfs) + log_rise_from_lcfs

    rho_fine = np.linspace(0.0, 1.0, 2001)
    density_fine = np.asarray(_settled_density_1e20(inputs, share, rho_fine))
    log_density_fine = np.log(density_fine)
    log_density_laws = np.interp(rho_cells, rho_fine, log_density_fine)
    np.testing.assert_allclose(log_density_cells, log_density_laws, atol=0.01)
