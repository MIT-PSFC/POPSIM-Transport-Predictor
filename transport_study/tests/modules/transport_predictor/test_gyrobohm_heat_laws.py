"""Tests of the heating and confinement laws of the Bohm-gyroBohm TORAX transport predictor"""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import eV

from transport_study.modules.transport_predictor.gyrobohm_heat_laws import (
    BALANCE_RHO_LOW,
    _enclosed_heating_MW,
    _unit_conducted_powers_MW,
    turbulent_multipliers,
)
from transport_study.modules.transport_predictor.train_configs import (
    PEDESTAL_TOP_RHO_NORM,
    make_transport_torax_config,
)
from transport_study.tests.modules.transport_predictor.synthetic_plasma import (
    NE0,
    TE0,
    make_inputs,
    scalar,
    small_torax,
)


def test_unit_conducted_powers_match_torax_diffusivities():
    """Compare the closed-form powers with those of the smoothed diffusivities TORAX computes for the same state

    The config takes no clipping of the diffusivities, which _unit_conducted_powers_MW leaves out.
    TORAX sets the turbulent transport beyond the pedestal top to zero, so the faces inside it are compared.
    """
    torax_config = make_transport_torax_config("gyrobohm")
    torax_config["transport"].update({"chi_min": 0.0, "chi_max": 1e6})
    module = small_torax("gyrobohm", torax_config=torax_config)
    inputs = make_inputs()
    state = module.seed_state(inputs, jnp.asarray(NE0), jnp.asarray(TE0))
    sim_state = state.sim_state
    coeffs = module.nn_coefficients(inputs, scalar(state.energy_thermal_MJ))
    power_bohm_MW, power_gyrobohm_MW, power_neoclassical_MW = _unit_conducted_powers_MW(sim_state)

    def torax_power_MW(transport) -> np.ndarray:
        kinetic = sim_state.core_profiles.kinetic
        heat_flux_electrons = kinetic.n_e.face_value() * transport.chi_face_el * jnp.abs(kinetic.T_e.face_grad())
        heat_flux_ions = kinetic.n_i.face_value() * transport.chi_face_ion * jnp.abs(kinetic.T_i.face_grad())
        power_MW = sim_state.geometry.g1_over_vpr_face * (heat_flux_electrons + heat_flux_ions) * eV * 1e3 / 1e6
        return np.asarray(power_MW)

    # The seed hands TORAX the raw shares as its multipliers
    power_turbulent_MW = (
        scalar(coeffs["chi_bohm_multiplier"]) * power_bohm_MW + scalar(coeffs["chi_gyrobohm_multiplier"]) * power_gyrobohm_MW
    )
    rho_face = np.asarray(sim_state.geometry.rho_face_norm)
    mask_core = (rho_face > 0) & (rho_face < PEDESTAL_TOP_RHO_NORM - 1e-3)
    turbulent_torax_MW = torax_power_MW(sim_state.core_transport.turbulent.total)
    neoclassical_torax_MW = torax_power_MW(sim_state.core_transport.neoclassical)
    np.testing.assert_allclose(np.asarray(power_turbulent_MW)[mask_core], turbulent_torax_MW[mask_core], rtol=5e-3)
    np.testing.assert_allclose(np.asarray(power_neoclassical_MW)[mask_core], neoclassical_torax_MW[mask_core], rtol=1e-6)


def test_turbulent_multipliers_conduct_asked_share_of_heating():
    """Conduct twice the heating inside the averaged faces, the neoclassical transport included"""
    module = small_torax("gyrobohm")
    inputs = make_inputs()
    state = module.seed_state(inputs, jnp.asarray(NE0), jnp.asarray(TE0))
    sim_state = state.sim_state
    multiplier_bohm, multiplier_gyrobohm = turbulent_multipliers(0.3, 0.7, sim_state, 2.0)
    powers_MW = np.asarray(_unit_conducted_powers_MW(sim_state))
    enclosed_MW = np.asarray(_enclosed_heating_MW(sim_state))
    rho_face = np.asarray(sim_state.geometry.rho_face_norm)
    mask_averaged = (rho_face > BALANCE_RHO_LOW) & (rho_face < PEDESTAL_TOP_RHO_NORM - 1e-3)
    bohm_MW, gyrobohm_MW, neoclassical_MW = powers_MW[:, mask_averaged].mean(axis=1)
    conducted_MW = scalar(multiplier_bohm) * bohm_MW + scalar(multiplier_gyrobohm) * gyrobohm_MW + neoclassical_MW
    assert conducted_MW == pytest.approx(2.0 * enclosed_MW[mask_averaged].mean(), rel=1e-5)
    # The shares split the turbulent part
    assert scalar(multiplier_bohm) * bohm_MW == pytest.approx(3.0 / 7.0 * scalar(multiplier_gyrobohm) * gyrobohm_MW, rel=1e-5)
