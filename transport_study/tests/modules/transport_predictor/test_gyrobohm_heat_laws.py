"""Tests of the heating and confinement laws of the Bohm-gyroBohm TORAX transport predictor"""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import eV

from transport_study.modules import plasma_parameters
from transport_study.modules.transport_predictor.gyrobohm_heat_laws import (
    ACCESS_EPSILON_REFERENCE,
    ACCESS_LOG_POWER_RATIO,
    ACCESS_SPHERICAL_SLOPE,
    BALANCE_RHO_LOW,
    L_MODE_H98,
    _enclosed_heating_MW,
    _unit_conducted_powers_MW,
    confinement_time_s,
    h_mode_share,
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


def _h_mode_share_at_ratios(density_ratio: float, power_ratio: float, **overrides) -> float:
    """Return the H-mode share at a density over that of the lowest threshold power and a heating power over the threshold power"""
    inputs = make_inputs(**overrides)
    plasma = (inputs.ip_MA, inputs.b_geo, inputs.geometric_axis_r, inputs.minor_radius)
    density = density_ratio * plasma_parameters.lh_minimum_density_1e20(*plasma)
    threshold_MW = plasma_parameters.lh_threshold_power_MW(*plasma, inputs.elongation_volumetric, density)
    inputs_scaled = make_inputs(**overrides, n_e_line_average_1e20=density)
    share = h_mode_share(inputs_scaled, power_ratio * threshold_MW, jnp.zeros(2))
    return scalar(share)


def test_h_mode_share_rises_through_threshold_and_vanishes_at_low_density():
    """Take a quarter at the half points of both sigmoids, nearly all far above them, and nearly none far below either one"""
    inputs = make_inputs()
    epsilon = inputs.minor_radius / inputs.geometric_axis_r
    spherical_term = ACCESS_SPHERICAL_SLOPE * ((epsilon / ACCESS_EPSILON_REFERENCE) ** 4 - 1.0)
    power_ratio_half = np.exp(ACCESS_LOG_POWER_RATIO + spherical_term)
    assert _h_mode_share_at_ratios(1.0, power_ratio_half) == pytest.approx(0.25)
    assert _h_mode_share_at_ratios(4.0, 8.0) > 0.99
    assert _h_mode_share_at_ratios(4.0, 0.25) < 0.01
    assert _h_mode_share_at_ratios(0.25, 8.0) < 0.01
    # A MAST-like aspect ratio needs far more power
    assert _h_mode_share_at_ratios(4.0, 8.0, geometric_axis_r=0.85, minor_radius=0.6) < 0.01


def test_confinement_time_of_iter():
    """Reproduce the 3.7 s of the ITER baseline plasma, within the few percent its published inputs are rounded to, and half of it in L-mode"""
    inputs = make_inputs(
        ip_MA=15.0,
        b_geo=5.3,
        geometric_axis_r=6.2,
        minor_radius=2.0,
        elongation_volumetric=1.7,
        n_e_line_average_1e20=1.03,
    )
    time_h_mode_s = scalar(confinement_time_s(inputs, 87.0, 1.0))
    time_l_mode_s = scalar(confinement_time_s(inputs, 87.0, 0.0))
    # Fuel mass 2 in place of 2.5
    mass_factor = (2.0 / 2.5) ** 0.19
    assert time_h_mode_s == pytest.approx(3.7 * mass_factor, rel=0.06)
    assert time_l_mode_s == pytest.approx(L_MODE_H98 * time_h_mode_s)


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
