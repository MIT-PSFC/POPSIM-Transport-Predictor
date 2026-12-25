"""Tests of the Bohm-gyroBohm TORAX transport predictor: the laws it starts from, and the stability of its solver step"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import eV

from transport_study.modules import plasma_parameters, torax_overrides
from transport_study.modules.transport_predictor.sciml_torax_gyrobohm import (
    CONDUCTED_POWER_RHO_RANGE,
    DENSITY_CONTROL_TIME_S,
    L_MODE_H98,
    RHO_MEAN_TO_LINE_AVERAGE,
    density_control_source_1e21_per_s,
    h_mode_share,
    iter98_confinement_time_s,
    unit_conducted_powers_MW,
)
from transport_study.modules.transport_predictor.train_configs import (
    make_transport_torax_config,
)
from transport_study.tests.modules.transport_predictor.synthetic_plasma import (
    N_RHO,
    NE0,
    RHO,
    TE0,
    make_inputs,
    scalar,
    small_torax,
)


def test_h_mode_share_rises_through_threshold_and_vanishes_at_low_density():
    """Take a quarter at both thresholds, nearly all far above them, and nearly none far below either one"""
    inputs = make_inputs()
    ip_MA, b_geo, geometric_axis_r, minor_radius = inputs.ip_MA, inputs.b_geo, inputs.geometric_axis_r, inputs.minor_radius
    density_minimum = plasma_parameters.lh_minimum_density_1e20(ip_MA, b_geo, geometric_axis_r, minor_radius)
    nn_access_out = jnp.zeros(2)

    def share(density_ratio: float, power_ratio: float) -> float:
        density = density_ratio * density_minimum
        threshold_MW = plasma_parameters.lh_threshold_power_MW(
            ip_MA, b_geo, geometric_axis_r, minor_radius, inputs.elongation_volumetric, density
        )
        inputs_scaled = make_inputs(n_e_line_average_1e20=density)
        return scalar(h_mode_share(inputs_scaled, power_ratio * threshold_MW, nn_access_out))

    assert share(1.0, 1.0) == pytest.approx(0.25)
    assert share(4.0, 4.0) > 0.99
    assert share(4.0, 0.25) < 0.01
    assert share(0.25, 4.0) < 0.01


def test_iter98_confinement_time_of_iter():
    """Reproduce the 3.7 s of the ITER baseline plasma, within the few percent its published inputs are rounded to"""
    inputs = make_inputs(
        ip_MA=15.0,
        b_geo=5.3,
        geometric_axis_r=6.2,
        minor_radius=2.0,
        elongation_volumetric=1.7,
        n_e_line_average_1e20=1.03,
    )
    confinement_time_s = iter98_confinement_time_s(inputs, 87.0)
    # Fuel mass 2 in place of 2.5
    mass_factor = (2.0 / 2.5) ** 0.19
    assert scalar(confinement_time_s) == pytest.approx(3.7 * mass_factor, rel=0.06)


def test_density_control_removes_excess_and_spares_empty_edge():
    inputs = make_inputs()
    ne_line = inputs.n_e_line_average_1e20
    rho = jnp.asarray(RHO)
    inventory_1e21 = 0.1 * ne_line * inputs.volume_m3
    ne_at_target = jnp.full(N_RHO, RHO_MEAN_TO_LINE_AVERAGE * ne_line)

    def source_per_inventory(ne) -> float:
        return scalar(density_control_source_1e21_per_s(inputs, ne, rho)) / inventory_1e21

    np.testing.assert_allclose(source_per_inventory(ne_at_target), 0.0, atol=1e-8)
    # One percent off the target is corrected at the control time constant
    assert source_per_inventory(1.01 * ne_at_target) == pytest.approx(-0.01 / DENSITY_CONTROL_TIME_S)
    assert source_per_inventory(0.99 * ne_at_target) == pytest.approx(0.01 / DENSITY_CONTROL_TIME_S)
    # A dense plasma with an empty edge loses nothing
    ne_empty_edge = jnp.where(rho > 0.9, 0.05 * ne_line, 2.0 * ne_line)
    assert source_per_inventory(ne_empty_edge) == 0.0


def test_unit_conducted_powers_match_torax_diffusivities():
    """Compare the closed-form powers with those of the diffusivities TORAX computes for the same state

    The config takes neither smoothing nor clipping of the diffusivities, which unit_conducted_powers_MW leaves out,
    and its pedestal top is outside the averaged range, since TORAX sets the turbulent transport beyond the top to zero.
    """
    torax_config = make_transport_torax_config("gyrobohm")
    torax_config["transport"].update({"smoothing_width": 0.0, "chi_min": 0.0, "chi_max": 1e6})
    torax_config["pedestal"]["structure_model"]["rho_norm_top"] = 0.98
    module = small_torax("gyrobohm", torax_config=torax_config)
    inputs = make_inputs()
    state = module.seed_state(inputs, jnp.asarray(NE0), jnp.asarray(TE0))
    sim_state = state.sim_state
    coeffs = module.nn_coefficients(inputs, scalar(state.energy_thermal_MJ))
    powers_unit_MW = unit_conducted_powers_MW(sim_state)

    kinetic = sim_state.core_profiles.kinetic
    chi_turbulent = sim_state.core_transport.turbulent.total
    heat_flux_keV = kinetic.n_e.face_value() * (
        chi_turbulent.chi_face_el * jnp.abs(kinetic.T_e.face_grad()) + chi_turbulent.chi_face_ion * jnp.abs(kinetic.T_i.face_grad())
    )
    power_MW = sim_state.geometry.g1_over_vpr_face * heat_flux_keV * eV * 1e3 / 1e6
    rho_face = sim_state.geometry.rho_face_norm
    mask_averaged = (rho_face > CONDUCTED_POWER_RHO_RANGE[0]) & (rho_face < CONDUCTED_POWER_RHO_RANGE[1])
    power_torax_MW = float(jnp.mean(power_MW, where=mask_averaged))

    # The seed hands TORAX the raw shares as its multipliers
    power_expected_MW = (
        scalar(coeffs["chi_bohm_multiplier"]) * powers_unit_MW[0] + scalar(coeffs["chi_gyrobohm_multiplier"]) * powers_unit_MW[1]
    )
    assert float(power_expected_MW) == pytest.approx(power_torax_MW, rel=5e-3)


def test_untrained_transport_conducts_power_of_confinement_law():
    """Conduct W / (H98 tau_98) with zero network outputs, twice as much in L-mode as in H-mode"""
    module = small_torax("gyrobohm")
    inputs = make_inputs()
    state = module.seed_state(inputs, jnp.asarray(NE0), jnp.asarray(TE0))
    energy_mhd_MJ = scalar(state.energy_thermal_MJ)
    coeffs = module.nn_coefficients(inputs, energy_mhd_MJ, state)
    power_bohm_MW, power_gyrobohm_MW = unit_conducted_powers_MW(state.sim_state)
    power_conducted_MW = (
        scalar(coeffs["chi_bohm_multiplier"]) * power_bohm_MW + scalar(coeffs["chi_gyrobohm_multiplier"]) * power_gyrobohm_MW
    )
    power_absorbed_MW = inputs.power_additional_MW * scalar(coeffs["absorption_fraction"]) + scalar(state.power_ohm_MW)
    confinement_time_s = scalar(iter98_confinement_time_s(inputs, power_absorbed_MW))
    h98 = L_MODE_H98 ** (1.0 - scalar(coeffs["h_mode_share"]))
    assert float(power_conducted_MW) == pytest.approx(energy_mhd_MJ / (h98 * confinement_time_s), rel=1e-6)


@pytest.mark.slow
def test_one_ms_step_matches_fine_substeps(monkeypatch):
    """Match twenty carried 1 ms steps of an untrained model with two hundred converged 0.1 ms substeps

    Pins the transport solver of make_transport_torax_config.
    The density starts 30 percent low and the density control raises it,
    so a solver that leaves out a part of the T dn/dt term misses T_e.
    That part does not shrink with dt and a self-convergence check would not show it,
    so the reference runs 8 fixed-point iterations without Pereverzev whatever the config says,
    the temperatures of each guess taking half of their update.
    """
    converged_solver = {"use_pereverzev": False, "use_fixed_point": True, "n_fixed_point_iterations": 8}

    def carried_cell_profiles(sim_dt: float, n_steps: int, solver_overrides: dict) -> tuple[np.ndarray, np.ndarray]:
        # The guess share is read when a step is traced
        jax.clear_caches()
        torax_config = make_transport_torax_config("gyrobohm")
        torax_config["time_step_calculator"].update({"t_final": sim_dt, "dt": sim_dt, "min_dt": sim_dt / 10})
        torax_config["solver"].update(solver_overrides)
        module = small_torax("gyrobohm", torax_config=torax_config, sim_dt=sim_dt)
        inputs = make_inputs()
        ne_initial = jnp.asarray(0.7 * NE0)
        state = module.seed_state(inputs, ne_initial, jnp.asarray(TE0))
        # jax.jit flattens the TORAX state to its leaves, eqx.filter_jit would split it into halves TORAX rejects
        advance = jax.jit(lambda state: module(state, inputs)[0])
        for _ in range(n_steps):
            state = advance(state)
        kinetic = state.sim_state.core_profiles.kinetic
        return np.asarray(kinetic.T_e.value), np.asarray(kinetic.n_e.value)

    te_coarse, ne_coarse = carried_cell_profiles(1e-3, 20, {})
    monkeypatch.setattr(torax_overrides, "TEMPERATURE_GUESS_SHARE", 0.5)
    te_fine, ne_fine = carried_cell_profiles(1e-4, 200, converged_solver)
    te_error = np.sqrt(np.mean((te_coarse - te_fine) ** 2)) / np.abs(te_fine).max()
    ne_error = np.sqrt(np.mean((ne_coarse - ne_fine) ** 2)) / np.abs(ne_fine).max()
    assert te_error < 0.02
    assert ne_error < 0.02


@pytest.mark.slow
def test_rollout_damps_fine_wiggles():
    """Roll out an untrained model from a Te with a 2 percent wiggle over four grid points and check that the wiggle decays

    The diffusivities rise with the profile gradients, and each fixed-point iteration takes them from its last guess.
    """
    module = small_torax("gyrobohm")
    inputs = make_inputs()
    advance = jax.jit(lambda state: module(state, inputs)[0])
    # A wiggle that alternates from point to point would cancel in the interpolation onto the TORAX cells
    wiggle_signs = np.array([1.0, 1.0, -1.0, -1.0])
    wiggle_factors = 1.0 + 0.02 * np.resize(wiggle_signs, N_RHO)

    def first_and_last_te(te_initial: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        state = module.seed_state(inputs, jnp.asarray(NE0), jnp.asarray(te_initial))
        te_first = np.asarray(state.sim_state.core_profiles.kinetic.T_e.value)
        for _ in range(10):
            state = advance(state)
        te_last = np.asarray(state.sim_state.core_profiles.kinetic.T_e.value)
        return te_first, te_last

    te_wiggly_initial = TE0 * wiggle_factors
    te_first_smooth, te_last_smooth = first_and_last_te(TE0)
    te_first_wiggly, te_last_wiggly = first_and_last_te(te_wiggly_initial)
    curvature_first = np.diff(te_first_wiggly - te_first_smooth, n=2)
    curvature_last = np.diff(te_last_wiggly - te_last_smooth, n=2)
    curvature_first_max = np.abs(curvature_first).max()
    curvature_last_max = np.abs(curvature_last).max()
    assert curvature_last_max < 1e-3 * curvature_first_max
