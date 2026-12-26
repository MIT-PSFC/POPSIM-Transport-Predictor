"""Tests of the Bohm-gyroBohm TORAX transport predictor: the laws an untrained model settles on, and the stability of its solver step"""

from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest

from transport_study.modules import torax_overrides
from transport_study.modules.transport_predictor.gyrobohm_density_laws import (
    law_values,
    settled_log_density,
)
from transport_study.modules.transport_predictor.module import energy_mhd_from_profiles
from transport_study.modules.transport_predictor.sciml_torax_gyrobohm import (
    DENSITY_CONTROL_TIME_S,
    density_control_source_1e21_per_s,
)
from transport_study.modules.transport_predictor.train_configs import (
    PEDESTAL_TOP_RHO_NORM,
    make_transport_torax_config,
)
from transport_study.plot_style import figure_theme
from transport_study.tests.modules.transport_predictor.synthetic_plasma import (
    N_RHO,
    NE0,
    RHO,
    TE0,
    known_case_laws,
    make_inputs,
    scalar,
    small_torax,
)

# Inputs that differ from the C-Mod-like plasma of synthetic_plasma, those of a MAST plasma with a few ms of confinement time
DEVICE_SCALARS = {
    "cmod": {},
    "mast": {
        "ip_MA": 0.4,
        "b_geo": 0.4,
        "n_e_line_average_1e20": 0.15,
        "geometric_axis_r": 0.85,
        "minor_radius": 0.6,
        "elongation_volumetric": 1.8,
        "power_additional_MW": 5.0,
    },
}

OUTPUT_DIR = Path(__file__).parents[2] / "test_outputs" / "modules" / "transport_predictor" / "test_sciml_torax_gyrobohm"


def test_density_control_removes_excess_and_spares_empty_edge():
    inputs = make_inputs()
    ne_line = inputs.n_e_line_average_1e20
    rho = jnp.asarray(RHO)
    inventory_1e21 = 0.1 * ne_line * inputs.volume_m3
    mean_to_line_average = scalar(known_case_laws().mean_to_line_average)
    ne_at_target = jnp.full(N_RHO, mean_to_line_average * ne_line)

    def source_per_inventory(ne) -> float:
        source_1e21_per_s = density_control_source_1e21_per_s(mean_to_line_average, inputs, ne, rho)
        return scalar(source_1e21_per_s) / inventory_1e21

    np.testing.assert_allclose(source_per_inventory(ne_at_target), 0.0, atol=1e-8)
    # One percent off the target is corrected at the control time constant
    assert source_per_inventory(1.01 * ne_at_target) == pytest.approx(-0.01 / DENSITY_CONTROL_TIME_S)
    assert source_per_inventory(0.99 * ne_at_target) == pytest.approx(0.01 / DENSITY_CONTROL_TIME_S)
    # A dense plasma with an empty edge loses nothing
    ne_empty_edge = jnp.where(rho > 0.9, 0.05 * ne_line, 2.0 * ne_line)
    assert source_per_inventory(ne_empty_edge) == 0.0


@pytest.mark.slow
@pytest.mark.parametrize(("device", "geometry_builder"), [("cmod", "circular"), ("cmod", "miller"), ("mast", "circular")])
def test_untrained_model_settles_on_laws(device, geometry_builder):
    """Hold the inputs for ten confinement times and compare the stored energy, the ohmic power, and the density with the laws"""
    module = small_torax("gyrobohm", geometry_builder=geometry_builder)
    inputs = make_inputs(**DEVICE_SCALARS[device])
    rho = jnp.asarray(RHO)
    density_scale = inputs.n_e_line_average_1e20 / make_inputs().n_e_line_average_1e20
    temperature_scale = {"cmod": 1.0, "mast": 0.2}[device]
    ne_initial = 0.8 * density_scale * NE0
    te_initial = temperature_scale * TE0
    state = module.seed_state(inputs, jnp.asarray(ne_initial), jnp.asarray(te_initial))
    advance = jax.jit(lambda state: module(state, inputs))
    n_steps = 500
    energies_MJ, energies_law_MJ, line_ratios = [], [], []
    for _ in range(n_steps):
        state, output = advance(state)
        energy_mhd_MJ = energy_mhd_from_profiles(output.ne, output.te, rho, inputs.volume_m3)
        coeffs = module.nn_coefficients(inputs, energy_mhd_MJ)
        energies_MJ.append(scalar(energy_mhd_MJ))
        energy_law_MJ = coeffs["confinement_time_s"] * coeffs["power_absorbed_MW"]
        energies_law_MJ.append(scalar(energy_law_MJ))
        density = np.asarray(output.ne)
        density_mean = np.trapezoid(density, RHO)
        line_ratios.append(density_mean / inputs.n_e_line_average_1e20)
    assert n_steps * module.sim_dt > 10 * scalar(coeffs["confinement_time_s"])
    values = law_values(module.case_laws.density_laws, inputs, coeffs["h_mode_share"])
    log_density_law = np.asarray(settled_log_density(rho, values, coeffs["h_mode_share"], module.case_laws.mean_to_line_average))
    density_law = np.exp(log_density_law) * inputs.n_e_line_average_1e20

    fig_dir = OUTPUT_DIR / "test_untrained_model_settles_on_laws"
    fig_dir.mkdir(parents=True, exist_ok=True)
    time_ms = 1e3 * module.sim_dt * np.arange(1, n_steps + 1)
    with figure_theme("dark"):
        fig, (ax_energy, ax_density) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        ax_energy.plot(time_ms, energies_MJ, label="model")
        ax_energy.plot(time_ms, energies_law_MJ, linestyle="--", label="confinement time times absorbed power")
        ax_energy.set_xlabel("Time [ms]")
        ax_energy.set_ylabel("Stored energy [MJ]")
        ax_density.plot(RHO, density, label="model")
        ax_density.plot(RHO, density_law, linestyle="--", label="density laws")
        ax_density.set_xlabel("rho")
        ax_density.set_ylabel("n_e [1e20 m^-3]")
        for ax in (ax_energy, ax_density):
            ax.legend()
        fig.savefig(fig_dir / f"settled_plasma_{device}_{geometry_builder}.png", dpi=150)
        plt.close(fig)

    assert energies_MJ[-1] == pytest.approx(energies_law_MJ[-1], rel=0.1)
    assert scalar(state.power_ohm_MW) == pytest.approx(scalar(coeffs["power_ohm_MW"]), rel=0.02)
    assert line_ratios[-1] == pytest.approx(scalar(module.case_laws.mean_to_line_average), rel=0.02)
    np.testing.assert_allclose(density, density_law, rtol=0.03)
    # TORAX smooths nothing beyond the pedestal top, so the pinch there is that of the laws unless a limit cuts it.
    # On MAST it passes the 50 m/s TORAX allows by default
    sim_state = state.sim_state
    mask_edge = np.asarray(sim_state.geometry.rho_face_norm) > PEDESTAL_TOP_RHO_NORM + 1e-3
    pinch_torax = np.asarray(sim_state.core_transport.turbulent.total.v_face_el)[mask_edge]
    pinch_law = np.asarray(coeffs["density_V"])[mask_edge]
    np.testing.assert_allclose(pinch_torax, pinch_law, rtol=0.01)
    if device == "mast":
        assert np.abs(pinch_law).max() > 50.0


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
