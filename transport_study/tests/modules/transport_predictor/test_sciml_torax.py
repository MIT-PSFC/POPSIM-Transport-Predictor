"""Tests of the TORAX transport predictor

Covers the measured P_aux feed-through, the NN-predicted absorption_fraction, the prescribed psi,
the carried TORAX state under the env, and the gradients through a solver step.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from popsim.ml.envs import ModuleEvalEnvInput
from popsim.ml.utils import pad_time_with_epsilon
from popsim.xarray_utils import run_function_with_dim_removed
from transport_validation_datasets.machine.generic import UNIFORM_TIMEBASE_DT

from transport_study import RADIAL_DIM
from transport_study.modules.normalization import make_normalizer
from transport_study.modules.profile_predictor.sciml_torax import (
    ProfilePredictorSciMLTorax,
)
from transport_study.modules.profile_predictor.train_configs import (
    TORAX_CONFIG_BASE,
)
from transport_study.modules.transport_predictor.module import (
    TransportPredictorEnv,
    energy_mhd_from_profiles,
)
from transport_study.modules.transport_predictor.sciml_torax import (
    ABSORPTION_DEPTH_BIAS,
    NE_SEED_FLOOR_20,
    SOURCE_SHAPE_COEFFICIENT_NAMES,
    TE_SEED_FLOOR_KEV,
)
from transport_study.modules.transport_predictor.train_configs import (
    make_transport_torax_config,
)
from transport_study.tests.modules.transport_predictor.synthetic_plasma import (
    INPUT_SCALARS,
    N_RHO,
    NE0,
    RHO,
    TE0,
    make_inputs,
    make_observations,
    scalar,
    small_torax,
)


@pytest.mark.slow
def test_torax_inferred_outputs_track_the_state_and_reach_the_transport_network(torax_module):
    """Report the stored energy and ohmic power of the carried state at the current time.

    They are finite and positive, the thermal energy sits near the profile-implied one,
    and after one step the ohmic power depends on the transport network through the evolved profiles,
    so a multiobjective anchor trains it.
    """
    obs = make_observations()
    inputs = TransportPredictorEnv.create_inputs(obs)
    state = TransportPredictorEnv(module=torax_module, domain_adaptation=None).create_state(obs, obs)
    ne_floored = jnp.maximum(jnp.asarray(NE0), NE_SEED_FLOOR_20)
    te_floored = jnp.maximum(jnp.asarray(TE0), TE_SEED_FLOOR_KEV)
    energy_mhd_MJ_profiles = energy_mhd_from_profiles(ne_floored, te_floored, jnp.asarray(RHO), inputs.volume_m3)
    _next_state, output = torax_module(state, inputs)

    energy_mhd_MJ_pred = float(output.energy_mhd_MJ_pred)
    power_ohm_MW_pred = float(output.power_ohm_MW_pred)
    assert energy_mhd_MJ_pred == pytest.approx(float(state.post_processed_initial.W_thermal_total) / 1e6)
    assert power_ohm_MW_pred == pytest.approx(float(state.post_processed_initial.P_ohmic_e) / 1e6)
    assert energy_mhd_MJ_pred > 0.0
    assert power_ohm_MW_pred > 0.0
    assert 0.5 < energy_mhd_MJ_pred / float(energy_mhd_MJ_profiles) < 2.0
    assert np.isnan(float(output.power_radiated_MW_pred))

    def ohmic_power_after_one_step(module):
        stepped_state, _ = module(state, inputs)
        _, stepped_output = module(stepped_state, inputs)
        return stepped_output.power_ohm_MW_pred

    grads = eqx.filter_jit(eqx.filter_grad(ohmic_power_after_one_step))(torax_module)
    transport_leaves = jax.tree_util.tree_leaves(eqx.filter(grads.nn_transport, eqx.is_inexact_array))
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in transport_leaves)
    assert any(bool(jnp.any(leaf != 0.0)) for leaf in transport_leaves)


def test_torax_p_aux_feed_through(torax_module):
    """The measured power_additional_MW input is wired directly to the TORAX generic_heat.P_total runtime update (MW to W).

    That holds for every step and for the seed of a segment, both build their provider with build_provider.
    The sources network predicts only the deposition shape (gaussian_location, gaussian_width, electron_heat_fraction),
    the gas-puff fueling, the absorption_fraction, and the current-profile exponent,
    so no NN output can override the measured injected heating magnitude.
    """
    module = torax_module

    # The sources network has no heating-magnitude output slot
    assert SOURCE_SHAPE_COEFFICIENT_NAMES == (
        "S_total",
        "gaussian_location",
        "gaussian_width",
        "electron_heat_fraction",
        "absorption_fraction",
        "current_profile_nu",
    )
    assert not any("P_aux" in name or "P_total" in name for name in SOURCE_SHAPE_COEFFICIENT_NAMES)
    assert module.nn_sources.out_size == len(SOURCE_SHAPE_COEFFICIENT_NAMES)

    for p_aux in (0.0, 2.0, 6.0):
        inputs = make_inputs(power_additional_MW=p_aux)
        coeffs = module.nn_coefficients(inputs, 0.15)
        provider = module.build_provider(inputs, coeffs)
        heat = provider(t=0.0).sources["generic_heat"]
        # Measured heating magnitude, MW to W, straight through
        np.testing.assert_allclose(np.asarray(heat.P_total), p_aux * 1e6)
        # The NN-predicted deposition shape reaches the runtime params
        np.testing.assert_allclose(np.asarray(heat.gaussian_location), np.squeeze(np.asarray(coeffs["gaussian_location"])))
        np.testing.assert_allclose(np.asarray(heat.gaussian_width), np.squeeze(np.asarray(coeffs["gaussian_width"])))
        np.testing.assert_allclose(
            np.asarray(heat.electron_heat_fraction),
            np.squeeze(np.asarray(coeffs["electron_heat_fraction"])),
        )
        # Bounds on the NN-predicted source shape coefficients
        assert 0.0 <= scalar(coeffs["gaussian_location"]) <= 0.8
        assert 0.02 <= scalar(coeffs["gaussian_width"]) <= 0.4
        assert 0.2 <= scalar(coeffs["electron_heat_fraction"]) <= 0.95
        assert scalar(coeffs["S_total"]) >= 0.0

    # Transport coefficient bounds saturate for any raw network output,
    # dimensionless against the device diffusivity scale chi_ref that a zero output gives
    minor_radius = make_inputs().minor_radius
    chi_ref = scalar(module.transport_coefficients(jnp.zeros(4), minor_radius)["chi_i"])
    for raw in (50.0, -50.0):
        bounded = module.transport_coefficients(jnp.full((4,), raw), minor_radius)
        for name in ("chi_i", "chi_e", "D_e"):
            assert 0.1 <= scalar(bounded[name]) / chi_ref <= 10.0, name
        peaking_rate = scalar(bounded["V_e"]) * minor_radius / scalar(bounded["D_e"])
        assert -6.0 - 1e-5 <= peaking_rate <= 2.0 + 1e-5

    # Perturbing the sources network changes its predictions but can never
    # touch the measured heating magnitude
    inputs = make_inputs()
    arrays, static = eqx.partition(module.nn_sources, eqx.is_inexact_array)
    perturbed_nn = eqx.combine(jax.tree_util.tree_map(lambda x: x + 0.7, arrays), static)
    perturbed = eqx.tree_at(lambda m: m.nn_sources, module, perturbed_nn)
    coeffs = module.nn_coefficients(inputs, 0.15)
    coeffs_perturbed = perturbed.nn_coefficients(inputs, 0.15)
    assert not np.allclose(
        np.asarray(coeffs["absorption_fraction"]),
        np.asarray(coeffs_perturbed["absorption_fraction"]),
    )
    provider = module.build_provider(inputs, coeffs)
    provider_perturbed = perturbed.build_provider(inputs, coeffs_perturbed)
    heat = provider(t=0.0).sources["generic_heat"]
    heat_perturbed = provider_perturbed(t=0.0).sources["generic_heat"]
    np.testing.assert_allclose(np.asarray(heat.P_total), inputs.power_additional_MW * 1e6)
    np.testing.assert_allclose(np.asarray(heat_perturbed.P_total), inputs.power_additional_MW * 1e6)


@pytest.mark.slow
def test_torax_p_aux_change_reaches_one_step_output(torax_module):
    """Changing power_additional_MW changes the one-step evolved profiles with the
    module weights held fixed, so the measured heating magnitude feeds
    through the whole TORAX solve, not just the runtime params."""
    obs = make_observations()
    state = TransportPredictorEnv(module=torax_module, domain_adaptation=None).create_state(obs, obs)
    next_low, _ = torax_module(state, make_inputs(power_additional_MW=0.0))
    next_high, _ = torax_module(state, make_inputs(power_additional_MW=8.0))
    te_low = np.asarray(next_low.sim_state.core_profiles.kinetic.T_e.value)
    te_high = np.asarray(next_high.sim_state.core_profiles.kinetic.T_e.value)
    assert np.all(np.isfinite(te_low))
    assert np.all(np.isfinite(te_high))
    assert not np.allclose(te_low, te_high)


@pytest.mark.slow
@pytest.mark.parametrize("transport_model", ["constant", "gyrobohm"])
def test_torax_step_gradients_finite(transport_model):
    """One checkpointed solver step from a carried state gives finite, nonzero gradients for every trainable network."""
    module = small_torax(transport_model, geometry_builder="miller")
    obs = make_observations()
    state = TransportPredictorEnv(module=module, domain_adaptation=None).create_state(obs, obs)
    inputs = make_inputs()

    def loss(mod):
        next_state, _output = mod(state, inputs)
        kinetic_next = next_state.sim_state.core_profiles.kinetic
        return jnp.sum(kinetic_next.T_e.value) + jnp.sum(kinetic_next.n_e.value) / 1e20

    value, grads = eqx.filter_jit(eqx.filter_value_and_grad(loss))(module)
    assert np.isfinite(float(value))
    for name in ("nn_transport", "nn_sources", "nn_edge"):
        leaves = jax.tree_util.tree_leaves(eqx.filter(getattr(grads, name), eqx.is_inexact_array))
        assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves), name
        assert any(bool(jnp.any(leaf != 0.0)) for leaf in leaves), name


def _with_zero_transport_output(module):
    """Zero the last layer of the transport network, so the TORAX transport model runs on its reference coefficients"""
    return eqx.tree_at(lambda m: (m.nn_transport.layers[-1].weight, m.nn_transport.layers[-1].bias), module, replace_fn=jnp.zeros_like)


@pytest.mark.slow
def test_torax_one_ms_step_matches_fine_substeps():
    """Twenty carried 1 ms gyrobohm steps match two hundred converged 0.1 ms substeps.

    Pins the transport solver of make_transport_torax_config.
    The reference runs 4 fixed-point iterations without Pereverzev whatever the config says:
    the missing -T dn/dt of an iteration-free step does not shrink with dt, so a self-convergence check would miss it.
    The transport network outputs zero, the TORAX default BGB coefficients with no pinch.
    A random init can produce an outward pinch, which no iteration count fixes at 1 ms.
    """
    converged_solver = {"use_pereverzev": False, "use_fixed_point": True, "n_fixed_point_iterations": 4}

    def carried_cell_profiles(sim_dt: float, n_steps: int, solver_overrides: dict) -> tuple[np.ndarray, np.ndarray]:
        torax_config = make_transport_torax_config("gyrobohm")
        torax_config["time_step_calculator"].update({"t_final": sim_dt, "dt": sim_dt, "min_dt": sim_dt / 10})
        torax_config["solver"].update(solver_overrides)
        module = small_torax("gyrobohm", torax_config=torax_config, sim_dt=sim_dt)
        module = _with_zero_transport_output(module)
        inputs = make_inputs()
        state = module.seed_state(inputs, jnp.asarray(NE0), jnp.asarray(TE0))
        # jax.jit flattens the TORAX state to its leaves, eqx.filter_jit would split it into halves TORAX rejects
        advance = jax.jit(lambda state: module(state, inputs)[0])
        for _ in range(n_steps):
            state = advance(state)
        kinetic = state.sim_state.core_profiles.kinetic
        return np.asarray(kinetic.T_e.value), np.asarray(kinetic.n_e.value)

    te_coarse, ne_coarse = carried_cell_profiles(1e-3, 20, {})
    te_fine, ne_fine = carried_cell_profiles(1e-4, 200, converged_solver)
    te_error = np.sqrt(np.mean((te_coarse - te_fine) ** 2)) / np.abs(te_fine).max()
    ne_error = np.sqrt(np.mean((ne_coarse - ne_fine) ** 2)) / np.abs(ne_fine).max()
    assert te_error < 0.02
    assert ne_error < 0.02


@pytest.mark.slow
def test_gyrobohm_rollout_damps_fine_wiggles():
    """Roll out gyrobohm from a Te with a 2 percent wiggle over four grid points and check that the wiggle decays

    The gyrobohm diffusivities rise with the profile gradients, and each fixed-point iteration takes them from its last guess.
    The smoothing of the diffusivities over rho lets the wiggle decay to less than a thousandth of its size within ten steps.
    Without that smoothing about a tenth of it is left.
    """
    module_drawn = small_torax("gyrobohm")
    module = _with_zero_transport_output(module_drawn)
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


def test_torax_absorption_fraction_nn(torax_module):
    """The absorption output of the transport sources network sets absorption_fraction
    via the saturating Beer-Lambert form 1 - exp(-softplus(nn output) * n_e_line_average_1e20 * a),
    a dimensionless optical depth per unit line-integrated density:
    always in (0, 1), linear in line density when optically thin,
    smoothly saturating toward 1 with no gradient-dead cap. The value reaches
    the generic_heat.absorption_fraction runtime update in
    build_provider, and the TORAX modules of the profile predictor keep
    the fixed config value 0.9."""
    module = torax_module
    wtot = 0.15
    absorption_idx = SOURCE_SHAPE_COEFFICIENT_NAMES.index("absorption_fraction")

    # Manual reconstruction of the Beer-Lambert form from the raw network output
    for ne in (0.05, 0.5, 1.5, 5.0):
        inputs = make_inputs(n_e_line_average_1e20=ne)
        coeffs = module.nn_coefficients(inputs, wtot)
        nn_inputs = module.normalizer(inputs, wtot)
        nn_sources_out = module.nn_sources(nn_inputs)
        opacity = jax.nn.softplus(nn_sources_out[absorption_idx : absorption_idx + 1] + ABSORPTION_DEPTH_BIAS)
        expected = 1.0 - jnp.exp(-opacity * ne * inputs.minor_radius)
        np.testing.assert_allclose(np.asarray(coeffs["absorption_fraction"]), np.asarray(expected), rtol=1e-6)
        assert 0.0 < scalar(coeffs["absorption_fraction"]) < 1.0

    # Fix the opacity and probe the functional form in line density
    inputs = make_inputs()
    nn_inputs = module.normalizer(inputs, wtot)
    nn_sources_out = module.nn_sources(nn_inputs)
    opacity = float(jax.nn.softplus(nn_sources_out[absorption_idx] + ABSORPTION_DEPTH_BIAS))
    assert opacity > 0.0

    def beer_lambert(ne_line):
        return 1.0 - jnp.exp(-ne_line * opacity)

    # Optically thin: linear in line density
    thin = 1e-4
    assert float(beer_lambert(thin)) == pytest.approx(thin * opacity, rel=1e-3)
    # Saturates toward 1 while the gradient stays strictly positive (no dead cap)
    assert float(beer_lambert(1e3)) > 0.999
    assert float(jax.grad(beer_lambert)(50.0)) > 0.0

    # The predicted value reaches the generic_heat runtime params
    coeffs = module.nn_coefficients(inputs, wtot)
    provider = module.build_provider(inputs, coeffs)
    heat = provider(t=0.0).sources["generic_heat"]
    np.testing.assert_allclose(np.asarray(heat.absorption_fraction), np.squeeze(np.asarray(coeffs["absorption_fraction"])))

    # The profile predictor's TORAX modules keep the fixed config absorption:
    # 0.9 in the shared config skeleton, never overridden by their provider
    assert TORAX_CONFIG_BASE["sources"]["generic_heat"]["absorption_fraction"] == 0.9
    assert make_transport_torax_config("constant")["sources"]["generic_heat"]["absorption_fraction"] == 0.9
    profile_config = {**ProfilePredictorSciMLTorax.model_init_defaults("sciml-torax-constant"), "geometry_builder": "circular"}
    profile_normalizer = make_normalizer("profile", "dimensionless-fgw", "none", None, ("cmod",), target_idx=0, prng_seed=0)
    profile_module = ProfilePredictorSciMLTorax.init("sciml-torax-constant", profile_config, RHO, profile_normalizer, None)
    profile_inputs = inputs.to_profile_predictor_inputs(rho=jnp.asarray(RHO), energy_mhd_MJ=0.15)
    profile_coeffs = profile_module.nn_coefficients(profile_inputs)
    profile_provider = profile_module.build_provider(profile_inputs, profile_coeffs)
    profile_heat = profile_provider(t=0.0).sources["generic_heat"]
    np.testing.assert_allclose(np.asarray(profile_heat.absorption_fraction), 0.9)


@pytest.mark.slow
def test_torax_absorbed_power_matches_absorption_fraction(torax_module):
    """The absorbed power inside TORAX equals P_total * absorption_fraction:
    after one solver step the post-processed generic_heat total is the
    measured P_aux scaled by the NN-predicted absorption fraction."""
    obs = make_observations()
    inputs = TransportPredictorEnv.create_inputs(obs)
    state = torax_module.seed_state(inputs, jnp.asarray(NE0), jnp.asarray(TE0))
    ne_floored = jnp.maximum(jnp.asarray(NE0), NE_SEED_FLOOR_20)
    te_floored = jnp.maximum(jnp.asarray(TE0), TE_SEED_FLOOR_KEV)
    energy_mhd_MJ = energy_mhd_from_profiles(ne_floored, te_floored, jnp.asarray(RHO), inputs.volume_m3)
    coeffs = torax_module.nn_coefficients(inputs, energy_mhd_MJ)
    provider = torax_module.build_provider(inputs, coeffs)

    _next_state, next_post = torax_module.step_fn(state.sim_state, state.post_processed_initial, runtime_params_overrides=provider)
    absorbed = float(np.squeeze(np.asarray(next_post.P_generic_heat_total)))
    expected = float(inputs.power_additional_MW) * 1e6 * scalar(coeffs["absorption_fraction"])
    assert absorbed == pytest.approx(expected, rel=1e-3)


@pytest.mark.slow
def test_torax_rollout_under_env_carries_ions_and_prescribes_psi(torax_module):
    """Roll the TORAX state out through the env under the DISCRETE stepper, T_i evolving and psi following the measured Ip.

    A TORAX SimState cannot pass a popsim state partition (CellVariable rejects the None-filled halves),
    so the module returns its next state whole and the rollout records no state.
    The first output is the seeded state itself, later ones differ from it.
    """
    n_steps = 4
    obs = make_observations()
    inputs_over_time = xr.Dataset({name: ("time", np.full(n_steps, value)) for name, value in INPUT_SCALARS.items()})
    env = TransportPredictorEnv(module=torax_module, domain_adaptation=None)
    env_input = ModuleEvalEnvInput(initial_state=obs, inputs=inputs_over_time, time=jnp.arange(n_steps) * UNIFORM_TIMEBASE_DT)
    solution = env(env_input)
    assert "state" not in solution.ys
    te_rollout = np.asarray(solution.ys["output"].te)
    assert te_rollout.shape == (n_steps, N_RHO)
    assert np.all(np.isfinite(te_rollout))

    state_seeded = env.create_state(obs, obs)
    inputs = make_inputs()
    _state_next, output_seeded = torax_module(state_seeded, inputs)
    np.testing.assert_allclose(te_rollout[0], np.asarray(output_seeded.te), rtol=1e-10)
    assert not np.allclose(te_rollout[-1], te_rollout[0])

    # A network whose exponent output ignores its inputs, so the exponent does not move with the evolving state
    nu_idx = SOURCE_SHAPE_COEFFICIENT_NAMES.index("current_profile_nu")
    module_fixed_exponent = eqx.tree_at(
        lambda m: m.nn_sources.layers[-1].weight, torax_module, replace_fn=lambda weight: weight.at[nu_idx].set(0.0)
    )
    advance = jax.jit(lambda state, inputs: module_fixed_exponent(state, inputs)[0])
    state_fixed_seeded = module_fixed_exponent.seed_state(inputs, jnp.asarray(NE0), jnp.asarray(TE0))
    state_once = advance(state_fixed_seeded, inputs)
    state_stepped = advance(state_once, inputs)
    kinetic_stepped = state_stepped.sim_state.core_profiles.kinetic
    flux_seeded = state_fixed_seeded.sim_state.core_profiles.poloidal_flux
    flux_stepped = state_stepped.sim_state.core_profiles.poloidal_flux
    # T_i starts equal to T_e and then evolves by itself
    assert not np.allclose(np.asarray(kinetic_stepped.T_i.value), np.asarray(kinetic_stepped.T_e.value))
    assert float(state_stepped.sim_state.t) == pytest.approx(2 * UNIFORM_TIMEBASE_DT)
    # The current does not diffuse: at constant inputs and exponent psi and q stay the formula ones of the seed
    np.testing.assert_allclose(np.asarray(flux_stepped.psi.value), np.asarray(flux_seeded.psi.value), rtol=1e-10)
    np.testing.assert_allclose(np.asarray(flux_stepped.q_face), np.asarray(flux_seeded.q_face), rtol=1e-10)
    # A step at another Ip prescribes the psi of that Ip, on the circular geometry psi scales with Ip and q with 1 / Ip
    ip_ratio = 1.2
    inputs_ramped = make_inputs(ip_MA=ip_ratio * INPUT_SCALARS["ip_MA"])
    flux_ramped = advance(state_stepped, inputs_ramped).sim_state.core_profiles.poloidal_flux
    np.testing.assert_allclose(np.asarray(flux_ramped.psi.value), ip_ratio * np.asarray(flux_seeded.psi.value), rtol=1e-10)
    np.testing.assert_allclose(np.asarray(flux_ramped.q_face), np.asarray(flux_seeded.q_face) / ip_ratio, rtol=1e-8)


@pytest.mark.slow
def test_torax_prescribed_psi_follows_predicted_exponent(torax_module):
    """Every step prescribes the current-profile formula psi at the exponent the sources network predicts for it.

    A larger exponent peaks the current, which lowers q on axis,
    and a step under a network predicting another exponent replaces the psi of the state it starts from.
    """
    inputs = make_inputs()
    nu_idx = SOURCE_SHAPE_COEFFICIENT_NAMES.index("current_profile_nu")
    # An exponent output that ignores its inputs, so its bias alone sets the exponent: the reference exponent at 0
    module_reference = eqx.tree_at(
        lambda m: m.nn_sources.layers[-1].weight, torax_module, replace_fn=lambda weight: weight.at[nu_idx].set(0.0)
    )
    module_reference = eqx.tree_at(
        lambda m: m.nn_sources.layers[-1].bias, module_reference, replace_fn=lambda bias: bias.at[nu_idx].set(0.0)
    )
    state_reference = module_reference.seed_state(inputs, jnp.asarray(NE0), jnp.asarray(TE0))
    q_axis_reference = float(state_reference.sim_state.core_profiles.poloidal_flux.q_face[0])

    def q_axis_after_step(nu_bias, state):
        module_shifted = eqx.tree_at(
            lambda m: m.nn_sources.layers[-1].bias, module_reference, replace_fn=lambda bias: bias.at[nu_idx].set(nu_bias)
        )
        state_next, _output = module_shifted(state, inputs)
        return state_next.sim_state.core_profiles.poloidal_flux.q_face[0]

    # jax.jit flattens the TORAX state to its leaves, eqx.filter_jit would split it into halves TORAX rejects.
    # The state is an argument: a TORAX state closed over by a traced function caches traced face values
    q_axis_after_step_jit = jax.jit(q_axis_after_step)
    q_axis_gradient_jit = jax.jit(jax.grad(q_axis_after_step))
    q_axis_unshifted = float(q_axis_after_step_jit(0.0, state_reference))
    q_axis_peaked = float(q_axis_after_step_jit(1.0, state_reference))
    q_axis_gradient = float(q_axis_gradient_jit(0.0, state_reference))
    assert q_axis_unshifted == pytest.approx(q_axis_reference, rel=1e-10)
    # A bias of 1 takes the exponent from 2 to 2 exp(ln(2) tanh(1)) = 3.4
    assert q_axis_peaked < 0.8 * q_axis_reference
    assert np.isfinite(q_axis_gradient)
    assert q_axis_gradient < 0.0


@pytest.mark.slow
def test_torax_env_rollout_gradients_finite(torax_module):
    """Reverse mode through a vmapped rollout of the env gives finite, nonzero gradients for the transport network.

    The training path: the DISCRETE scan of popsim over the checkpointed steps, batched over samples.
    The second sample ends in a forward-filled tail, each time one time_epsilon after the time before it as the loaders pad.
    popsim holds the state over the tail, so every output there repeats the output at the last real time.
    """
    n_samples, n_steps = 2, 12
    sample_dim = "sample"
    env = TransportPredictorEnv(module=torax_module, domain_adaptation=None)
    # Batched as the study loaders hand them over, xarray objects with a leading sample dim
    initial = xr.Dataset(
        {
            "n_e_1e20": ((sample_dim, RADIAL_DIM), np.tile(NE0, (n_samples, 1))),
            "t_e_keV": ((sample_dim, RADIAL_DIM), np.tile(TE0, (n_samples, 1))),
            "energy_mhd_MJ": (sample_dim, np.full(n_samples, 0.15)),
            **{name: (sample_dim, np.full(n_samples, value)) for name, value in INPUT_SCALARS.items()},
        }
    )
    inputs_over_time = xr.Dataset(
        {name: ((sample_dim, "time"), np.full((n_samples, n_steps), value)) for name, value in INPUT_SCALARS.items()}
    )
    times = np.tile(np.arange(n_steps) * UNIFORM_TIMEBASE_DT, (n_samples, 1))
    n_real = n_steps // 2
    times[1, n_real:] = times[1, n_real - 1]
    times_repeated = jnp.asarray(times)
    times_padded = jax.vmap(pad_time_with_epsilon)(times_repeated)

    def rollout_sum(env, initial, inputs_over_time, times):
        def one_sample(initial_sample, inputs_sample, time_sample):
            env_input = ModuleEvalEnvInput(initial_state=initial_sample, inputs=inputs_sample, time=time_sample)
            output = env(env_input).ys["output"]
            sample_sum = jnp.sum(output.te) + jnp.sum(output.energy_mhd_MJ_pred)
            return sample_sum, output.te

        per_sample, te_rollouts = run_function_with_dim_removed(
            one_sample, (initial, inputs_over_time, times), sample_dim, in_axes=(0, 0, 0)
        )
        return jnp.sum(per_sample), te_rollouts

    grad_fn = eqx.filter_jit(eqx.filter_value_and_grad(rollout_sum, has_aux=True))
    (value, te_rollouts), grads = grad_fn(env, initial, inputs_over_time, times_padded)
    assert np.isfinite(float(value))
    te_rollouts = np.asarray(te_rollouts)
    # The sample without padding keeps evolving over the same steps
    assert not np.allclose(te_rollouts[0, -1], te_rollouts[0, n_real - 1])
    te_last_real_tiled = np.broadcast_to(te_rollouts[1, n_real - 1], (n_steps - n_real, N_RHO))
    np.testing.assert_array_equal(te_rollouts[1, n_real:], te_last_real_tiled)
    leaves = jax.tree_util.tree_leaves(eqx.filter(grads.module.nn_transport, eqx.is_inexact_array))
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves)
    assert any(bool(jnp.any(leaf != 0.0)) for leaf in leaves)
