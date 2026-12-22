"""Tests of the pieces every transport predictor shares

Covers TransportPredictorEnv state seeding and trainable selections over every model,
the profile floor, and the feature matrix the input normalizer is fitted on.
Study-level wiring lives in tests/transport_transfer/.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from popsim.ml.dataloading import DEFAULT_HISTORY_DIM
from popsim.simulate import StepperType
from transport_validation_datasets.machine.generic import UNIFORM_TIMEBASE_DT

from transport_study import RADIAL_DIM
from transport_study.modules import plasma_parameters
from transport_study.modules.normalization import (
    CoralFeatureNormalizer,
    ShiftScaleFeatureNormalizer,
    feature_fit_arrays,
)
from transport_study.modules.power_balance.module import (
    FREEZABLE_SUBMODULES,
    PowerBalance,
)
from transport_study.modules.torax_common import TAU_REF_S
from transport_study.modules.transport_predictor.dd_transformer import (
    TransportPredictorTransformer,
)
from transport_study.modules.transport_predictor.module import (
    LOG_TAU_MULTIPLIER_LIMIT,
    MIN_PROFILE,
    MIN_W_MJ,
    N_TRANSPORT_NN_INPUTS,
    NE_HISTORY_VAR,
    PROFILE_LEAK_SLOPE,
    TE_HISTORY_VAR,
    TRANSPORT_NN_INPUT_NAMES,
    Inputs,
    TransportPredictor,
    TransportPredictorEnv,
    energy_mhd_from_profiles,
    make_transport_nn_input_normalizer,
    transport_nn_input_matrix,
)
from transport_study.modules.transport_predictor.sciml_torax import (
    NE_SEED_FLOOR_20,
    TE_SEED_FLOOR_KEV,
    TransportPredictorSciMLTorax,
)
from transport_study.orchestration.organize_data import add_volumetric_elongation
from transport_study.signals import convert_to_working_units
from transport_study.tests.modules.transport_predictor.synthetic_plasma import (
    HISTORY_LEN,
    INPUT_SCALARS,
    N_HISTORY_STEPS,
    NE0,
    RHO,
    TE0,
    make_observations,
    scalar,
)
from transport_study.tests.sample_data import SAMPLE_DIR, requires_sample_data


def _leaf_in_selection(selection, leaf) -> bool:
    """Whether an exact array object appears among the selection's leaves."""
    return any(sel_leaf is leaf for sel_leaf in jax.tree_util.tree_leaves(selection))


def _normalizer_leaves(module) -> list:
    return jax.tree_util.tree_leaves(eqx.filter(module.normalizer, eqx.is_array))


def test_env_create_state_per_model_type(transformer_module, sciml_module, torax_module):
    """TransportPredictorEnv.create_state seeds the right state per module, under the stepper of the module:
    transformer gets a (history_len, 2 n_rho) buffer of the measured profiles of the last steps before the sample, then its t0 profiles,
    sciml-taue-shape gets PowerBalance.State with the measured energy_mhd_MJ,
    and torax gets a TORAX state seeded from the floored profiles with the edge faces pinned to the NN boundary conditions,
    T_i equal to T_e, and psi from the current-profile formula."""
    # A history that differs from step to step, so the rows the transformer keeps and their order are pinned
    history_scales = np.linspace(0.5, 0.9, N_HISTORY_STEPS)[:, np.newaxis]
    ne_history = history_scales * NE0
    te_history = history_scales**2 * TE0
    history_dims = (DEFAULT_HISTORY_DIM, RADIAL_DIM)
    obs = make_observations(**{NE_HISTORY_VAR: (history_dims, ne_history), TE_HISTORY_VAR: (history_dims, te_history)})

    # Transformer: the raw measured profiles of the last history_len - 1 steps before the sample, then the t0 row
    env_tf = TransportPredictorEnv(module=transformer_module, domain_adaptation=None)
    state_tf = env_tf.create_state(obs, obs)
    assert env_tf.stepper == StepperType.SIMPLE_EULER
    assert isinstance(state_tf, TransportPredictorTransformer.State)
    rows_measured = np.concatenate([ne_history, te_history], axis=1)
    row_now = np.concatenate([NE0, TE0])
    profiles_expected = np.concatenate([rows_measured[-(HISTORY_LEN - 1) :], row_now[np.newaxis, :]])
    np.testing.assert_array_equal(np.asarray(state_tf.profiles), profiles_expected)

    # Sciml: PowerBalance.State seeded with the measured stored energy
    env_sciml = TransportPredictorEnv(module=sciml_module, domain_adaptation=None)
    state_sciml = env_sciml.create_state(obs, obs)
    assert env_sciml.stepper == StepperType.SIMPLE_EULER
    assert isinstance(state_sciml, PowerBalance.State)
    assert float(state_sciml.energy_mhd_MJ) == pytest.approx(0.15)

    # Torax: a TORAX state on the cell grid, the edge faces pinned to the NN Dirichlet
    # boundary conditions computed from the floored seeds
    env_torax = TransportPredictorEnv(module=torax_module, domain_adaptation=None)
    state_torax = env_torax.create_state(obs, obs)
    assert env_torax.stepper == StepperType.DISCRETE
    assert isinstance(state_torax, TransportPredictorSciMLTorax.State)
    kinetic = state_torax.sim_state.core_profiles.kinetic
    ne_seeded = np.asarray(kinetic.n_e.cell_plus_boundaries()) / 1e20
    te_seeded = np.asarray(kinetic.T_e.cell_plus_boundaries())
    ti_seeded = np.asarray(kinetic.T_i.cell_plus_boundaries())

    # The exact-zero measured edge points really hit the floors before the seed
    assert np.all(TE0[-3:] == 0.0)
    inputs0 = TransportPredictorEnv.create_inputs(obs)
    ne_floored = jnp.maximum(jnp.asarray(NE0), NE_SEED_FLOOR_20)
    te_floored = jnp.maximum(jnp.asarray(TE0), TE_SEED_FLOOR_KEV)
    wtot0 = energy_mhd_from_profiles(ne_floored, te_floored, jnp.asarray(RHO), inputs0.volume_m3)
    coeffs = torax_module.nn_coefficients(inputs0, wtot0)
    np.testing.assert_allclose(te_seeded[-1], scalar(coeffs["T_e_right_bc"]), rtol=1e-6)
    np.testing.assert_allclose(ne_seeded[-1], scalar(coeffs["n_e_right_bc"]), rtol=1e-6)
    np.testing.assert_array_equal(ti_seeded, te_seeded)
    assert np.all(np.isfinite(np.asarray(state_torax.sim_state.core_profiles.poloidal_flux.psi.value)))
    assert np.all(te_seeded > 0.0)
    assert np.all(ne_seeded > 0.0)
    # The stored energy and ohmic power of the seeded state ride along for the first output
    assert float(state_torax.energy_thermal_MJ) == pytest.approx(float(state_torax.post_processed_initial.W_thermal_total) / 1e6)
    assert float(state_torax.power_ohm_MW) == pytest.approx(float(state_torax.post_processed_initial.P_ohmic_e) / 1e6)


def test_env_get_trainable_selections(transformer_module, sciml_module, torax_module):
    """get_trainable never includes normalizer statistics.

    For transfer it returns only last-layer leaves (transformer head, the three torax MLPs, sciml-taue-shape taue/profile last layers).
    For sciml-taue-shape with freeze_submodules only the p_oh / p_rad predictors drop out,
    the tau_E network and the profile predictor still train.
    For the transformer at da=none the selection is every float array of the model but the normalizer statistics.
    """
    # Transformer, da=none: every float array but the normalizer statistics
    sel_tf = TransportPredictorEnv(module=transformer_module, domain_adaptation=None).get_trainable()
    selection_ids = {id(leaf) for leaf in jax.tree_util.tree_leaves(sel_tf)}
    float_arrays = eqx.filter(transformer_module, eqx.is_inexact_array)
    float_array_ids = {id(leaf) for leaf in jax.tree_util.tree_leaves(float_arrays)}
    normalizer_ids = {id(leaf) for leaf in _normalizer_leaves(transformer_module)}
    assert len(normalizer_ids) > 0
    assert selection_ids == float_array_ids - normalizer_ids

    # Transformer, transfer: only the head's last layer
    sel_tf_transfer = TransportPredictorEnv(module=transformer_module, domain_adaptation="transfer").get_trainable()
    head_last = transformer_module.head.layers[-1]
    assert len(sel_tf_transfer) == 2
    assert sel_tf_transfer[0] is head_last.weight
    assert sel_tf_transfer[1] is head_last.bias
    for leaf in _normalizer_leaves(transformer_module):
        assert not _leaf_in_selection(sel_tf_transfer, leaf)

    # Torax, transfer: last layers of the three MLPs, nothing else
    sel_tx_transfer = TransportPredictorEnv(module=torax_module, domain_adaptation="transfer").get_trainable()
    expected = []
    for nn in (torax_module.nn_transport, torax_module.nn_sources, torax_module.nn_edge):
        expected += [nn.layers[-1].weight, nn.layers[-1].bias]
    assert len(sel_tx_transfer) == len(expected)
    for got, want in zip(sel_tx_transfer, expected, strict=True):
        assert got is want
    for leaf in _normalizer_leaves(torax_module):
        assert not _leaf_in_selection(sel_tx_transfer, leaf)

    # Torax, da=none: exactly the three MLPs, normalizer excluded
    sel_tx = TransportPredictorEnv(module=torax_module, domain_adaptation=None).get_trainable()
    assert sorted(sel_tx.keys()) == ["nn_edge", "nn_sources", "nn_transport"]
    for leaf in _normalizer_leaves(torax_module):
        assert not _leaf_in_selection(sel_tx, leaf)

    # Sciml, da=none: both submodule subtrees present, frozen ones keep the tau_E network but drop p_oh / p_rad
    sel_sciml = TransportPredictorEnv(module=sciml_module, domain_adaptation=None).get_trainable()
    assert sorted(sel_sciml.keys()) == ["power_balance", "profile_predictor"]
    assert sorted(sel_sciml["power_balance"].keys()) == ["normalizer", "p_oh_predictor", "p_rad_predictor", "taue_predictor"]
    sel_sciml_frozen = TransportPredictorEnv(
        module=sciml_module,
        domain_adaptation=None,
        freeze_submodules=list(FREEZABLE_SUBMODULES),
    ).get_trainable()
    assert sorted(sel_sciml_frozen.keys()) == ["power_balance", "profile_predictor"]
    assert sorted(sel_sciml_frozen["power_balance"].keys()) == ["normalizer", "taue_predictor"]

    # Sciml, transfer: taue / p_oh / p_rad / profile last layers only
    sel_sciml_transfer = TransportPredictorEnv(module=sciml_module, domain_adaptation="transfer").get_trainable()
    pb = sciml_module.power_balance
    expected_sciml = [
        pb.taue_predictor.nn.layers[-1].weight,
        pb.taue_predictor.nn.layers[-1].bias,
        pb.p_oh_predictor.nn.layers[-1].weight,
        pb.p_oh_predictor.nn.layers[-1].bias,
        pb.p_rad_predictor.nn.layers[-1].weight,
        pb.p_rad_predictor.nn.layers[-1].bias,
        sciml_module.profile_predictor.nn.layers[-1].weight,
        sciml_module.profile_predictor.nn.layers[-1].bias,
    ]
    assert len(sel_sciml_transfer) == len(expected_sciml)
    for want in expected_sciml:
        assert _leaf_in_selection(sel_sciml_transfer, want)
    for leaf in _normalizer_leaves(sciml_module.profile_predictor):
        assert not _leaf_in_selection(sel_sciml_transfer, leaf)
        assert not _leaf_in_selection(sel_sciml, leaf)

    # Sciml, transfer with frozen p_oh / p_rad: the taue and profile last layers only
    sel_sciml_transfer_frozen = TransportPredictorEnv(
        module=sciml_module,
        domain_adaptation="transfer",
        freeze_submodules=list(FREEZABLE_SUBMODULES),
    ).get_trainable()
    expected_sciml_frozen = [
        pb.taue_predictor.nn.layers[-1].weight,
        pb.taue_predictor.nn.layers[-1].bias,
        sciml_module.profile_predictor.nn.layers[-1].weight,
        sciml_module.profile_predictor.nn.layers[-1].bias,
    ]
    assert len(sel_sciml_transfer_frozen) == len(expected_sciml_frozen)
    for want in expected_sciml_frozen:
        assert _leaf_in_selection(sel_sciml_transfer_frozen, want)


def test_positive_profiles_leak_below_the_floor():
    """Identity at and above MIN_PROFILE, slope PROFILE_LEAK_SLOPE below it.

    A point under the floor keeps its gradient, where the hard clip it replaced gave it none.
    """
    profile = jnp.array([-1.0, 0.0, 0.5 * MIN_PROFILE, MIN_PROFILE, 0.3, 4.0])
    ne_floored, te_floored, _ = TransportPredictor.positive_profiles(profile, profile)
    np.testing.assert_array_equal(np.asarray(ne_floored[3:]), np.asarray(profile[3:]))
    np.testing.assert_array_equal(np.asarray(te_floored), np.asarray(ne_floored))
    assert np.all(np.asarray(ne_floored[1:3]) > 0.0)

    def floored_sum(values):
        floored, _, _ = TransportPredictor.positive_profiles(values, values)
        return jnp.sum(floored)

    gradient = jax.grad(floored_sum)(profile)
    np.testing.assert_allclose(np.asarray(gradient), [PROFILE_LEAK_SLOPE] * 3 + [1.0] * 3)


def test_runaway_time_scale_output_keeps_profiles_moving(transformer_module):
    """Time scale outputs far past their limits still move both profiles and leave the change outputs a gradient"""
    n_rho = len(RHO)
    profile = jnp.asarray(NE0 + 0.1)
    profile_changes = jnp.full(2 * n_rho, 0.5)
    tau_longest_s = TAU_REF_S * np.exp(LOG_TAU_MULTIPLIER_LIMIT)

    def advanced_profile_sum(changes, log_tau_multipliers):
        change_outputs = jnp.concatenate([changes, log_tau_multipliers])
        ne_next, te_next, _ = transformer_module.advanced_profiles(profile, profile, change_outputs)
        return jnp.sum(ne_next) + jnp.sum(te_next)

    # ne at the longest time scale and te at the shortest, one step of the data, then the other way round
    for runaway_outputs, tau_limits_s in (
        ((1e3, -1e3), (tau_longest_s, UNIFORM_TIMEBASE_DT)),
        ((-1e3, 1e3), (UNIFORM_TIMEBASE_DT, tau_longest_s)),
    ):
        log_tau_multipliers = jnp.asarray(runaway_outputs)
        change_gradient = jax.grad(advanced_profile_sum)(profile_changes, log_tau_multipliers)
        change_gradient_host = np.asarray(change_gradient)
        np.testing.assert_allclose(change_gradient_host[:n_rho], UNIFORM_TIMEBASE_DT / tau_limits_s[0], rtol=1e-12)
        np.testing.assert_allclose(change_gradient_host[n_rho:], UNIFORM_TIMEBASE_DT / tau_limits_s[1], rtol=1e-12)


def test_collisionality_of_stored_energy_at_equal_temperatures():
    """Collisionality of a stored energy is nu_star at T = W / (3 n V), half of the single-fluid estimate"""
    inputs = Inputs(**INPUT_SCALARS)
    energy_mhd_MJ = 0.15
    temperature_keV = plasma_parameters.stored_energy_temperature_keV(energy_mhd_MJ, inputs.n_e_line_average_1e20, inputs.volume_m3)
    nu_star_expected = plasma_parameters.nu_star(
        temperature_keV, inputs.n_e_line_average_1e20, inputs.q_star, inputs.geometric_axis_r, inputs.minor_radius
    )
    transport_features = np.asarray(inputs.transport_nn_inputs(energy_mhd_MJ))
    log_nu_star = transport_features[TRANSPORT_NN_INPUT_NAMES.index("log_nu_star")]
    te_approx_keV = inputs.te_approx_from_energy_mhd(energy_mhd_MJ)
    # nu* falls as T^-2, so a halving left out or applied twice is a factor of 4
    np.testing.assert_allclose(np.exp(log_nu_star), nu_star_expected, rtol=1e-5)
    np.testing.assert_allclose(te_approx_keV, 2.0 * temperature_keV, rtol=1e-6)


@requires_sample_data
def test_normalizer_fit_features():
    """make_transport_nn_input_normalizer builds an (N, N_TRANSPORT_NN_INPUTS) feature matrix
    whose columns match Inputs.transport_nn_inputs evaluated with the
    measured energy_mhd_MJ, drops rows with NaN device index,
    and aligns the populated device to the few-shot target under physics-coral."""
    assert TRANSPORT_NN_INPUT_NAMES[-1] == "paux_norm"

    ds_sample = xr.open_dataset(SAMPLE_DIR / "cmod-low1.nc").isel(shot=slice(0, 40), time_idx=slice(0, 600, 3))
    ds_working = convert_to_working_units(ds_sample)
    ds = add_volumetric_elongation(ds_working)
    source_idx_per_shot = np.zeros(ds.sizes["shot"])
    source_idx_per_shot[30:35] = 1.0  # the target, too few shots for a CORAL source but enough as the reference
    source_idx_per_shot[35:] = np.nan  # unattributed shots (NaN-padded concat)
    ds["ds_source_idx"] = ("shot", source_idx_per_shot)
    n_devices = 3  # device 2 is registered but absent from the fit data

    matrix = transport_nn_input_matrix(ds)
    n_times = ds.sizes["time_idx"]
    assert matrix.shape == (ds.sizes["shot"] * n_times, N_TRANSPORT_NN_INPUTS)

    # Columns match Inputs.transport_nn_inputs evaluated with the MEASURED
    # stored energy, checked on one complete flattened row
    reference = ds["ip_MA"]

    def flat(var: str) -> np.ndarray:
        return np.asarray(ds[var].broadcast_like(reference).values, dtype=float).ravel()

    source_vars = (
        "ip_MA",
        "b_geo",
        "n_e_line_average_1e20",
        "geometric_axis_r",
        "minor_radius",
        "elongation_volumetric",
        "triangularity_upper",
        "triangularity_lower",
        "power_additional_MW",
    )
    columns = {var: flat(var) for var in (*source_vars, "energy_mhd_MJ")}
    stacked = np.column_stack(list(columns.values()))
    row = int(np.argmax(~np.isnan(stacked).any(axis=1)))
    assert not np.isnan(stacked[row]).any()
    scalar_inputs = Inputs(**{var: columns[var][row] for var in source_vars}, ds_source_idx=0.0)
    np.testing.assert_allclose(
        np.asarray(scalar_inputs.transport_nn_inputs(columns["energy_mhd_MJ"][row])),
        matrix[row],
        rtol=1e-6,
    )
    # The aux power slot is the dimensionless TAU_REF_S * P_aux / Wtot scale,
    # log1p compressed so a near-zero stored energy cannot send it out of
    # distribution (P_aux = 0 still maps to exactly 0)
    expected_paux_norm = np.log1p(TAU_REF_S * columns["power_additional_MW"] / np.maximum(columns["energy_mhd_MJ"], MIN_W_MJ))
    np.testing.assert_allclose(matrix[:, -1], expected_paux_norm, rtol=1e-6, equal_nan=True)

    # Rows with a NaN device index are dropped before fitting
    features, source_idx, _shot_idx = feature_fit_arrays(ds, matrix)
    n_attributed_shots = int(np.sum(~np.isnan(source_idx_per_shot)))
    assert features.shape == (n_attributed_shots * n_times, N_TRANSPORT_NN_INPUTS)
    assert not np.isnan(source_idx).any()
    assert set(np.unique(source_idx)) == {0, 1}

    # physics-coral aligns to the target, device 1 (its few shots are enough for the reference).
    # The well-populated device gets fitted stats, the target and the absent device keep identity rows
    normalizer = make_transport_nn_input_normalizer("physics-coral", ds, n_devices, target_idx=1)
    assert isinstance(normalizer, CoralFeatureNormalizer)
    eye = np.eye(N_TRANSPORT_NN_INPUTS)
    assert not np.allclose(np.asarray(normalizer.transforms[0]), eye)
    complete = ~np.isnan(features).any(axis=1)
    device0 = complete & (source_idx == 0)
    np.testing.assert_allclose(np.asarray(normalizer.means[0]), features[device0].mean(axis=0), rtol=1e-6)
    for identity_device in (1, 2):
        np.testing.assert_array_equal(np.asarray(normalizer.transforms[identity_device]), eye)
        np.testing.assert_array_equal(np.asarray(normalizer.means[identity_device]), 0.0)

    # physics-zscore: fitted for present devices, identity for the absent one
    zscore = make_transport_nn_input_normalizer("physics-zscore", ds, n_devices, target_idx=1)
    assert isinstance(zscore, ShiftScaleFeatureNormalizer)
    assert not np.allclose(np.asarray(zscore.offsets[0]), 0.0)
    np.testing.assert_array_equal(np.asarray(zscore.offsets[2]), 0.0)
    np.testing.assert_array_equal(np.asarray(zscore.scales[2]), 1.0)

    # physics keeps identity buffers, and fit_ds None yields identity stats
    # with the checkpoint's pytree structure
    for identity_normalizer in (
        make_transport_nn_input_normalizer("physics", ds, n_devices, target_idx=1),
        make_transport_nn_input_normalizer("physics-coral", None, n_devices, target_idx=1),
    ):
        assert isinstance(identity_normalizer, CoralFeatureNormalizer)
        np.testing.assert_array_equal(
            np.asarray(identity_normalizer.transforms),
            np.tile(eye, (n_devices, 1, 1)),
        )
    assert isinstance(make_transport_nn_input_normalizer("physics-zscore", None, n_devices, target_idx=1), ShiftScaleFeatureNormalizer)
