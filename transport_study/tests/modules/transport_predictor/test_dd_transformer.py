"""Tests of the transport transformer

Covers the buffer semantics, the validity mask, and the change head of the module,
and the buffers under the study dataloaders:
the buffers of a training segment start as the measured steps before the segment, the profile buffer then its first step,
and those of a whole-shot validation sample as its first step repeated and masked.
"""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from popsim.ml.dataloading import DEFAULT_HISTORY_DIM, HISTORY_VALID_VAR
from transport_validation_datasets.machine.generic import UNIFORM_TIMEBASE_DT

from transport_study import EPISODE_DIM, RADIAL_DIM, TIME_COORD
from transport_study.modules.attention_block import history_buffer_len
from transport_study.modules.torax_common import TAU_REF_S
from transport_study.modules.transport_predictor.module import (
    N_TRANSPORT_NN_INPUTS,
    TRANSPORT_INPUT_VARS,
    Inputs,
    TransportPredictorEnv,
    energy_mhd_from_profiles,
)
from transport_study.modules.transport_predictor.trb import TransportPredictorTRB
from transport_study.tests.datasets.synthetic_store import write_synthetic_store
from transport_study.tests.modules.history_buffers import (
    measured_shot_series,
    plot_buffer_seed,
    seeded_buffers,
    steps_before,
)
from transport_study.tests.modules.transport_predictor.synthetic_plasma import (
    D_MODEL,
    HISTORY_LEN,
    N_HISTORY_STEPS,
    N_RHO,
    NE0,
    RHO,
    TE0,
    fresh_transformer,
    make_inputs,
    make_observations,
    with_random_head,
)
from transport_study.transport_transfer.transport_transfer_study import TransportStudy

OUTPUT_DIR = Path(__file__).parents[2] / "test_outputs" / "modules" / "transport_predictor" / "test_dd_transformer"
SEGMENT_LENGTH = 10
SEGMENT_STRIDE = 5
HISTORY_STRIDE = 2
BUFFER_NAMES = ("profiles", "feature_history", "history_valid")


def test_transformer_position_embedding_orders_history(transformer_module):
    """The transformer output must change when rows of the profile history buffer swap
    (position embedding breaks permutation invariance), and
    pos_embed has shape (history_len, d_model) with a small nonzero init,
    so the tokens of a steady plasma are still told apart by slot."""
    pos_embed = np.asarray(transformer_module.pos_embed)
    assert pos_embed.shape == (HISTORY_LEN, D_MODEL)
    assert np.any(pos_embed != 0.0)
    # Small init: breaks slot symmetry without drowning the profile tokens
    assert np.max(np.abs(pos_embed)) < 0.2

    inputs = make_inputs()
    obs = make_observations()
    seeded = TransportPredictorEnv(module=transformer_module, domain_adaptation=None).create_state(obs, obs)
    # Nonconstant history, then swap two rows that are NOT the newest one so
    # the current profile (and the features derived from it) stay identical
    profiles = seeded.profiles.at[0].mul(1.2).at[1].mul(0.8)
    permuted = profiles.at[0].set(profiles[1]).at[1].set(profiles[0])
    state = seeded.replace(profiles=profiles)
    state_perm = seeded.replace(profiles=permuted)

    next_state, output = transformer_module(state, inputs)
    next_state_perm, output_perm = transformer_module(state_perm, inputs)
    # The reported output (profile at time t) is order-independent by design
    np.testing.assert_array_equal(np.asarray(output.ne), np.asarray(output_perm.ne))
    # But the predicted step must see the history order.
    # A step is a small change of the profile, so the steps are compared, not the next profiles
    step = np.asarray(next_state.profiles[-1] - profiles[-1])
    step_perm = np.asarray(next_state_perm.profiles[-1] - permuted[-1])
    assert np.max(np.abs(step - step_perm)) > 1e-6 * np.max(np.abs(step))

    # Zeroing pos_embed restores permutation invariance, so the position
    # embedding is exactly what breaks it
    no_pos = eqx.tree_at(lambda m: m.pos_embed, transformer_module, jnp.zeros_like(transformer_module.pos_embed))
    next_no_pos, _ = no_pos(state, inputs)
    next_no_pos_perm, _ = no_pos(state_perm, inputs)
    np.testing.assert_allclose(
        np.asarray(next_no_pos.profiles[-1]),
        np.asarray(next_no_pos_perm.profiles[-1]),
        rtol=1e-6,
        atol=1e-8,
    )


def test_transformer_buffers_shift_by_one_step(transformer_module):
    """Every call drops the oldest row of each buffer and appends the current step

    The profile buffer gains the predicted next profile, the feature buffer the features of the current step,
    and the validity buffer a valid row. The rows carried over are unchanged whatever the current inputs.
    """
    obs = make_observations()
    state = TransportPredictorEnv(module=transformer_module, domain_adaptation=None).create_state(obs, obs)
    assert state.profiles.shape == (HISTORY_LEN, 2 * N_RHO)
    assert state.feature_history.shape == (HISTORY_LEN, N_TRANSPORT_NN_INPUTS)
    assert state.history_valid.shape == (HISTORY_LEN,)

    inputs_unheated = make_inputs(power_additional_MW=0.0)
    inputs_heated = make_inputs(power_additional_MW=6.0)
    next_unheated, _ = transformer_module(state, inputs_unheated)
    next_heated, _ = transformer_module(state, inputs_heated)
    for next_state, inputs in ((next_unheated, inputs_unheated), (next_heated, inputs_heated)):
        np.testing.assert_array_equal(np.asarray(next_state.profiles[:-1]), np.asarray(state.profiles[1:]))
        np.testing.assert_array_equal(np.asarray(next_state.feature_history[:-1]), np.asarray(state.feature_history[1:]))
        features_now, _ = transformer_module.step_features(state.profiles[-1, :N_RHO], state.profiles[-1, N_RHO:], inputs)
        np.testing.assert_array_equal(np.asarray(next_state.feature_history[-1]), np.asarray(features_now))
        assert np.all(np.asarray(next_state.history_valid))
    # Only the newest rows respond to the changed inputs
    assert not np.allclose(np.asarray(next_unheated.profiles[-1]), np.asarray(next_heated.profiles[-1]))
    assert not np.allclose(np.asarray(next_unheated.feature_history[-1]), np.asarray(next_heated.feature_history[-1]))

    # The next call reads its Output from the newest buffered profile
    _, output = transformer_module(next_unheated, make_inputs())
    np.testing.assert_array_equal(np.asarray(output.ne), np.asarray(next_unheated.profiles[-1, :N_RHO]))
    np.testing.assert_array_equal(np.asarray(output.te), np.asarray(next_unheated.profiles[-1, N_RHO:]))


def test_rows_before_shot_start_masked_until_rollout_replaces_them():
    """A sample at the start of a shot holds one valid row, its first step, and every step of the rollout adds one

    The rows before the shot start are copies of its first step that the attention never reads:
    other values there change no prediction, while other values in a row of the rollout do.
    """
    fresh_module = fresh_transformer(history_stride=HISTORY_STRIDE)
    module = with_random_head(fresh_module)
    buffer_len = history_buffer_len(HISTORY_LEN, HISTORY_STRIDE)
    no_step_valid = np.zeros(N_HISTORY_STEPS, dtype=bool)
    obs = make_observations(**{HISTORY_VALID_VAR: (DEFAULT_HISTORY_DIM, no_step_valid)})
    state = TransportPredictorEnv(module=module, domain_adaptation=None).create_state(obs, obs)
    inputs = make_inputs()
    assert state.profiles.shape == (buffer_len, 2 * N_RHO)

    for num_steps_taken in range(buffer_len + 1):
        mask_valid = np.asarray(state.history_valid)
        num_rows_valid = min(num_steps_taken + 1, buffer_len)
        # The valid rows are the most recent ones
        np.testing.assert_array_equal(mask_valid, np.arange(buffer_len) >= buffer_len - num_rows_valid)

        mask_masked = jnp.asarray(~mask_valid)
        # A feature row is one step behind the profile row of its step
        mask_masked_features = jnp.concatenate([jnp.array([True]), mask_masked[:-1]])
        profiles_changed = jnp.where(mask_masked[:, jnp.newaxis], 2.0 * state.profiles + 0.5, state.profiles)
        features_changed = jnp.where(mask_masked_features[:, jnp.newaxis], state.feature_history + 3.0, state.feature_history)
        state_changed = state.replace(profiles=profiles_changed, feature_history=features_changed)
        state_next, _ = module(state, inputs)
        state_next_changed, _ = module(state_changed, inputs)
        np.testing.assert_array_equal(np.asarray(state_next_changed.profiles[-1]), np.asarray(state_next.profiles[-1]))
        state = state_next

    # Every row now holds a step of the rollout, and the oldest one is a token the attention reads
    assert np.all(np.asarray(state.history_valid))
    profiles_changed = state.profiles.at[0].mul(2.0)
    state_next, _ = module(state, inputs)
    state_next_changed, _ = module(state.replace(profiles=profiles_changed), inputs)
    assert np.any(np.asarray(state_next_changed.profiles[-1]) != np.asarray(state_next.profiles[-1]))


def test_gradients_finite_at_shot_start():
    """Every array of the model has a finite gradient where the attention reads the current step alone"""
    fresh_module = fresh_transformer(multiobjective=True, history_stride=HISTORY_STRIDE)
    module = with_random_head(fresh_module)
    no_step_valid = np.zeros(N_HISTORY_STEPS, dtype=bool)
    obs = make_observations(**{HISTORY_VALID_VAR: (DEFAULT_HISTORY_DIM, no_step_valid)})
    state = TransportPredictorEnv(module=module, domain_adaptation=None).create_state(obs, obs)
    inputs = make_inputs()

    def summed_outputs(module_differentiated):
        state_out, output = module_differentiated(state, inputs)
        return jnp.sum(state_out.profiles[-1]) + output.energy_mhd_MJ_pred + output.power_ohm_MW_pred

    grads = eqx.filter_grad(summed_outputs)(module)
    for grad_leaf in jax.tree_util.tree_leaves(grads):
        assert np.all(np.isfinite(np.asarray(grad_leaf)))
    assert np.any(np.asarray(grads.block.attention.value_proj.weight) != 0)


def test_transformer_multiobjective_heads_leave_the_profiles_alone(transformer_module):
    """The two multiobjective head rows come after the profile changes and the two time scales.

    A multiobjective twin sharing every plain weight, its extra head rows zeroed,
    steps to the same next profile, reports the profile-implied stored energy and zero ohmic power.
    The plain transformer reports neither.
    """
    multiobjective_module = fresh_transformer(multiobjective=True)
    plain_arrays, _ = eqx.partition(transformer_module, eqx.is_array)
    multiobjective_arrays, multiobjective_static = eqx.partition(multiobjective_module, eqx.is_array)
    plain_leaves = jax.tree_util.tree_leaves(plain_arrays)
    multiobjective_leaves, multiobjective_treedef = jax.tree_util.tree_flatten(multiobjective_arrays)
    twin_leaves = []
    for plain_leaf, multiobjective_leaf in zip(plain_leaves, multiobjective_leaves, strict=True):
        n_extra_rows = multiobjective_leaf.shape[0] - plain_leaf.shape[0]
        extra_rows = jnp.zeros((n_extra_rows, *plain_leaf.shape[1:]), dtype=plain_leaf.dtype)
        twin_leaves.append(jnp.concatenate([plain_leaf, extra_rows]))
    twin_arrays = jax.tree_util.tree_unflatten(multiobjective_treedef, twin_leaves)
    twin = eqx.combine(twin_arrays, multiobjective_static)

    obs = make_observations()
    inputs = make_inputs()
    state = TransportPredictorEnv(module=transformer_module, domain_adaptation=None).create_state(obs, obs)
    next_plain, output_plain = transformer_module(state, inputs)
    next_twin, output_twin = twin(state, inputs)

    np.testing.assert_array_equal(np.asarray(next_twin.profiles), np.asarray(next_plain.profiles))
    energy_mhd_MJ_profiles = energy_mhd_from_profiles(state.profiles[-1, :N_RHO], state.profiles[-1, N_RHO:], RHO, inputs.volume_approx)
    assert float(output_twin.energy_mhd_MJ_pred) == pytest.approx(float(energy_mhd_MJ_profiles))
    assert float(output_twin.power_ohm_MW_pred) == 0.0
    assert np.isnan(float(output_plain.energy_mhd_MJ_pred))
    assert np.isnan(float(output_plain.power_ohm_MW_pred))

    # Freshly initialized, the zero head reports the profile-implied stored energy and zero ohmic power
    _, output_multiobjective = multiobjective_module(state, inputs)
    assert float(output_multiobjective.energy_mhd_MJ_pred) == pytest.approx(float(energy_mhd_MJ_profiles))
    assert float(output_multiobjective.power_ohm_MW_pred) == 0.0


def test_transformer_starts_at_persistence_and_steps_by_its_time_scales():
    """A fresh transformer's zero head leaves the profile unchanged, at both time scales TAU_REF_S.

    A head outputting a change c at every point and log multipliers m_ne, m_te of TAU_REF_S
    moves each point by UNIFORM_TIMEBASE_DT / (TAU_REF_S exp(m)) x c in its channel.
    """
    module = fresh_transformer()
    # Every seeded point above MIN_PROFILE, where the leaky floor is the identity
    obs = make_observations(n_e_1e20=(RADIAL_DIM, NE0 + 0.1), t_e_keV=(RADIAL_DIM, TE0 + 0.1))
    state = TransportPredictorEnv(module=module, domain_adaptation=None).create_state(obs, obs)
    next_state, output = module(state, make_inputs())
    np.testing.assert_array_equal(np.asarray(next_state.profiles[-1]), np.asarray(state.profiles[-1]))
    assert float(output.debug_info["tau_ne_s"]) == pytest.approx(TAU_REF_S)
    assert float(output.debug_info["tau_te_s"]) == pytest.approx(TAU_REF_S)

    change, log_tau_ne, log_tau_te = 2.0, 0.5, -0.5
    change_points = jnp.full(2 * N_RHO, change)
    log_taus = jnp.array([log_tau_ne, log_tau_te])
    bias = jnp.concatenate([change_points, log_taus])
    stepping = eqx.tree_at(lambda m: m.head.layers[-1].bias, module, bias)
    next_stepped, _ = stepping(state, make_inputs())
    ne_step = UNIFORM_TIMEBASE_DT / (TAU_REF_S * np.exp(log_tau_ne)) * change
    te_step = UNIFORM_TIMEBASE_DT / (TAU_REF_S * np.exp(log_tau_te)) * change
    ne_now = np.asarray(state.profiles[-1, :N_RHO])
    te_now = np.asarray(state.profiles[-1, N_RHO:])
    np.testing.assert_allclose(np.asarray(next_stepped.profiles[-1, :N_RHO]), ne_now + ne_step, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(next_stepped.profiles[-1, N_RHO:]), te_now + te_step, rtol=1e-12)


def test_buffers_start_as_measured_steps_before_segment(tmp_path, make_synthetic_study):
    # Stores whose profiles grow in time, so the measured past of a segment differs from its first step repeated
    store_paths = {device: tmp_path / "stores" / f"{device}.zarr" for device in ("cmod", "mast")}
    for store_path in store_paths.values():
        write_synthetic_store(store_path, internal=False, time_growth=0.5)
    study = make_synthetic_study(
        TransportStudy,
        store_paths,
        "dd-transformer",
        "addition",
        segment_length=SEGMENT_LENGTH,
        segment_overlap=SEGMENT_LENGTH - SEGMENT_STRIDE,
    )
    case = next(case for case in study.cases if case.model_type == "dd-transformer" and not case.multiobjective)
    train_config = study.make_train_config(case)
    _, train_dl, val_dl, _ = TransportPredictorTRB.get_dataloaders(train_config.dataloader_config)
    # A buffer over a stride, shorter than the first segment starts of a synthetic shot
    model_init_config = {**train_config.model_init_config, "history_len": HISTORY_LEN, "history_stride": HISTORY_STRIDE}
    env = TransportPredictorTRB.model_init(train_dl, model_init_config)
    buffer_len = history_buffer_len(HISTORY_LEN, HISTORY_STRIDE)

    buffers_train = seeded_buffers(env, train_dl, BUFFER_NAMES)
    sample_shots = train_dl.ds[EPISODE_DIM].values
    sample_starts = train_dl.ds["input_batch"].values * SEGMENT_STRIDE
    # Profiles sit on (sample, time, rho)
    sample_ne = train_dl.ds["n_e_1e20"].values
    sample_te = train_dl.ds["t_e_keV"].values
    sample_profiles = np.concatenate([sample_ne, sample_te], axis=2)
    sample_time = train_dl.ds[TIME_COORD].values
    n_rho = sample_ne.shape[2]

    num_mid_shot_samples = 0
    plotted_start = -1
    for shot in np.unique(sample_shots):
        (shot_sample_idxs,) = np.nonzero(sample_shots == shot)
        profiles = measured_shot_series(sample_profiles, sample_starts, shot_sample_idxs, SEGMENT_LENGTH)
        time_s = measured_shot_series(sample_time, sample_starts, shot_sample_idxs, SEGMENT_LENGTH)
        # Features of every step of the shot, from its measured inputs and the stored energy its measured profile implies
        input_series = {}
        for input_var in (*TRANSPORT_INPUT_VARS, "ds_source_idx"):
            input_series[input_var] = measured_shot_series(train_dl.ds[input_var].values, sample_starts, shot_sample_idxs, SEGMENT_LENGTH)
        inputs_shot = Inputs(**input_series)
        features_shot, _ = jax.vmap(env.module.step_features)(
            jnp.asarray(profiles[:, :n_rho]), jnp.asarray(profiles[:, n_rho:]), inputs_shot
        )
        features_shot = np.asarray(features_shot)
        for sample_idx in shot_sample_idxs:
            start = int(sample_starts[sample_idx])
            # The last profile row is the current step, the first step of the segment
            buffer_steps = steps_before(start + 1, buffer_len)
            profiles_seeded = buffers_train["profiles"][sample_idx]
            np.testing.assert_allclose(profiles_seeded, profiles[buffer_steps], rtol=1e-12)
            # A row is valid when its step is a step of the shot
            steps_unclipped = np.arange(start + 1 - buffer_len, start + 1)
            np.testing.assert_array_equal(buffers_train["history_valid"][sample_idx], steps_unclipped >= 0)
            # The feature rows hold the steps before the current one
            feature_steps = steps_before(start, buffer_len)
            np.testing.assert_allclose(buffers_train["feature_history"][sample_idx], features_shot[feature_steps], rtol=1e-12)
            if start >= buffer_len:
                num_mid_shot_samples += 1
                # The measured past differs from the first step of the segment repeated
                ne_axis_buffer = profiles_seeded[:, 0]
                te_axis_buffer = profiles_seeded[:, n_rho]
                assert np.ptp(ne_axis_buffer) > 0
                assert np.ptp(te_axis_buffer) > 0
                # The stored energy slots of the features follow the growing profiles
                assert np.ptp(buffers_train["feature_history"][sample_idx], axis=0).max() > 0
                if start > plotted_start:
                    plotted_start = start
                    traces = [
                        ("n_e on axis [1e20 m^-3]", profiles[:, 0], buffer_steps, ne_axis_buffer),
                        ("T_e on axis [keV]", profiles[:, n_rho], buffer_steps, te_axis_buffer),
                    ]
                    title = "History buffer of the transport transformer at a mid-shot segment start"
                    output_path = OUTPUT_DIR / "test_buffers_start_as_measured_steps_before_segment" / "buffer_seed.png"
                    plot_buffer_seed(time_s, start, SEGMENT_LENGTH, traces, title, output_path)
    assert num_mid_shot_samples > 0

    # A validation sample is a whole shot, its buffers are the first step of the shot repeated, valid in the current row alone
    buffers_val = seeded_buffers(env, val_dl, BUFFER_NAMES)
    first_ne = val_dl.ds["n_e_1e20"].values[:, :1]
    first_te = val_dl.ds["t_e_keV"].values[:, :1]
    first_steps = np.concatenate([first_ne, first_te], axis=2)
    first_steps_repeated = np.repeat(first_steps, buffer_len, axis=1)
    np.testing.assert_allclose(buffers_val["profiles"], first_steps_repeated, rtol=1e-12)
    mask_current_row = np.arange(buffer_len) == buffer_len - 1
    num_val_samples = buffers_val["history_valid"].shape[0]
    np.testing.assert_array_equal(buffers_val["history_valid"], np.tile(mask_current_row, (num_val_samples, 1)))
    first_features_repeated = np.repeat(buffers_val["feature_history"][:, :1], buffer_len, axis=1)
    np.testing.assert_array_equal(buffers_val["feature_history"], first_features_repeated)
