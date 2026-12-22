"""Tests of the power balance transformer

Covers the validity mask and the strided buffers of the module,
and the buffers under the study dataloaders:
the buffers of a training segment start as the measured steps before the segment,
and those of a whole-shot validation sample as its first step repeated and masked.
"""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from transport_study import EPISODE_DIM, TIME_COORD
from transport_study.modules.attention_block import history_buffer_len
from transport_study.modules.normalization import (
    FEATURE_SET_SLOTS,
    MIN_WTOT_MJ,
    NORM_INPUT_VARS,
    InputNormalizer,
)
from transport_study.modules.power_balance.module import PowerBalanceEnv
from transport_study.modules.power_balance.trb import PowerBalanceTRB
from transport_study.power_balance_transfer.power_balance_study import PowerBalanceStudy
from transport_study.tests.datasets.synthetic_store import write_synthetic_store
from transport_study.tests.modules.history_buffers import (
    measured_shot_series,
    plot_buffer_seed,
    seeded_buffers,
    steps_before,
)
from transport_study.tests.modules.power_balance.small_models import (
    N_HISTORY_STEPS,
    TRANSFORMER_HISTORY_LEN,
    make_transformer,
    scalar_inputs,
    transformer_observations,
)

OUTPUT_DIR = Path(__file__).parents[2] / "test_outputs" / "modules" / "power_balance" / "test_dd_transformer"
SEGMENT_LENGTH = 10
SEGMENT_STRIDE = 5
HISTORY_STRIDE = 2
BUFFER_NAMES = ("feature_history", "history_valid")
# Feature set of the study case, and the slot of it drawn in the buffer plot
FEATURE_SET = "dimensionless-fgw"
PLOTTED_SLOT = "beta_t_percent"
# Step of the hand-stepped rollout [s], short enough that the random head keeps Wtot off its floor, where dW/dt is cut to 0
STEP_S = 1e-4


def _stepped(module, state, inputs):
    """Return the state one simple-Euler step on, and the head output of the step"""
    state_out, output = module(state, inputs)
    energy_mhd_MJ_next = state.energy_mhd_MJ + STEP_S * state_out.energy_mhd_MJ
    state_next = state_out.replace(energy_mhd_MJ=energy_mhd_MJ_next)
    return state_next, output.taue_predictor_output.debug_info["nn_out"]


def test_rows_before_shot_start_masked_until_rollout_replaces_them():
    """A sample at the start of a shot holds no valid row, and every step of the rollout adds one

    The rows before the shot start are copies of its first step that the attention never reads:
    other values there change no prediction, while other values in a row of the rollout do.
    """
    module = make_transformer(history_stride=HISTORY_STRIDE)
    buffer_len = history_buffer_len(TRANSFORMER_HISTORY_LEN, HISTORY_STRIDE)
    no_step_valid = np.zeros(N_HISTORY_STEPS, dtype=bool)
    observations = transformer_observations(no_step_valid)
    state = PowerBalanceEnv(module=module, domain_adaptation=None).create_state(observations, observations)
    inputs = scalar_inputs()
    assert state.feature_history.shape == (buffer_len, module.normalizer.n_features)

    for num_steps_taken in range(buffer_len + 2):
        mask_valid = np.asarray(state.history_valid)
        num_rows_valid = min(num_steps_taken, buffer_len)
        # The valid rows are the most recent ones
        np.testing.assert_array_equal(mask_valid, np.arange(buffer_len) >= buffer_len - num_rows_valid)

        mask_masked = jnp.asarray(~mask_valid)
        features_changed = jnp.where(mask_masked[:, jnp.newaxis], state.feature_history + 3.0, state.feature_history)
        state_changed = state.replace(feature_history=features_changed)
        state_next, head_out = _stepped(module, state, inputs)
        _, head_out_changed = _stepped(module, state_changed, inputs)
        assert float(head_out_changed) == float(head_out)
        state = state_next

    # Every row now holds a step of the rollout, and the oldest one is a token the attention reads
    assert np.all(np.asarray(state.history_valid))
    features_changed = state.feature_history.at[1].add(3.0)
    _, head_out = _stepped(module, state, inputs)
    _, head_out_changed = _stepped(module, state.replace(feature_history=features_changed), inputs)
    assert float(head_out_changed) != float(head_out)


def test_every_array_but_normalizer_trains_with_finite_gradient():
    """Every float array of the model but the normalizer statistics is in the trainable selection,
    and each has a finite gradient at the start of a shot, where the attention reads the current step alone"""
    module = make_transformer(history_stride=HISTORY_STRIDE, multiobjective=True)
    env = PowerBalanceEnv(module=module, domain_adaptation=None)
    selection_leaves = jax.tree_util.tree_leaves(env.get_trainable())
    selection_ids = {id(leaf) for leaf in selection_leaves}
    float_arrays = eqx.filter(module, eqx.is_inexact_array)
    normalizer_ids = {id(leaf) for leaf in jax.tree_util.tree_leaves(float_arrays.normalizer)}
    float_array_ids = {id(leaf) for leaf in jax.tree_util.tree_leaves(float_arrays)}
    assert len(normalizer_ids) > 0
    assert selection_ids == float_array_ids - normalizer_ids

    no_step_valid = np.zeros(N_HISTORY_STEPS, dtype=bool)
    observations = transformer_observations(no_step_valid)
    state = env.create_state(observations, observations)
    inputs = scalar_inputs()

    def summed_outputs(module_differentiated):
        state_out, output = module_differentiated(state, inputs)
        return state_out.energy_mhd_MJ + output.power_ohm_MW_pred + output.power_radiated_MW_pred

    grads = eqx.filter_grad(summed_outputs)(module)
    for grad_leaf in jax.tree_util.tree_leaves(grads):
        assert np.all(np.isfinite(np.asarray(grad_leaf)))
    assert np.any(np.asarray(grads.block.attention.value_proj.weight) != 0)


def test_buffers_start_as_measured_steps_before_segment(tmp_path, make_synthetic_study):
    # Stores whose Wtot grows in time, so the measured past of a segment differs from its first step repeated
    store_paths = {device: tmp_path / "stores" / f"{device}.zarr" for device in ("cmod", "mast")}
    for store_path in store_paths.values():
        write_synthetic_store(store_path, internal=False, time_growth=0.5)
    study = make_synthetic_study(
        PowerBalanceStudy,
        store_paths,
        "dd-transformer",
        "addition",
        segment_length=SEGMENT_LENGTH,
        segment_overlap=SEGMENT_LENGTH - SEGMENT_STRIDE,
        data_normalization_methods=(FEATURE_SET,),
    )
    case = next(case for case in study.cases if case.model_type == "dd-transformer" and not case.multiobjective)
    train_config = study.make_train_config(case)
    _, train_dl, val_dl, _ = PowerBalanceTRB.get_dataloaders(train_config.dataloader_config)
    # A buffer over a stride, shorter than the first segment starts of a synthetic shot
    model_init_config = {**train_config.model_init_config, "history_len": TRANSFORMER_HISTORY_LEN, "history_stride": HISTORY_STRIDE}
    env = PowerBalanceTRB.model_init(train_dl, model_init_config)
    buffer_len = history_buffer_len(TRANSFORMER_HISTORY_LEN, HISTORY_STRIDE)
    normalizer = env.module.normalizer
    plotted_slot_idx = FEATURE_SET_SLOTS["power_balance"][FEATURE_SET].index(PLOTTED_SLOT)

    buffers_train = seeded_buffers(env, train_dl, BUFFER_NAMES)
    sample_shots = train_dl.ds[EPISODE_DIM].values
    sample_starts = train_dl.ds["input_batch"].values * SEGMENT_STRIDE
    sample_time = train_dl.ds[TIME_COORD].values

    num_mid_shot_samples = 0
    plotted_start = -1
    for shot in np.unique(sample_shots):
        (shot_sample_idxs,) = np.nonzero(sample_shots == shot)
        series = {}
        for var in ("energy_mhd_MJ", *NORM_INPUT_VARS, "ds_source_idx"):
            series[var] = measured_shot_series(train_dl.ds[var].values, sample_starts, shot_sample_idxs, SEGMENT_LENGTH)
        wtot_MJ = series["energy_mhd_MJ"]
        time_s = measured_shot_series(sample_time, sample_starts, shot_sample_idxs, SEGMENT_LENGTH)
        # Features of every step of the shot, at the measured Wtot of the step, floored as the model floors its state
        inputs_shot = InputNormalizer.inputs_from_dict(series)
        wtot_floored_MJ = jnp.maximum(wtot_MJ, MIN_WTOT_MJ)
        features_shot = np.asarray(jax.vmap(normalizer)(inputs_shot, wtot_floored_MJ))
        plotted_series = features_shot[:, plotted_slot_idx]
        for sample_idx in shot_sample_idxs:
            start = int(sample_starts[sample_idx])
            # The buffers hold the steps before the current one
            history_steps = steps_before(start, buffer_len)
            features_seeded = buffers_train["feature_history"][sample_idx]
            np.testing.assert_allclose(features_seeded, features_shot[history_steps], rtol=1e-12)
            plotted_seeded = features_seeded[:, plotted_slot_idx]
            # A row is valid when its step is a step of the shot
            steps_unclipped = np.arange(start - buffer_len, start)
            np.testing.assert_array_equal(buffers_train["history_valid"][sample_idx], steps_unclipped >= 0)
            if start >= buffer_len:
                num_mid_shot_samples += 1
                # The measured past differs from the first step of the segment repeated
                assert np.ptp(plotted_seeded) > 0
                if start > plotted_start:
                    plotted_start = start
                    traces = [(f"{PLOTTED_SLOT} feature", plotted_series, history_steps, plotted_seeded)]
                    title = "History buffer of the power balance transformer at a mid-shot segment start"
                    output_path = OUTPUT_DIR / "test_buffers_start_as_measured_steps_before_segment" / "buffer_seed.png"
                    plot_buffer_seed(time_s, start, SEGMENT_LENGTH, traces, title, output_path)
    assert num_mid_shot_samples > 0

    # A validation sample is a whole shot, its buffer is the first step of the shot repeated, no row of it valid
    buffers_val = seeded_buffers(env, val_dl, BUFFER_NAMES)
    assert not np.any(buffers_val["history_valid"])
    first_features_repeated = np.repeat(buffers_val["feature_history"][:, :1], buffer_len, axis=1)
    np.testing.assert_array_equal(buffers_val["feature_history"], first_features_repeated)
    # The repeated row holds the features of the first measured step of the shot
    series_first = {var: val_dl.ds[var].values[:, 0] for var in ("energy_mhd_MJ", *NORM_INPUT_VARS, "ds_source_idx")}
    inputs_first = InputNormalizer.inputs_from_dict(series_first)
    wtot_first_floored_MJ = jnp.maximum(series_first["energy_mhd_MJ"], MIN_WTOT_MJ)
    features_first = np.asarray(jax.vmap(normalizer)(inputs_first, wtot_first_floored_MJ))
    np.testing.assert_allclose(buffers_val["feature_history"][:, 0], features_first, rtol=1e-12)
