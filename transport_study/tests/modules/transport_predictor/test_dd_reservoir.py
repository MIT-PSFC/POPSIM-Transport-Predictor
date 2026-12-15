"""Tests of the transport reservoir

Covers the warm-up of the reservoir on the measured history, its leak, the start from persistence,
the gradients of a rollout, and the state under the study dataloaders.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from popsim.ml.dataloading import DEFAULT_HISTORY_DIM, HISTORY_VALID_VAR

from transport_study import RADIAL_DIM
from transport_study.modules.transport_predictor.module import (
    NE_HISTORY_VAR,
    TE_HISTORY_VAR,
    TransportPredictorEnv,
)
from transport_study.modules.transport_predictor.trb import TransportPredictorTRB
from transport_study.tests.datasets.synthetic_store import write_synthetic_store
from transport_study.tests.modules.history_buffers import seeded_buffers
from transport_study.tests.modules.random_layers import random_linear
from transport_study.tests.modules.transport_predictor.synthetic_plasma import (
    N_HISTORY_STEPS,
    N_RHO,
    NE0,
    RESERVOIR_SIZE,
    RESERVOIR_SPECTRAL_RADIUS,
    TE0,
    fresh_reservoir,
    make_inputs,
    make_observations,
)
from transport_study.transport_transfer.transport_transfer_study import TransportStudy

SEGMENT_LENGTH = 10
SEGMENT_STRIDE = 5


def _varying_history_observations(num_valid_rows: int, invalid_row_value: float = 1.0):
    """Observations whose measured history differs from step to step, valid in its num_valid_rows most recent rows

    invalid_row_value scales the profiles of the rows that hold no step of the shot.
    """
    history_scales = np.linspace(0.5, 0.9, N_HISTORY_STEPS)[:, np.newaxis]
    mask_valid = np.arange(N_HISTORY_STEPS) >= N_HISTORY_STEPS - num_valid_rows
    row_scales = np.where(mask_valid[:, np.newaxis], history_scales, invalid_row_value * history_scales)
    history_dims = (DEFAULT_HISTORY_DIM, RADIAL_DIM)
    overrides = {
        NE_HISTORY_VAR: (history_dims, row_scales * (NE0 + 0.1)),
        TE_HISTORY_VAR: (history_dims, row_scales**2 * (TE0 + 0.1)),
        HISTORY_VALID_VAR: (DEFAULT_HISTORY_DIM, mask_valid),
    }
    return make_observations(**overrides)


def test_reservoir_warmed_on_valid_history_rows_alone():
    """Seed the reservoir as the zero vector driven over the valid measured steps before the sample, in time order

    The rows before the start of a shot leave it unchanged whatever they hold, NaN included,
    and a sample with no valid row starts from zero.
    """
    module = fresh_reservoir()
    env = TransportPredictorEnv(module=module, domain_adaptation=None)
    num_valid_rows = 5
    obs = _varying_history_observations(num_valid_rows)
    state = env.create_state(obs, obs)
    np.testing.assert_array_equal(np.asarray(state.profiles), np.concatenate([NE0, TE0]))

    profiles_before, features_before, _ = module.measured_history(obs, N_HISTORY_STEPS)
    reservoir_expected = jnp.zeros(RESERVOIR_SIZE)
    for row in range(N_HISTORY_STEPS - num_valid_rows, N_HISTORY_STEPS):
        reservoir_expected = module.driven_reservoir(reservoir_expected, profiles_before[row], features_before[row])
    np.testing.assert_allclose(np.asarray(state.reservoir), np.asarray(reservoir_expected), rtol=1e-12, atol=1e-15)
    assert np.max(np.abs(np.asarray(state.reservoir))) > 1e-3

    for invalid_row_value in (3.0, np.nan):
        obs_changed = _varying_history_observations(num_valid_rows, invalid_row_value)
        state_changed = env.create_state(obs_changed, obs_changed)
        np.testing.assert_array_equal(np.asarray(state_changed.reservoir), np.asarray(state.reservoir))

    obs_shot_start = _varying_history_observations(0)
    state_shot_start = env.create_state(obs_shot_start, obs_shot_start)
    np.testing.assert_array_equal(np.asarray(state_shot_start.reservoir), 0.0)


def test_linear_reservoir_forgets_in_memory_time_at_bound():
    """Recurrent weights with every eigenvalue at the spectral radius forget a small undriven state by 1 / e in one memory time

    That is the slowest reservoir the bound of the leak allows, and a memory time no leak can reach gives a leak of 1.
    """
    memory_time_ms = 20.0
    module = fresh_reservoir(memory_time_ms)
    assert 0.0 < module.leak_rate < 1.0
    w_res_at_bound = RESERVOIR_SPECTRAL_RADIUS * jnp.eye(RESERVOIR_SIZE)
    undriven_weights = (jnp.zeros_like(module.w_in), w_res_at_bound, jnp.zeros_like(module.res_bias))
    undriven = eqx.tree_at(lambda m: (m.w_in, m.w_res, m.res_bias), module, undriven_weights)
    obs = make_observations()
    state = TransportPredictorEnv(module=undriven, domain_adaptation=None).create_state(obs, obs)
    # Small enough that every tanh is linear to rounding
    reservoir_start = 1e-9 * jnp.linspace(-1.0, 1.0, RESERVOIR_SIZE)
    state = state.replace(reservoir=reservoir_start)
    inputs = make_inputs()
    for _ in range(int(memory_time_ms)):
        state, _ = undriven(state, inputs)
    np.testing.assert_allclose(np.asarray(state.reservoir), np.asarray(reservoir_start) / np.e, rtol=1e-9)

    module_fast = fresh_reservoir(memory_time_ms=1.0)
    assert module_fast.leak_rate == 1.0


def test_fresh_reservoir_holds_measured_profile_while_reservoir_moves():
    module = fresh_reservoir()
    # Every seeded point above MIN_PROFILE, where the leaky floor is the identity
    obs = make_observations(n_e_1e20=(RADIAL_DIM, NE0 + 0.1), t_e_keV=(RADIAL_DIM, TE0 + 0.1))
    state = TransportPredictorEnv(module=module, domain_adaptation=None).create_state(obs, obs)
    next_state, output = module(state, make_inputs())
    np.testing.assert_array_equal(np.asarray(next_state.profiles), np.asarray(state.profiles))
    np.testing.assert_array_equal(np.asarray(output.ne), np.asarray(state.profiles[:N_RHO]))
    assert np.any(np.asarray(next_state.reservoir) != np.asarray(state.reservoir))


def test_rollout_gradient_finite_and_readout_only_trainable():
    """A rollout gives every leaf a finite gradient and the readout one that is not zero

    The readout is the whole trainable selection, in a transfer finetune too.
    """
    fresh_module = fresh_reservoir()
    module = eqx.tree_at(lambda m: m.readout, fresh_module, random_linear(fresh_module.readout))
    env = TransportPredictorEnv(module=module, domain_adaptation=None)
    obs = _varying_history_observations(N_HISTORY_STEPS)
    state_start = env.create_state(obs, obs)
    inputs = make_inputs()

    def rolled_out_profile_sum(module_differentiated):
        state = state_start
        for _ in range(6):
            state, _ = module_differentiated(state, inputs)
        return jnp.sum(state.profiles)

    grads = eqx.filter_grad(rolled_out_profile_sum)(module)
    for grad_leaf in jax.tree_util.tree_leaves(grads):
        assert np.all(np.isfinite(np.asarray(grad_leaf)))
    assert np.any(np.asarray(grads.readout.weight) != 0)

    for domain_adaptation in (None, "transfer"):
        selection = TransportPredictorEnv(module=module, domain_adaptation=domain_adaptation).get_trainable()
        selection_ids = {id(leaf) for leaf in jax.tree_util.tree_leaves(selection)}
        assert selection_ids == {id(module.readout.weight), id(module.readout.bias)}


def test_reservoir_state_under_study_dataloaders(tmp_path, make_synthetic_study):
    """A training segment within a shot starts with a warm reservoir, a sample at the start of a shot from zero"""
    store_paths = {device: tmp_path / "stores" / f"{device}.zarr" for device in ("cmod", "mast")}
    for store_path in store_paths.values():
        write_synthetic_store(store_path, internal=False, time_growth=0.5)
    study = make_synthetic_study(
        TransportStudy,
        store_paths,
        "dd-reservoir",
        "addition",
        segment_length=SEGMENT_LENGTH,
        segment_overlap=SEGMENT_LENGTH - SEGMENT_STRIDE,
    )
    case = next(case for case in study.cases if case.model_type == "dd-reservoir")
    assert not case.multiobjective
    train_config = study.make_train_config(case)
    _, train_dl, val_dl, _ = TransportPredictorTRB.get_dataloaders(train_config.dataloader_config)
    model_init_config = {**train_config.model_init_config, "reservoir_size": RESERVOIR_SIZE}
    env = TransportPredictorTRB.model_init(train_dl, model_init_config)

    state_names = ("profiles", "reservoir")
    states_train = seeded_buffers(env, train_dl, state_names)
    sample_starts = train_dl.ds["input_batch"].values * SEGMENT_STRIDE
    first_ne = train_dl.ds["n_e_1e20"].values[:, 0]
    first_te = train_dl.ds["t_e_keV"].values[:, 0]
    np.testing.assert_allclose(states_train["profiles"], np.concatenate([first_ne, first_te], axis=1), rtol=1e-12)
    reservoir_sizes = np.abs(states_train["reservoir"]).max(axis=1)
    mask_shot_start = sample_starts == 0
    assert mask_shot_start.any() and (~mask_shot_start).any()
    np.testing.assert_array_equal(reservoir_sizes[mask_shot_start], 0.0)
    assert np.all(reservoir_sizes[~mask_shot_start] > 1e-3)

    # A validation sample is a whole shot
    states_val = seeded_buffers(env, val_dl, state_names)
    np.testing.assert_array_equal(states_val["reservoir"], 0.0)
