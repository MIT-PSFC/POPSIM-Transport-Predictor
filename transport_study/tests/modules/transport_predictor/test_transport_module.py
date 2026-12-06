"""Module-level tests for the transport predictor architectures.

Covers TransportPredictorEnv state seeding, trainable selections, the
transformer's history buffer semantics, and the TORAX modules' measured
P_aux feed-through, NN-predicted absorption_fraction, and prescribed psi. Study-level
wiring lives in tests/transport_transfer/.
"""

import copy
import dataclasses
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from popsim.ml.dataloading import DEFAULT_HISTORY_DIM
from popsim.ml.envs import ModuleEvalEnvInput
from popsim.ml.partition import make_partition_by_members
from popsim.ml.utils import pad_time_with_epsilon
from popsim.simulate import StepperType
from popsim.xarray_utils import run_function_with_dim_removed
from transport_validation_datasets.machine.generic import UNIFORM_TIMEBASE_DT

from transport_study import RADIAL_DIM
from transport_study.config import RHO_GRID
from transport_study.modules.normalization import (
    CoralFeatureNormalizer,
    RawNormalizer,
    ZScoreFeatureNormalizer,
    feature_fit_arrays,
)
from transport_study.modules.power_balance.module import (
    FREEZABLE_SUBMODULES,
    PowerBalance,
    PowerBalanceSciML,
)
from transport_study.modules.power_balance.p_oh.module import OhmicPower
from transport_study.modules.power_balance.p_rad.module import RadiatedPower
from transport_study.modules.profile_predictor.module import (
    N_NN_INPUTS,
    ProfilePredictorUnstructuredNN,
)
from transport_study.modules.profile_predictor.torax_module import (
    TAU_REF_S,
    ProfilePredictorTorax,
)
from transport_study.modules.profile_predictor.train_configs import (
    TORAX_CONFIG_BASE,
    TORAX_TRANSPORT_BLOCKS,
)
from transport_study.modules.transport_predictor.module import (
    ABSORPTION_DEPTH_BIAS,
    MIN_PROFILE,
    MIN_W_MJ,
    N_TRANSPORT_NN_INPUTS,
    NE_HISTORY_VAR,
    NE_SEED_FLOOR_20,
    PROFILE_LEAK_SLOPE,
    SOURCE_SHAPE_COEFFICIENT_NAMES,
    TE_HISTORY_VAR,
    TE_SEED_FLOOR_KEV,
    TRANSPORT_NN_INPUT_NAMES,
    Inputs,
    TransportPredictor,
    TransportPredictorEnv,
    TransportPredictorSciML,
    TransportPredictorTorax,
    TransportPredictorTransformer,
    energy_mhd_from_profiles,
    make_transport_nn_input_normalizer,
    transport_nn_input_matrix,
)
from transport_study.modules.transport_predictor.train_configs import (
    make_transport_torax_config,
)
from transport_study.modules.transport_predictor.trb import TransportPredictorTRB
from transport_study.signals import convert_to_working_units
from transport_study.tests.sample_data import SAMPLE_DIR, requires_sample_data
from transport_study.transport_transfer.transport_transfer_study import TransportStudy

RHO = np.asarray(RHO_GRID)
N_RHO = len(RHO)

HISTORY_LEN = 4
D_MODEL = 8
# Steps of profile history in the observations, more than a buffer of HISTORY_LEN rows takes
N_HISTORY_STEPS = 6

# Measured t0 profiles with exact-zero edge points, as GP-fit rampdown
# timeslices produce, so the TORAX seed floors are exercised
NE0 = 1.5 * (1.0 - 0.5 * RHO**2)
NE0[-1] = 0.0
TE0 = 2.0 * (1.0 - RHO**2) + 0.05
TE0[-3:] = 0.0

INPUT_SCALARS = {
    "ip_MA": 1.0,
    "b0": 5.56,
    "b_geo": 5.4,
    "n_e_line_average_1e20": 1.5,
    "geometric_axis_r": 0.68,
    "minor_radius": 0.22,
    "elongation": 1.6,
    "triangularity_upper": 0.35,
    "triangularity_lower": 0.45,
    "power_additional_MW": 2.0,
    "ds_source_idx": 0.0,
}


def make_observations(**overrides) -> xr.Dataset:
    """Build what the dataloader hands create_state: the t0 slice of the state_init_vars and the profile history

    The history is the t0 profiles repeated, as for a sample at the start of a shot.
    """
    data = {
        "n_e_1e20": (RADIAL_DIM, NE0.copy()),
        "t_e_keV": (RADIAL_DIM, TE0.copy()),
        NE_HISTORY_VAR: ((DEFAULT_HISTORY_DIM, RADIAL_DIM), np.tile(NE0, (N_HISTORY_STEPS, 1))),
        TE_HISTORY_VAR: ((DEFAULT_HISTORY_DIM, RADIAL_DIM), np.tile(TE0, (N_HISTORY_STEPS, 1))),
        "energy_mhd_MJ": 0.15,
        **INPUT_SCALARS,
        **overrides,
    }
    return xr.Dataset(data)


def make_inputs(**overrides) -> Inputs:
    return Inputs(**{**INPUT_SCALARS, **overrides})


def scalar(value) -> float:
    """Squeeze a shape (1,) coefficient array to a python float."""
    return float(np.squeeze(np.asarray(value)))


def leaf_in_selection(selection, leaf) -> bool:
    """Whether an exact array object appears among the selection's leaves."""
    return any(sel_leaf is leaf for sel_leaf in jax.tree_util.tree_leaves(selection))


def normalizer_leaves(module) -> list:
    return jax.tree_util.tree_leaves(eqx.filter(module.normalizer, eqx.is_array))


def fresh_transformer(multiobjective: bool = False) -> TransportPredictorTransformer:
    """A small transformer as init builds it, its head's last layer zero."""
    return TransportPredictorTransformer.init(
        d_model=D_MODEL,
        num_heads=2,
        history_len=HISTORY_LEN,
        nn_width=8,
        nn_depth=1,
        rhogrid=RHO,
        normalizer=make_transport_nn_input_normalizer("physics", None, 2, target_idx=0),
        multiobjective=multiobjective,
        prng_seed=0,
    )


def with_random_head(module: TransportPredictorTransformer, seed: int = 0) -> TransportPredictorTransformer:
    """The transformer with a random last head layer in place of its zero init, so its next profile responds to its inputs and history."""
    key = jax.random.PRNGKey(seed)
    key_weight, key_bias = jax.random.split(key)
    last_layer = module.head.layers[-1]
    weight = 0.1 * jax.random.normal(key_weight, last_layer.weight.shape)
    bias = 0.1 * jax.random.normal(key_bias, last_layer.bias.shape)
    return eqx.tree_at(lambda m: (m.head.layers[-1].weight, m.head.layers[-1].bias), module, (weight, bias))


@pytest.fixture(scope="module")
def transformer_module() -> TransportPredictorTransformer:
    """A transformer as training leaves it, with a non-zero head."""
    module = fresh_transformer()
    return with_random_head(module)


@pytest.fixture(scope="module")
def sciml_module() -> TransportPredictorSciML:
    p_oh = OhmicPower.init(nn_width=4, nn_depth=1, prng_seed=0, normalizer=RawNormalizer())
    p_rad = RadiatedPower.init(nn_width=4, nn_depth=1, prng_seed=1, normalizer=RawNormalizer())
    power_balance = PowerBalanceSciML.init(
        nn_width=4,
        nn_depth=1,
        p_oh_predictor=p_oh,
        p_rad_predictor=p_rad,
        normalizer=RawNormalizer(),
        prng_seed=42,
    )
    profile_predictor = ProfilePredictorUnstructuredNN(
        nn_width=4,
        nn_depth=1,
        rhogrid=tuple(RHO.tolist()),
        key=jax.random.PRNGKey(0),
        normalizer=CoralFeatureNormalizer.identity(2, N_NN_INPUTS),
    )
    return TransportPredictorSciML.init(power_balance=power_balance, profile_predictor=profile_predictor)


@pytest.fixture(scope="module")
def torax_module() -> TransportPredictorTorax:
    return TransportPredictorTorax.init(
        rhogrid=RHO,
        torax_config=make_transport_torax_config("constant"),
        nn_width=8,
        nn_depth=2,
        prng_seed=0,
        normalizer=make_transport_nn_input_normalizer("physics", None, 2, target_idx=0),
        sim_dt=0.001,
        transport_model="constant",
        geometry_builder="circular",
        delta_exponent=2.0,
    )


def test_env_create_state_per_model_type(transformer_module, sciml_module, torax_module):
    """TransportPredictorEnv.create_state seeds the right state per module, under the stepper of the module:
    transformer gets a (history_len, 2 n_rho) buffer of the measured profiles of the last steps before the sample, then its t0 profiles,
    sciml gets PowerBalance.State with the measured energy_mhd_MJ,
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
    assert isinstance(state_torax, TransportPredictorTorax.State)
    kinetic = state_torax.sim_state.core_profiles.kinetic
    ne_seeded = np.asarray(kinetic.n_e.cell_plus_boundaries()) / 1e20
    te_seeded = np.asarray(kinetic.T_e.cell_plus_boundaries())
    ti_seeded = np.asarray(kinetic.T_i.cell_plus_boundaries())

    # The exact-zero measured edge points really hit the floors before the seed
    assert np.all(TE0[-3:] == 0.0)
    inputs0 = TransportPredictorEnv.create_inputs(obs)
    ne_floored = jnp.maximum(jnp.asarray(NE0), NE_SEED_FLOOR_20)
    te_floored = jnp.maximum(jnp.asarray(TE0), TE_SEED_FLOOR_KEV)
    wtot0 = energy_mhd_from_profiles(ne_floored, te_floored, jnp.asarray(RHO), inputs0.volume_approx)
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

    For transfer it returns only last-layer leaves (transformer head, the three torax MLPs, sciml taue/profile last layers).
    For sciml with freeze_submodules only the p_oh / p_rad predictors drop out, the tau_E network and the profile predictor still train.
    For the transformer at da=none the selection is exactly feature_embed, profile_embed, pos_embed, attention and head.
    """
    # Transformer, da=none: exactly the five architecture components
    sel_tf = TransportPredictorEnv(module=transformer_module, domain_adaptation=None).get_trainable()
    assert sorted(sel_tf.keys()) == ["attention", "feature_embed", "head", "pos_embed", "profile_embed"]
    assert leaf_in_selection(sel_tf, transformer_module.pos_embed)
    for leaf in normalizer_leaves(transformer_module):
        assert not leaf_in_selection(sel_tf, leaf)

    # Transformer, transfer: only the head's last layer
    sel_tf_transfer = TransportPredictorEnv(module=transformer_module, domain_adaptation="transfer").get_trainable()
    head_last = transformer_module.head.layers[-1]
    assert len(sel_tf_transfer) == 2
    assert sel_tf_transfer[0] is head_last.weight
    assert sel_tf_transfer[1] is head_last.bias
    for leaf in normalizer_leaves(transformer_module):
        assert not leaf_in_selection(sel_tf_transfer, leaf)

    # Torax, transfer: last layers of the three MLPs, nothing else
    sel_tx_transfer = TransportPredictorEnv(module=torax_module, domain_adaptation="transfer").get_trainable()
    expected = []
    for nn in (torax_module.nn_transport, torax_module.nn_sources, torax_module.nn_edge):
        expected += [nn.layers[-1].weight, nn.layers[-1].bias]
    assert len(sel_tx_transfer) == len(expected)
    for got, want in zip(sel_tx_transfer, expected, strict=True):
        assert got is want
    for leaf in normalizer_leaves(torax_module):
        assert not leaf_in_selection(sel_tx_transfer, leaf)

    # Torax, da=none: exactly the three MLPs, normalizer excluded
    sel_tx = TransportPredictorEnv(module=torax_module, domain_adaptation=None).get_trainable()
    assert sorted(sel_tx.keys()) == ["nn_edge", "nn_sources", "nn_transport"]
    for leaf in normalizer_leaves(torax_module):
        assert not leaf_in_selection(sel_tx, leaf)

    # Sciml, da=none: both submodule subtrees present, frozen ones keep the tau_E network but drop p_oh / p_rad
    sel_sciml = TransportPredictorEnv(module=sciml_module, domain_adaptation=None).get_trainable()
    assert sorted(sel_sciml.keys()) == ["power_balance", "profile_predictor"]
    assert sorted(sel_sciml["power_balance"].keys()) == ["p_oh_predictor", "p_rad_predictor", "taue_predictor"]
    sel_sciml_frozen = TransportPredictorEnv(
        module=sciml_module,
        domain_adaptation=None,
        freeze_submodules=list(FREEZABLE_SUBMODULES),
    ).get_trainable()
    assert sorted(sel_sciml_frozen.keys()) == ["power_balance", "profile_predictor"]
    assert sorted(sel_sciml_frozen["power_balance"].keys()) == ["taue_predictor"]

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
        assert leaf_in_selection(sel_sciml_transfer, want)
    for leaf in normalizer_leaves(sciml_module.profile_predictor):
        assert not leaf_in_selection(sel_sciml_transfer, leaf)
        assert not leaf_in_selection(sel_sciml, leaf)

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
        assert leaf_in_selection(sel_sciml_transfer_frozen, want)


def test_transformer_position_embedding_orders_history(transformer_module):
    """The transformer output must change when the profile history buffer is
    reversed (position embedding breaks permutation invariance), and
    pos_embed has shape (history_len, d_model) with a small nonzero init so
    the constant buffer of a sample at the start of a shot still yields slot-distinguishable tokens."""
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
    state = TransportPredictorTransformer.State(profiles=profiles)
    state_perm = TransportPredictorTransformer.State(profiles=permuted)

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


def test_transformer_history_holds_profiles_only(transformer_module):
    """The rolling State buffer contains only ne/te profile rows,
    (history_len, 2 n_rho): past input features are never stored, only the
    current timestep's features form the attention query."""
    field_names = [f.name for f in dataclasses.fields(TransportPredictorTransformer.State)]
    assert field_names == ["profiles"]

    obs = make_observations()
    state = TransportPredictorEnv(module=transformer_module, domain_adaptation=None).create_state(obs, obs)
    assert state.profiles.shape == (HISTORY_LEN, 2 * N_RHO)

    # The buffer update is a pure shift plus the newest prediction: the rows
    # carried over are byte-identical to the old rows regardless of the
    # current input features, so no feature values ever enter the buffer
    next_a, _ = transformer_module(state, make_inputs(power_additional_MW=0.0))
    next_b, _ = transformer_module(state, make_inputs(power_additional_MW=6.0))
    np.testing.assert_array_equal(np.asarray(next_a.profiles[:-1]), np.asarray(state.profiles[1:]))
    np.testing.assert_array_equal(np.asarray(next_b.profiles[:-1]), np.asarray(state.profiles[1:]))
    # Only the newest row responds to the changed features (via the query)
    assert not np.allclose(np.asarray(next_a.profiles[-1]), np.asarray(next_b.profiles[-1]))

    # The next call reads its Output from the newest buffered profile
    _, output = transformer_module(next_a, make_inputs())
    np.testing.assert_array_equal(np.asarray(output.ne), np.asarray(next_a.profiles[-1, :N_RHO]))
    np.testing.assert_array_equal(np.asarray(output.te), np.asarray(next_a.profiles[-1, N_RHO:]))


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
    energy_mhd_MJ_profiles = energy_mhd_from_profiles(ne_floored, te_floored, jnp.asarray(RHO), inputs.volume_approx)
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
    module = TransportPredictorTorax.init(
        rhogrid=RHO,
        torax_config=make_transport_torax_config(transport_model),
        nn_width=8,
        nn_depth=2,
        prng_seed=0,
        normalizer=make_transport_nn_input_normalizer("physics", None, 2, target_idx=0),
        sim_dt=0.001,
        transport_model=transport_model,
        geometry_builder="miller",
        delta_exponent=2.0,
    )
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
        module = TransportPredictorTorax.init(
            rhogrid=jnp.asarray(RHO),
            torax_config=torax_config,
            nn_width=8,
            nn_depth=2,
            prng_seed=0,
            normalizer=make_transport_nn_input_normalizer("physics", None, 2, target_idx=0),
            sim_dt=sim_dt,
            transport_model="gyrobohm",
            geometry_builder="circular",
            delta_exponent=2.0,
        )
        module = eqx.tree_at(
            lambda m: (m.nn_transport.layers[-1].weight, m.nn_transport.layers[-1].bias),
            module,
            replace_fn=jnp.zeros_like,
        )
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
        nn_inputs = module.normalizer(inputs.transport_nn_inputs(wtot), inputs.ds_source_idx)
        nn_sources_out = module.nn_sources(nn_inputs)
        opacity = jax.nn.softplus(nn_sources_out[absorption_idx : absorption_idx + 1] + ABSORPTION_DEPTH_BIAS)
        expected = 1.0 - jnp.exp(-opacity * ne * inputs.minor_radius)
        np.testing.assert_allclose(np.asarray(coeffs["absorption_fraction"]), np.asarray(expected), rtol=1e-6)
        assert 0.0 < scalar(coeffs["absorption_fraction"]) < 1.0

    # Fix the opacity and probe the functional form in line density
    inputs = make_inputs()
    nn_inputs = module.normalizer(inputs.transport_nn_inputs(wtot), inputs.ds_source_idx)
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
    profile_torax_config = copy.deepcopy(TORAX_CONFIG_BASE)
    profile_torax_config["transport"] = copy.deepcopy(TORAX_TRANSPORT_BLOCKS["constant"])
    profile_module = ProfilePredictorTorax(
        nn_width=8,
        nn_depth=2,
        rhogrid=tuple(RHO.tolist()),
        torax_config=profile_torax_config,
        key=jax.random.PRNGKey(0),
        normalizer=CoralFeatureNormalizer.identity(1, N_NN_INPUTS),
        transport_model="constant",
        geometry_builder="circular",
        delta_exponent=2.0,
    )
    profile_inputs = inputs.to_profile_predictor_inputs(rho=jnp.asarray(RHO), beta_tor_norm=1.5)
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
    energy_mhd_MJ = energy_mhd_from_profiles(ne_floored, te_floored, jnp.asarray(RHO), inputs.volume_approx)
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


@requires_sample_data
def test_normalizer_fit_features():
    """make_transport_nn_input_normalizer builds an (N, 11) feature matrix
    whose columns match Inputs.transport_nn_inputs evaluated with the
    measured energy_mhd_MJ, drops rows with NaN device index,
    and aligns the populated device to the few-shot target under physics-coral."""
    assert N_TRANSPORT_NN_INPUTS == 11
    assert len(TRANSPORT_NN_INPUT_NAMES) == N_TRANSPORT_NN_INPUTS
    assert TRANSPORT_NN_INPUT_NAMES[-1] == "paux_norm"

    ds_sample = xr.open_dataset(SAMPLE_DIR / "cmod-low1.nc").isel(shot=slice(0, 40), time_idx=slice(0, 600, 3))
    ds = convert_to_working_units(ds_sample)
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
        "b0",
        "b_geo",
        "n_e_line_average_1e20",
        "geometric_axis_r",
        "minor_radius",
        "elongation",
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
    assert isinstance(zscore, ZScoreFeatureNormalizer)
    assert not np.allclose(np.asarray(zscore.means[0]), 0.0)
    np.testing.assert_array_equal(np.asarray(zscore.means[2]), 0.0)
    np.testing.assert_array_equal(np.asarray(zscore.stds[2]), 1.0)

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
    assert isinstance(make_transport_nn_input_normalizer("physics-zscore", None, n_devices, target_idx=1), ZScoreFeatureNormalizer)


def test_sciml_power_balance_subtree_runs_at_the_submodule_lr(sciml_module, tmp_path):
    """The study's submodule_lr_factors keys must name the sciml pytree paths, or the subtree silently trains at the full rate.

    Adam normalizes the first-step update to the learning rate, so the update ratio between the groups is the factor.
    """
    study = TransportStudy(
        TransportStudy.Config(
            study_name="test-sciml-lr-groups",
            working_dir_base=tmp_path,
            dataset_paths={"cmod": Path("path/to/cmod.zarr"), "mast": Path("path/to/mast.zarr")},
            target_device="mast",
            target_test_set_size=1,
            training_datasets=("cmod",),
        )
    )
    optimizer_config = study.base_optimizer_config()
    optimizer = TransportPredictorTRB.get_optimizer(optimizer_config)
    trainable, _ = make_partition_by_members(lambda module: module)(sciml_module)

    grads = jax.tree.map(jnp.ones_like, trainable)
    updates, _ = optimizer.update(grads, optimizer.init(trainable), trainable)

    update_sizes = {"power_balance": [], "profile_predictor": []}
    for path, leaf in jax.tree_util.tree_leaves_with_path(updates):
        path_str = jax.tree_util.keystr(path)
        for group, sizes in update_sizes.items():
            if f".{group}" in path_str:
                sizes.append(float(jnp.abs(leaf).mean()))
    update_ratio = np.mean(update_sizes["power_balance"]) / np.mean(update_sizes["profile_predictor"])
    assert update_ratio == pytest.approx(optimizer_config["submodule_lr_factors"]["power_balance"], rel=1e-2)
