"""Tests for the power balance TRB and modules: the training loss (submodule anchor terms), the module outputs,
and the grouped optimizer (reduced submodule learning rate, no weight decay on the scaling law).
"""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from popsim.ml.partition import make_partition_by_members

from transport_study.config import StudyConfig, config, load_config
from transport_study.modules.attention_block import LAYER_NORM_FIELDS
from transport_study.modules.normalization import make_normalizer
from transport_study.modules.power_balance.dd_mlp import PowerBalanceMLP
from transport_study.modules.power_balance.module import (
    PowerBalance,
    TauePredictorOutputs,
)
from transport_study.modules.power_balance.sciml_taue_nn import PowerBalanceSciMLTaueNN
from transport_study.modules.power_balance.sciml_taue_scalinglaw import (
    SCALING_LAW_FIELDS,
    PowerBalanceSciMLTaueScalingLaw,
)
from transport_study.modules.power_balance.trb import PowerBalanceTRB
from transport_study.modules.trb_utils import (
    ADAMW_DEFAULTS,
    DIVERGED_SCALAR_LIMIT,
    SCALAR_REL_ERROR_FLOORS,
    make_grouped_exponential_adamw,
)
from transport_study.tests.modules.power_balance.small_models import (
    DEVICE_NAMES,
    N_HISTORY_STEPS,
    SMALL_NN_CONFIG,
    make_submodules,
    make_transformer,
    scalar_inputs,
    transformer_observations,
)
from transport_study.tests.modules.random_layers import random_linear

##################
# Loss functions #
##################

# Unit typical values, so the training residuals keep their plain values
UNIT_RESIDUAL_SCALES = {device: {"energy_mhd_MJ": 1.0, "power_ohm_MW": 1.0, "power_radiated_MW": 1.0} for device in ("cmod", "mast")}
BASE_LOSS_CONFIG = {
    "huber_delta": 0.5,
    "anchor_weight_power_ohm": 0.1,
    "anchor_weight_power_radiated": 0.1,
    "anchor_huber_deltas": {"power_ohm_MW": 0.5, "power_radiated_MW": 0.5},
    "residual_scales": UNIT_RESIDUAL_SCALES,
    "training_counts": {device: {"every_timeslice": 100, "fresh_equilibrium": 100} for device in ("cmod", "mast")},
    "device_weights": {},
    "divergence_penalty_val": 1e4,
}


@pytest.fixture
def loaded_config():
    """cmod and mast, which the residual scales and device weights are keyed by (ds_source_to_idx sorts them: cmod 0, mast 1)."""
    return load_config(
        StudyConfig(
            study_name="pb_trb_loss_test",
            dataset_paths={"cmod": Path("unused_a.nc"), "mast": Path("unused_b.nc")},
            target_device="mast",
        )
    )


def _huber(residual: float, delta: float) -> float:
    return 0.5 * residual**2 if abs(residual) <= delta else delta * (abs(residual) - 0.5 * delta)


def _make_output(n: int, p_oh: float | None = None, p_rad: float | None = None, energy: float = 1.0) -> PowerBalance.Output:
    kwargs = {}
    if p_oh is not None:
        kwargs["power_ohm_MW_pred"] = jnp.full(n, p_oh)
    if p_rad is not None:
        kwargs["power_radiated_MW_pred"] = jnp.full(n, p_rad)
    return PowerBalance.Output(
        energy_mhd_MJ_pred=jnp.full(n, energy),
        P_cond_MW=jnp.ones(n),
        taue_predictor_output=TauePredictorOutputs(taue_pred=jnp.ones(n), debug_info={}),
        **kwargs,
    )


def _make_targets(n: int, with_powers: bool = True, ds_source_idx=None) -> dict:
    if ds_source_idx is None:
        ds_source_idx = np.zeros(n, dtype=np.float32)
    targ = {
        "energy_mhd_MJ": xr.DataArray(np.ones(n, dtype=np.float32)),
        "fresh_equilibrium": xr.DataArray(np.ones(n, dtype=np.float32)),
        "ds_source_idx": xr.DataArray(np.asarray(ds_source_idx, dtype=np.float32)),
    }
    if with_powers:
        targ["power_ohm_MW"] = xr.DataArray(np.full(n, 2.0, dtype=np.float32))
        targ["power_radiated_MW"] = xr.DataArray(np.full(n, 1.0, dtype=np.float32))
    return targ


def test_anchor_terms_enter_train_loss_for_sciml(loaded_config):
    # P_rad counts every timeslice, 4 for each fresh reconstruction the Wtot and P_oh terms count
    training_counts = {device: {"every_timeslice": 400, "fresh_equilibrium": 100} for device in ("cmod", "mast")}
    inst = PowerBalanceTRB.get_loss_fn({**BASE_LOSS_CONFIG, "training_counts": training_counts}).instantaneous_loss
    targ = _make_targets(4)

    loss_match = inst(_make_output(4, p_oh=2.0, p_rad=1.0), targ)
    loss_drift = inst(_make_output(4, p_oh=5.0, p_rad=1.0), targ)
    loss_drift_rad = inst(_make_output(4, p_oh=2.0, p_rad=4.0), targ)

    # Wtot term is zero (pred == targ), so the difference is exactly the
    # P_oh anchor: anchor_weight * huber(5 - 2) at the anchor's own delta
    assert float(loss_match) == 0.0
    assert np.isclose(float(loss_drift), 0.1 * _huber(3.0, 0.5), atol=1e-6)
    assert np.isclose(float(loss_drift_rad), 0.1 * _huber(3.0, 0.5) / 4, atol=1e-6)


def test_training_loss_weighs_relative_misses_alike_across_devices(loaded_config):
    """A 10 percent Wtot miss costs the same training loss on a 0.03 MJ and a 0.6 MJ device,
    and the validation loss is the relative miss, floored at a small stored energy."""
    typical_energies = {"cmod": 0.03, "mast": 0.6}
    residual_scales = {
        device: {"energy_mhd_MJ": energy, "power_ohm_MW": 1.0, "power_radiated_MW": 1.0} for device, energy in typical_energies.items()
    }
    loss_config = {**BASE_LOSS_CONFIG, "residual_scales": residual_scales}
    train_inst = PowerBalanceTRB.get_loss_fn(loss_config).instantaneous_loss
    val_inst = PowerBalanceTRB.get_val_loss_fn(loss_config).instantaneous_loss

    train_losses, val_losses = {}, {}
    for device, energy in typical_energies.items():
        targ = _make_targets(4, with_powers=False, ds_source_idx=[float(config.ds_source_to_idx[device])] * 4)
        targ["energy_mhd_MJ"] = xr.DataArray(np.full(4, energy, dtype=np.float32))
        pred = _make_output(4, energy=1.1 * energy)
        train_losses[device] = float(train_inst(pred, targ))
        val_losses[device] = float(val_inst(pred, targ))

    assert np.isclose(train_losses["cmod"], train_losses["mast"], rtol=1e-5)
    energy_floor = SCALAR_REL_ERROR_FLOORS["energy_mhd_MJ"]
    for device, energy in typical_energies.items():
        assert np.isclose(val_losses[device], 0.1 * energy / (energy + energy_floor), rtol=1e-5)


def test_anchor_terms_absent_from_val_loss():
    inst = PowerBalanceTRB.get_val_loss_fn(BASE_LOSS_CONFIG).instantaneous_loss
    targ = _make_targets(4)

    loss_match = inst(_make_output(4, p_oh=2.0, p_rad=1.0), targ)
    loss_drift = inst(_make_output(4, p_oh=5.0, p_rad=4.0), targ)

    assert np.isclose(float(loss_match), float(loss_drift))


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, 10.0 * DIVERGED_SCALAR_LIMIT])
def test_val_loss_charges_diverged_wtot_penalty(bad_value):
    """One diverged sample of four adds a quarter of the penalty to the error of the rest, at a fresh timeslice alone"""
    inst = PowerBalanceTRB.get_val_loss_fn(BASE_LOSS_CONFIG).instantaneous_loss
    energy_pred = jnp.array([1.2, bad_value, 1.0, 1.0])
    pred = eqx.tree_at(lambda output: output.energy_mhd_MJ_pred, _make_output(4), energy_pred)
    targ = _make_targets(4, with_powers=False)

    relative_error = 0.2 / (1.0 + SCALAR_REL_ERROR_FLOORS["energy_mhd_MJ"])
    loss_fresh = float(inst(pred, targ))
    assert loss_fresh == pytest.approx((relative_error + BASE_LOSS_CONFIG["divergence_penalty_val"]) / 4, rel=1e-6)

    # The reconstruction is held over the diverged timeslice, so nothing of it counts
    targ["fresh_equilibrium"] = xr.DataArray(np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float32))
    loss_stale = float(inst(pred, targ))
    assert loss_stale == pytest.approx(relative_error / 4, rel=1e-6)


def test_anchor_terms_noop_without_power_targets(loaded_config):
    # mlp / transformer target_vars carry no powers, and their Output keeps
    # the NaN defaults, which must never reach the loss
    inst = PowerBalanceTRB.get_loss_fn(BASE_LOSS_CONFIG).instantaneous_loss
    targ = _make_targets(4, with_powers=False)

    loss = inst(_make_output(4), targ)

    assert np.isfinite(float(loss))
    assert float(loss) == 0.0


def test_anchor_weight_zero_disables_term(loaded_config):
    loss_config = {**BASE_LOSS_CONFIG, "anchor_weight_power_ohm": 0.0, "anchor_weight_power_radiated": 0.0}
    inst = PowerBalanceTRB.get_loss_fn(loss_config).instantaneous_loss
    targ = _make_targets(4)

    loss_drift = inst(_make_output(4, p_oh=5.0, p_rad=4.0), targ)

    assert float(loss_drift) == 0.0


def test_anchor_terms_respect_device_weights(loaded_config):
    loss_config = {**BASE_LOSS_CONFIG, "device_weights": {"cmod": 1.0, "mast": 5.0}}
    inst = PowerBalanceTRB.get_loss_fn(loss_config).instantaneous_loss
    targ = _make_targets(4, ds_source_idx=[0.0, 0.0, 1.0, 1.0])

    # P_oh anchor error is 1.0 everywhere, so the term is
    # anchor_weight * mean(sample_weights) * huber(1.0) = 0.1 * mean([1, 1, 5, 5]) * huber(1.0)
    loss = inst(_make_output(4, p_oh=3.0, p_rad=1.0), targ)

    assert np.isclose(float(loss), 0.1 * 3.0 * _huber(1.0, 0.5), atol=1e-6)


##################
# Module outputs #
##################


def test_structured_outputs_carry_submodule_predictions():
    p_oh, p_rad = make_submodules()
    inputs = scalar_inputs()
    state = PowerBalance.State(energy_mhd_MJ=jnp.asarray(0.1))

    expected_p_oh = p_oh(inputs, state.energy_mhd_MJ).power_ohm_MW_pred
    expected_p_rad = p_rad(inputs, state.energy_mhd_MJ).power_radiated_MW_pred

    normalizer = make_normalizer("power_balance", "engineering", "none", None, DEVICE_NAMES, target_idx=0, prng_seed=0)
    sciml = PowerBalanceSciMLTaueNN.init("sciml-taue-nn", SMALL_NN_CONFIG, normalizer, (p_oh, p_rad))
    scalinglaw = PowerBalanceSciMLTaueScalingLaw.init("sciml-taue-scalinglaw", SMALL_NN_CONFIG, normalizer, (p_oh, p_rad))
    for module in (sciml, scalinglaw):
        _, output = module(state, inputs)
        assert np.isclose(float(output.power_ohm_MW_pred), float(expected_p_oh))
        assert np.isclose(float(output.power_radiated_MW_pred), float(expected_p_rad))

    mlp = PowerBalanceMLP.init("dd-mlp", SMALL_NN_CONFIG, normalizer, None)
    _, output = mlp(state, inputs)
    assert np.isnan(float(output.power_ohm_MW_pred))
    assert np.isnan(float(output.power_radiated_MW_pred))

    every_step_valid = np.ones(N_HISTORY_STEPS, dtype=bool)
    observations = transformer_observations(every_step_valid)
    for predicts_powers in (False, True):
        transformer = make_transformer(multiobjective=predicts_powers)
        transformer_state = transformer.initial_state(observations)
        _, output = transformer(transformer_state, inputs)
        # Only the multiobjective head predicts the powers the training loss anchors
        assert np.isfinite(float(output.power_ohm_MW_pred)) == predicts_powers
        assert np.isfinite(float(output.power_radiated_MW_pred)) == predicts_powers


def test_mlp_feeds_back_its_predicted_wtot():
    """The mlp's dW/dt depends on its own state, without that feedback a rollout is an open-loop integrator."""
    normalizer = make_normalizer("power_balance", "engineering", "none", None, DEVICE_NAMES, target_idx=0, prng_seed=0)
    mlp_untrained = PowerBalanceMLP.init("dd-mlp", SMALL_NN_CONFIG, normalizer, None)
    # A random last layer in place of the zero init, as training leaves it
    last_layer_random = random_linear(mlp_untrained.nn.layers[-1])
    mlp = eqx.tree_at(lambda module: module.nn.layers[-1], mlp_untrained, last_layer_random)
    inputs = scalar_inputs()

    state_dot_low, _ = mlp(PowerBalance.State(energy_mhd_MJ=jnp.asarray(0.05)), inputs)
    state_dot_high, _ = mlp(PowerBalance.State(energy_mhd_MJ=jnp.asarray(0.5)), inputs)

    assert float(state_dot_low.energy_mhd_MJ) != float(state_dot_high.energy_mhd_MJ)


@pytest.mark.parametrize("feature_set", ["engineering", "dimensionless-fgw"])
def test_untrained_data_driven_models_hold_stored_energy(feature_set):
    """Last layer of the mlp and of the transformer head starts at zero, so dW/dt is 0 before any training step"""
    normalizer = make_normalizer("power_balance", feature_set, "none", None, DEVICE_NAMES, target_idx=0, prng_seed=0)
    inputs = scalar_inputs()
    mlp = PowerBalanceMLP.init("dd-mlp", SMALL_NN_CONFIG, normalizer, None)
    mlp_state_dot, _ = mlp(PowerBalance.State(energy_mhd_MJ=jnp.asarray(0.3)), inputs)
    assert float(mlp_state_dot.energy_mhd_MJ) == 0.0

    transformer = make_transformer(random_head=False, feature_set=feature_set)
    observations = transformer_observations(np.ones(N_HISTORY_STEPS, dtype=bool))
    transformer_state = transformer.initial_state(observations)
    transformer_state_dot, _ = transformer(transformer_state, inputs)
    assert float(transformer_state_dot.energy_mhd_MJ) == 0.0


#####################
# Grouped optimizer #
#####################


class FakeSubmodule(eqx.Module):
    nn: eqx.nn.MLP


class FakeModule(eqx.Module):
    taue_predictor: FakeSubmodule
    p_oh_predictor: FakeSubmodule
    p_rad_predictor: FakeSubmodule


OPTIMIZER_CONFIG = {
    "lr0": 1e-3,
    "lrf_frac": 0.01,
    "warmup_steps": 0,
    "warmup_start_frac": 1.0,
    "transition_steps": 100,
    "decay_rate": 0.9,
    "weight_decay": 0.0,
    **ADAMW_DEFAULTS,
    "submodule_lr_factors": {"p_oh_predictor": 0.1, "p_rad_predictor": 0.1},
}


def _make_fake_module() -> FakeModule:
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(0), 3)
    return FakeModule(
        taue_predictor=FakeSubmodule(eqx.nn.MLP(2, 1, 8, 2, key=k1)),
        p_oh_predictor=FakeSubmodule(eqx.nn.MLP(2, 1, 8, 2, key=k2)),
        p_rad_predictor=FakeSubmodule(eqx.nn.MLP(2, 1, 8, 2, key=k3)),
    )


def _first_step_updates(optimizer, trainable):
    opt_state = optimizer.init(trainable)
    grads = jax.tree.map(jnp.ones_like, trainable)
    updates, _ = optimizer.update(grads, opt_state, trainable)
    return updates


def test_grouped_adamw_scales_submodule_updates():
    # Adam normalizes the first-step update to the learning rate, so the
    # update ratio between groups is exactly the configured factor
    trainable, _ = make_partition_by_members(lambda m: m)(_make_fake_module())
    updates = _first_step_updates(make_grouped_exponential_adamw(OPTIMIZER_CONFIG), trainable)

    u_taue = jnp.abs(updates.taue_predictor.nn.layers[0].weight).mean()
    for submodule in ("p_oh_predictor", "p_rad_predictor"):
        u_sub = jnp.abs(getattr(updates, submodule).nn.layers[0].weight).mean()
        assert np.isclose(float(u_sub / u_taue), 0.1, atol=1e-3)


def test_grouped_adamw_falls_back_to_plain_adamw():
    trainable, _ = make_partition_by_members(lambda m: m)(_make_fake_module())

    # The grouped state is a partition keyed by label, the plain adamw state is not
    grouped_state = make_grouped_exponential_adamw(OPTIMIZER_CONFIG).init(trainable)
    assert hasattr(grouped_state, "inner_states")

    for optimizer_config in (
        {k: v for k, v in OPTIMIZER_CONFIG.items() if k != "submodule_lr_factors"},
        {**OPTIMIZER_CONFIG, "submodule_lr_factors": {}},
        {**OPTIMIZER_CONFIG, "submodule_lr_factors": {"p_oh_predictor": 1.0, "p_rad_predictor": 1.0}},
    ):
        plain_state = make_grouped_exponential_adamw(optimizer_config).init(trainable)
        assert not hasattr(plain_state, "inner_states")


def test_grouped_adamw_labels_transfer_partition():
    # Transfer mode trains only last-layer leaves, the rest of the pytree is
    # None. Path labeling must still find the submodule leaves.
    model = _make_fake_module()
    partition_fn = make_partition_by_members(
        lambda m: [
            m.taue_predictor.nn.layers[-1].weight,
            m.p_oh_predictor.nn.layers[-1].weight,
        ]
    )
    trainable, _ = partition_fn(model)
    updates = _first_step_updates(make_grouped_exponential_adamw(OPTIMIZER_CONFIG), trainable)

    u_taue = jnp.abs(updates.taue_predictor.nn.layers[-1].weight).mean()
    u_p_oh = jnp.abs(updates.p_oh_predictor.nn.layers[-1].weight).mean()
    assert np.isclose(float(u_p_oh / u_taue), 0.1, atol=1e-3)


def test_scaling_law_coefficients_skip_weight_decay():
    """With zero gradients the AdamW step is pure weight decay, which the NNs take and the coefficients of the scaling laws do not."""
    p_oh, p_rad = make_submodules()
    normalizer = make_normalizer("power_balance", "dimensionless-fgw", "none", None, DEVICE_NAMES, target_idx=0, prng_seed=0)
    model = PowerBalanceSciMLTaueScalingLaw.init("sciml-taue-scalinglaw", SMALL_NN_CONFIG, normalizer, (p_oh, p_rad))
    trainable, _ = make_partition_by_members(lambda m: m)(model)
    optimizer = PowerBalanceTRB.get_optimizer({**OPTIMIZER_CONFIG, "weight_decay": 0.1})
    opt_state = optimizer.init(trainable)
    zero_grads = jax.tree.map(jnp.zeros_like, trainable)

    updates, _ = optimizer.update(zero_grads, opt_state, trainable)

    for name in SCALING_LAW_FIELDS:
        scaling_updates = getattr(updates.taue_predictor, name)
        assert all(float(update) == 0.0 for update in scaling_updates.values())
    assert float(jnp.abs(updates.taue_predictor.blend_nn.layers[0].weight).max()) > 0.0
    assert float(jnp.abs(updates.p_oh_predictor.nn.layers[0].weight).max()) > 0.0


def test_transformer_layer_norms_skip_weight_decay():
    """With zero gradients the AdamW step is pure weight decay, which the attention and the head take and the LayerNorms do not."""
    model = make_transformer()
    trainable, _ = make_partition_by_members(lambda m: m.trainable_leaves(False, []))(model)
    optimizer = PowerBalanceTRB.get_optimizer({**OPTIMIZER_CONFIG, "weight_decay": 0.1})
    opt_state = optimizer.init(trainable)
    zero_grads = jax.tree.map(jnp.zeros_like, trainable)

    updates, _ = optimizer.update(zero_grads, opt_state, trainable)

    for name in LAYER_NORM_FIELDS:
        norm_updates = getattr(updates.block, name)
        assert float(jnp.abs(norm_updates.weight).max()) == 0.0
        assert float(jnp.abs(norm_updates.bias).max()) == 0.0
    assert float(jnp.abs(updates.block.attention.value_proj.weight).max()) > 0.0
    assert float(jnp.abs(updates.block.feedforward.layers[0].weight).max()) > 0.0
    assert float(jnp.abs(updates.head.layers[0].weight).max()) > 0.0
