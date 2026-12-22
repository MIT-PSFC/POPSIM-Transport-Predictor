"""Tests of the tau_e power balance step, with and without a dedicated P_rad"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from transport_study.modules.normalization import (
    make_normalizer,
    stored_energy_bohm_time_s,
)
from transport_study.modules.power_balance.module import (
    FREEZABLE_SUBMODULES,
    PowerBalance,
)
from transport_study.modules.power_balance.sciml_taue import bound_taue
from transport_study.modules.power_balance.sciml_taue_nn import (
    BOHM_MULTIPLE_START,
    PowerBalanceSciMLTaueNN,
)
from transport_study.modules.power_balance.sciml_taue_scalinglaw import (
    PowerBalanceSciMLTaueScalingLaw,
)
from transport_study.tests.modules.power_balance.small_models import (
    DEVICE_NAMES,
    INPUT_SCALARS,
    SMALL_NN_CONFIG,
    make_submodules,
    scalar_inputs,
)

# A Bohm set, whose untrained networks start near the measured tau_e and powers
FEATURE_SET = "dimensionless-fgw"


def _tau_e_models(submodules: tuple) -> list[PowerBalance]:
    normalizer = make_normalizer("power_balance", FEATURE_SET, "none", None, DEVICE_NAMES, target_idx=0, prng_seed=0)
    return [
        PowerBalanceSciMLTaueNN.init("sciml-taue-nn", SMALL_NN_CONFIG, normalizer, submodules),
        PowerBalanceSciMLTaueScalingLaw.init("sciml-taue-scalinglaw", SMALL_NN_CONFIG, normalizer, submodules),
    ]


def test_step_without_dedicated_p_rad_drops_only_radiated_power():
    """Both steps share P_oh and tau_e, so their dW/dt differ by the predicted P_rad alone"""
    p_oh, p_rad = make_submodules(FEATURE_SET)
    inputs = scalar_inputs()
    # Where the untrained powers and Wtot / tau_e keep dW/dt between the knees of its bound
    state = PowerBalance.State(energy_mhd_MJ=jnp.asarray(0.3))
    p_rad_output = p_rad(inputs, state.energy_mhd_MJ)
    power_radiated_MW = float(p_rad_output.power_radiated_MW_pred)
    assert power_radiated_MW > 0.1

    for model_dedicated, model_classic in zip(_tau_e_models((p_oh, p_rad)), _tau_e_models((p_oh, None)), strict=True):
        state_dot_dedicated, output_dedicated = model_dedicated(state, inputs)
        state_dot_classic, output_classic = model_classic(state, inputs)
        energy_dot_dedicated = float(state_dot_dedicated.energy_mhd_MJ)
        energy_dot_classic = float(state_dot_classic.energy_mhd_MJ)
        P_cond_MW = float(output_classic.P_cond_MW)
        assert P_cond_MW == pytest.approx(float(output_dedicated.P_cond_MW))

        # dW/dt = P_aux + P_oh - Wtot / tau_e, less P_rad with a dedicated P_rad.
        # The dW/dt bound returns a value between its knees unchanged
        power_absorbed_MW = float(inputs.power_additional_MW) + float(output_classic.power_ohm_MW_pred)
        energy_dot_raw_classic = power_absorbed_MW - P_cond_MW
        assert energy_dot_classic == pytest.approx(energy_dot_raw_classic, rel=1e-12)
        assert energy_dot_classic - energy_dot_dedicated == pytest.approx(power_radiated_MW, rel=1e-12)
        # Nothing predicts the radiated power, so the anchor has nothing to read
        assert np.isnan(output_classic.power_radiated_MW_pred)


def test_trainable_leaves_without_dedicated_p_rad_hold_no_p_rad():
    p_oh, _ = make_submodules(FEATURE_SET)
    for model in _tau_e_models((p_oh, None)):
        trainable = model.trainable_leaves(transfer=False, freeze_submodules=[])
        assert sorted(trainable) == ["normalizer", "p_oh_predictor", "taue_predictor"]
        frozen = model.trainable_leaves(transfer=False, freeze_submodules=list(FREEZABLE_SUBMODULES))
        assert sorted(frozen) == ["normalizer", "taue_predictor"]
        # A transfer finetune adds the last layer of the one submodule to the tau_e leaves
        taue_leaves = model.taue_trainable_leaves(transfer=True)
        transfer_leaves = model.trainable_leaves(transfer=True, freeze_submodules=[])
        assert len(transfer_leaves) == len(taue_leaves) + 2


def test_every_device_embedding_trains_unless_submodule_frozen():
    """The embedding of the model and those of its unfrozen submodules are selected"""

    def _leaf_ids(leaves) -> set[int]:
        return {id(leaf) for leaf in jax.tree.leaves(leaves)}

    p_oh, p_rad = make_submodules("dimensionless-embedding")
    normalizer = make_normalizer("power_balance", "dimensionless-embedding", "none", None, DEVICE_NAMES, target_idx=0, prng_seed=0)
    model = PowerBalanceSciMLTaueNN.init("sciml-taue-nn", SMALL_NN_CONFIG, normalizer, (p_oh, p_rad))
    embedding_ids = _leaf_ids(normalizer.trainable_leaves())
    p_oh_embedding_ids = _leaf_ids(p_oh.normalizer.trainable_leaves())
    assert embedding_ids and p_oh_embedding_ids

    trainable_ids = _leaf_ids(model.trainable_leaves(transfer=False, freeze_submodules=[]))
    assert embedding_ids | p_oh_embedding_ids <= trainable_ids
    frozen_ids = _leaf_ids(model.trainable_leaves(transfer=False, freeze_submodules=list(FREEZABLE_SUBMODULES)))
    assert embedding_ids <= frozen_ids
    assert not p_oh_embedding_ids & frozen_ids


def test_bohm_taue_network_starts_at_multiple_of_bohm_time():
    """Under a Bohm feature set a zero network output gives tau_e = BOHM_MULTIPLE_START Bohm times at the state stored energy"""
    submodules = make_submodules(FEATURE_SET)
    normalizer = make_normalizer("power_balance", FEATURE_SET, "none", None, DEVICE_NAMES, target_idx=0, prng_seed=0)
    model = PowerBalanceSciMLTaueNN.init("sciml-taue-nn", SMALL_NN_CONFIG, normalizer, submodules)
    last_layer = model.taue_predictor.nn.layers[-1]
    model = eqx.tree_at(
        lambda m: (m.taue_predictor.nn.layers[-1].weight, m.taue_predictor.nn.layers[-1].bias),
        model,
        (jnp.zeros_like(last_layer.weight), jnp.zeros_like(last_layer.bias)),
    )
    inputs = scalar_inputs()
    energy_mhd_MJ = 1.0
    state = PowerBalance.State(energy_mhd_MJ=jnp.asarray(energy_mhd_MJ))

    _, output = model(state, inputs)

    bohm_time_s = stored_energy_bohm_time_s(
        energy_mhd_MJ,
        INPUT_SCALARS["n_e_line_average_1e20"],
        INPUT_SCALARS["b_geo"],
        INPUT_SCALARS["geometric_axis_r"],
        INPUT_SCALARS["minor_radius"],
        INPUT_SCALARS["elongation_volumetric"],
    )
    taue_expected_s = bound_taue(BOHM_MULTIPLE_START * bohm_time_s)
    # Inside the bounds of tau_e, so the product is returned unchanged
    assert 0.01 < float(taue_expected_s) < 0.5
    np.testing.assert_allclose(output.P_cond_MW, energy_mhd_MJ / taue_expected_s, rtol=1e-6)
    np.testing.assert_allclose(taue_expected_s, BOHM_MULTIPLE_START * bohm_time_s, rtol=1e-9)
