"""Tests of the tau_e power balance step, with and without a dedicated P_rad"""

import jax.numpy as jnp
import numpy as np
import pytest

from transport_study.modules.normalization import make_normalizer
from transport_study.modules.power_balance.module import (
    FREEZABLE_SUBMODULES,
    PowerBalance,
)
from transport_study.modules.power_balance.sciml_taue_nn import PowerBalanceSciMLTaueNN
from transport_study.modules.power_balance.sciml_taue_scalinglaw import (
    PowerBalanceSciMLTaueScalingLaw,
)
from transport_study.tests.modules.power_balance.small_models import (
    SMALL_NN_CONFIG,
    make_submodules,
    scalar_inputs,
)


def _tau_e_models(submodules: tuple) -> list[PowerBalance]:
    raw_normalizer = make_normalizer("raw", None, 1, target_idx=0)
    return [
        PowerBalanceSciMLTaueNN.init("sciml-taue-nn", SMALL_NN_CONFIG, raw_normalizer, submodules),
        PowerBalanceSciMLTaueScalingLaw.init("sciml-taue-scalinglaw", {}, None, submodules),
    ]


def test_step_without_dedicated_p_rad_drops_only_radiated_power():
    """Both steps share P_oh and tau_e, so their raw dW/dt differ by the predicted P_rad alone"""
    p_oh, p_rad = make_submodules()
    inputs = scalar_inputs()
    # Small enough that Wtot / tau_e of the untrained tau_e network stays off the dW/dt bounds
    state = PowerBalance.State(energy_mhd_MJ=jnp.asarray(0.01))
    p_rad_output = p_rad(inputs)
    power_radiated_MW = float(p_rad_output.power_radiated_MW_pred)
    assert power_radiated_MW > 0.1

    for model_dedicated, model_classic in zip(_tau_e_models((p_oh, p_rad)), _tau_e_models((p_oh, None)), strict=True):
        state_dot_dedicated, output_dedicated = model_dedicated(state, inputs)
        state_dot_classic, output_classic = model_classic(state, inputs)
        energy_dot_dedicated = float(state_dot_dedicated.energy_mhd_MJ)
        energy_dot_classic = float(state_dot_classic.energy_mhd_MJ)
        P_cond_MW = float(output_classic.P_cond_MW)
        assert P_cond_MW == pytest.approx(float(output_dedicated.P_cond_MW))

        # dW/dt = P_aux + P_oh - Wtot / tau_e, less P_rad with a dedicated P_rad, both through the shared dW/dt bound
        power_absorbed_MW = float(inputs.power_additional_MW) + float(output_classic.power_ohm_MW_pred)
        energy_dot_raw_classic = power_absorbed_MW - P_cond_MW
        energy_dot_raw_dedicated = energy_dot_raw_classic - power_radiated_MW
        energy_dot_expected_classic = float(PowerBalance.bound_wtot_dot(state.energy_mhd_MJ, energy_dot_raw_classic))
        energy_dot_expected_dedicated = float(PowerBalance.bound_wtot_dot(state.energy_mhd_MJ, energy_dot_raw_dedicated))
        assert energy_dot_classic == pytest.approx(energy_dot_expected_classic)
        assert energy_dot_dedicated == pytest.approx(energy_dot_expected_dedicated)
        assert energy_dot_classic - energy_dot_dedicated > 0.5 * power_radiated_MW
        # Nothing predicts the radiated power, so the anchor has nothing to read
        assert np.isnan(output_classic.power_radiated_MW_pred)


def test_trainable_leaves_without_dedicated_p_rad_hold_no_p_rad():
    p_oh, _ = make_submodules()
    for model in _tau_e_models((p_oh, None)):
        trainable = model.trainable_leaves(transfer=False, freeze_submodules=[])
        assert sorted(trainable) == ["p_oh_predictor", "taue_predictor"]
        frozen = model.trainable_leaves(transfer=False, freeze_submodules=list(FREEZABLE_SUBMODULES))
        assert sorted(frozen) == ["taue_predictor"]
        # A transfer finetune adds the last layer of the one submodule to the tau_e leaves
        taue_leaves = model.taue_trainable_leaves(transfer=True)
        transfer_leaves = model.trainable_leaves(transfer=True, freeze_submodules=[])
        assert len(transfer_leaves) == len(taue_leaves) + 2
