import abc
from typing import ClassVar

import equinox as eqx
from jaxtyping import ArrayLike

from transport_study.modules.normalization import InputNormalizer
from transport_study.modules.power_balance.module import (
    FREEZABLE_SUBMODULES,
    PowerBalance,
    TauePredictorOutputs,
)
from transport_study.modules.power_balance.p_oh.module import OhmicPower
from transport_study.modules.power_balance.p_rad.module import RadiatedPower

MIN_TAUE = 0.001  # Minimum reasonable value for tau_e [s]
MAX_TAUE = 0.8  # Maximum reasonable value for tau_e [s]


class PowerBalanceSciMLTaue(PowerBalance):
    """Base of the tau_e models, dW/dt = P_aux + P_oh - Wtot / tau_e with a predicted P_oh, less a predicted P_rad when it has one.

    Subclasses declare the submodule fields and implement predict_taue.
    With a dedicated P_rad (a p_rad_predictor) tau_E covers the conducted power alone,
    which is not quite the tau_E of the H89 and H98 scaling laws:
    ITER89-P and IPB98(y,2) define tau_E with the loss power P_heat - dW/dt,
    radiation not subtracted, and for only the thermal energy.
    Without one (p_rad_predictor None) the step is dW/dt = P_aux + P_oh - Wtot / tau_e,
    so tau_E counts radiation as a loss like the scaling laws do, still on the total energy.
    """

    PARADIGM: ClassVar[str] = "sciml"
    TAKES_SUBMODULES: ClassVar[bool] = True
    # The measured powers, so the submodule predictions stay close to them while the whole model trains on Wtot
    ANCHORED_SIGNALS: ClassVar[tuple[str, ...]] = ("power_ohm_MW", "power_radiated_MW")

    p_oh_predictor: eqx.AbstractVar[OhmicPower]
    # None in a case without a dedicated P_rad
    p_rad_predictor: eqx.AbstractVar[RadiatedPower | None]

    @abc.abstractmethod
    def predict_taue(self, inputs: InputNormalizer.Inputs, power_ohm_MW: ArrayLike) -> TauePredictorOutputs:
        """tau_e from the physical inputs and the predicted ohmic power."""

    @abc.abstractmethod
    def taue_trainable_leaves(self, transfer: bool) -> list | dict:
        """Trainable leaves of the tau_e predictor, as a list of its last-layer analog in a transfer finetune"""

    def trainable_leaves(self, transfer: bool, freeze_submodules: list[str]) -> list | dict:
        # The submodules the model holds and the case does not freeze
        trained_submodules = {
            name: getattr(self, name) for name in FREEZABLE_SUBMODULES if name not in freeze_submodules and getattr(self, name) is not None
        }
        if transfer:
            last_layer_leaves = self.taue_trainable_leaves(transfer)
            for submodule in trained_submodules.values():
                last_layer_leaves += [submodule.nn.layers[-1].weight, submodule.nn.layers[-1].bias]
            return last_layer_leaves
        trainable_leaves = {name: eqx.filter(submodule.nn, eqx.is_inexact_array) for name, submodule in trained_submodules.items()}
        trainable_leaves["taue_predictor"] = self.taue_trainable_leaves(transfer)
        return trainable_leaves

    def __call__(self, state: PowerBalance.State, inputs: InputNormalizer.Inputs) -> tuple[PowerBalance.State, PowerBalance.Output]:
        # Submodules take physical inputs and normalize internally with their own stats
        p_oh_predictor_output = self.p_oh_predictor(inputs)
        power_ohm_MW = p_oh_predictor_output.power_ohm_MW_pred

        taue_predictor_output = self.predict_taue(inputs, power_ohm_MW)
        energy_mhd_MJ = self.positive_wtot(state.energy_mhd_MJ)
        P_cond_MW = energy_mhd_MJ / taue_predictor_output.taue_pred
        P_abs_MW = inputs.power_additional_MW + power_ohm_MW
        # Without a dedicated P_rad the radiated power is part of Wtot / tau_e and no prediction of it exists
        P_loss_MW = P_cond_MW
        power_radiated_MW = float("nan")
        if self.p_rad_predictor is not None:
            p_rad_predictor_output = self.p_rad_predictor(inputs)
            power_radiated_MW = p_rad_predictor_output.power_radiated_MW_pred
            P_loss_MW = P_cond_MW + power_radiated_MW
        energy_mhd_MJ_dot = self.bound_wtot_dot(state.energy_mhd_MJ, P_abs_MW - P_loss_MW)

        state_dot = PowerBalance.State(energy_mhd_MJ=energy_mhd_MJ_dot)
        output = PowerBalance.Output(
            energy_mhd_MJ_pred=energy_mhd_MJ,
            P_cond_MW=P_cond_MW,
            taue_predictor_output=taue_predictor_output,
            power_ohm_MW_pred=power_ohm_MW,
            power_radiated_MW_pred=power_radiated_MW,
        )
        return state_dot, output
