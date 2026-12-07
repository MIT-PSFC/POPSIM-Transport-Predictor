import abc

import equinox as eqx
from jaxtyping import ArrayLike

from transport_study.modules.normalization import InputNormalizer
from transport_study.modules.power_balance.module import (
    PowerBalance,
    TauePredictorOutputs,
)
from transport_study.modules.power_balance.p_oh.module import OhmicPower
from transport_study.modules.power_balance.p_rad.module import RadiatedPower

MIN_TAUE = 0.001  # Minimum reasonable value for tau_e [s]
MAX_TAUE = 0.8  # Maximum reasonable value for tau_e [s]


class PowerBalanceSciMLTaue(PowerBalance):
    """Base of the tau_e models, dW/dt = P_aux + P_oh - P_rad - Wtot / tau_e with predicted P_oh and P_rad.

    Subclasses declare the submodule fields and implement predict_taue.
    Note that while we are including most of the same terms,
    this tau_E is not quite the same as in H89 and H98 scaling laws.
    Here we say the tau_E is based on total energy for only the conducted power, while
    ITER89-P and IPB98(y,2) define tau_E with the loss power P_heat - dW/dt,
    radiation not subtracted, and for only the thermal energy.
    """

    p_oh_predictor: eqx.AbstractVar[OhmicPower]
    p_rad_predictor: eqx.AbstractVar[RadiatedPower]

    @abc.abstractmethod
    def predict_taue(self, inputs: InputNormalizer.Inputs, power_ohm_MW: ArrayLike) -> TauePredictorOutputs:
        """tau_e from the physical inputs and the predicted ohmic power."""

    def __call__(self, state: PowerBalance.State, inputs: InputNormalizer.Inputs) -> tuple[PowerBalance.State, PowerBalance.Output]:
        # Submodules take physical inputs and normalize internally with their own stats
        p_oh_predictor_output = self.p_oh_predictor(inputs)
        p_rad_predictor_output = self.p_rad_predictor(inputs)
        power_ohm_MW = p_oh_predictor_output.power_ohm_MW_pred
        power_radiated_MW = p_rad_predictor_output.power_radiated_MW_pred

        taue_predictor_output = self.predict_taue(inputs, power_ohm_MW)
        energy_mhd_MJ = self.positive_wtot(state.energy_mhd_MJ)
        P_cond_MW = energy_mhd_MJ / taue_predictor_output.taue_pred
        P_abs_MW = inputs.power_additional_MW + power_ohm_MW
        energy_mhd_MJ_dot = self.bound_wtot_dot(state.energy_mhd_MJ, P_abs_MW - P_cond_MW - power_radiated_MW)

        state_dot = PowerBalance.State(energy_mhd_MJ=energy_mhd_MJ_dot)
        output = PowerBalance.Output(
            energy_mhd_MJ_pred=energy_mhd_MJ,
            P_cond_MW=P_cond_MW,
            taue_predictor_output=taue_predictor_output,
            power_ohm_MW_pred=power_ohm_MW,
            power_radiated_MW_pred=power_radiated_MW,
        )
        return state_dot, output
