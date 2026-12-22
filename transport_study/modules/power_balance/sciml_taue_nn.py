from typing import ClassVar

import equinox as eqx
import jax
from jaxtyping import Array, ArrayLike
from popsim.math_utils import identity_clamp

from transport_study.modules.model_types import mlp_parameter_count
from transport_study.modules.normalization import (
    BOHM_FEATURE_SETS,
    MAX_FEATURE_COUNT,
    InputNormalizer,
    network_input_count,
    stored_energy_bohm_time_s,
)
from transport_study.modules.power_balance.module import (
    BOUND_CLAMP_WIDTH_FRAC,
    TauePredictorOutputs,
    log_head_multiplier,
)
from transport_study.modules.power_balance.p_oh.module import OhmicPower
from transport_study.modules.power_balance.p_rad.module import RadiatedPower
from transport_study.modules.power_balance.sciml_taue import (
    MAX_TAUE,
    MIN_TAUE,
    PowerBalanceSciMLTaue,
    bound_taue,
)

# tau_E over the Bohm time at a zero network output of the Bohm head.
# The median over the measured energy balance is 6.5 to 15 on the four devices
BOHM_MULTIPLE_START = 10.0


class TaueNN(eqx.Module):
    """tau_e from an NN over the network input features, bounded to [MIN_TAUE, MAX_TAUE]

    Under the engineering feature set the network output is tau_e itself [s] between the knees of identity_clamp,
    BOUND_CLAMP_WIDTH_FRAC of the range inside each bound, and approaches the bound exponentially beyond.
    Under a Bohm feature set (predicts_bohm_multiple) the output is the logarithm of tau_e over BOHM_MULTIPLE_START Bohm times,
    so a zero output gives tau_e = BOHM_MULTIPLE_START tau_B, and the product goes through bound_taue.
    """

    nn: eqx.Module
    predicts_bohm_multiple: bool = eqx.field(static=True)

    def __call__(self, feature_vec: Array, bohm_time_s: ArrayLike) -> TauePredictorOutputs:
        nn_out = self.nn(feature_vec).squeeze()
        if self.predicts_bohm_multiple:
            start_multiple = log_head_multiplier(nn_out)
            taue_unbounded_s = BOHM_MULTIPLE_START * start_multiple * bohm_time_s
            taue_pred = bound_taue(taue_unbounded_s)
        else:
            width = BOUND_CLAMP_WIDTH_FRAC * (MAX_TAUE - MIN_TAUE)
            taue_pred = identity_clamp(nn_out, MIN_TAUE, MAX_TAUE, width, width)

        output = TauePredictorOutputs(
            taue_pred=taue_pred,
            debug_info={
                "nn_out": nn_out,
            },
        )

        return output


class PowerBalanceSciMLTaueNN(PowerBalanceSciMLTaue):
    MODEL_TYPES: ClassVar[dict[str, str]] = {"sciml-taue-nn": "SciML tau_E NN"}
    WIDTH_HYPERPARAMETERS: ClassVar[dict[str, int]] = {"nn_width": 1}
    # No hidden layer is narrower than the inputs of the network under any feature set
    WIDTH_FLOORS: ClassVar[dict[str, int]] = {"nn_width": MAX_FEATURE_COUNT["power_balance"]}

    taue_predictor: TaueNN
    p_oh_predictor: OhmicPower
    p_rad_predictor: RadiatedPower | None
    normalizer: InputNormalizer

    @classmethod
    def trainable_parameter_count(cls, model_type: str, model_init_config: dict) -> int:
        """Count the parameters of the tau_e network"""
        n_features = network_input_count("power_balance", model_init_config["data_normalization"])
        return mlp_parameter_count(n_features, 1, model_init_config["nn_width"], model_init_config["nn_depth"])

    @classmethod
    def init(
        cls, model_type: str, model_init_config: dict, normalizer: InputNormalizer, submodules: tuple | None
    ) -> "PowerBalanceSciMLTaueNN":
        p_oh_predictor, p_rad_predictor = submodules
        taue_predictor = TaueNN(
            nn=eqx.nn.MLP(
                in_size=normalizer.n_features,
                out_size=1,
                width_size=model_init_config["nn_width"],
                depth=model_init_config["nn_depth"],
                key=jax.random.PRNGKey(model_init_config["prng_seed"]),
            ),
            predicts_bohm_multiple=normalizer.feature_set in BOHM_FEATURE_SETS,
        )
        return cls(
            model_type=model_type,
            taue_predictor=taue_predictor,
            p_oh_predictor=p_oh_predictor,
            p_rad_predictor=p_rad_predictor,
            normalizer=normalizer,
        )

    def taue_trainable_leaves(self, transfer: bool) -> list | dict:
        nn = self.taue_predictor.nn
        if transfer:
            return [nn.layers[-1].weight, nn.layers[-1].bias]
        return eqx.filter(nn, eqx.is_inexact_array)

    def predict_taue(self, inputs: InputNormalizer.Inputs, power_ohm_MW: ArrayLike, energy_mhd_MJ: ArrayLike) -> TauePredictorOutputs:
        # The tau_e NN reads the features of this model, built with the statistics it holds
        feature_vec = self.normalizer(inputs, energy_mhd_MJ)
        bohm_time_s = stored_energy_bohm_time_s(
            energy_mhd_MJ,
            inputs.n_e_line_average_1e20,
            inputs.b_geo,
            inputs.geometric_axis_r,
            inputs.minor_radius,
            inputs.elongation_volumetric,
        )
        return self.taue_predictor(feature_vec, bohm_time_s)
