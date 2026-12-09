from typing import ClassVar

import equinox as eqx
import jax
from jaxtyping import Array, ArrayLike
from popsim.math_utils import identity_clamp

from transport_study.modules.model_types import mlp_parameter_count
from transport_study.modules.normalization import N_FEATURES, InputNormalizer
from transport_study.modules.power_balance.module import (
    BOUND_CLAMP_WIDTH_FRAC,
    TauePredictorOutputs,
)
from transport_study.modules.power_balance.p_oh.module import OhmicPower
from transport_study.modules.power_balance.p_rad.module import RadiatedPower
from transport_study.modules.power_balance.sciml_taue import (
    MAX_TAUE,
    MIN_TAUE,
    PowerBalanceSciMLTaue,
)


class TaueNN(eqx.Module):
    """tau_e from an NN over the normalized input features, clamped to [min_val, max_val]

    The network output is tau_e itself [s] between the knees of identity_clamp,
    BOUND_CLAMP_WIDTH_FRAC of the range inside each bound, and approaches the bound exponentially beyond.
    """

    nn: eqx.Module
    min_val: float = eqx.field(static=True)
    max_val: float = eqx.field(static=True)

    def __call__(self, feature_vec: Array) -> TauePredictorOutputs:
        nn_out = self.nn(feature_vec)
        width = BOUND_CLAMP_WIDTH_FRAC * (self.max_val - self.min_val)
        bounded = identity_clamp(nn_out, self.min_val, self.max_val, width, width)
        bounded_out = bounded.squeeze()

        output = TauePredictorOutputs(
            taue_pred=bounded_out,
            debug_info={
                "nn_out": nn_out.squeeze(),
            },
        )

        return output


class PowerBalanceSciMLTaueNN(PowerBalanceSciMLTaue):
    MODEL_TYPES: ClassVar[dict[str, str]] = {"sciml-taue-nn": "SciML tau_E NN"}
    WIDTH_HYPERPARAMETERS: ClassVar[dict[str, int]] = {"nn_width": 1}
    # No hidden layer is narrower than the inputs of the network
    WIDTH_FLOORS: ClassVar[dict[str, int]] = {"nn_width": N_FEATURES}

    taue_predictor: TaueNN
    p_oh_predictor: OhmicPower
    p_rad_predictor: RadiatedPower | None
    normalizer: InputNormalizer

    @classmethod
    def trainable_parameter_count(cls, model_type: str, model_init_config: dict) -> int:
        """Count the parameters of the tau_e network"""
        return mlp_parameter_count(N_FEATURES, 1, model_init_config["nn_width"], model_init_config["nn_depth"])

    @classmethod
    def init(
        cls, model_type: str, model_init_config: dict, normalizer: InputNormalizer | None, submodules: tuple | None
    ) -> "PowerBalanceSciMLTaueNN":
        p_oh_predictor, p_rad_predictor = submodules
        taue_predictor = TaueNN(
            nn=eqx.nn.MLP(
                in_size=N_FEATURES,
                out_size=1,
                width_size=model_init_config["nn_width"],
                depth=model_init_config["nn_depth"],
                key=jax.random.PRNGKey(model_init_config["prng_seed"]),
            ),
            min_val=MIN_TAUE,
            max_val=MAX_TAUE,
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

    def predict_taue(self, inputs: InputNormalizer.Inputs, power_ohm_MW: ArrayLike) -> TauePredictorOutputs:
        # The tau_e NN sees this model's own normalized features
        features = self.normalizer(inputs)
        feature_vec = features.to_vec()
        return self.taue_predictor(feature_vec)
