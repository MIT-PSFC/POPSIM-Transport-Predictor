from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp

from transport_study.modules.model_types import mlp_parameter_count, zeroed_linear
from transport_study.modules.normalization import (
    MAX_FEATURE_COUNT,
    InputNormalizer,
    network_input_count,
)
from transport_study.modules.power_balance.module import (
    PowerBalance,
    TauePredictorOutputs,
)


class PowerBalanceMLP(PowerBalance):
    """dW/dt from an MLP over the features of the inputs and the current predicted Wtot.

    The predicted Wtot is the rollout's only feedback, the model's own state as in the tau_e models' Wtot / tau_e.
    Without it dW/dt is a function of the inputs alone,
    an open-loop integrator that accumulates every error over the shot.
    The normalizer builds the NN input from the inputs and Wtot
    and maps the NN output back to dW/dt (network_energy_rate_MW):
    under a Bohm feature set the output is tau_B dln(W)/dt, near 0.1 in magnitude on every device.
    The last layer starts at zero, so an untrained model holds the measured stored energy.
    A Bohm time is a few steps of the data, so a random output near 1 in magnitude takes Wtot to its floor, or dW/dt to its bound, within some steps.
    The rate is W / tau_B times the output and W / tau_B goes as W^2, so a model at the floor gets almost no gradient.
    """

    PARADIGM: ClassVar[str] = "dd"
    MODEL_TYPES: ClassVar[dict[str, str]] = {"dd-mlp": "Data-driven MLP"}
    WIDTH_HYPERPARAMETERS: ClassVar[dict[str, int]] = {"nn_width": 1}
    # No hidden layer is narrower than the inputs of the network under any feature set
    WIDTH_FLOORS: ClassVar[dict[str, int]] = {"nn_width": MAX_FEATURE_COUNT["power_balance"]}

    nn: eqx.Module
    normalizer: InputNormalizer

    def __call__(self, state: PowerBalance.State, inputs: InputNormalizer.Inputs) -> tuple[PowerBalance.State, PowerBalance.Output]:
        energy_mhd_MJ = self.positive_wtot(state.energy_mhd_MJ)
        nn_input = self.normalizer(inputs, energy_mhd_MJ)
        nn_out = self.nn(nn_input).squeeze()
        energy_mhd_MJ_dot_unbounded = self.normalizer.network_energy_rate_MW(nn_out, inputs, energy_mhd_MJ)
        energy_mhd_MJ_dot = self.bound_wtot_dot(state.energy_mhd_MJ, energy_mhd_MJ_dot_unbounded)

        state_dot = PowerBalance.State(energy_mhd_MJ=energy_mhd_MJ_dot)
        output = PowerBalance.Output(
            energy_mhd_MJ_pred=energy_mhd_MJ,
            P_cond_MW=jnp.nan,  # Not predicted in this model
            taue_predictor_output=TauePredictorOutputs(taue_pred=jnp.nan, debug_info={"nn_out": nn_out}),
        )

        return state_dot, output

    @classmethod
    def trainable_parameter_count(cls, model_type: str, model_init_config: dict) -> int:
        n_features = network_input_count("power_balance", model_init_config["data_normalization"])
        return mlp_parameter_count(n_features, 1, model_init_config["nn_width"], model_init_config["nn_depth"])

    @classmethod
    def init(cls, model_type: str, model_init_config: dict, normalizer: InputNormalizer, submodules: tuple | None) -> "PowerBalanceMLP":
        nn = eqx.nn.MLP(
            in_size=normalizer.n_features,
            out_size=1,
            width_size=model_init_config["nn_width"],
            depth=model_init_config["nn_depth"],
            key=jax.random.PRNGKey(model_init_config["prng_seed"]),
        )
        last_layer_zeroed = zeroed_linear(nn.layers[-1])
        nn = eqx.tree_at(lambda mlp: mlp.layers[-1], nn, last_layer_zeroed)
        return cls(model_type=model_type, nn=nn, normalizer=normalizer)

    def trainable_leaves(self, transfer: bool, freeze_submodules: list[str]) -> list | dict:
        if transfer:
            return [self.nn.layers[-1].weight, self.nn.layers[-1].bias]
        return {"nn": eqx.filter(self.nn, eqx.is_inexact_array), "normalizer": self.normalizer.trainable_leaves()}
