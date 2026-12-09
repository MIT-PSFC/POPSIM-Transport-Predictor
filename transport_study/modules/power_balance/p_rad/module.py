from typing import ClassVar

import chex
import equinox as eqx
import jax
import jax.numpy as jnp
from popsim.module_base import TimeIndepModule

from transport_study.modules.model_types import (
    DeclaresModelTypes,
    mlp_parameter_count,
)
from transport_study.modules.normalization import N_FEATURES, InputNormalizer
from transport_study.modules.power_balance.scalar_power import leaky_softplus


class RadiatedPower(TimeIndepModule, DeclaresModelTypes):
    """Model that predicts radiated power from plasma parameters.

    P_rad = ne20 * leaky_softplus(network),
    i.e. the network predicts a per-density radiation factor,
    positive except for the leak that keeps a very negative network learning

    Consumes PHYSICAL inputs and normalizes them internally with its own normalizer,
    so its NN weights and normalization statistics always travel together through checkpoints
    (standalone training, submodule restore, and transfer learning all round-trip both)
    """

    # A prereq component of the SciML tau_E models, no study compares it as a model
    PARADIGM: ClassVar[str | None] = None
    MODEL_TYPES: ClassVar[dict[str, str]] = {"p_rad": "P_rad component"}
    WIDTH_HYPERPARAMETERS: ClassVar[dict[str, int]] = {"nn_width": 1}
    # No hidden layer is narrower than the inputs of the network
    WIDTH_FLOORS: ClassVar[dict[str, int]] = {"nn_width": N_FEATURES}

    nn: eqx.Module
    normalizer: InputNormalizer

    # Physical inputs plus the device index selecting per-device normalization stats
    Inputs = InputNormalizer.Inputs

    @chex.dataclass
    class Output:
        power_radiated_MW_pred: float
        debug_info: dict

    def __call__(self, inputs: InputNormalizer.Inputs) -> Output:
        if not isinstance(inputs, InputNormalizer.Inputs):
            # Standalone training feeds a dataloader batch of raw dataset variables
            inputs = InputNormalizer.inputs_from_dict(inputs)

        features = self.normalizer(inputs)
        nn_out = self.nn(features.to_vec())
        density_magnitude = jnp.abs(inputs.n_e_line_average_1e20)
        radiation_factor = leaky_softplus(nn_out)
        p_rad = (density_magnitude * radiation_factor).squeeze()

        output = RadiatedPower.Output(
            power_radiated_MW_pred=p_rad,
            debug_info={
                "nn_out": nn_out.squeeze(),
            },
        )

        return output

    @classmethod
    def trainable_parameter_count(cls, model_type: str, model_init_config: dict) -> int:
        return mlp_parameter_count(N_FEATURES, 1, model_init_config["nn_width"], model_init_config["nn_depth"])

    @classmethod
    def init(cls, model_type: str, model_init_config: dict, normalizer: InputNormalizer) -> "RadiatedPower":
        nn = eqx.nn.MLP(
            in_size=N_FEATURES,
            out_size=1,
            width_size=model_init_config["nn_width"],
            depth=model_init_config["nn_depth"],
            key=jax.random.PRNGKey(model_init_config["prng_seed"]),
        )
        return cls(model_type=model_type, nn=nn, normalizer=normalizer)
