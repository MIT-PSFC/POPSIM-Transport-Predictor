from typing import ClassVar

import chex
import equinox as eqx
import jax
from jaxtyping import ArrayLike
from popsim.module_base import TimeIndepModule

from transport_study.modules.model_types import (
    DeclaresModelTypes,
    mlp_parameter_count,
)
from transport_study.modules.normalization import (
    MAX_FEATURE_COUNT,
    InputNormalizer,
    network_input_count,
    variable_arrays,
)
from transport_study.modules.power_balance.module import PowerBalance
from transport_study.modules.power_balance.scalar_power import radiated_power_MW


class RadiatedPower(TimeIndepModule, DeclaresModelTypes):
    """Model that predicts radiated power from plasma parameters.

    P_rad is the bremsstrahlung power of the plasma times a multiplier, the exponential of the network output,
    see scalar_power.radiated_power_MW.

    Consumes PHYSICAL inputs and the stored energy, and builds its network inputs internally with its normalizer,
    so its NN weights and normalization statistics always travel together through checkpoints
    (standalone training, submodule restore, and transfer learning all round-trip both).
    The stored energy is the state of the model that holds it as a submodule,
    and the measured one in standalone training.
    """

    # A prereq component of the SciML tau_E models, no study compares it as a model
    PARADIGM: ClassVar[str | None] = None
    MODEL_TYPES: ClassVar[dict[str, str]] = {"p_rad": "P_rad component"}
    WIDTH_HYPERPARAMETERS: ClassVar[dict[str, int]] = {"nn_width": 1}
    # No hidden layer is narrower than the inputs of the network under any feature set
    WIDTH_FLOORS: ClassVar[dict[str, int]] = {"nn_width": MAX_FEATURE_COUNT["power_balance"]}

    nn: eqx.Module
    normalizer: InputNormalizer

    # Physical inputs plus the device index, which selects the normalization statistics and the number of the device embedding
    Inputs = InputNormalizer.Inputs

    @chex.dataclass
    class Output:
        power_radiated_MW_pred: float
        debug_info: dict

    def __call__(self, inputs: InputNormalizer.Inputs, energy_mhd_MJ: ArrayLike | None = None) -> Output:
        if not isinstance(inputs, InputNormalizer.Inputs):
            # Standalone training feeds a dataloader batch of raw dataset variables, the measured stored energy among them
            measured = variable_arrays(inputs)
            energy_mhd_MJ = measured["energy_mhd_MJ"]
            inputs = InputNormalizer.inputs_from_dict(measured)

        energy_floored_MJ = PowerBalance.positive_wtot(energy_mhd_MJ)
        features = self.normalizer(inputs, energy_floored_MJ)
        nn_out = self.nn(features).squeeze()
        power_radiated_MW_pred = radiated_power_MW(nn_out, inputs, energy_floored_MJ)

        output = RadiatedPower.Output(
            power_radiated_MW_pred=power_radiated_MW_pred,
            debug_info={
                "nn_out": nn_out,
            },
        )

        return output

    @classmethod
    def trainable_parameter_count(cls, model_type: str, model_init_config: dict) -> int:
        n_features = network_input_count("power_balance", model_init_config["data_normalization"])
        return mlp_parameter_count(n_features, 1, model_init_config["nn_width"], model_init_config["nn_depth"])

    @classmethod
    def init(cls, model_type: str, model_init_config: dict, normalizer: InputNormalizer) -> "RadiatedPower":
        nn = eqx.nn.MLP(
            in_size=normalizer.n_features,
            out_size=1,
            width_size=model_init_config["nn_width"],
            depth=model_init_config["nn_depth"],
            key=jax.random.PRNGKey(model_init_config["prng_seed"]),
        )
        return cls(model_type=model_type, nn=nn, normalizer=normalizer)
