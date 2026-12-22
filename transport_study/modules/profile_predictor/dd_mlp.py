from typing import ClassVar

import jax
import jax.numpy as jnp
import xarray as xr
from jaxtyping import ArrayLike
from popsim.ml import DataLoader
from popsim.ml.rtd_mlp import Activation, RtdMLP

from transport_study.config import N_RHO_POINTS
from transport_study.modules.model_types import mlp_parameter_count
from transport_study.modules.normalization import (
    MAX_FEATURE_COUNT,
    InputNormalizer,
    network_input_count,
)
from transport_study.modules.profile_predictor.module import (
    Inputs,
    Outputs,
    ProfilePredictor,
    static_rhogrid,
)


class ProfilePredictorMLP(ProfilePredictor):
    PARADIGM: ClassVar[str] = "dd"
    MODEL_TYPES: ClassVar[dict[str, str]] = {"dd-mlp": "Data-driven MLP"}
    WIDTH_HYPERPARAMETERS: ClassVar[dict[str, int]] = {"nn_width": 1}
    # No hidden layer is narrower than the inputs of the network
    WIDTH_FLOORS: ClassVar[dict[str, int]] = {"nn_width": MAX_FEATURE_COUNT["profile"]}

    nn: RtdMLP

    @classmethod
    def trainable_parameter_count(cls, model_type: str, model_init_config: dict) -> int:
        num_outputs = 2 * N_RHO_POINTS + 2
        n_features = network_input_count("profile", model_init_config["data_normalization"])
        return mlp_parameter_count(n_features, num_outputs, model_init_config["nn_width"], model_init_config["nn_depth"])

    @classmethod
    def init(
        cls, model_type: str, model_init_config: dict, rhogrid: ArrayLike, normalizer: InputNormalizer, fit_dl: DataLoader | None
    ) -> "ProfilePredictorMLP":
        rhogrid_tuple = static_rhogrid(rhogrid)
        prng_key = jax.random.PRNGKey(model_init_config["prng_seed"])
        _key, subkey = jax.random.split(prng_key)
        nn = RtdMLP(
            in_size=normalizer.n_features,
            out_size=(len(rhogrid_tuple) * 2) + 2,  # +2 for the correction factors
            width_size=model_init_config["nn_width"],
            depth=model_init_config["nn_depth"],
            activation=Activation.RELU,
            final_activation=Activation.IDENTITY,
            key=subkey,
        )
        return cls(model_type=model_type, rhogrid=rhogrid_tuple, normalizer=normalizer, nn=nn)

    def networks(self) -> tuple:
        return (self.nn,)

    def __call__(self, inputs: Inputs | xr.Dataset, debug: bool = False) -> Outputs:
        if isinstance(inputs, xr.Dataset):
            inputs = Inputs.from_dataset(inputs, jnp.array(self.rhogrid))

        nn_inputs = self.normalizer(inputs, inputs.energy_mhd_MJ)
        # Profile values directly on the rhogrid
        nn_outputs = self.nn(nn_inputs)
        return self.assemble_profile_outputs(nn_outputs)
