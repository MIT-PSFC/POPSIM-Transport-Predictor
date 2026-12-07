import jax
import jax.numpy as jnp
import xarray as xr
from popsim.ml.rtd_mlp import Activation, RtdMLP

from transport_study.modules.normalization import FeatureNormalizer
from transport_study.modules.profile_predictor.module import (
    N_NN_INPUTS,
    Inputs,
    Outputs,
    ProfilePredictor,
    static_rhogrid,
)


class ProfilePredictorMLP(ProfilePredictor):
    def __init__(
        self,
        nn_width: int,
        nn_depth: int,
        rhogrid: tuple,
        key: jax.random.PRNGKey,
        normalizer: FeatureNormalizer,
    ):
        rhogrid_tuple = static_rhogrid(rhogrid)
        self.normalizer = normalizer

        key, subkey = jax.random.split(key)
        self.nn = RtdMLP(
            in_size=N_NN_INPUTS,
            out_size=(len(rhogrid_tuple) * 2) + 2,  # +2 for the correction factors
            width_size=nn_width,
            depth=nn_depth,
            activation=Activation.RELU,
            final_activation=Activation.IDENTITY,
            key=subkey,
        )
        self.rhogrid = rhogrid_tuple

    def __call__(self, inputs: Inputs | xr.Dataset, debug: bool = False) -> Outputs:
        if isinstance(inputs, xr.Dataset):
            inputs = Inputs.from_dataset(inputs, jnp.array(self.rhogrid))

        nn_inputs = self.normalizer(inputs.nn_inputs, inputs.ds_source_idx)
        # Profile values directly on the rhogrid
        nn_outputs = self.nn(nn_inputs)
        return self.assemble_profile_outputs(nn_outputs)
