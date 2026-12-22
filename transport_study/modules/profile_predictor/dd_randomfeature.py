from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import xarray as xr
from jaxtyping import Array, ArrayLike
from popsim.ml import DataLoader
from popsim.ml.rtd_mlp import Activation, RtdMLP

from transport_study.config import N_RHO_POINTS
from transport_study.modules.model_types import (
    NN_INIT_DEFAULTS,
    linear_parameter_count,
)
from transport_study.modules.normalization import InputNormalizer
from transport_study.modules.profile_predictor.module import (
    Inputs,
    Outputs,
    ProfilePredictor,
    static_rhogrid,
)
from transport_study.modules.reservoir_weights import scaled_to_spectral_radius

# The per-sample reservoir states ProfilePredictorTRB.model_init caches on the training and validation loaders,
# and the fingerprint of the frozen leaves that made them (ProfilePredictorRandomFeature.frozen_fingerprint)
RESERVOIR_DIM = "reservoir"
RESERVOIR_STATE_VAR = "reservoir_state"
RESERVOIR_FINGERPRINT_VAR = "reservoir_fingerprint"
# Reduction-order noise moves the fingerprint by ~1e-14 of itself.
# Another seed, spectral radius, input scaling or normalizer fit moves it by 1e-5 or more
RESERVOIR_FINGERPRINT_RTOL = 1e-9


class ProfilePredictorRandomFeature(ProfilePredictor):
    """Memoryless random-feature profile predictor

    No echo state network over time: one timeslice of inputs gives one profile, and no state is carried between timeslices.
    Same input/output contract as ProfilePredictorMLP, but instead of an MLP
    the network inputs are expanded through a fixed random reservoir.
    The reservoir state of a timeslice is iterated to a washed-out state with a leaky tanh update,
    and a linear readout (self.nn, an RtdMLP with depth=0) is trained on it.
    The reservoir weights (w_in, w_res, res_bias) are drawn once at init
    and stay frozen: networks holds the readout alone, so trainable_leaves never selects them.
    So the state of a sample never changes during training, but under the embedding feature set:
    model_init caches every sample's state on the loaders (RESERVOIR_STATE_VAR),
    and a batch carrying it skips the reservoir, which dominated the cost of every step.
    The device embedding trains through the reservoir, so its states change every step and none is cached.
    """

    PARADIGM: ClassVar[str] = "dd"
    MODEL_TYPES: ClassVar[dict[str, str]] = {"dd-randomfeature": "Data-driven random features"}
    WIDTH_HYPERPARAMETERS: ClassVar[dict[str, int]] = {"reservoir_size": 1}

    nn: RtdMLP  # Trainable linear readout
    w_in: Array  # Fixed random input weights (reservoir_size, network inputs)
    w_res: Array  # Fixed random recurrent weights (reservoir_size, reservoir_size)
    res_bias: Array  # Fixed random bias (reservoir_size,)
    n_steps: int = eqx.field(static=True)  # Reservoir update iterations before readout
    leak_rate: float = eqx.field(static=True)  # Leaky integration rate in (0, 1]

    @classmethod
    def model_init_defaults(cls, model_type: str) -> dict:
        return {
            "prng_seed": NN_INIT_DEFAULTS["prng_seed"],
            "reservoir_size": 128,  # Fixed random reservoir state dimension
            "spectral_radius": 0.9,  # Contraction factor of the recurrent weights
            "input_scaling": 0.5,  # Scale of the random input weights and bias
            "leak_rate": 1.0,  # Leaky integration rate of the state update
            "n_steps": 20,  # Reservoir iterations before readout
        }

    @classmethod
    def trainable_parameter_count(cls, model_type: str, model_init_config: dict) -> int:
        """Count the parameters of the linear readout, the only trained part beside a device embedding"""
        num_outputs = 2 * N_RHO_POINTS + 2
        return linear_parameter_count(model_init_config["reservoir_size"], num_outputs)

    @classmethod
    def init(
        cls, model_type: str, model_init_config: dict, rhogrid: ArrayLike, normalizer: InputNormalizer, fit_dl: DataLoader | None
    ) -> "ProfilePredictorRandomFeature":
        rhogrid_tuple = static_rhogrid(rhogrid)
        reservoir_size = model_init_config["reservoir_size"]
        input_scaling = model_init_config["input_scaling"]

        prng_key = jax.random.PRNGKey(model_init_config["prng_seed"])
        key_in, key_res, key_bias, key_out = jax.random.split(prng_key, 4)
        w_in = input_scaling * jax.random.uniform(key_in, (reservoir_size, normalizer.n_features), minval=-1.0, maxval=1.0)
        w_res_unscaled = jax.random.normal(key_res, (reservoir_size, reservoir_size))
        w_res = scaled_to_spectral_radius(w_res_unscaled, model_init_config["spectral_radius"])
        res_bias = input_scaling * jax.random.uniform(key_bias, (reservoir_size,), minval=-1.0, maxval=1.0)

        # depth=0 makes RtdMLP a single Linear layer
        nn = RtdMLP(
            in_size=reservoir_size,
            out_size=(len(rhogrid_tuple) * 2) + 2,  # +2 for the correction factors
            width_size=reservoir_size,
            depth=0,
            activation=Activation.RELU,
            final_activation=Activation.IDENTITY,
            key=key_out,
        )
        return cls(
            model_type=model_type,
            rhogrid=rhogrid_tuple,
            normalizer=normalizer,
            nn=nn,
            w_in=w_in,
            w_res=w_res,
            res_bias=res_bias,
            n_steps=model_init_config["n_steps"],
            leak_rate=model_init_config["leak_rate"],
        )

    def networks(self) -> tuple:
        return (self.nn,)

    def reservoir_state(self, nn_inputs: Array) -> Array:
        """Iterate the leaky tanh reservoir update to a washed-out state."""
        drive = self.w_in @ nn_inputs + self.res_bias

        def step(_i, h):
            return (1.0 - self.leak_rate) * h + self.leak_rate * jnp.tanh(drive + self.w_res @ h)

        h0 = jnp.zeros(self.res_bias.shape, dtype=drive.dtype)
        return jax.lax.fori_loop(0, self.n_steps, step, h0)

    def reservoir_state_of(self, inputs: Inputs | xr.Dataset) -> Array:
        """The washed-out reservoir state of one sample's inputs, normalized like the readout sees them."""
        if isinstance(inputs, xr.Dataset):
            inputs = Inputs.from_dataset(inputs, jnp.array(self.rhogrid))
        nn_inputs = self.normalizer(inputs, inputs.energy_mhd_MJ)
        return self.reservoir_state(nn_inputs)

    def frozen_fingerprint(self) -> Array:
        """A positive scalar of the frozen leaves the reservoir state depends on.

        The sum of squares of w_in, res_bias, the diagonal of w_res and the normalizer buffers.
        Every redraw or rescale of the reservoir changes the diagonal,
        and leaving out the rest of w_res keeps the check cheap inside every train step.
        """
        w_res_diagonal = jnp.diagonal(self.w_res)
        normalizer_leaves = [leaf for leaf in jax.tree.leaves(self.normalizer) if eqx.is_inexact_array(leaf)]
        frozen_leaves = [self.w_in, self.res_bias, w_res_diagonal, *normalizer_leaves]
        return sum(jnp.sum(leaf**2) for leaf in frozen_leaves)

    def cached_readout(self, inputs: xr.Dataset) -> Array:
        """The readout of the state model_init cached for this sample, raising when this module's frozen leaves did not make it.

        A checkpoint of another seed restored after model_init leaves the cache stale.
        The check rides on the small readout output:
        on the (reservoir_size,) state it copied every batch's states and cost a quarter of a CPU train step.
        """
        cached_state = inputs[RESERVOIR_STATE_VAR].data
        nn_outputs = self.nn(cached_state)
        cached_fingerprint = inputs[RESERVOIR_FINGERPRINT_VAR].data
        own_fingerprint = self.frozen_fingerprint()
        fingerprint_tolerance = RESERVOIR_FINGERPRINT_RTOL * own_fingerprint
        mask_fingerprint_mismatch = jnp.abs(cached_fingerprint - own_fingerprint) > fingerprint_tolerance
        return eqx.error_if(
            nn_outputs,
            mask_fingerprint_mismatch,
            "The cached reservoir states were made by another reservoir, a checkpoint restored after model_init leaves them stale",
        )

    def __call__(self, inputs: Inputs | xr.Dataset, debug: bool = False) -> Outputs:
        # Profile values directly on the rhogrid
        if isinstance(inputs, xr.Dataset) and RESERVOIR_STATE_VAR in inputs:
            nn_outputs = self.cached_readout(inputs)
        else:
            state = self.reservoir_state_of(inputs)
            nn_outputs = self.nn(state)
        return self.assemble_profile_outputs(nn_outputs)
