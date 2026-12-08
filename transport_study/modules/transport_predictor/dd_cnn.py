from typing import ClassVar

import chex
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike
from popsim import discrete_no_save_field

from transport_study.modules.model_types import NN_INIT_DEFAULTS
from transport_study.modules.normalization import FeatureNormalizer
from transport_study.modules.profile_predictor.module import static_rhogrid
from transport_study.modules.transport_predictor.module import (
    N_TRANSPORT_NN_INPUTS,
    Inputs,
    Output,
    TransportPredictorDataDriven,
    peak_normalized_rows,
    zeroed_linear,
)

# Output channels of the two convolution blocks over the profile
CONV_CHANNELS = (16, 32)
CONV_KERNEL_SIZE = 3
POOL_SIZE = 2
# use_ceil keeps a last window shorter than POOL_SIZE, so no point of the profile is dropped
PROFILE_POOL = eqx.nn.MaxPool1d(kernel_size=POOL_SIZE, stride=POOL_SIZE, use_ceil=True)


def _encoded_profile_size(n_rho: int) -> int:
    """Flattened size of a profile of n_rho points after the convolution blocks, each an unpadded convolution and a max pool"""
    num_points = n_rho
    for _ in CONV_CHANNELS:
        num_points_convolved = num_points - (CONV_KERNEL_SIZE - 1)
        # Ceiling division, the pool keeps a last short window
        num_points = -(-num_points_convolved // POOL_SIZE)
    return CONV_CHANNELS[-1] * num_points


class TransportPredictorCNN(TransportPredictorDataDriven):
    """Transport predictor using a memoryless convolutional step model

    The state is the current profiles alone (see TransportPredictorDataDriven), nothing of earlier steps is carried.
    Each step
    1: derive the normalized transport features of the current step from the current profiles and the inputs
    2: the peak-normalized ne and te profiles are the two channels of a 1D signal over rho,
    encoded by two blocks of an unpadded convolution, a ReLU, and a max pool (51 points to 25 to 12),
    the pool keeping a last short window so that every point of the profile reaches the encoding
    3: a linear bottleneck reads the flattened encoding
    4: an MLP head reads the bottleneck, the features, and the two profile peaks,
    and gives the change outputs (TransportPredictorDataDriven.advanced_profiles)
    The last layer of the head starts at zero.
    The bottleneck has no activation: a narrow ReLU layer can start with every unit off on every plasma,
    which cuts the profile shape off the head for good.
    The frozen per-device feature normalizer stands in for batch normalization,
    which a rollout mapped over samples has no batch statistics for.
    """

    MODEL_TYPES: ClassVar[dict[str, str]] = {"dd-cnn": "Data-driven CNN"}
    TRAINED_FIELDS: ClassVar[tuple[str, ...]] = ("conv_blocks", "bottleneck", "head")

    conv_blocks: tuple[eqx.nn.Conv1d, ...]
    bottleneck: eqx.nn.Linear
    head: eqx.nn.MLP

    @chex.dataclass
    class State:
        # (2 * n_rho,) raw physical profiles [ne | te] of the current step
        profiles: Array = discrete_no_save_field(default=None)

    def encoded_profiles(self, profile_channels: Array) -> Array:
        """Flattened encoding of the (2, n_rho) peak-normalized profile channels"""
        encoding = profile_channels
        for conv in self.conv_blocks:
            convolved = conv(encoding)
            activated = jax.nn.relu(convolved)
            encoding = PROFILE_POOL(activated)
        return encoding.reshape(-1)

    def __call__(self, state: "TransportPredictorCNN.State", inputs: Inputs) -> tuple:
        n_rho = len(self.rhogrid)
        rho = jnp.array(self.rhogrid)
        ne_now = state.profiles[:n_rho]
        te_now = state.profiles[n_rho:]

        features, energy_mhd_MJ = self.step_features(ne_now, te_now, inputs)
        profile_rows = peak_normalized_rows(state.profiles[jnp.newaxis], n_rho)
        profile_inputs = profile_rows[0]
        profile_channels = profile_inputs[: 2 * n_rho].reshape(2, n_rho)
        profile_peaks = profile_inputs[2 * n_rho :]
        encoding = self.encoded_profiles(profile_channels)
        encoding_reduced = self.bottleneck(encoding)
        head_inputs = jnp.concatenate([encoding_reduced, features, profile_peaks])
        change_outputs = self.head(head_inputs)
        ne_next, te_next, debug_info = self.advanced_profiles(ne_now, te_now, change_outputs)
        debug_info.update(energy_mhd_MJ_state=energy_mhd_MJ)

        profiles_next = jnp.concatenate([ne_next, te_next])
        state_out = TransportPredictorCNN.State(profiles=profiles_next)
        output = Output(ne=ne_now, te=te_now, rho=rho, debug_info=debug_info)
        return state_out, output

    @classmethod
    def model_init_defaults(cls, model_type: str) -> dict:
        return {
            "bottleneck_size": 16,  # Width of the linear layer that reads the encoded profiles
            **NN_INIT_DEFAULTS,
        }

    @classmethod
    def init(
        cls,
        model_type: str,
        model_init_config: dict,
        rhogrid: ArrayLike,
        normalizer: FeatureNormalizer | None,
        submodules: tuple | None,
    ) -> "TransportPredictorCNN":
        bottleneck_size = model_init_config["bottleneck_size"]
        rhogrid_tuple = static_rhogrid(rhogrid)
        n_rho = len(rhogrid_tuple)
        prng_key = jax.random.PRNGKey(model_init_config["prng_seed"])
        key_bottleneck, key_head, *conv_keys = jax.random.split(prng_key, 2 + len(CONV_CHANNELS))

        conv_blocks = []
        # The ne and te profiles are the two input channels
        in_channels = 2
        for out_channels, conv_key in zip(CONV_CHANNELS, conv_keys, strict=True):
            conv = eqx.nn.Conv1d(in_channels, out_channels, kernel_size=CONV_KERNEL_SIZE, key=conv_key)
            conv_blocks.append(conv)
            in_channels = out_channels
        encoded_size = _encoded_profile_size(n_rho)
        bottleneck = eqx.nn.Linear(encoded_size, bottleneck_size, key=key_bottleneck)
        head = eqx.nn.MLP(
            # The bottleneck, the features, and the ne and te peaks
            in_size=bottleneck_size + N_TRANSPORT_NN_INPUTS + 2,
            # +2 for the ne and te time scales
            out_size=2 * n_rho + 2,
            width_size=model_init_config["nn_width"],
            depth=model_init_config["nn_depth"],
            key=key_head,
        )
        last_layer_zeroed = zeroed_linear(head.layers[-1])
        head = eqx.tree_at(lambda mlp: mlp.layers[-1], head, last_layer_zeroed)
        return cls(
            model_type=model_type,
            normalizer=normalizer,
            rhogrid=rhogrid_tuple,
            conv_blocks=tuple(conv_blocks),
            bottleneck=bottleneck,
            head=head,
        )

    def initial_state(self, observations: dict[str, ArrayLike]) -> "TransportPredictorCNN.State":
        profiles = self.measured_start_profiles(observations)
        return TransportPredictorCNN.State(profiles=profiles)

    def last_layer(self) -> eqx.nn.Linear:
        return self.head.layers[-1]
