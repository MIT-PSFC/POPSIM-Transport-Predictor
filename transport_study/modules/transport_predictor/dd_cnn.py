from typing import ClassVar

import chex
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike
from popsim import discrete_no_save_field

from transport_study.config import N_RHO_POINTS
from transport_study.modules.model_types import (
    NN_INIT_DEFAULTS,
    linear_parameter_count,
    mlp_parameter_count,
    zeroed_linear,
)
from transport_study.modules.normalization import (
    InputNormalizer,
    network_input_count,
)
from transport_study.modules.profile_predictor.module import static_rhogrid
from transport_study.modules.transport_predictor.module import (
    Inputs,
    Output,
    TransportPredictorDataDriven,
    peak_normalized_rows,
)

# Output channels of the two convolution blocks over the profile, as multiples of conv_channels
CONV_CHANNEL_MULTIPLES = (1, 2)
CONV_KERNEL_SIZE = 3
# Smallest conv_channels, bottleneck_size, and width of the MLP head a model size gives the CNN.
# A fortieth of the default parameter budget is 5 of each
CNN_WIDTH_FLOOR = 8
# Slope of the convolution activation below 0, so a unit that starts off keeps a gradient.
# With a plain ReLU the whole encoding of a plasma starts at zero in about 1 of 1000 inits at conv_channels 4, and in 1 of 5 at 1
CONV_LEAK_SLOPE = 0.01
POOL_SIZE = 2
# use_ceil keeps a last window shorter than POOL_SIZE, so no point of the profile is dropped
PROFILE_POOL = eqx.nn.MaxPool1d(kernel_size=POOL_SIZE, stride=POOL_SIZE, use_ceil=True)


def _encoded_profile_size(n_rho: int, conv_channels: int) -> int:
    """Flattened size of a profile of n_rho points after the convolution blocks, each an unpadded convolution and a max pool"""
    num_points = n_rho
    for _ in CONV_CHANNEL_MULTIPLES:
        num_points_convolved = num_points - (CONV_KERNEL_SIZE - 1)
        # Ceiling division, the pool keeps a last short window
        num_points = -(-num_points_convolved // POOL_SIZE)
    return CONV_CHANNEL_MULTIPLES[-1] * conv_channels * num_points


class TransportPredictorCNN(TransportPredictorDataDriven):
    """Transport predictor using a memoryless convolutional step model

    The state is the current profiles alone (see TransportPredictorDataDriven), nothing of earlier steps is carried.
    Each step
    1: derive the normalized transport features of the current step from the current profiles and the inputs
    2: the peak-normalized ne and te profiles are the two channels of a 1D signal over rho,
    encoded by two blocks of an unpadded convolution, a leaky ReLU, and a max pool (51 points to 25 to 12),
    the first of conv_channels channels and the second of twice as many,
    the pool keeping a last short window so that every point of the profile reaches the encoding
    3: a linear bottleneck reads the flattened encoding
    4: an MLP head reads the bottleneck, the features, and the two profile peaks,
    and gives the change outputs (TransportPredictorDataDriven.advanced_profiles)
    The last layer of the head starts at zero.
    The bottleneck has no activation: a narrow ReLU layer can start with every unit off on every plasma,
    which cuts the profile shape off the head for good.
    The frozen statistics of the input normalizer stand in for batch normalization,
    which a rollout mapped over samples has no batch statistics for.
    """

    MODEL_TYPES: ClassVar[dict[str, str]] = {"dd-cnn": "Data-driven CNN"}
    WIDTH_HYPERPARAMETERS: ClassVar[dict[str, int]] = {"nn_width": 1, "bottleneck_size": 1, "conv_channels": 1}
    WIDTH_FLOORS: ClassVar[dict[str, int]] = dict.fromkeys(("nn_width", "bottleneck_size", "conv_channels"), CNN_WIDTH_FLOOR)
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
            activated = jax.nn.leaky_relu(convolved, negative_slope=CONV_LEAK_SLOPE)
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
            "conv_channels": 16,  # Channels of the first convolution block, the second has twice as many
            "bottleneck_size": 16,  # Width of the linear layer that reads the encoded profiles
            **NN_INIT_DEFAULTS,
        }

    @classmethod
    def trainable_parameter_count(cls, model_type: str, model_init_config: dict) -> int:
        conv_channels = model_init_config["conv_channels"]
        bottleneck_size = model_init_config["bottleneck_size"]
        conv_blocks = 0
        in_channels = 2
        for channel_multiple in CONV_CHANNEL_MULTIPLES:
            out_channels = channel_multiple * conv_channels
            conv_blocks += (in_channels * CONV_KERNEL_SIZE + 1) * out_channels
            in_channels = out_channels
        encoded_size = _encoded_profile_size(N_RHO_POINTS, conv_channels)
        bottleneck = linear_parameter_count(encoded_size, bottleneck_size)
        n_features = network_input_count("transport", model_init_config["data_normalization"])
        head = mlp_parameter_count(
            bottleneck_size + n_features + 2,
            2 * N_RHO_POINTS + 2,
            model_init_config["nn_width"],
            model_init_config["nn_depth"],
        )
        return conv_blocks + bottleneck + head

    @classmethod
    def init(
        cls,
        model_type: str,
        model_init_config: dict,
        rhogrid: ArrayLike,
        normalizer: InputNormalizer | None,
        submodules: tuple | None,
    ) -> "TransportPredictorCNN":
        conv_channels = model_init_config["conv_channels"]
        bottleneck_size = model_init_config["bottleneck_size"]
        rhogrid_tuple = static_rhogrid(rhogrid)
        n_rho = len(rhogrid_tuple)
        prng_key = jax.random.PRNGKey(model_init_config["prng_seed"])
        key_bottleneck, key_head, *conv_keys = jax.random.split(prng_key, 2 + len(CONV_CHANNEL_MULTIPLES))

        conv_blocks = []
        # The ne and te profiles are the two input channels
        in_channels = 2
        for channel_multiple, conv_key in zip(CONV_CHANNEL_MULTIPLES, conv_keys, strict=True):
            out_channels = channel_multiple * conv_channels
            conv = eqx.nn.Conv1d(in_channels, out_channels, kernel_size=CONV_KERNEL_SIZE, key=conv_key)
            conv_blocks.append(conv)
            in_channels = out_channels
        encoded_size = _encoded_profile_size(n_rho, conv_channels)
        bottleneck = eqx.nn.Linear(encoded_size, bottleneck_size, key=key_bottleneck)
        head = eqx.nn.MLP(
            # The bottleneck, the features, and the ne and te peaks
            in_size=bottleneck_size + normalizer.n_features + 2,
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
