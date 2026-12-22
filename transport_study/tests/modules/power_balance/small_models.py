"""Scalar inputs and the small models the power balance module tests share"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import xarray as xr
from popsim.ml.dataloading import (
    DEFAULT_HISTORY_DIM,
    HISTORY_VALID_VAR,
    HISTORY_VAR_SUFFIX,
)

from transport_study.modules.normalization import (
    NORM_INPUT_VARS,
    InputNormalizer,
    make_normalizer,
)
from transport_study.modules.power_balance.dd_transformer import (
    WTOT_HISTORY_VAR,
    PowerBalanceTransformer,
)
from transport_study.modules.power_balance.module import PowerBalance
from transport_study.modules.power_balance.p_oh.module import OhmicPower
from transport_study.modules.power_balance.p_rad.module import RadiatedPower
from transport_study.tests.modules.random_layers import random_linear

# Model init config of a small network
SMALL_NN_CONFIG = {"nn_width": 4, "nn_depth": 1, "prng_seed": 42}

TRANSFORMER_HISTORY_LEN = 4
# Steps of history in the observations, more than the buffer of TRANSFORMER_HISTORY_LEN tokens at a stride of 2 takes
N_HISTORY_STEPS = 8

# The one device of the registry the small models are built for, a carbon wall
DEVICE_NAMES = ("d3d",)

INPUT_SCALARS = {
    "ip_MA": 1.0,
    "b_geo": 5.0,
    "geometric_axis_r": 1.7,
    "minor_radius": 0.5,
    "elongation_volumetric": 1.7,
    "n_e_line_average_1e20": 1.5,
    "power_additional_MW": 2.0,
}


def scalar_inputs() -> InputNormalizer.Inputs:
    input_arrays = {input_var: jnp.asarray(value) for input_var, value in INPUT_SCALARS.items()}
    return PowerBalance.Inputs(**input_arrays, ds_source_idx=jnp.asarray(0))


def make_transformer(
    history_stride: int = 1, multiobjective: bool = False, random_head: bool = True, feature_set: str = "engineering"
) -> PowerBalanceTransformer:
    """A small transformer of TRANSFORMER_HISTORY_LEN tokens

    random_head: a random last head layer in place of its zero init, so dW/dt responds to the inputs as in a trained model
    """
    model_init_config = {
        "d_model": 8,
        "num_heads": 2,
        "history_len": TRANSFORMER_HISTORY_LEN,
        "history_stride": history_stride,
        **SMALL_NN_CONFIG,
        "multiobjective": multiobjective,
    }
    normalizer = make_normalizer("power_balance", feature_set, "zscore-local", None, DEVICE_NAMES, target_idx=0, prng_seed=0)
    transformer = PowerBalanceTransformer.init("dd-transformer", model_init_config, normalizer, None)
    if not random_head:
        return transformer
    last_layer_random = random_linear(transformer.head.layers[-1])
    return eqx.tree_at(lambda module: module.head.layers[-1], transformer, last_layer_random)


def transformer_observations(history_valid: np.ndarray, energy_mhd_MJ: float = 0.1) -> xr.Dataset:
    """Build what the dataloader hands create_state for a transformer: the t0 state vars and the history of the steps before them

    The history repeats the t0 values over N_HISTORY_STEPS steps.
    history_valid: (N_HISTORY_STEPS,) bool, True on the steps of the shot, all False for a sample at the start of a shot
    """
    input_histories = {
        f"{input_var}{HISTORY_VAR_SUFFIX}": (DEFAULT_HISTORY_DIM, np.full(N_HISTORY_STEPS, INPUT_SCALARS[input_var]))
        for input_var in NORM_INPUT_VARS
    }
    data = {
        "energy_mhd_MJ": energy_mhd_MJ,
        "ds_source_idx": 0,
        WTOT_HISTORY_VAR: (DEFAULT_HISTORY_DIM, np.full(N_HISTORY_STEPS, energy_mhd_MJ)),
        HISTORY_VALID_VAR: (DEFAULT_HISTORY_DIM, history_valid),
        **input_histories,
    }
    return xr.Dataset(data)


def make_submodules(feature_set: str = "engineering") -> tuple[OhmicPower, RadiatedPower]:
    normalizer = make_normalizer("power_balance", feature_set, "none", None, DEVICE_NAMES, target_idx=0, prng_seed=0)
    p_oh = OhmicPower.init("p_oh", {**SMALL_NN_CONFIG, "prng_seed": 1}, normalizer)
    p_rad = RadiatedPower.init("p_rad", {**SMALL_NN_CONFIG, "prng_seed": 2}, normalizer)
    return p_oh, p_rad
