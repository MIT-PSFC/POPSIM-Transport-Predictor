"""Scalar inputs and small p_oh / p_rad submodules the power balance module tests share"""

import jax.numpy as jnp

from transport_study.modules.normalization import InputNormalizer, make_normalizer
from transport_study.modules.power_balance.module import PowerBalance
from transport_study.modules.power_balance.p_oh.module import OhmicPower
from transport_study.modules.power_balance.p_rad.module import RadiatedPower

# Model init config of a small network
SMALL_NN_CONFIG = {"nn_width": 4, "nn_depth": 1, "prng_seed": 42}


def scalar_inputs() -> InputNormalizer.Inputs:
    return PowerBalance.Inputs(
        ip_MA=jnp.asarray(1.0),
        b_geo=jnp.asarray(5.0),
        geometric_axis_r=jnp.asarray(1.7),
        minor_radius=jnp.asarray(0.5),
        elongation=jnp.asarray(1.7),
        n_e_line_average_1e20=jnp.asarray(1.5),
        power_additional_MW=jnp.asarray(2.0),
        ds_source_idx=jnp.asarray(0),
    )


def make_submodules() -> tuple[OhmicPower, RadiatedPower]:
    raw_normalizer = make_normalizer("raw", None, 1, target_idx=0)
    p_oh = OhmicPower.init("p_oh", {**SMALL_NN_CONFIG, "prng_seed": 1}, raw_normalizer)
    p_rad = RadiatedPower.init("p_rad", {**SMALL_NN_CONFIG, "prng_seed": 2}, raw_normalizer)
    return p_oh, p_rad
