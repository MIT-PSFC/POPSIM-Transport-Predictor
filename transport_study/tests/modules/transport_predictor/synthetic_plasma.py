"""Synthetic C-Mod-like plasma and the small models the transport predictor tests share"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import xarray as xr
from popsim.ml.dataloading import (
    DEFAULT_HISTORY_DIM,
    HISTORY_VALID_VAR,
    HISTORY_VAR_SUFFIX,
)

from transport_study import RADIAL_DIM
from transport_study.config import RHO_GRID
from transport_study.modules.normalization import InputNormalizer, make_normalizer
from transport_study.modules.transport_predictor.dd_cnn import TransportPredictorCNN
from transport_study.modules.transport_predictor.dd_reservoir import (
    TransportPredictorReservoir,
)
from transport_study.modules.transport_predictor.dd_transformer import (
    TransportPredictorTransformer,
)
from transport_study.modules.transport_predictor.gyrobohm_case_laws import CaseLaws
from transport_study.modules.transport_predictor.models import MODEL_CLASS_BY_TYPE
from transport_study.modules.transport_predictor.module import (
    NE_HISTORY_VAR,
    TE_HISTORY_VAR,
    TRANSPORT_INPUT_VARS,
    Inputs,
)
from transport_study.modules.transport_predictor.sciml_torax import (
    TransportPredictorSciMLTorax,
)
from transport_study.modules.transport_predictor.train_configs import (
    make_transport_torax_config,
)
from transport_study.tests.modules.random_layers import random_linear

RHO = np.asarray(RHO_GRID)
N_RHO = len(RHO)

HISTORY_LEN = 4
D_MODEL = 8
# Steps of history in the observations, more than the buffer of HISTORY_LEN tokens at a stride of 2 takes
N_HISTORY_STEPS = 8

# Measured t0 profiles with exact-zero edge points, as GP-fit rampdown
# timeslices produce, so the TORAX seed floors are exercised
NE0 = 1.5 * (1.0 - 0.5 * RHO**2)
NE0[-1] = 0.0
TE0 = 2.0 * (1.0 - RHO**2) + 0.05
TE0[-3:] = 0.0

INPUT_SCALARS = {
    "ip_MA": 1.0,
    "b_geo": 5.4,
    "n_e_line_average_1e20": 1.5,
    "geometric_axis_r": 0.68,
    "minor_radius": 0.22,
    "elongation_volumetric": 1.5,
    "triangularity_upper": 0.35,
    "triangularity_lower": 0.45,
    "power_additional_MW": 2.0,
    "ds_source_idx": 0.0,
}


def make_observations(**overrides) -> xr.Dataset:
    """Build what the dataloader hands create_state: the t0 slice of the state_init_vars and the history of the steps before it

    The history repeats the t0 values and every step of it is valid, as for a sample within a steady plasma.
    A sample at the start of a shot overrides HISTORY_VALID_VAR with False.
    """
    input_histories = {
        f"{input_var}{HISTORY_VAR_SUFFIX}": (DEFAULT_HISTORY_DIM, np.full(N_HISTORY_STEPS, INPUT_SCALARS[input_var]))
        for input_var in TRANSPORT_INPUT_VARS
    }
    data = {
        "n_e_1e20": (RADIAL_DIM, NE0.copy()),
        "t_e_keV": (RADIAL_DIM, TE0.copy()),
        NE_HISTORY_VAR: ((DEFAULT_HISTORY_DIM, RADIAL_DIM), np.tile(NE0, (N_HISTORY_STEPS, 1))),
        TE_HISTORY_VAR: ((DEFAULT_HISTORY_DIM, RADIAL_DIM), np.tile(TE0, (N_HISTORY_STEPS, 1))),
        HISTORY_VALID_VAR: (DEFAULT_HISTORY_DIM, np.ones(N_HISTORY_STEPS, dtype=bool)),
        "energy_mhd_MJ": 0.15,
        **input_histories,
        **INPUT_SCALARS,
        **overrides,
    }
    return xr.Dataset(data)


def make_inputs(**overrides) -> Inputs:
    return Inputs(**{**INPUT_SCALARS, **overrides})


def scalar(value) -> float:
    """Squeeze a shape (1,) coefficient array to a python float."""
    return float(np.squeeze(np.asarray(value)))


def small_normalizer(feature_set: str = "dimensionless-fgw") -> InputNormalizer:
    """Build the input normalizer of the small models, two devices without a stat stage"""
    return make_normalizer("transport", feature_set, "none", None, ("cmod", "mast"), target_idx=0, prng_seed=0)


def fresh_transformer(
    multiobjective: bool = False, history_stride: int = 1, feature_set: str = "dimensionless-fgw"
) -> TransportPredictorTransformer:
    """A small transformer as init builds it, its head's last layer zero."""
    model_init_config = {
        "d_model": D_MODEL,
        "num_heads": 2,
        "history_len": HISTORY_LEN,
        "history_stride": history_stride,
        "nn_width": 8,
        "nn_depth": 1,
        "prng_seed": 0,
        "multiobjective": multiobjective,
    }
    normalizer = small_normalizer(feature_set)
    return TransportPredictorTransformer.init("dd-transformer", model_init_config, RHO, normalizer, None)


def known_case_laws() -> CaseLaws:
    """Return constants of the gyrobohm laws within the range the fits on the four devices give"""
    return CaseLaws(
        ohmic_to_spitzer=jnp.array(1.5, jnp.float32),
        absorption_depth=jnp.array(9.0, jnp.float32),
        access_law=jnp.array([1.35, -1.0, 0.2, 0.9, 1.3, 4.0, -1.4, 0.4], jnp.float32),
        confinement_law=jnp.array([-1.93, 0.55, 0.25, 0.7, -0.7, 3.0, 0.9, 0.3], jnp.float32),
        pedestal_fraction_h_mode=jnp.array(0.3, jnp.float32),
        pedestal_fraction_l_mode=jnp.array(0.11, jnp.float32),
        edge_fraction=jnp.array(0.05, jnp.float32),
        mean_to_line_average=jnp.array(0.98, jnp.float32),
        density_laws=jnp.array([[0.4, 0.0, 0.1], [0.5, -0.4, -0.5], [0.6, 0.0, -0.6], [-0.4, 0.9, 0.5]], jnp.float32),
    )


def small_torax(
    transport_model: str, geometry_builder: str = "circular", torax_config: dict | None = None, sim_dt: float = 0.001
) -> TransportPredictorSciMLTorax:
    """Build a small TORAX transport predictor, on the transport config of its TORAX transport model unless one is given

    The gyrobohm model takes the constants of known_case_laws in place of a fit.
    """
    model_types_by_transport_model = {model: model_type for model_type, model in TransportPredictorSciMLTorax.TRANSPORT_MODELS.items()}
    model_type = model_types_by_transport_model[transport_model]
    model_init_config = {
        "nn_width": 8,
        "nn_depth": 2,
        "prng_seed": 0,
        "torax_config": torax_config or make_transport_torax_config(transport_model),
        "geometry_builder": geometry_builder,
        "delta_exponent": 1.0,
        "sim_dt": sim_dt,
    }
    normalizer = small_normalizer()
    module = MODEL_CLASS_BY_TYPE[model_type].init(model_type, model_init_config, RHO, normalizer, None)
    if transport_model != "gyrobohm":
        return module
    return eqx.tree_at(lambda m: m.case_laws, module, known_case_laws())


def with_random_head(
    module: TransportPredictorTransformer | TransportPredictorCNN, seed: int = 0
) -> TransportPredictorTransformer | TransportPredictorCNN:
    """Return the model with a random last head layer in place of its zero init, so its next profile responds to its inputs"""
    last_layer_random = random_linear(module.head.layers[-1], seed)
    return eqx.tree_at(lambda m: m.head.layers[-1], module, last_layer_random)


def fresh_cnn() -> TransportPredictorCNN:
    """Build a small CNN model as init does, the last layer of its head zero"""
    model_init_config = {"conv_channels": 4, "bottleneck_size": 4, "nn_width": 8, "nn_depth": 2, "prng_seed": 0}
    normalizer = small_normalizer()
    return TransportPredictorCNN.init("dd-cnn", model_init_config, RHO, normalizer, None)


RESERVOIR_SIZE = 24
RESERVOIR_SPECTRAL_RADIUS = 0.9


def fresh_reservoir(memory_time_ms: float = 20.0) -> TransportPredictorReservoir:
    """Build a small reservoir model as init does, its readout zero"""
    model_init_config = {
        "reservoir_size": RESERVOIR_SIZE,
        "spectral_radius": RESERVOIR_SPECTRAL_RADIUS,
        "input_scaling": 0.5,
        "memory_time_ms": memory_time_ms,
        "prng_seed": 0,
    }
    normalizer = small_normalizer()
    return TransportPredictorReservoir.init("dd-reservoir", model_init_config, RHO, normalizer, None)
