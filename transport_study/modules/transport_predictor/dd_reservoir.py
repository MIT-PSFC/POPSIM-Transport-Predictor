import math
from typing import ClassVar

import chex
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike
from popsim import discrete_no_save_field
from popsim.ml.dataloading import HISTORY_VALID_VAR
from transport_validation_datasets.machine.generic import UNIFORM_TIMEBASE_DT

from transport_study.config import N_RHO_POINTS
from transport_study.modules.model_types import (
    NN_INIT_DEFAULTS,
    linear_parameter_count,
    zeroed_linear,
)
from transport_study.modules.normalization import InputNormalizer
from transport_study.modules.profile_predictor.module import static_rhogrid
from transport_study.modules.reservoir_weights import (
    scaled_to_spectral_radius,
    sparse_rows,
)
from transport_study.modules.transport_predictor.module import (
    MEASURED_HISTORY_VARS,
    Inputs,
    Output,
    TransportPredictorDataDriven,
    peak_normalized_rows,
)

# Nonzero entries in every row of the input and recurrent weights
RESERVOIR_ROW_NONZEROS = 10


class TransportPredictorReservoir(TransportPredictorDataDriven):
    """Transport predictor using a leaky tanh echo state network carried along the rollout

    The reservoir vector is DISCRETE state beside the profiles (see TransportPredictorDataDriven).
    Each step
    1: derive the normalized transport features of the current step from the current profiles and the inputs
    2: drive the reservoir with the peak-normalized current profiles, their two peaks, and the features:
    reservoir = (1 - leak) reservoir + leak tanh(w_in drive + w_res reservoir + res_bias)
    3: a linear readout of the reservoir divided by its size gives the change outputs
    (TransportPredictorDataDriven.advanced_profiles)
    The input weights, the recurrent weights, and the bias are drawn once at init and stay frozen.
    Every row of the recurrent weights holds RESERVOIR_ROW_NONZEROS entries.
    Every row of the input weights holds RESERVOIR_ROW_NONZEROS of the profile points and every scalar input
    (the two peaks and the features), so every reservoir unit reads the profile scale and every feature at any reservoir size.
    The readout trains through the rollout and starts at zero.
    Beside it only the device embedding of the feature set that has one trains.
    Every reservoir unit stays within -1 to 1, so the readout reads a vector whose absolute values sum to at most 1.
    Adam moves a readout weight by at most about the learning rate in a step,
    so a step moves a change output by at most about the learning rate at any reservoir size.
    The gradient of a readout weight is smaller by the reservoir size too,
    and Adam steps by less than the learning rate once its eps is above that gradient.

    The leak is set by a memory time, an upper bound of the time over which the reservoir forgets a state.
    With every tanh in its linear range a step multiplies a state by (1 - leak) I + leak w_res,
    whose eigenvalues are at most 1 - leak (1 - spectral radius) in magnitude,
    and the leak is the one that makes this bound exp(-UNIFORM_TIMEBASE_DT / memory time):
    leak = (1 - exp(-UNIFORM_TIMEBASE_DT / memory time)) / (1 - spectral radius).
    So a state falls by at least 1 / e per memory time once its transient is over.
    The drawn weights forget faster than the bound, which only an eigenvalue at the spectral radius on the positive real axis reaches,
    and the update is not normal, so the first 1 / e of a state can take longer than one memory time.
    The spectral radius, which must be below 1, sets how much of the memory the recurrent weights hold and how much the leak.
    Where a leak of 1 cannot forget that fast (a memory time below UNIFORM_TIMEBASE_DT / -ln(spectral radius), 19.5 [ms] at 0.95),
    the leak is 1 and the recurrent weights alone set the memory, whatever the memory time.

    The reservoir of a sample starts at zero and is driven over the measured steps before the sample, valid rows only
    (the dataloader marks the rows before the start of a shot invalid).
    So a training segment within a shot starts warm, and a whole-shot sample starts from zero at the start of its shot.
    The sweep keeps the memory time at or below half the attached history (test_sweep_configs),
    so the warm-up of a segment within a shot is at least twice the memory time.
    """

    MODEL_TYPES: ClassVar[dict[str, str]] = {"dd-reservoir": "Data-driven reservoir"}
    WIDTH_HYPERPARAMETERS: ClassVar[dict[str, int]] = {"reservoir_size": 1}
    # The reservoir is warmed on the measured profiles and the measured inputs of the steps before each sample
    HISTORY_VARS: ClassVar[tuple[str, ...]] = MEASURED_HISTORY_VARS
    TRAINED_FIELDS: ClassVar[tuple[str, ...]] = ("readout",)

    readout: eqx.nn.Linear  # Trainable linear readout of the reservoir
    w_in: Array  # Fixed random input weights (reservoir_size, 2 * n_rho + 2 + network inputs), sparse over the profile points
    w_res: Array  # Fixed random recurrent weights (reservoir_size, reservoir_size)
    res_bias: Array  # Fixed random bias (reservoir_size,)
    leak_rate: float = eqx.field(static=True)  # Leaky integration rate in (0, 1]

    @chex.dataclass
    class State:
        # (2 * n_rho,) raw physical profiles [ne | te] of the current step
        profiles: Array = discrete_no_save_field(default=None)
        # (reservoir_size,) reservoir vector, driven by every step before the current one
        reservoir: Array = discrete_no_save_field(default=None)

    def driven_reservoir(self, reservoir: Array, profiles: Array, features: Array) -> Array:
        """Reservoir vector after one leaky update on the raw [ne | te] profiles and the normalized features of a step"""
        n_rho = len(self.rhogrid)
        profile_rows = peak_normalized_rows(profiles[jnp.newaxis], n_rho)
        drive = jnp.concatenate([profile_rows[0], features])
        pre_activation = self.w_in @ drive + self.w_res @ reservoir + self.res_bias
        activation = jnp.tanh(pre_activation)
        return (1.0 - self.leak_rate) * reservoir + self.leak_rate * activation

    def __call__(self, state: "TransportPredictorReservoir.State", inputs: Inputs) -> tuple:
        n_rho = len(self.rhogrid)
        rho = jnp.array(self.rhogrid)
        ne_now = state.profiles[:n_rho]
        te_now = state.profiles[n_rho:]

        features, energy_mhd_MJ = self.step_features(ne_now, te_now, inputs)
        reservoir = self.driven_reservoir(state.reservoir, state.profiles, features)
        reservoir_size = reservoir.shape[0]
        reservoir_over_size = reservoir / reservoir_size
        change_outputs = self.readout(reservoir_over_size)
        ne_next, te_next, debug_info = self.advanced_profiles(ne_now, te_now, change_outputs)
        debug_info.update(energy_mhd_MJ_state=energy_mhd_MJ)

        profiles_next = jnp.concatenate([ne_next, te_next])
        state_out = TransportPredictorReservoir.State(profiles=profiles_next, reservoir=reservoir)
        output = Output(ne=ne_now, te=te_now, rho=rho, debug_info=debug_info)
        return state_out, output

    @classmethod
    def model_init_defaults(cls, model_type: str) -> dict:
        return {
            "prng_seed": NN_INIT_DEFAULTS["prng_seed"],
            "reservoir_size": 128,  # Reservoir vector dimension
            "spectral_radius": 0.9,  # Largest eigenvalue magnitude of the recurrent weights
            "input_scaling": 0.5,  # Scale of the random input weights and bias
            "memory_time_ms": 25.0,  # Upper bound of the time over which the linear reservoir forgets a state by 1 / e [ms]
        }

    @classmethod
    def trainable_parameter_count(cls, model_type: str, model_init_config: dict) -> int:
        """Count the parameters of the linear readout, the only trained part beside a device embedding"""
        num_outputs = 2 * N_RHO_POINTS + 2
        return linear_parameter_count(model_init_config["reservoir_size"], num_outputs)

    @classmethod
    def init(
        cls,
        model_type: str,
        model_init_config: dict,
        rhogrid: ArrayLike,
        normalizer: InputNormalizer | None,
        submodules: tuple | None,
    ) -> "TransportPredictorReservoir":
        reservoir_size = model_init_config["reservoir_size"]
        input_scaling = model_init_config["input_scaling"]
        spectral_radius = model_init_config["spectral_radius"]
        if not 0.0 < spectral_radius < 1.0:
            raise ValueError(f"spectral_radius must be between 0 and 1 for the reservoir to forget, got {spectral_radius}")
        rhogrid_tuple = static_rhogrid(rhogrid)
        n_rho = len(rhogrid_tuple)
        # The drive is the peak-normalized [ne | te] points, then the scalar inputs: the two peaks and the features
        num_profile_points = 2 * n_rho
        num_scalar_inputs = 2 + normalizer.n_features

        prng_key = jax.random.PRNGKey(model_init_config["prng_seed"])
        key_profile, key_profile_sparse, key_scalar, key_res, key_res_sparse, key_bias, key_readout = jax.random.split(prng_key, 7)
        w_profile_unit = jax.random.uniform(key_profile, (reservoir_size, num_profile_points), minval=-1.0, maxval=1.0)
        w_profile_dense = input_scaling * w_profile_unit
        w_profile = sparse_rows(key_profile_sparse, w_profile_dense, RESERVOIR_ROW_NONZEROS)
        w_scalar_unit = jax.random.uniform(key_scalar, (reservoir_size, num_scalar_inputs), minval=-1.0, maxval=1.0)
        w_scalar = input_scaling * w_scalar_unit
        w_in = jnp.concatenate([w_profile, w_scalar], axis=1)
        w_res_dense = jax.random.normal(key_res, (reservoir_size, reservoir_size))
        w_res_sparse = sparse_rows(key_res_sparse, w_res_dense, RESERVOIR_ROW_NONZEROS)
        w_res = scaled_to_spectral_radius(w_res_sparse, spectral_radius)
        res_bias_unit = jax.random.uniform(key_bias, (reservoir_size,), minval=-1.0, maxval=1.0)
        res_bias = input_scaling * res_bias_unit

        # +2 for the ne and te time scales
        readout = eqx.nn.Linear(reservoir_size, 2 * n_rho + 2, key=key_readout)
        readout_zeroed = zeroed_linear(readout)
        memory_time_s = 1e-3 * model_init_config["memory_time_ms"]
        memory_decay = math.exp(-UNIFORM_TIMEBASE_DT / memory_time_s)
        leak_rate_unbounded = (1.0 - memory_decay) / (1.0 - spectral_radius)
        leak_rate = min(leak_rate_unbounded, 1.0)
        return cls(
            model_type=model_type,
            normalizer=normalizer,
            rhogrid=rhogrid_tuple,
            readout=readout_zeroed,
            w_in=w_in,
            w_res=w_res,
            res_bias=res_bias,
            leak_rate=leak_rate,
        )

    def initial_state(self, observations: dict[str, ArrayLike]) -> "TransportPredictorReservoir.State":
        profiles = self.measured_start_profiles(observations)

        # Every measured step the dataloader attached before the sample, most recent last
        num_history_rows = observations[HISTORY_VALID_VAR].data.shape[0]
        profiles_before, features_before, valid_before = self.measured_history(observations, num_history_rows)

        def warm_step(reservoir: Array, history_row: tuple) -> tuple[Array, None]:
            profiles_row, features_row, valid_row = history_row
            reservoir_driven = self.driven_reservoir(reservoir, profiles_row, features_row)
            # A row that holds no step of the shot leaves the reservoir as it was
            return jnp.where(valid_row, reservoir_driven, reservoir), None

        reservoir_at_rest = jnp.zeros_like(self.res_bias)
        reservoir, _ = jax.lax.scan(warm_step, reservoir_at_rest, (profiles_before, features_before, valid_before))
        return TransportPredictorReservoir.State(profiles=profiles, reservoir=reservoir)

    def last_layer(self) -> eqx.nn.Linear:
        # The readout is the whole trained model, so a transfer finetune trains the same leaves
        return self.readout
