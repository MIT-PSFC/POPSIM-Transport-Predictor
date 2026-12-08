from collections.abc import Mapping
from typing import ClassVar

import chex
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike
from popsim.math_utils import identity_clamp

from transport_study.modules.normalization import InputNormalizer
from transport_study.modules.power_balance.module import (
    BOUND_CLAMP_WIDTH_FRAC,
    TauePredictorOutputs,
)
from transport_study.modules.power_balance.p_oh.module import OhmicPower
from transport_study.modules.power_balance.p_rad.module import RadiatedPower
from transport_study.modules.power_balance.sciml_taue import (
    MAX_TAUE,
    MIN_TAUE,
    PowerBalanceSciMLTaue,
)

# Width of the bend at the floor of the scaling-law tau_e clamp [s],
# narrow so a tau_e of 20-50 [ms], where devices commonly sit, passes through unchanged
TAUE_CLAMP_MIN_WIDTH = 0.001

# Sharpness of the sigmoid L-H mode blend in the scaling law
# a hard jnp.where switch would zero the gradient of the P_LH threshold coefficients
LH_BLEND_SHARPNESS = 8.0


# Starting coefficients of the scaling-law tau_e model, a prefactor and the exponent of each factor.
# ITER89-P L-mode [s], its a^0.3 folded into R^1.5 epsilon^0.3,
# density in 1e19 m^-3 (the published 0.048 is for 1e20 m^-3, times 10^-0.1)
ITER89P_LMODE = {
    "coeff": 0.038,
    "alpha_I": 0.85,
    "alpha_B": 0.2,
    "alpha_N": 0.1,
    "alpha_P": -0.5,
    "alpha_R": 1.5,
    "alpha_kappa": 0.5,
    "alpha_epsilon": 0.3,
    "alpha_mass": 0.5,
}
# IPB98(y,2) H-mode [s], density in 1e19 m^-3
IPB98Y2_HMODE = {
    "coeff": 0.0562,
    "alpha_I": 0.93,
    "alpha_B": 0.15,
    "alpha_N": 0.41,
    "alpha_P": -0.69,
    "alpha_R": 1.97,
    "alpha_kappa": 0.78,
    "alpha_epsilon": 0.58,
    "alpha_mass": 0.19,
}
# ITER 1996 L-H power threshold [MW], density in 1e20 m^-3
# (https://ukaea.github.io/PROCESS/physics-models/plasma_h_mode/)
ITER1996_LH_THRESHOLD = {
    "coeff": 0.45,
    "alpha_N": 0.75,
    "alpha_B": 1.0,
    "alpha_R": 2.0,
}
# The TaueScalingLaw fields holding those coefficients.
# They train but take no weight decay, a pull toward zero is no prior for a physics exponent
SCALING_LAW_FIELDS = ("scaling_lmode", "scaling_hmode", "scaling_lh_transition")


def trainable_scaling(scaling: dict[str, float]) -> dict[str, Array]:
    """The trainable leaves of a scaling, its prefactor stored as log_coeff.

    A log prefactor stays positive and trains in relative steps like the exponents.
    A linear one sits at ~0.05, where an Adam step of ~lr could flip its sign.
    """
    leaves = {name: jnp.asarray(value, dtype=float) for name, value in scaling.items() if name != "coeff"}
    coeff = jnp.asarray(scaling["coeff"], dtype=float)
    leaves["log_coeff"] = jnp.log(coeff)
    return leaves


def power_law(scaling: Mapping[str, ArrayLike], factors: Mapping[str, ArrayLike]) -> Array:
    """exp(log_coeff) * prod(factor^alpha) over the exponents of a scaling, factors keyed by exponent name."""
    log_terms = [alpha * jnp.log(factors[name]) for name, alpha in scaling.items() if name != "log_coeff"]
    return jnp.exp(scaling["log_coeff"] + sum(log_terms))


class TaueScalingLaw(eqx.Module):
    """Predict tau_e with a scaling law"""

    # Trainable coefficient leaves, NOT static
    # trainable_leaves selects them so the scaling law fits its coefficients to data
    scaling_lmode: dict[str, Array]
    scaling_hmode: dict[str, Array]
    scaling_lh_transition: dict[str, Array]

    isotope_mass: float = eqx.field(static=True, default=2)  # Assume DD operation, the source devices carry no per-shot isotope signal

    @chex.dataclass
    class Inputs:
        """Inputs for scaling law predictor, MUST BE IN REAL UNITS"""

        ip_MA: float  # [MA]
        b_geo: float  # Vacuum toroidal field at the geometric axis [T]
        geometric_axis_r: float  # Major radius [m]
        minor_radius: float  # Minor radius [m]
        elongation: float  # Elongation [-]
        n_e_line_average_1e20: float  # Electron density [10^20 m^-3]
        power_additional_MW: float

        # Needed for the scaling law to calculate P_abs
        # This MUST come from the P_oh submodule and NOT from the training dataset!
        # otherwise that's giving this model more information and that's cheating!
        power_ohm_MW: float

        @property
        def epsilon(self):
            return self.minor_radius / self.geometric_axis_r

        @property
        def P_abs_MW(self):
            return self.power_additional_MW + self.power_ohm_MW

    def __init__(self):
        """ITER89-P L-mode, IPB98(y,2) H-mode and the 1996 L-H threshold as the starting coefficients."""
        self.scaling_lmode = trainable_scaling(ITER89P_LMODE)
        self.scaling_hmode = trainable_scaling(IPB98Y2_HMODE)
        self.scaling_lh_transition = trainable_scaling(ITER1996_LH_THRESHOLD)

    def __call__(self, inp: Inputs) -> TauePredictorOutputs:
        # Every factor floored at 0.001 so its log stays finite
        ip_MA = jnp.clip(inp.ip_MA, 0.001, None)
        b_geo = jnp.clip(inp.b_geo, 0.001, None)
        ne19 = jnp.clip(inp.n_e_line_average_1e20 * 10, 0.001, None)
        ne20 = jnp.clip(inp.n_e_line_average_1e20, 0.001, None)
        P_abs_MW = jnp.clip(inp.P_abs_MW, 0.001, None)
        elongation = jnp.clip(inp.elongation, 0.001, None)
        epsilon = jnp.clip(inp.epsilon, 0.001, None)
        geometric_axis_r = jnp.clip(inp.geometric_axis_r, 0.001, None)

        confinement_factors: dict[str, ArrayLike] = {
            "alpha_I": ip_MA,
            "alpha_B": b_geo,
            "alpha_N": ne19,
            "alpha_P": P_abs_MW,
            "alpha_R": geometric_axis_r,
            "alpha_kappa": elongation,
            "alpha_epsilon": epsilon,
            "alpha_mass": self.isotope_mass,
        }
        taue_lmode = power_law(self.scaling_lmode, confinement_factors)
        taue_hmode = power_law(self.scaling_hmode, confinement_factors)
        threshold_factors: dict[str, ArrayLike] = {"alpha_N": ne20, "alpha_B": b_geo, "alpha_R": geometric_axis_r}
        p_thresh = power_law(self.scaling_lh_transition, threshold_factors)

        # Smooth blend so gradient reaches the scaling_lh_transition coefficients
        lh_weight = jax.nn.sigmoid(LH_BLEND_SHARPNESS * (P_abs_MW / p_thresh - 1.0))
        taue = (1.0 - lh_weight) * taue_lmode + lh_weight * taue_hmode

        # The clamp input is the physical scaling-law tau_e,
        # returned unchanged between 2 [ms] and 0.72 [s], the knees of the clamp.
        # A floor width of the range fraction would bend every tau_e below 81 [ms], where devices commonly sit.
        # TaueNN keeps symmetric widths, its clamp input is a raw NN output
        width_max = BOUND_CLAMP_WIDTH_FRAC * (MAX_TAUE - MIN_TAUE)
        bounded = identity_clamp(taue, MIN_TAUE, MAX_TAUE, TAUE_CLAMP_MIN_WIDTH, width_max)
        taue_pred = bounded.squeeze()

        out = TauePredictorOutputs(
            taue_pred=taue_pred,
            debug_info={
                "p_thresh": p_thresh,
                "taue_lmode": taue_lmode,
                "taue_hmode": taue_hmode,
                "lh_weight": lh_weight,
            },
        )

        return out


class PowerBalanceSciMLTaueScalingLaw(PowerBalanceSciMLTaue):
    MODEL_TYPES: ClassVar[dict[str, str]] = {"sciml-taue-scalinglaw": "SciML tau_E scaling law"}
    # The scaling law consumes physical units and holds no normalizer,
    # data_normalization reaches only its p_oh / p_rad prereq cases
    NORMALIZES_INPUTS: ClassVar[bool] = False

    taue_predictor: TaueScalingLaw
    p_oh_predictor: OhmicPower
    p_rad_predictor: RadiatedPower | None

    @classmethod
    def trainable_parameter_count(cls, model_type: str, model_init_config: dict) -> int:
        """Count the coefficients of the three scalings, a prefactor and its exponents each"""
        return len(ITER89P_LMODE) + len(IPB98Y2_HMODE) + len(ITER1996_LH_THRESHOLD)

    @classmethod
    def init(
        cls, model_type: str, model_init_config: dict, normalizer: InputNormalizer | None, submodules: tuple | None
    ) -> "PowerBalanceSciMLTaueScalingLaw":
        p_oh_predictor, p_rad_predictor = submodules
        return cls(
            model_type=model_type,
            taue_predictor=TaueScalingLaw(),
            p_oh_predictor=p_oh_predictor,
            p_rad_predictor=p_rad_predictor,
        )

    def taue_trainable_leaves(self, transfer: bool) -> list | dict:
        if transfer:
            # No last-layer analog, fine-tune all three coefficient dicts
            coefficient_leaves = []
            for name in SCALING_LAW_FIELDS:
                scaling = getattr(self.taue_predictor, name)
                coefficient_leaves += list(scaling.values())
            return coefficient_leaves
        return eqx.filter(self.taue_predictor, eqx.is_inexact_array)

    def predict_taue(self, inputs: InputNormalizer.Inputs, power_ohm_MW: ArrayLike) -> TauePredictorOutputs:
        # The scaling law is dimensional physics, it MUST see physical units
        taue_predictor_inputs = TaueScalingLaw.Inputs(
            ip_MA=inputs.ip_MA,
            b_geo=inputs.b_geo,
            geometric_axis_r=inputs.geometric_axis_r,
            minor_radius=inputs.minor_radius,
            elongation=inputs.elongation,
            n_e_line_average_1e20=inputs.n_e_line_average_1e20,
            power_additional_MW=inputs.power_additional_MW,
            power_ohm_MW=power_ohm_MW,
        )
        return self.taue_predictor(taue_predictor_inputs)
