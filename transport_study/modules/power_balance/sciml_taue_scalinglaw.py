"""Scaling-law tau_E model of the power balance family, an L-mode and an H-mode power law blended by a network

Under an engineering feature set the two laws are the published ones, tau_E [s] in the engineering variables.
Under a Bohm feature set they are power laws in the dimensionless factors of the set for Theta = tau_E / tau_B,
and their starting exponents are those of the published laws converted to these factors (_bohm_start_scaling).

The network reads the features of the set and the heating power over an L-H threshold power, and gives the weight of the H-mode law.
A threshold law alone does not decide the mode: published laws are far below the threshold measured on MAST
(Howlett et al. 2023, Nucl. Fusion 63 052001),
and the divertor and the configuration shift it on every device.
"""

from collections.abc import Mapping
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike

from transport_study.modules import plasma_parameters
from transport_study.modules.model_types import mlp_parameter_count, zeroed_linear
from transport_study.modules.normalization import (
    BOHM_FEATURE_SETS,
    DEUTERIUM_MASS_NUMBER,
    ENGINEERING_SLOTS,
    FEATURE_SET_SLOTS,
    MAX_FEATURE_COUNT,
    METAL_SUFFIX,
    WALL_FLAG_SLOT,
    InputNormalizer,
    feature_values,
    stored_energy_bohm_time_s,
)
from transport_study.modules.power_balance.module import TauePredictorOutputs
from transport_study.modules.power_balance.p_oh.module import OhmicPower
from transport_study.modules.power_balance.p_rad.module import RadiatedPower
from transport_study.modules.power_balance.sciml_taue import (
    PowerBalanceSciMLTaue,
    bound_taue,
)

# Smallest value of a measured input or heating power inside the laws, so its log stays finite
MIN_LAW_INPUT = 0.001


# Published coefficients of the two laws, a prefactor and the exponent of each engineering factor.
# ITER89-P L-mode [s], its a^0.3 folded into R^1.5 epsilon^0.3,
# density in 1e19 m^-3 (the published 0.048 is for 1e20 m^-3, times 10^-0.1)
ITER89P_LMODE = {
    "coeff": 0.038,
    "alpha_I": 0.85,
    "alpha_B": 0.2,
    "alpha_n19": 0.1,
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
    "alpha_n19": 0.41,
    "alpha_P": -0.69,
    "alpha_R": 1.97,
    "alpha_kappa": 0.78,
    "alpha_epsilon": 0.58,
    "alpha_mass": 0.19,
}
# The TaueScalingLaw fields holding the coefficients.
# They train but take no weight decay, a pull toward zero is no prior for a physics exponent
SCALING_LAW_FIELDS = ("scaling_lmode", "scaling_hmode")

# Exponent of 1 + wall flag, 2 on a metal wall and 1 on a carbon one
WALL_EXPONENT = "alpha_wall"
# Exponent of the factor in each slot of a Bohm feature set.
# The safety factor is q_cyl where the networks read q_star, in the q slot and inside nu*:
# q_cyl is a power law in the engineering variables and q_star, with its aspect ratio term, is not,
# so the published laws convert exactly
EXPONENT_BY_BOHM_SLOT = {
    "q_star": "alpha_q_cyl",
    "epsilon": "alpha_epsilon",
    "elongation_volumetric": "alpha_kappa",
    "rho_star_percent": "alpha_rho_star",
    "nu_star": "alpha_nu_star",
    "beta_t_percent": "alpha_beta_t",
    "bohm_heating_rate": "alpha_bohm_heating_rate",
    "greenwald_fraction": "alpha_greenwald",
    "debye_length_over_minor_radius": "alpha_debye",
    "temperature_over_rydberg": "alpha_rydberg",
    WALL_FLAG_SLOT: WALL_EXPONENT,
}
# A beam-heated DIII-D plasma, the operating point the published laws are converted at.
# The exponents do not depend on it.
# It sets the Coulomb logarithm the conversion holds constant,
# and the plasma at which the laws of the dimensionless set equal the published ones
REFERENCE_PLASMA = {
    "ip_MA": 0.8,
    "b_geo": 2.0,
    "geometric_axis_r": 1.67,
    "minor_radius": 0.58,
    "elongation_volumetric": 1.65,
    "n_e_line_average_1e20": 0.45,
    "power_MW": 7.5,
    "energy_mhd_MJ": 0.6,
}


def trainable_scaling(scaling: Mapping[str, ArrayLike]) -> dict[str, Array]:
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


def scaling_law_factors(feature_set: str, plasma: Mapping[str, ArrayLike], wall_flag: ArrayLike) -> dict[str, ArrayLike]:
    """Factors of the two laws under a feature set, keyed by the name of their exponent

    plasma: the ENGINEERING_SLOTS by name, every one positive, with the heating power P_aux + P_oh as power_MW
    """
    wall_factor = 1.0 + wall_flag
    if feature_set in BOHM_FEATURE_SETS:
        slot_values = feature_values(feature_set, **plasma, wall_flag=wall_flag)
        q_cyl = plasma_parameters.q_cylindrical(
            plasma["ip_MA"], plasma["b_geo"], plasma["geometric_axis_r"], plasma["minor_radius"], plasma["elongation_volumetric"]
        )
        # nu* is linear in its safety factor
        nu_star_cylindrical = slot_values["nu_star"] * q_cyl / slot_values["q_star"]
        factor_values = slot_values | {"q_star": q_cyl, "nu_star": nu_star_cylindrical}
        if WALL_FLAG_SLOT in slot_values:
            factor_values[WALL_FLAG_SLOT] = wall_factor
        return {EXPONENT_BY_BOHM_SLOT[slot]: value for slot, value in factor_values.items()}
    factors = {
        "alpha_I": plasma["ip_MA"],
        "alpha_B": plasma["b_geo"],
        "alpha_n19": plasma["n_e_line_average_1e20"] * 10,
        "alpha_P": plasma["power_MW"],
        "alpha_R": plasma["geometric_axis_r"],
        "alpha_kappa": plasma["elongation_volumetric"],
        "alpha_epsilon": plasma_parameters.inverse_aspect_ratio(plasma["minor_radius"], plasma["geometric_axis_r"]),
        # Deuterium plasmas alone, the source devices carry no isotope signal per shot
        "alpha_mass": DEUTERIUM_MASS_NUMBER,
    }
    if feature_set.endswith(METAL_SUFFIX):
        factors[WALL_EXPONENT] = wall_factor
    return factors


def _bohm_time_of_plasma(plasma: Mapping[str, ArrayLike]) -> ArrayLike:
    """Bohm time [s] at the temperature of the stored energy of a plasma"""
    state = {slot: value for slot, value in plasma.items() if slot not in ("ip_MA", "power_MW")}
    return stored_energy_bohm_time_s(**state)


def _bohm_start_scaling(plain_set: str, published_scaling: Mapping[str, float]) -> dict[str, float]:
    """Convert a published engineering law to the factors of a Bohm set, a prefactor and an exponent for each factor

    The published tau_E becomes Theta = tau_E / tau_B.
    With the Coulomb logarithm of nu* held at its value in REFERENCE_PLASMA
    every factor is a power law in the 8 engineering variables, log(factor) = J log(variables) + const,
    so the exponents alpha solve J^T alpha = g, with g the engineering exponents of Theta.
    The 8 factors of a normalized set span the 8 variables and the conversion is exact.
    The dimensionless set holds 7, so R_geo is the eighth factor of the solve and its exponent is dropped,
    as in Verdoolaege et al. 2021 eq. 4.
    The prefactor gives the published value at REFERENCE_PLASMA.
    """
    published_leaves = trainable_scaling(published_scaling)
    solved_exponents = [EXPONENT_BY_BOHM_SLOT[slot] for slot in FEATURE_SET_SLOTS[plain_set]]

    def _log_factors(log_plasma: Array) -> Array:
        plasma_values = jnp.exp(log_plasma)
        plasma = dict(zip(ENGINEERING_SLOTS, plasma_values, strict=True))
        factors = scaling_law_factors(plain_set, plasma, 0.0)
        volume_m3 = plasma_parameters.volume_elliptic_torus(
            plasma["geometric_axis_r"], plasma["minor_radius"], plasma["elongation_volumetric"]
        )
        temperature_keV = plasma_parameters.stored_energy_temperature_keV(
            plasma["energy_mhd_MJ"], plasma["n_e_line_average_1e20"], volume_m3
        )
        ln_lambda = plasma_parameters.coulomb_logarithm(temperature_keV, plasma["n_e_line_average_1e20"])
        # The gradient of nu* without that of its Coulomb logarithm, at the same value
        factors["alpha_nu_star"] = factors["alpha_nu_star"] / ln_lambda * jax.lax.stop_gradient(ln_lambda)
        factor_values = [factors[name] for name in solved_exponents]
        if plain_set == "dimensionless":
            factor_values.append(plasma["geometric_axis_r"])
        factor_vector = jnp.stack(factor_values)
        return jnp.log(factor_vector)

    def _log_law(log_plasma: Array) -> Array:
        plasma_values = jnp.exp(log_plasma)
        plasma = dict(zip(ENGINEERING_SLOTS, plasma_values, strict=True))
        factors = scaling_law_factors("engineering", plasma, 0.0)
        taue_s = power_law(published_leaves, factors)
        bohm_time_s = _bohm_time_of_plasma(plasma)
        theta = taue_s / bohm_time_s
        return jnp.log(theta)

    reference_values = jnp.asarray([REFERENCE_PLASMA[slot] for slot in ENGINEERING_SLOTS], dtype=float)
    log_reference = jnp.log(reference_values)
    factor_exponents = jax.jacfwd(_log_factors)(log_reference)
    law_exponents = jax.grad(_log_law)(log_reference)
    solution = jnp.linalg.solve(factor_exponents.T, law_exponents)
    # The R_geo exponent of the dimensionless set is the last of the solution and has no name to go with
    exponents = {name: float(alpha) for name, alpha in zip(solved_exponents, solution, strict=False)}
    log_factors_reference = _log_factors(log_reference)
    log_factor_by_name = dict(zip(solved_exponents, log_factors_reference, strict=False))
    log_power_terms = sum(alpha * log_factor_by_name[name] for name, alpha in exponents.items())
    log_coeff = _log_law(log_reference) - log_power_terms
    coeff = jnp.exp(log_coeff)
    return {"coeff": float(coeff), **exponents}


def start_scalings(feature_set: str) -> dict[str, dict[str, float]]:
    """Starting coefficients of the two laws under a feature set, by TaueScalingLaw field

    ITER89-P and IPB98(y,2) as published under an engineering set, converted under a Bohm set.
    A -metal set starts with the exponent of its wall factor at 0, a carbon and a metal wall alike.
    """
    published = {"scaling_lmode": ITER89P_LMODE, "scaling_hmode": IPB98Y2_HMODE}
    scalings = {field: dict(scaling) for field, scaling in published.items()}
    if feature_set in BOHM_FEATURE_SETS:
        plain_set = feature_set.removesuffix(METAL_SUFFIX)
        scalings = {field: _bohm_start_scaling(plain_set, scaling) for field, scaling in published.items()}
    if feature_set.endswith(METAL_SUFFIX):
        for scaling in scalings.values():
            scaling[WALL_EXPONENT] = 0.0
    return scalings


def blend_input_count(feature_set: str) -> int:
    """Inputs of the blend network, the features of the set and the logarithm of the heating power over the L-H threshold"""
    return len(FEATURE_SET_SLOTS[feature_set]) + 1


class TaueScalingLaw(eqx.Module):
    """Predict tau_e as the linear blend of an L-mode and an H-mode scaling law, the weight of the H-mode law given by a network

    The laws are written in the factors of the feature set.
    The network reads the features of the model and log(P_heat / P_LH), with P_LH the threshold of lh_threshold_power_MW.
    Its last layer starts at zero, so an untrained model weighs both laws alike and the weight has its full gradient in every plasma.
    """

    # Trainable coefficient leaves, NOT static
    # trainable_leaves selects them so the scaling law fits its coefficients to data
    scaling_lmode: dict[str, Array]
    scaling_hmode: dict[str, Array]
    blend_nn: eqx.nn.MLP

    feature_set: str = eqx.field(static=True)

    def __init__(self, feature_set: str, nn_width: int, nn_depth: int, prng_seed: int):
        """Start from the published laws in the factors of the feature set (start_scalings) at equal weights"""
        scalings = start_scalings(feature_set)
        self.scaling_lmode = trainable_scaling(scalings["scaling_lmode"])
        self.scaling_hmode = trainable_scaling(scalings["scaling_hmode"])
        self.feature_set = feature_set
        blend_nn = eqx.nn.MLP(
            in_size=blend_input_count(feature_set),
            out_size=1,
            width_size=nn_width,
            depth=nn_depth,
            key=jax.random.PRNGKey(prng_seed),
        )
        last_layer_zeroed = zeroed_linear(blend_nn.layers[-1])
        self.blend_nn = eqx.tree_at(lambda nn: nn.layers[-1], blend_nn, last_layer_zeroed)

    def __call__(
        self,
        inputs: InputNormalizer.Inputs,
        power_ohm_MW: ArrayLike,
        energy_mhd_MJ: ArrayLike,
        wall_flag: ArrayLike,
        feature_vec: Array,
    ) -> TauePredictorOutputs:
        """Predict tau_e of one plasma from the physical inputs and a positive stored energy

        power_ohm_MW: the P_oh predicted by the submodule, never the measured one,
        which would hand this model a signal the others do not get
        feature_vec: features of the plasma from the normalizer of the model
        """
        power_heat_MW = inputs.power_additional_MW + power_ohm_MW
        law_inputs = {
            "ip_MA": inputs.ip_MA,
            "b_geo": inputs.b_geo,
            "geometric_axis_r": inputs.geometric_axis_r,
            "minor_radius": inputs.minor_radius,
            "elongation_volumetric": inputs.elongation_volumetric,
            "n_e_line_average_1e20": inputs.n_e_line_average_1e20,
            "power_MW": power_heat_MW,
        }
        plasma: dict[str, ArrayLike] = {slot: jnp.maximum(value, MIN_LAW_INPUT) for slot, value in law_inputs.items()}
        plasma["energy_mhd_MJ"] = energy_mhd_MJ
        factors = scaling_law_factors(self.feature_set, plasma, wall_flag)
        # Theta to tau_E under a Bohm set
        time_unit_s = _bohm_time_of_plasma(plasma) if self.feature_set in BOHM_FEATURE_SETS else 1.0
        taue_lmode = time_unit_s * power_law(self.scaling_lmode, factors)
        taue_hmode = time_unit_s * power_law(self.scaling_hmode, factors)

        # The threshold is written for the areal elongation, the volumetric one stands in for it
        power_threshold_MW = plasma_parameters.lh_threshold_power_MW(
            plasma["ip_MA"],
            plasma["b_geo"],
            plasma["geometric_axis_r"],
            plasma["minor_radius"],
            plasma["elongation_volumetric"],
            plasma["n_e_line_average_1e20"],
        )
        power_over_threshold = plasma["power_MW"] / power_threshold_MW
        log_power_over_threshold = jnp.log(power_over_threshold)
        blend_input = jnp.append(feature_vec, log_power_over_threshold)
        blend_output = self.blend_nn(blend_input).squeeze()
        hmode_weight = jax.nn.sigmoid(blend_output)
        taue = (1.0 - hmode_weight) * taue_lmode + hmode_weight * taue_hmode

        bounded = bound_taue(taue)
        taue_pred = bounded.squeeze()

        return TauePredictorOutputs(
            taue_pred=taue_pred,
            debug_info={
                "power_over_threshold": power_over_threshold,
                "taue_lmode": taue_lmode,
                "taue_hmode": taue_hmode,
                "hmode_weight": hmode_weight,
            },
        )


class PowerBalanceSciMLTaueScalingLaw(PowerBalanceSciMLTaue):
    MODEL_TYPES: ClassVar[dict[str, str]] = {"sciml-taue-scalinglaw": "SciML tau_E scaling law"}
    WIDTH_HYPERPARAMETERS: ClassVar[dict[str, int]] = {"nn_width": 1}
    # No hidden layer is narrower than the inputs of the blend network under any feature set
    WIDTH_FLOORS: ClassVar[dict[str, int]] = {"nn_width": MAX_FEATURE_COUNT + 1}

    taue_predictor: TaueScalingLaw
    normalizer: InputNormalizer
    p_oh_predictor: OhmicPower
    p_rad_predictor: RadiatedPower | None

    @classmethod
    def trainable_parameter_count(cls, model_type: str, model_init_config: dict) -> int:
        """Count the coefficients of the two laws, a prefactor and its exponents each, and the parameters of the blend network"""
        feature_set = model_init_config["data_normalization"]
        if feature_set in BOHM_FEATURE_SETS:
            # An exponent for each slot, the wall flag included
            coefficient_count = len(SCALING_LAW_FIELDS) * (1 + len(FEATURE_SET_SLOTS[feature_set]))
        else:
            coefficient_count = len(ITER89P_LMODE) + len(IPB98Y2_HMODE)
            if feature_set.endswith(METAL_SUFFIX):
                coefficient_count += len(SCALING_LAW_FIELDS)
        in_size = blend_input_count(feature_set)
        network_count = mlp_parameter_count(in_size, 1, model_init_config["nn_width"], model_init_config["nn_depth"])
        return coefficient_count + network_count

    @classmethod
    def init(
        cls, model_type: str, model_init_config: dict, normalizer: InputNormalizer, submodules: tuple | None
    ) -> "PowerBalanceSciMLTaueScalingLaw":
        p_oh_predictor, p_rad_predictor = submodules
        taue_predictor = TaueScalingLaw(
            normalizer.feature_set, model_init_config["nn_width"], model_init_config["nn_depth"], model_init_config["prng_seed"]
        )
        return cls(
            model_type=model_type,
            taue_predictor=taue_predictor,
            normalizer=normalizer,
            p_oh_predictor=p_oh_predictor,
            p_rad_predictor=p_rad_predictor,
        )

    def taue_trainable_leaves(self, transfer: bool) -> list | dict:
        if transfer:
            # The laws have no last-layer analog, so all their coefficients train beside the last layer of the blend network
            last_layer = self.taue_predictor.blend_nn.layers[-1]
            transfer_leaves = [last_layer.weight, last_layer.bias]
            for name in SCALING_LAW_FIELDS:
                scaling = getattr(self.taue_predictor, name)
                transfer_leaves += list(scaling.values())
            return transfer_leaves
        return eqx.filter(self.taue_predictor, eqx.is_inexact_array)

    def predict_taue(self, inputs: InputNormalizer.Inputs, power_ohm_MW: ArrayLike, energy_mhd_MJ: ArrayLike) -> TauePredictorOutputs:
        wall_flag = self.normalizer.device_wall_flag(inputs.ds_source_idx)
        feature_vec = self.normalizer(inputs, energy_mhd_MJ)
        return self.taue_predictor(inputs, power_ohm_MW, energy_mhd_MJ, wall_flag, feature_vec)
