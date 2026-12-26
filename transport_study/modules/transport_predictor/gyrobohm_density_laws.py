"""Density laws of the Bohm-gyroBohm TORAX transport predictor: the pinch that sets the shape, the density at the LCFS, and the diffusivity

Without a source the density settles where diffusion and pinch cancel, d ln n / d rho = -g.
So the laws give the log gradient g of the density, and the pinch follows from it, V = -g D / a in the circular geometry:
- a core part, linear in rho between its values at GRADIENT_KNOTS_RHO
- an edge term that falls off inward over the width of the pedestal.
  Its amplitude follows from the line average, the density at the LCFS, and the core part
The diffusivity comes from the confinement time and sets how fast the density follows, not where it settles.

The constants of the laws are arguments, fitted to the training data of a case (gyrobohm_case_laws).
"""

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike
from torax import experimental as torax_experimental
from torax._src import math_utils as torax_math_utils
from torax._src.geometry import geometry as torax_geometry

from transport_study.modules.torax_common import DENSITY_TRANSPORT_KEY, J01_SQUARED
from transport_study.modules.transport_predictor.gyrobohm_heat_laws import (
    PLASMA_REFERENCE,
)
from transport_study.modules.transport_predictor.module import Inputs
from transport_study.modules.transport_predictor.train_configs import (
    MIN_DENSITY_DIFFUSIVITY,
)

# Radii between which the core part of g is linear.
# It is zero on the axis, takes the values of gradient_axis, gradient_mid, and gradient_outer at the next three, and stays at the last
GRADIENT_KNOTS_RHO = (0.0, 0.15, 0.45, 0.75, 1.0)
# Decay length of the edge term in rho, set by hand.
# The fitted laws give the same chi for any value from 0.02 to 0.05 in H-mode
EDGE_WIDTH_H_MODE = 0.03
EDGE_WIDTH_L_MODE = 0.10
# Range of the amplitude of the edge term, the log ratio of the density inside the edge layer to that at the LCFS
EDGE_AMPLITUDE_BOUNDS = (-1.0, 4.0)
# Newton steps on that amplitude, and the largest one
N_AMPLITUDE_STEPS = 4
MAX_AMPLITUDE_STEP = 0.7
# Range of the density at the LCFS over the line average
EDGE_FRACTION_BOUNDS = (0.02, 0.92)

# Diffusivity over a^2 / (J01_SQUARED tau_E) at mid radius, the exponent of its rise with rho,
# and the factor on it at the LCFS of an H-mode pedestal.
# The steady density does not depend on them
DIFFUSIVITY_LEVEL = 0.4
DIFFUSIVITY_RADIAL_EXPONENT = 1.0
DIFFUSIVITY_PEDESTAL_FACTOR = 0.25

# Rows of the array that holds the constants of the laws.
# edge_density is the logit of the place of n_e(LCFS) / line average within EDGE_FRACTION_BOUNDS
LAW_NAMES = ("gradient_axis", "gradient_mid", "gradient_outer", "edge_density")


def law_values(laws: Array, inputs: Inputs, share_h_mode: Array) -> dict[str, Array]:
    """Return the value of every law at a timeslice, by name

    laws: Row per entry of LAW_NAMES of a constant, a slope on the H-mode share - 0.5, and a slope on ln(R / R of PLASMA_REFERENCE)
    """
    size = jnp.log(inputs.geometric_axis_r / PLASMA_REFERENCE["geometric_axis_r"])
    constant = jnp.ones_like(size)
    features = jnp.stack([constant, share_h_mode - 0.5, size])
    values = laws @ features
    return dict(zip(LAW_NAMES, values, strict=True))


def _edge_term_width(share_h_mode: Array) -> Array:
    """Return the decay length of the edge term in rho, between that of an L-mode and that of an H-mode by the H-mode share"""
    return EDGE_WIDTH_L_MODE * (EDGE_WIDTH_H_MODE / EDGE_WIDTH_L_MODE) ** share_h_mode


def settled_log_density(rho: Array, values: dict[str, Array], share_h_mode: Array, mean_to_line_average: ArrayLike) -> Array:
    """Return ln(n_e / line average) on rho of the density a plasma settles at

    rho: Points from the axis to the LCFS
    values: Values of the laws (law_values)
    mean_to_line_average: Mean of the density over rho divided by its line average
    """
    gradient_axis, gradient_mid, gradient_outer = values["gradient_axis"], values["gradient_mid"], values["gradient_outer"]
    gradient_on_axis = jnp.zeros_like(gradient_axis)
    knots_rho = jnp.array(GRADIENT_KNOTS_RHO)
    knot_values = jnp.stack([gradient_on_axis, gradient_axis, gradient_mid, gradient_outer, gradient_outer])
    gradient_core = jnp.interp(rho, knots_rho, knot_values)
    fraction_low, fraction_high = EDGE_FRACTION_BOUNDS
    place_in_bounds = jax.nn.sigmoid(values["edge_density"])
    edge_fraction = fraction_low + (fraction_high - fraction_low) * place_in_bounds
    log_fall_from_axis = torax_math_utils.cumulative_trapezoid(gradient_core, rho, initial=0.0)
    log_rise_core = log_fall_from_axis[-1] - log_fall_from_axis
    log_density_core = jnp.log(edge_fraction) + log_rise_core

    # The integral of the edge term from rho to the LCFS, at an amplitude of 1
    edge_width = _edge_term_width(share_h_mode)
    edge_shape = 1.0 - jnp.exp(-(1.0 - rho) / edge_width)
    density_core = jnp.exp(log_density_core)
    mean_core = jnp.trapezoid(density_core, rho)
    amplitude = jnp.log(mean_to_line_average / mean_core)
    for _ in range(N_AMPLITUDE_STEPS):
        density = density_core * jnp.exp(amplitude * edge_shape)
        mean = jnp.trapezoid(density, rho)
        slope = jnp.trapezoid(density * edge_shape, rho)
        step = jnp.clip((mean - mean_to_line_average) / slope, -MAX_AMPLITUDE_STEP, MAX_AMPLITUDE_STEP)
        amplitude = jnp.clip(amplitude - step, *EDGE_AMPLITUDE_BOUNDS)
    return log_density_core + amplitude * edge_shape


def density_coefficients(
    laws: Array,
    mean_to_line_average: ArrayLike,
    inputs: Inputs,
    geometry: torax_geometry.Geometry,
    share_h_mode: Array,
    confinement_time_s: ArrayLike,
    nn_changes: dict[str, Array],
) -> dict:
    """Return the diffusivity [m^2 / s] and the pinch [m / s] on the faces, and the density at the LCFS [1e20 m^-3]

    laws: Constants of the laws (law_values)
    mean_to_line_average: Mean of the density over rho divided by its line average
    geometry: TORAX geometry of the timeslice, at its settled density the pinch balances the diffusion
    nn_changes: Raw network outputs, each a change that is zero before training:
        diffusivity, gradient_core at the two inner knots of g, gradient_outer, and edge_density
    """
    values = law_values(laws, inputs, share_h_mode)
    change_core, change_outer = jnp.tanh(nn_changes["gradient_core"]), jnp.tanh(nn_changes["gradient_outer"])
    values_changed = {
        "gradient_axis": values["gradient_axis"] + change_core,
        "gradient_mid": values["gradient_mid"] + change_core,
        "gradient_outer": values["gradient_outer"] + change_outer,
        "edge_density": values["edge_density"] + nn_changes["edge_density"],
    }
    rho_face = geometry.rho_face_norm
    rho_points = jnp.concatenate([rho_face[:1], geometry.rho_norm, rho_face[-1:]])
    log_density = settled_log_density(rho_points, values_changed, share_h_mode, mean_to_line_average)
    # The exponential scheme of TORAX settles at these log ratios of neighboring cells, and of the last cell and the LCFS.
    # No particles cross the axis
    log_gradient = -jnp.diff(log_density) / jnp.diff(rho_points)
    log_gradient_face = log_gradient.at[0].set(0.0)
    # Factor of D over that of V in the particle balance of TORAX, 1 / a for the circular geometry
    flux_ratio_face = geometry.g1_over_vpr2_face / geometry.g0_over_vpr_face

    diffusivity_mid = DIFFUSIVITY_LEVEL * inputs.minor_radius**2 / (J01_SQUARED * confinement_time_s)
    log_network_factor = jnp.tanh(nn_changes["diffusivity"])
    radial_factor = jnp.exp(DIFFUSIVITY_RADIAL_EXPONENT * (rho_face - 0.5) + log_network_factor)
    # The diffusivity falls over the width of the edge term by the H-mode share
    edge_width = _edge_term_width(share_h_mode)
    edge_distance = (1.0 - rho_face) / (2.0 * edge_width)
    pedestal_extent = jnp.exp(-(edge_distance**4))
    pedestal_factor = 1.0 - share_h_mode * (1.0 - DIFFUSIVITY_PEDESTAL_FACTOR) * pedestal_extent
    diffusivity = jnp.maximum(diffusivity_mid * radial_factor * pedestal_factor, MIN_DENSITY_DIFFUSIVITY)
    return {
        "density_D": diffusivity,
        "density_V": -log_gradient_face * diffusivity * flux_ratio_face,
        "n_e_right_bc": jnp.exp(log_density[-1:]) * inputs.n_e_line_average_1e20,
    }


def density_provider_mapping(coeffs: dict, rho_face: Array) -> dict:
    """Return the runtime-params overrides that hand the diffusivity and the pinch to TORAX

    Both transport domains take the same profiles, TORAX uses one inside and one outside of the pedestal top.
    """
    mapping = {}
    for domain in ("core_transport_models", "pedestal_transport_models"):
        for field, name in (("D_e", "density_D"), ("V_e", "density_V")):
            profile = coeffs[name][jnp.newaxis, :]
            mapping[f"transport_model.{domain}.{DENSITY_TRANSPORT_KEY}.{field}"] = torax_experimental.TimeVaryingArrayUpdate(
                value=profile, rho_norm=rho_face
            )
    return mapping
