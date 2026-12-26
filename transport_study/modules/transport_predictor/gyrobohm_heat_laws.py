"""Heating and confinement laws of the Bohm-gyroBohm TORAX transport predictor

The laws give the absorbed and the ohmic power, the H-mode share, and the confinement time at them.
turbulent_multipliers scales the turbulent transport so that a steady plasma holds the stored energy of the laws.
The stored energy is that of energy_mhd_from_profiles, twice the energy of the electrons,
and the constants of this module hold for it.
"""

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike
from scipy.constants import eV
from torax import experimental as torax_experimental
from torax._src import math_utils as torax_math_utils

from transport_study.modules import plasma_parameters
from transport_study.modules.power_balance.sciml_taue_scalinglaw import (
    IPB98Y2_HMODE,
    power_law,
    scaling_law_factors,
    trainable_scaling,
)
from transport_study.modules.transport_predictor.module import Inputs
from transport_study.modules.transport_predictor.train_configs import (
    PEDESTAL_TOP_RHO_NORM,
    TRANSPORT_BLOCK_UPDATES,
)

# Smallest heating power [MW] inside the laws, a plasma without any would have an infinite confinement time
MIN_HEATING_POWER_MW = 0.02

# Absorbed share of the additional power, 1 - exp(-depth n_e a), the depth per 1e20 m^-2 of line-integrated density.
# A power balance with the laws of this module gives 11 to 18 on the source devices and on low-power DIII-D shots
ABSORPTION_DEPTH = 12.0

# Ohmic power over that of the Spitzer resistivity at T = W / (3 n V) and Z_eff 1.
# It covers the effective charge, the trapped particles, and the shape of the profiles.
# TORAX computes two to five times the measured ohmic power at the prescribed current profile
OHMIC_TO_SPITZER = 1.2
# Smallest T [keV] in the ohmic law, whose resistivity rises as T^-1.5
MIN_OHMIC_TEMPERATURE_KEV = 0.05
# Range of the factor on the conductivity that brings the ohmic power of TORAX to that of the law
CONDUCTIVITY_MULTIPLIER_BOUNDS = (0.2, 20.0)
# Smallest ohmic power [MW] that factor is computed with
MIN_OHMIC_POWER_MW = 1e-3

# Steepness of the two sigmoids of the H-mode share, in ln(density) and in ln(power)
ACCESS_SHARPNESS = 6.0
# ln(heating power / threshold power) at the half of the power sigmoid at the aspect ratio of a conventional tokamak,
# and its rise with (epsilon / ACCESS_EPSILON_REFERENCE)^4 - 1, which keeps nearly every MAST plasma in L-mode as measured
ACCESS_LOG_POWER_RATIO = 0.3
ACCESS_SPHERICAL_SLOPE = 0.2
ACCESS_EPSILON_REFERENCE = 0.35

# H98 of an L-mode plasma, half that of an H-mode one
L_MODE_H98 = 0.5

# Lowest rho_norm of the faces the power balance is averaged over, the gradients vanish on the axis
BALANCE_RHO_LOW = 0.3
# Smallest share of the target power the turbulent terms conduct where the neoclassical transport takes more than the rest
MIN_TURBULENT_SHARE = 0.05
# Smallest heating inside the averaged faces over the total, radiation from the core can exceed the heating there for a moment
MIN_ENCLOSED_SHARE = 0.1
MEGAJOULE_PER_KEV = eV * 1e3 / 1e6


def absorption_fraction(nn_absorption_out: ArrayLike, inputs: Inputs) -> Array:
    """Return the absorbed share of the additional power, 1 - exp(-depth n_e a)

    nn_absorption_out: Raw network output, the log of a factor on ABSORPTION_DEPTH
    """
    optical_depth = ABSORPTION_DEPTH * jnp.exp(nn_absorption_out)
    line_density_1e20_m2 = inputs.n_e_line_average_1e20 * inputs.minor_radius
    return 1.0 - jnp.exp(-optical_depth * line_density_1e20_m2)


def ohmic_power_MW(inputs: Inputs, energy_mhd_MJ: ArrayLike) -> Array:
    """Return the ohmic power [MW] at a stored energy, OHMIC_TO_SPITZER times the Spitzer power"""
    temperature_keV = plasma_parameters.stored_energy_temperature_keV(energy_mhd_MJ, inputs.n_e_line_average_1e20, inputs.volume_m3)
    temperature_floored_keV = jnp.maximum(temperature_keV, MIN_OHMIC_TEMPERATURE_KEV)
    spitzer_MW = plasma_parameters.spitzer_ohmic_power_MW(
        inputs.ip_MA, temperature_floored_keV, inputs.geometric_axis_r, inputs.minor_radius, inputs.elongation_volumetric
    )
    return OHMIC_TO_SPITZER * spitzer_MW


def conductivity_multiplier(multiplier_state: ArrayLike, power_ohm_state_MW: ArrayLike, power_ohm_law_MW: ArrayLike) -> Array:
    """Return the factor on the conductivity at which TORAX heats with the ohmic power of the law

    The current is prescribed, so its ohmic power goes as the inverse of the conductivity.
    multiplier_state: Factor that TORAX computed power_ohm_state_MW with
    """
    power_at_unit_multiplier_MW = multiplier_state * power_ohm_state_MW
    multiplier = power_at_unit_multiplier_MW / jnp.maximum(power_ohm_law_MW, MIN_OHMIC_POWER_MW)
    return jnp.clip(multiplier, *CONDUCTIVITY_MULTIPLIER_BOUNDS)


def h_mode_share(inputs: Inputs, power_heating_MW: ArrayLike, nn_access_out: Array) -> Array:
    """Return the share of H-mode, 0 to 1, a sigmoid in density times a sigmoid in heating power

    The density is compared with that of the lowest L-H threshold power (plasma_parameters.lh_minimum_density_1e20),
    the power with the threshold power (plasma_parameters.lh_threshold_power_MW).
    The threshold power measured on MAST is several times that law, so the power needed rises toward a low aspect ratio.
    nn_access_out: Two raw network outputs, shifts of ln(density) and of ln(power) by up to 1
    """
    plasma = (inputs.ip_MA, inputs.b_geo, inputs.geometric_axis_r, inputs.minor_radius)
    density_minimum_1e20 = plasma_parameters.lh_minimum_density_1e20(*plasma)
    threshold_MW = plasma_parameters.lh_threshold_power_MW(*plasma, inputs.elongation_volumetric, inputs.n_e_line_average_1e20)
    epsilon = plasma_parameters.inverse_aspect_ratio(inputs.minor_radius, inputs.geometric_axis_r)
    spherical_term = ACCESS_SPHERICAL_SLOPE * ((epsilon / ACCESS_EPSILON_REFERENCE) ** 4 - 1.0)
    density_shift, power_shift = jnp.tanh(nn_access_out)
    log_density_ratio = jnp.log(inputs.n_e_line_average_1e20 / density_minimum_1e20)
    power_MW = jnp.maximum(power_heating_MW, MIN_HEATING_POWER_MW)
    log_power_ratio = jnp.log(power_MW / threshold_MW)
    log_power_excess = log_power_ratio - ACCESS_LOG_POWER_RATIO - spherical_term
    share_density = jax.nn.sigmoid(ACCESS_SHARPNESS * (log_density_ratio + density_shift))
    share_power = jax.nn.sigmoid(ACCESS_SHARPNESS * (log_power_excess + power_shift))
    return share_density * share_power


def confinement_time_s(inputs: Inputs, power_heating_MW: ArrayLike, share_h_mode: ArrayLike) -> Array:
    """Return the confinement time [s] at a heating power, the IPB98(y,2) law at an H98 between L_MODE_H98 and 1 by the H-mode share"""
    plasma: dict[str, ArrayLike] = {
        "ip_MA": inputs.ip_MA,
        "b_geo": inputs.b_geo,
        "geometric_axis_r": inputs.geometric_axis_r,
        "minor_radius": inputs.minor_radius,
        "elongation_volumetric": inputs.elongation_volumetric,
        "n_e_line_average_1e20": inputs.n_e_line_average_1e20,
        "power_MW": jnp.maximum(power_heating_MW, MIN_HEATING_POWER_MW),
    }
    factors = scaling_law_factors("engineering", plasma)
    scaling = trainable_scaling(IPB98Y2_HMODE)
    iter98_time_s = power_law(scaling, factors)
    h98 = L_MODE_H98 ** (1.0 - share_h_mode)
    return h98 * iter98_time_s


def _enclosed_heating_MW(sim_state: torax_experimental.SimState) -> Array:
    """Return the net heating power [MW] of both species inside every face of a TORAX state, radiation taken off"""
    geo, sources = sim_state.geometry, sim_state.core_sources
    # Power per unit of rho_norm in every cell [W]
    heating_ions = sources.total_sources("power_density_i", geo)
    heating_electrons = sources.total_sources("power_density_e", geo)
    cell_widths = jnp.diff(geo.rho_face_norm)
    heating_cells_MW = (heating_ions + heating_electrons) * cell_widths / 1e6
    enclosed_on_axis_MW = jnp.zeros(1)
    enclosed_beyond_axis_MW = jnp.cumsum(heating_cells_MW)
    return jnp.concatenate([enclosed_on_axis_MW, enclosed_beyond_axis_MW])


def _unit_conducted_powers_MW(sim_state: torax_experimental.SimState) -> tuple[Array, Array, Array]:
    """Return the powers [MW] conducted through every face by the Bohm term, the gyroBohm term, and the neoclassical transport

    The two turbulent terms are at multipliers of 1.
    Their chi are those of the TORAX bohm_gyrobohm model at its default coefficients,
    chi_i twice chi_e in the Bohm term and half of it in the gyroBohm term,
    smoothed over the faces inside the pedestal top as TORAX smooths them.
    """
    geo, core_profiles = sim_state.geometry, sim_state.core_profiles
    kinetic = core_profiles.kinetic
    # Densities [m^-3], temperatures [keV], and the size of their gradients over rho_norm on the faces
    n_e, n_i, t_e_keV = kinetic.n_e.face_value(), kinetic.n_i.face_value(), kinetic.T_e.face_value()
    n_e_gradient = jnp.abs(kinetic.n_e.face_grad())
    t_e_gradient = jnp.abs(kinetic.T_e.face_grad())
    t_i_gradient = jnp.abs(kinetic.T_i.face_grad())
    pressure_gradient = n_e_gradient * t_e_keV + t_e_gradient * n_e
    q_face = core_profiles.poloidal_flux.q_face
    chi_e_bohm = 8e-5 * geo.r_mid_face * q_face**2 / (geo.B_0 * n_e) * pressure_gradient * 1e3 / geo.rho_b
    chi_e_gyrobohm = 5e-6 * jnp.sqrt(t_e_keV * 1e3) / geo.B_0**2 * t_e_gradient * 1e3 / geo.rho_b
    mask_core = geo.rho_face_norm < PEDESTAL_TOP_RHO_NORM - 1e-3
    smoothing_width = TRANSPORT_BLOCK_UPDATES["gyrobohm"]["smoothing_width"]
    smoothing = torax_math_utils.gaussian_smoothing_matrix(geo.rho_face_norm, smoothing_width, active=mask_core, lower_cutoff=0.01)
    chi_e_bohm_smoothed = smoothing @ chi_e_bohm
    chi_e_gyrobohm_smoothed = smoothing @ chi_e_gyrobohm

    def power_MW(chi_e: Array, chi_i: Array) -> Array:
        heat_flux_keV = n_e * chi_e * t_e_gradient + n_i * chi_i * t_i_gradient
        return geo.g1_over_vpr_face * heat_flux_keV * MEGAJOULE_PER_KEV

    neoclassical = sim_state.core_transport.neoclassical
    return (
        power_MW(chi_e_bohm_smoothed, 2.0 * chi_e_bohm_smoothed),
        power_MW(chi_e_gyrobohm_smoothed, 0.5 * chi_e_gyrobohm_smoothed),
        power_MW(neoclassical.chi_face_el, neoclassical.chi_face_ion),
    )


def turbulent_multipliers(
    share_bohm: ArrayLike, share_gyrobohm: ArrayLike, sim_state: torax_experimental.SimState, loss_over_heating: ArrayLike
) -> tuple[Array, Array]:
    """Return the chi multipliers of the Bohm and the gyroBohm term at which a plasma conducts loss_over_heating times its heating

    In a steady state every face conducts the heating inside it.
    So with W / (tau P) for loss_over_heating the stored energy settles where that ratio is 1, on the confinement law.
    Both sides are means over the faces between BALANCE_RHO_LOW and the pedestal top, where TORAX applies the turbulent transport.
    The cell pinned at the pedestal top takes or gives any power, but all that reaches it from the core comes through these faces.
    share_bohm, share_gyrobohm: Powers of the two terms over the power the neoclassical transport leaves to them
    """
    rho_face_norm = sim_state.geometry.rho_face_norm
    mask_averaged = (rho_face_norm > BALANCE_RHO_LOW) & (rho_face_norm < PEDESTAL_TOP_RHO_NORM - 1e-3)
    enclosed_MW = _enclosed_heating_MW(sim_state)
    bohm_MW, gyrobohm_MW, neoclassical_MW = _unit_conducted_powers_MW(sim_state)
    enclosed_mean_MW = jnp.mean(enclosed_MW, where=mask_averaged)
    bohm_mean_MW = jnp.mean(bohm_MW, where=mask_averaged)
    gyrobohm_mean_MW = jnp.mean(gyrobohm_MW, where=mask_averaged)
    neoclassical_mean_MW = jnp.mean(neoclassical_MW, where=mask_averaged)
    total_heating_MW = jnp.maximum(enclosed_MW[-1], MIN_HEATING_POWER_MW)
    enclosed_floored_MW = jnp.maximum(enclosed_mean_MW, MIN_ENCLOSED_SHARE * total_heating_MW)
    target_MW = enclosed_floored_MW * loss_over_heating
    turbulent_MW = jnp.maximum(target_MW - neoclassical_mean_MW, MIN_TURBULENT_SHARE * target_MW)
    return share_bohm * turbulent_MW / bohm_mean_MW, share_gyrobohm * turbulent_MW / gyrobohm_mean_MW
