"""Density laws of the Bohm-gyroBohm TORAX transport predictor: the pinch that sets the shape, the density at the LCFS, and the diffusivity

Without a source the density settles where diffusion and pinch cancel, d ln n / d rho = -g.
So the laws give the log gradient g of the density, and the pinch follows from it, V = -g D / a in the circular geometry:
- a core part, linear in rho between its values at GRADIENT_KNOTS_RHO
- an edge term that falls off inward over the width of the pedestal.
  Its amplitude follows from the line average, the density at the LCFS, and the core part
The diffusivity comes from the confinement time and sets how fast the density follows, not where it settles.

The constants of the laws are fitted to the training profiles of a case when its model is built (fit_density_laws).
Each profile is taken as the one its inputs settle at, so the fit needs no simulation.
"""

from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from jaxtyping import Array, ArrayLike
from loguru import logger
from scipy.optimize import minimize
from torax import experimental as torax_experimental
from torax._src import math_utils as torax_math_utils
from torax._src.geometry import geometry as torax_geometry

from transport_study import RADIAL_DIM, TIME_COORD
from transport_study.modules import trb_utils
from transport_study.modules.torax_common import DENSITY_TRANSPORT_KEY, J01_SQUARED
from transport_study.modules.transport_predictor import gyrobohm_heat_laws
from transport_study.modules.transport_predictor.module import (
    TRANSPORT_INPUT_VARS,
    Inputs,
    energy_mhd_from_profiles,
)
from transport_study.modules.transport_predictor.train_configs import (
    MIN_DENSITY_DIFFUSIVITY,
)

# Mean over rho_tor_norm of a measured density profile over its line average, 0.96 to 1.0 on every device
MEAN_TO_LINE_AVERAGE = 0.975

# Radii between which the core part of g is linear.
# It is zero on the axis, takes the values of gradient_axis, gradient_mid, and gradient_outer at the next three, and stays at the last
GRADIENT_KNOTS_RHO = (0.0, 0.15, 0.45, 0.75, 1.0)
# Decay length of the edge term in rho, set by hand.
# In H-mode it lies between half an EPED pedestal width, 0.076 sqrt(beta_p,ped) in psi_N or 0.02 in rho at beta_p,ped of 0.3 to 0.4,
# and the 0.026 to 0.04 over which measured DIII-D densities decay.
# The fitted laws give the same chi for any value from 0.02 to 0.05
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

# Major radius [m] at which the size slopes of the laws vanish, that of DIII-D
MAJOR_RADIUS_REFERENCE_M = 1.7
# Rows of the array that holds the constants of the laws.
# edge_density is the logit of the place of n_e(LCFS) / line average within EDGE_FRACTION_BOUNDS
LAW_NAMES = ("gradient_axis", "gradient_mid", "gradient_outer", "edge_density")
# Constants before a fit, and the values its prior pulls them to:
# a log gradient of 0.5 everywhere in the core and an LCFS density in the middle of its range.
# The columns are a constant, a slope on the H-mode share - 0.5, and a slope on ln(R / MAJOR_RADIUS_REFERENCE_M)
LAWS_PRIOR = ((0.5, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.0, 0.0), (0.0, 0.0, 0.0))
# Constants the fit moves, the gradients on the axis and in the outer core take no slope on the H-mode share
LAWS_FITTED = ((True, False, True), (True, True, True), (True, False, True), (True, True, True))
# Chi a constant of each law costs per square of its distance to the prior.
# The density at the LCFS costs least, since it differs most between the devices:
# a quarter to a third of the line average on C-Mod, MAST, and TCV, and about half of it on DIII-D
PRIOR_STRENGTHS = (0.1, 0.1, 0.1, 0.01)
# Weight of the chi of the gradients beside that of the values, that of the validation loss
FIT_GRADIENT_WEIGHT = 0.2
# Relative change of the loss at which the fit stops, a few times what single precision resolves
FIT_TOLERANCE = 1e-6
# Fresh timeslices the fit draws from each device
N_FIT_TIMESLICES = 4000
# Fields of Inputs
INPUT_NAMES = (*TRANSPORT_INPUT_VARS, "ds_source_idx")


def _law_values(laws: Array, inputs: Inputs, share_h_mode: Array) -> dict[str, Array]:
    """Return the value of every law at a timeslice, by name"""
    size = jnp.log(inputs.geometric_axis_r / MAJOR_RADIUS_REFERENCE_M)
    constant = jnp.ones_like(size)
    features = jnp.stack([constant, share_h_mode - 0.5, size])
    values = laws @ features
    return dict(zip(LAW_NAMES, values, strict=True))


def _edge_term_width(share_h_mode: Array) -> Array:
    """Return the decay length of the edge term in rho, between that of an L-mode and that of an H-mode by the H-mode share"""
    return EDGE_WIDTH_L_MODE * (EDGE_WIDTH_H_MODE / EDGE_WIDTH_L_MODE) ** share_h_mode


def _settled_log_density(rho: Array, values: dict[str, Array], share_h_mode: Array) -> Array:
    """Return ln(n_e / line average) on rho of the density a plasma settles at, its mean over rho MEAN_TO_LINE_AVERAGE

    rho: Points from the axis to the LCFS
    values: Values of the laws (_law_values)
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
    amplitude = jnp.log(MEAN_TO_LINE_AVERAGE / mean_core)
    for _ in range(N_AMPLITUDE_STEPS):
        density = density_core * jnp.exp(amplitude * edge_shape)
        mean = jnp.trapezoid(density, rho)
        slope = jnp.trapezoid(density * edge_shape, rho)
        step = jnp.clip((mean - MEAN_TO_LINE_AVERAGE) / slope, -MAX_AMPLITUDE_STEP, MAX_AMPLITUDE_STEP)
        amplitude = jnp.clip(amplitude - step, *EDGE_AMPLITUDE_BOUNDS)
    return log_density_core + amplitude * edge_shape


def density_coefficients(
    laws: Array,
    inputs: Inputs,
    geometry: torax_geometry.Geometry,
    share_h_mode: Array,
    confinement_time_s: ArrayLike,
    nn_changes: dict[str, Array],
) -> dict:
    """Return the diffusivity [m^2 / s] and the pinch [m / s] on the faces, and the density at the LCFS [1e20 m^-3]

    laws: Constants of the laws, a row per entry of LAW_NAMES
    geometry: TORAX geometry of the timeslice, at its settled density the pinch balances the diffusion
    nn_changes: Raw network outputs, each a change that is zero before training:
        diffusivity, gradient_core at the two inner knots of g, gradient_outer, and edge_density
    """
    values = _law_values(laws, inputs, share_h_mode)
    change_core, change_outer = jnp.tanh(nn_changes["gradient_core"]), jnp.tanh(nn_changes["gradient_outer"])
    values_changed = {
        "gradient_axis": values["gradient_axis"] + change_core,
        "gradient_mid": values["gradient_mid"] + change_core,
        "gradient_outer": values["gradient_outer"] + change_outer,
        "edge_density": values["edge_density"] + nn_changes["edge_density"],
    }
    rho_face = geometry.rho_face_norm
    rho_points = jnp.concatenate([rho_face[:1], geometry.rho_norm, rho_face[-1:]])
    log_density = _settled_log_density(rho_points, values_changed, share_h_mode)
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


def _drawn_timeslices(ds_train: xr.Dataset, device_shares: Mapping[str, float] | None, prng_seed: int) -> xr.Dataset:
    """Return N_FIT_TIMESLICES random fresh timeslices of every device of the training samples, with their weight in the fit (fit_weight)

    The weights of a device add up to its share, or without device_shares to its share of the fresh timeslices.
    A timeslice counts once per sample that holds it, as in the training loss
    """
    names = [*INPUT_NAMES, trb_utils.FRESH_PROFILE]
    for channel, error_vars in trb_utils.CHI_ERROR_VARS.items():
        names += [channel, f"{channel}_gradient", *error_vars]
    sample_dim, time_dim = ds_train[TIME_COORD].dims
    # The loader holds JAX arrays, which xarray cannot index pointwise
    ds_samples = ds_train[names].transpose(sample_dim, time_dim, ...).as_numpy()
    # A sample that reaches past the end of its shot repeats the last timeslice
    mask_real = trb_utils.real_timeslice_mask(ds_samples[TIME_COORD], time_dim)
    fresh_profile = ds_samples[trb_utils.FRESH_PROFILE].values
    mask_fresh = mask_real.values & (fresh_profile > 0.5)
    device_of_sample = ds_samples["ds_source_idx"].values[:, 0].astype(int)
    device_names = trb_utils.device_names_by_idx()
    generator = np.random.default_rng(prng_seed)
    parts = []
    for device_idx in np.unique(device_of_sample):
        samples, steps = np.nonzero(mask_fresh & (device_of_sample == device_idx)[:, None])
        n_drawn = min(N_FIT_TIMESLICES, len(samples))
        drawn = generator.choice(len(samples), n_drawn, replace=False)
        samples_drawn = xr.DataArray(samples[drawn], dims="timeslice")
        steps_drawn = xr.DataArray(steps[drawn], dims="timeslice")
        ds_device = ds_samples.isel({sample_dim: samples_drawn, time_dim: steps_drawn})
        share = len(samples) / mask_fresh.sum() if device_shares is None else device_shares[device_names[device_idx]]
        fit_weights = np.full(n_drawn, share / n_drawn)
        ds_device["fit_weight"] = ("timeslice", fit_weights)
        parts.append(ds_device)
    return xr.concat(parts, dim="timeslice", coords="minimal", compat="override", join="override")


def fit_density_laws(laws_prior: Array, ds_train: xr.Dataset, device_shares: Mapping[str, float] | None, prng_seed: int) -> Array:
    """Return the constants of the laws that fit the density profiles of the training samples best

    The loss is the chi of the density, values plus gradients, and the squared distance of each law to laws_prior times its PRIOR_STRENGTHS.
    ds_train: Samples of the training loader
    device_shares: Share of each training device in the loss, None for the same weight of every fresh timeslice
    """
    ds_drawn = _drawn_timeslices(ds_train, device_shares, prng_seed)
    timeslices = {name: jnp.asarray(variable.values, jnp.float32) for name, variable in ds_drawn.data_vars.items()}
    rho = jnp.asarray(ds_train[RADIAL_DIM].values, jnp.float32)
    inputs = Inputs(**{name: timeslices[name] for name in INPUT_NAMES})
    sigma_floors = {}
    device_names = trb_utils.device_names_by_idx()
    for device_idx, ds_device in ds_drawn.groupby("ds_source_idx"):
        device = device_names[int(device_idx)]
        sigma_floors[device] = trb_utils.chi_sigma_floors_of([ds_device], f"the density fit on {device}")

    def measured_h_mode_share(inputs_one: Inputs, ne: Array, te: Array) -> Array:
        """Return the H-mode share at the stored energy of measured profiles"""
        energy_mhd_MJ = energy_mhd_from_profiles(ne, te, rho, inputs_one.volume_m3)
        power_ohm_MW = gyrobohm_heat_laws.ohmic_power_MW(inputs_one, energy_mhd_MJ)
        return gyrobohm_heat_laws.h_mode_share(inputs_one, inputs_one.power_additional_MW + power_ohm_MW, jnp.zeros(2))

    def settled_density_1e20(laws: Array, inputs_one: Inputs, share_h_mode: Array) -> Array:
        """Return the density [1e20 m^-3] on rho a timeslice settles at"""
        values = _law_values(laws, inputs_one, share_h_mode)
        log_density = _settled_log_density(rho, values, share_h_mode)
        return jnp.exp(log_density) * inputs_one.n_e_line_average_1e20

    shares_h_mode = jax.vmap(measured_h_mode_share)(inputs, timeslices["n_e_1e20"], timeslices["t_e_keV"])
    settled_densities = jax.vmap(settled_density_1e20, in_axes=(None, 0, 0))
    mask_fitted = np.array(LAWS_FITTED)
    rows_fitted, columns_fitted = np.nonzero(mask_fitted)
    prior_strengths = jnp.array(PRIOR_STRENGTHS)[:, None]
    value_error, gradient_error = trb_utils.CHI_ERROR_VARS["n_e_1e20"]
    value_floor = trb_utils.per_sample_sigma_floor(timeslices["ds_source_idx"], sigma_floors, value_error)
    gradient_floor = trb_utils.per_sample_sigma_floor(timeslices["ds_source_idx"], sigma_floors, gradient_error)

    def loss(constants: Array) -> Array:
        laws = laws_prior.at[rows_fitted, columns_fitted].set(constants)
        density = settled_densities(laws, inputs, shares_h_mode)
        chi = trb_utils.chi_profile_loss(
            density,
            timeslices["n_e_1e20"],
            timeslices[value_error],
            timeslices["n_e_1e20_gradient"],
            timeslices[gradient_error],
            value_floor,
            gradient_floor,
            rho,
            FIT_GRADIENT_WEIGHT,
        )
        prior_cost = jnp.sum(prior_strengths * (laws - laws_prior) ** 2)
        return jnp.sum(timeslices["fit_weight"] * chi) + prior_cost

    loss_and_gradient = jax.jit(jax.value_and_grad(loss))

    def objective(constants: np.ndarray) -> tuple[float, np.ndarray]:
        constants_float32 = jnp.asarray(constants, jnp.float32)
        value, gradient = loss_and_gradient(constants_float32)
        return float(value), np.asarray(gradient, dtype=float)

    constants_start = np.asarray(laws_prior, dtype=float)[mask_fitted]
    fit = minimize(objective, constants_start, jac=True, method="L-BFGS-B", options={"ftol": FIT_TOLERANCE})
    if not np.isfinite(fit.fun):
        raise ValueError(f"The fit of the density laws ended at a loss of {fit.fun}: {fit.message}")
    if not fit.success:
        logger.warning(f"The fit of the density laws stopped before it converged: {fit.message}")
    constants_fitted = jnp.asarray(fit.x, jnp.float32)
    laws_fitted = laws_prior.at[rows_fitted, columns_fitted].set(constants_fitted)
    laws_float64 = np.asarray(laws_fitted, dtype=float)
    laws_rounded = np.round(laws_float64, 3).tolist()
    constants_by_law = dict(zip(LAW_NAMES, laws_rounded, strict=True))
    logger.info(f"Density laws fitted at chi {fit.fun:.2f} after {fit.nit} iterations: {constants_by_law}")
    return laws_fitted
