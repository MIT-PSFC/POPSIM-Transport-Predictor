"""Fits of the constants of the Bohm-gyroBohm TORAX transport predictor to the training data of a case

fit_case_laws runs once, when the model of a case is built, and no training step changes the constants.
It reads the fresh profiles of the training samples alone, so a case knows nothing of shots it does not train on:
- the ohmic factor, the LCFS temperature, and the mean of the density over its line average are weighted medians
- a profile has a pedestal where T_e at the pedestal top is in the upper of two clusters.
  The medians of the clusters are the pedestal temperatures of H-mode and L-mode
- the H-mode share is a logistic regression of that flag on the logs of the plasma
- the confinement time is a power law whose stored energy matches the measured one, fitted together with the absorption depth
- the density laws take each profile as the one its inputs settle at, so their fit needs no simulation

Priors pull the constants that the data leave open to round values and to gyroBohm theory.
"""

from collections.abc import Callable, Mapping

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from jaxtyping import Array, ArrayLike
from loguru import logger
from scipy.optimize import minimize

from transport_study import RADIAL_DIM, TIME_COORD
from transport_study.modules import trb_utils
from transport_study.modules.torax_common import TE_SCALE_BOUNDS_KEV
from transport_study.modules.transport_predictor import (
    gyrobohm_density_laws,
    gyrobohm_heat_laws,
)
from transport_study.modules.transport_predictor.module import (
    TRANSPORT_INPUT_VARS,
    Inputs,
    energy_mhd_from_profiles,
)
from transport_study.modules.transport_predictor.train_configs import (
    PEDESTAL_TOP_RHO_NORM,
)

# Fields of Inputs
INPUT_NAMES = (*TRANSPORT_INPUT_VARS, "ds_source_idx")
# Fresh timeslices the fits draw from each device
N_FIT_TIMESLICES = 4000
# The rate of change of the stored energy at a timeslice is the slope of a line through the fresh profiles
# of its sample within this time [s], 0 with fewer than MIN_RATE_PROFILES of them
ENERGY_RATE_WINDOW_S = 0.06
MIN_RATE_PROFILES = 3
# Smallest measured ohmic power [MW] the ohmic factor is read from
MIN_MEASURED_OHMIC_POWER_MW = 0.02

# Loss of the logistic regression per square of a slope
ACCESS_PRIOR_STRENGTH = 1e-3

# Exponents of the confinement time of gyroBohm transport, by the names of PLASMA_REFERENCE:
# tau ~ a^2.4 R^0.6 B^0.8 n^0.6 P^-0.6 kappa^0.6
GYROBOHM_EXPONENTS = {
    "ip_MA": 0.0,
    "b_geo": 0.8,
    "n_e_line_average_1e20": 0.6,
    "power_MW": -0.6,
    "geometric_axis_r": 3.0,
    "inverse_aspect_ratio": 2.4,
    "elongation_volumetric": 0.6,
}
# Loss of the confinement fit per square of the distance of an exponent to theory.
# The source devices are close in major radius, so they leave its exponent open and it is held closer
EXPONENT_PRIOR_STRENGTHS = dict.fromkeys(GYROBOHM_EXPONENTS, 1e-3) | {"geometric_axis_r": 1e-1}
# Absorption depth per 1e20 m^-2 its prior pulls to, and the loss per square of the distance in its log
ABSORPTION_DEPTH_PRIOR = 10.0
ABSORPTION_PRIOR_STRENGTH = 1e-2
# Confinement time [s] at PLASMA_REFERENCE the fit starts from
CONFINEMENT_TIME_START_S = 0.05
# Error of ln(W) below which the loss of the confinement fit is quadratic, above it the loss is linear
ENERGY_ERROR_SMOOTHING = 0.05
# Damped steps to the stored energy whose ohmic power is that of the energy itself, and the share of the update each takes
N_ENERGY_STEPS = 25
ENERGY_STEP_SHARE = 0.4
# Largest ln(W / W measured) of a step
MAX_LOG_ENERGY_ERROR = 3.0
# Largest dW/dt over the heating power, the rest sustains the plasma
MAX_RATE_SHARE = 0.7

# Constants of the density laws before their fit, and the values its prior pulls them to:
# a log gradient of 0.5 everywhere in the core and an LCFS density in the middle of its range.
# The columns are those of gyrobohm_density_laws.law_values
DENSITY_LAWS_PRIOR = ((0.5, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.0, 0.0), (0.0, 0.0, 0.0))
# Constants the fit moves, the gradients on the axis and in the outer core take no slope on the H-mode share
DENSITY_LAWS_FITTED = ((True, False, True), (True, True, True), (True, False, True), (True, True, True))
# Chi a constant of each law costs per square of its distance to the prior.
# The density at the LCFS costs least, since it differs most between the devices:
# a quarter to a third of the line average on C-Mod, MAST, and TCV, and about half of it on DIII-D
DENSITY_PRIOR_STRENGTHS = (0.1, 0.1, 0.1, 0.01)
# Weight of the chi of the gradients beside that of the values, that of the validation loss
DENSITY_GRADIENT_WEIGHT = 0.2


class CaseLaws(eqx.Module):
    """Constants of the laws of one case

    A checkpoint holds them, so a restored model needs no fit.
    """

    # Factor on the Spitzer ohmic power (gyrobohm_heat_laws.ohmic_power_MW)
    ohmic_to_spitzer: Array
    # Depth of the absorbed share of the additional power (gyrobohm_heat_laws.absorption_fraction)
    absorption_depth: Array
    # Constant and slopes of the H-mode share (gyrobohm_heat_laws.h_mode_share)
    access_law: Array
    # Constant and exponents of the confinement time (gyrobohm_heat_laws.confinement_time_s)
    confinement_law: Array
    # Pedestal top temperature over the clipped te_approx in H-mode and in L-mode
    pedestal_fraction_h_mode: Array
    pedestal_fraction_l_mode: Array
    # LCFS temperature over the clipped te_approx
    edge_fraction: Array
    # Mean of the density over rho divided by its line average
    mean_to_line_average: Array
    # Constants of the density laws (gyrobohm_density_laws.law_values)
    density_laws: Array


def unfitted_case_laws() -> CaseLaws:
    """Return laws whose constants are all NaN, the shapes a fit or a checkpoint fills"""
    scalar = jnp.full((), jnp.nan, jnp.float32)
    plasma_law = jnp.full(1 + len(gyrobohm_heat_laws.PLASMA_REFERENCE), jnp.nan, jnp.float32)
    density_laws = jnp.full(np.shape(DENSITY_LAWS_PRIOR), jnp.nan, jnp.float32)
    return CaseLaws(
        ohmic_to_spitzer=scalar,
        absorption_depth=scalar,
        access_law=plasma_law,
        confinement_law=plasma_law,
        pedestal_fraction_h_mode=scalar,
        pedestal_fraction_l_mode=scalar,
        edge_fraction=scalar,
        mean_to_line_average=scalar,
        density_laws=density_laws,
    )


def _energy_rates_MW(time_s: np.ndarray, energy_MJ: np.ndarray, mask_fresh: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Return dW/dt [MW] of every row at its step, from a line through its fresh profiles within ENERGY_RATE_WINDOW_S

    time_s, energy_MJ, mask_fresh: One row per timeslice wanted, the sample that holds it along the last axis
    steps: Position of the timeslice in its row
    """
    rows = np.arange(len(steps))
    time_from_step = time_s - time_s[rows, steps][:, None]
    mask_near = mask_fresh & (np.abs(time_from_step) < ENERGY_RATE_WINDOW_S)
    n_near = mask_near.sum(axis=1)
    time_near = np.where(mask_near, time_from_step, 0.0)
    energy_near = np.where(mask_near, energy_MJ, 0.0)
    n_floored = np.maximum(n_near, 1)
    time_mean = time_near.sum(axis=1) / n_floored
    energy_mean = energy_near.sum(axis=1) / n_floored
    time_centered = np.where(mask_near, time_near - time_mean[:, None], 0.0)
    energy_centered = np.where(mask_near, energy_near - energy_mean[:, None], 0.0)
    covariance = np.sum(time_centered * energy_centered, axis=1)
    variance = np.sum(time_centered**2, axis=1)
    rates_MW = np.zeros(len(steps))
    return np.divide(covariance, variance, out=rates_MW, where=n_near >= MIN_RATE_PROFILES)


def _drawn_timeslices(ds_train: xr.Dataset, device_shares: Mapping[str, float] | None, prng_seed: int) -> xr.Dataset:
    """Return N_FIT_TIMESLICES random fresh timeslices of every device of the training samples

    With them come their weight in the fits (fit_weight), the stored energy of their profiles (energy_profiles_MJ),
    and its rate of change (energy_rate_MW).
    The weights of a device add up to its share, or without device_shares to its share of the fresh timeslices.
    A timeslice counts once per sample that holds it, as in the training loss
    """
    names = [*INPUT_NAMES, trb_utils.FRESH_PROFILE, "power_ohm_MW"]
    for channel, error_vars in trb_utils.CHI_ERROR_VARS.items():
        names += [channel, f"{channel}_gradient", *error_vars]
    sample_dim, time_dim = ds_train[TIME_COORD].dims
    # The loader holds JAX arrays, which xarray cannot index pointwise
    ds_samples = ds_train[names].transpose(sample_dim, time_dim, ...).as_numpy()
    # A sample that reaches past the end of its shot repeats the last timeslice
    mask_real = trb_utils.real_timeslice_mask(ds_samples[TIME_COORD], time_dim)
    fresh_profile = ds_samples[trb_utils.FRESH_PROFILE].values
    mask_fresh = mask_real.values & (fresh_profile > 0.5)
    time_s = ds_samples[TIME_COORD].values.astype(float)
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
        ds_device["fit_weight"] = ("timeslice", np.full(n_drawn, share / n_drawn))

        # Stored energy at every step of the samples of the device, for the slope around the drawn ones
        samples_device, rows_drawn = np.unique(samples[drawn], return_inverse=True)
        ds_whole = ds_samples[[*INPUT_NAMES, "n_e_1e20", "t_e_keV"]].isel({sample_dim: samples_device})
        inputs_whole = Inputs(**{name: ds_whole[name].values for name in INPUT_NAMES})
        ne_whole, te_whole = jnp.asarray(ds_whole["n_e_1e20"].values), jnp.asarray(ds_whole["t_e_keV"].values)
        rho = jnp.asarray(ds_whole[RADIAL_DIM].values)
        energy_jax = energy_mhd_from_profiles(ne_whole, te_whole, rho, inputs_whole.volume_m3)
        energy_MJ = np.asarray(energy_jax, dtype=float)[rows_drawn]
        rates_MW = _energy_rates_MW(time_s[samples[drawn]], energy_MJ, mask_fresh[samples[drawn]], steps[drawn])
        ds_device["energy_profiles_MJ"] = ("timeslice", energy_MJ[np.arange(n_drawn), steps[drawn]])
        ds_device["energy_rate_MW"] = ("timeslice", rates_MW)
        parts.append(ds_device)
    return xr.concat(parts, dim="timeslice", coords="minimal", compat="override", join="override")


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, quantiles: float | tuple[float, ...]) -> np.ndarray:
    """Return the quantiles of the values, each counted with its weight"""
    order = np.argsort(values)
    cumulative_share = np.cumsum(weights[order]) / weights.sum()
    values_at_quantiles = np.interp(quantiles, cumulative_share, values[order])
    return np.asarray(values_at_quantiles)


def _cluster_threshold(values: np.ndarray, weights: np.ndarray) -> float:
    """Return the point halfway between the centers of the two clusters a weighted k-means finds in the values

    It splits values of a single cluster as well, as in a case whose few shots all have a pedestal.
    """
    centers = _weighted_quantiles(values, weights, (0.1, 0.9))
    # The centers stop moving after a few passes
    for _ in range(100):
        mask_upper = values > centers.mean()
        center_lower = np.average(values[~mask_upper], weights=weights[~mask_upper])
        center_upper = np.average(values[mask_upper], weights=weights[mask_upper])
        centers = np.array([center_lower, center_upper])
    return float(centers.mean())


def _minimized(loss: Callable[[Array], Array], constants_start: np.ndarray, dtype: type, tolerance: float, label: str) -> np.ndarray:
    """Return the constants at which a loss is smallest

    dtype: Precision the loss is computed in
    tolerance: Relative change of the loss at which the search stops
    """
    loss_and_gradient = jax.jit(jax.value_and_grad(loss))

    def objective(constants: np.ndarray) -> tuple[float, np.ndarray]:
        value, gradient = loss_and_gradient(jnp.asarray(constants, dtype))
        return float(value), np.asarray(gradient, dtype=float)

    fit = minimize(objective, constants_start, jac=True, method="L-BFGS-B", options={"ftol": tolerance, "maxiter": 3000, "maxfun": 6000})
    if not np.isfinite(fit.fun):
        raise ValueError(f"The fit of the {label} ended at a loss of {fit.fun}: {fit.message}")
    if not fit.success:
        logger.warning(f"The fit of the {label} stopped before it converged: {fit.message}")
    logger.info(f"Fitted the {label} to a loss of {fit.fun:.4f} in {fit.nit} iterations")
    return fit.x


def _fit_access_law(mask_pedestal: np.ndarray, log_factors: Array, weights: np.ndarray) -> np.ndarray:
    """Return the constant and the slopes of the logit of the H-mode share, a logistic regression of the pedestal flag

    log_factors: gyrobohm_heat_laws.log_plasma_factors at the additional plus the ohmic power
    """
    flags = jnp.asarray(mask_pedestal, float)

    def loss(constants: Array) -> Array:
        logits = constants[0] + log_factors @ constants[1:]
        cross_entropy = jax.nn.softplus(logits) - flags * logits
        return jnp.sum(weights * cross_entropy) + ACCESS_PRIOR_STRENGTH * jnp.sum(constants[1:] ** 2)

    constants_start = np.zeros(1 + log_factors.shape[-1])
    return _minimized(loss, constants_start, float, 1e-10, "H-mode share")


def _log_energy_error(
    confinement_law: Array, absorption_depth: ArrayLike, inputs: Inputs, power_ohm_MW: Array, energy_MJ: Array, energy_rate_MW: Array
) -> Array:
    """Return ln(W / W measured) of the energy at which W = tau (P - dW/dt), with the ohmic power of that energy in P

    A regression of the time itself would be biased, since the ohmic power rises where the measured energy scatters low.
    power_ohm_MW: Ohmic power of the law at the measured energy, it goes as W^-1.5
    """
    absorption_fraction = gyrobohm_heat_laws.absorption_fraction(absorption_depth, inputs, 0.0)
    power_absorbed_MW = inputs.power_additional_MW * absorption_fraction
    log_error = jnp.zeros_like(energy_MJ)
    for _ in range(N_ENERGY_STEPS):
        power_ohm_at_energy_MW = power_ohm_MW * jnp.exp(-1.5 * log_error)
        power_MW = jnp.maximum(power_absorbed_MW + power_ohm_at_energy_MW, gyrobohm_heat_laws.MIN_HEATING_POWER_MW)
        rate_MW = jnp.clip(energy_rate_MW, -power_MW, MAX_RATE_SHARE * power_MW)
        confinement_time_s = gyrobohm_heat_laws.confinement_time_s(confinement_law, inputs, power_MW)
        log_error_updated = jnp.log(confinement_time_s * (power_MW - rate_MW) / energy_MJ)
        log_error_clipped = jnp.clip(log_error_updated, -MAX_LOG_ENERGY_ERROR, MAX_LOG_ENERGY_ERROR)
        log_error = (1.0 - ENERGY_STEP_SHARE) * log_error + ENERGY_STEP_SHARE * log_error_clipped
    return log_error


def _fit_confinement_law(
    inputs: Inputs, power_ohm_MW: Array, energy_MJ: Array, energy_rate_MW: Array, weights: np.ndarray
) -> tuple[np.ndarray, float]:
    """Return the constant and the exponents of the confinement time, and the absorption depth

    power_ohm_MW: Ohmic power of the law at the measured energy
    """
    exponents_theory = np.array([GYROBOHM_EXPONENTS[name] for name in gyrobohm_heat_laws.PLASMA_REFERENCE])
    prior_strengths = np.array([EXPONENT_PRIOR_STRENGTHS[name] for name in gyrobohm_heat_laws.PLASMA_REFERENCE])
    log_depth_prior = np.log(ABSORPTION_DEPTH_PRIOR)

    def loss(constants: Array) -> Array:
        confinement_law, log_depth = constants[:-1], constants[-1]
        absorption_depth = jnp.exp(log_depth)
        log_error = _log_energy_error(confinement_law, absorption_depth, inputs, power_ohm_MW, energy_MJ, energy_rate_MW)
        error_size = jnp.sqrt(log_error**2 + ENERGY_ERROR_SMOOTHING**2) - ENERGY_ERROR_SMOOTHING
        exponents_cost = jnp.sum(prior_strengths * (confinement_law[1:] - exponents_theory) ** 2)
        depth_cost = ABSORPTION_PRIOR_STRENGTH * (log_depth - log_depth_prior) ** 2
        return jnp.sum(weights * error_size) + exponents_cost + depth_cost

    log_time_start = np.log(CONFINEMENT_TIME_START_S)
    constants_start = np.array([log_time_start, *exponents_theory, log_depth_prior])
    constants = _minimized(loss, constants_start, float, 1e-10, "confinement time")
    absorption_depth = np.exp(constants[-1])
    return constants[:-1], float(absorption_depth)


def _fit_density_laws(ds_drawn: xr.Dataset, shares_h_mode: Array, mean_to_line_average: float) -> np.ndarray:
    """Return the constants of the density laws that fit the density profiles of the drawn timeslices best

    The loss is the chi of the density, values plus gradients,
    and the squared distance of each law to DENSITY_LAWS_PRIOR times its DENSITY_PRIOR_STRENGTHS.
    """
    # The chi of thousands of whole profiles, in single precision for speed
    timeslices = {name: jnp.asarray(variable.values, jnp.float32) for name, variable in ds_drawn.data_vars.items()}
    rho = jnp.asarray(ds_drawn[RADIAL_DIM].values, jnp.float32)
    inputs = Inputs(**{name: timeslices[name] for name in INPUT_NAMES})
    shares = jnp.asarray(shares_h_mode, jnp.float32)
    sigma_floors = {}
    device_names = trb_utils.device_names_by_idx()
    for device_idx, ds_device in ds_drawn.groupby("ds_source_idx"):
        device = device_names[int(device_idx)]
        sigma_floors[device] = trb_utils.chi_sigma_floors_of([ds_device], f"the density fit on {device}")

    def settled_density_1e20(laws: Array, inputs_one: Inputs, share_h_mode: Array) -> Array:
        """Return the density [1e20 m^-3] on rho a timeslice settles at"""
        values = gyrobohm_density_laws.law_values(laws, inputs_one, share_h_mode)
        log_density = gyrobohm_density_laws.settled_log_density(rho, values, share_h_mode, mean_to_line_average)
        return jnp.exp(log_density) * inputs_one.n_e_line_average_1e20

    settled_densities = jax.vmap(settled_density_1e20, in_axes=(None, 0, 0))
    laws_prior = jnp.array(DENSITY_LAWS_PRIOR, jnp.float32)
    mask_fitted = np.array(DENSITY_LAWS_FITTED)
    rows_fitted, columns_fitted = np.nonzero(mask_fitted)
    prior_strengths = jnp.array(DENSITY_PRIOR_STRENGTHS, jnp.float32)[:, None]
    value_error, gradient_error = trb_utils.CHI_ERROR_VARS["n_e_1e20"]
    value_floor = trb_utils.per_sample_sigma_floor(timeslices["ds_source_idx"], sigma_floors, value_error)
    gradient_floor = trb_utils.per_sample_sigma_floor(timeslices["ds_source_idx"], sigma_floors, gradient_error)

    def loss(constants: Array) -> Array:
        laws = laws_prior.at[rows_fitted, columns_fitted].set(constants)
        density = settled_densities(laws, inputs, shares)
        chi = trb_utils.chi_profile_loss(
            density,
            timeslices["n_e_1e20"],
            timeslices[value_error],
            timeslices["n_e_1e20_gradient"],
            timeslices[gradient_error],
            value_floor,
            gradient_floor,
            rho,
            DENSITY_GRADIENT_WEIGHT,
        )
        prior_cost = jnp.sum(prior_strengths * (laws - laws_prior) ** 2)
        return jnp.sum(timeslices["fit_weight"] * chi) + prior_cost

    laws_fitted = np.array(DENSITY_LAWS_PRIOR)
    # The tolerance is a few times what single precision resolves
    laws_fitted[mask_fitted] = _minimized(loss, laws_fitted[mask_fitted], jnp.float32, 1e-6, "density laws")
    return laws_fitted


def fit_case_laws(ds_train: xr.Dataset, device_shares: Mapping[str, float] | None, prng_seed: int) -> CaseLaws:
    """Return the constants of every law, fitted to the training samples of a case

    ds_train: Samples of the training loader
    device_shares: Share of each training device in the loss, None for the same weight of every fresh timeslice
    """
    ds_drawn = _drawn_timeslices(ds_train, device_shares, prng_seed)
    weights = ds_drawn["fit_weight"].values
    rho = ds_drawn[RADIAL_DIM].values
    ne, te = ds_drawn["n_e_1e20"].values, ds_drawn["t_e_keV"].values
    inputs = Inputs(**{name: jnp.asarray(ds_drawn[name].values, float) for name in INPUT_NAMES})
    energy_MJ = jnp.asarray(ds_drawn["energy_profiles_MJ"].values)
    energy_rate_MW = jnp.asarray(ds_drawn["energy_rate_MW"].values)

    power_spitzer_jax_MW = gyrobohm_heat_laws.ohmic_power_MW(1.0, inputs, energy_MJ)
    power_spitzer_MW = np.asarray(power_spitzer_jax_MW)
    power_ohm_measured_MW = ds_drawn["power_ohm_MW"].values
    # False for a timeslice without a measured ohmic power, whose value is NaN
    mask_measured = power_ohm_measured_MW > MIN_MEASURED_OHMIC_POWER_MW
    if not mask_measured.any():
        raise ValueError("No fresh training timeslice holds a measured ohmic power")
    log_ohmic_ratio = np.log(power_ohm_measured_MW[mask_measured] / power_spitzer_MW[mask_measured])
    log_ohmic_ratio_median = _weighted_quantiles(log_ohmic_ratio, weights[mask_measured], 0.5)
    ohmic_to_spitzer = np.exp(log_ohmic_ratio_median)
    power_ohm_MW = jnp.asarray(ohmic_to_spitzer * power_spitzer_MW)

    te_approx_keV = inputs.te_approx_from_energy_mhd(energy_MJ)
    te_scale_jax_keV = jnp.clip(te_approx_keV, *TE_SCALE_BOUNDS_KEV)
    te_scale_keV = np.asarray(te_scale_jax_keV)
    edge_fraction = _weighted_quantiles(te[:, -1] / te_scale_keV, weights, 0.5)
    ne_mean = np.trapezoid(ne, rho, axis=1)
    mean_to_line_average = _weighted_quantiles(ne_mean / ds_drawn["n_e_line_average_1e20"].values, weights, 0.5)

    te_top_keV = ds_drawn["t_e_keV"].interp({RADIAL_DIM: PEDESTAL_TOP_RHO_NORM}).values
    top_fractions = te_top_keV / te_scale_keV
    # Clustered on the fraction itself, on its log the coldest edges would move the threshold
    pedestal_threshold = _cluster_threshold(top_fractions, weights)
    mask_pedestal = top_fractions > pedestal_threshold
    pedestal_fraction_h_mode = _weighted_quantiles(top_fractions[mask_pedestal], weights[mask_pedestal], 0.5)
    pedestal_fraction_l_mode = _weighted_quantiles(top_fractions[~mask_pedestal], weights[~mask_pedestal], 0.5)

    power_heating_MW = inputs.power_additional_MW + power_ohm_MW
    log_factors = gyrobohm_heat_laws.log_plasma_factors(inputs, power_heating_MW)
    access_law = _fit_access_law(mask_pedestal, log_factors, weights)
    confinement_law, absorption_depth = _fit_confinement_law(inputs, power_ohm_MW, energy_MJ, energy_rate_MW, weights)
    shares_h_mode = gyrobohm_heat_laws.h_mode_share(jnp.asarray(access_law), inputs, power_heating_MW, jnp.zeros(2))
    density_laws = _fit_density_laws(ds_drawn, shares_h_mode, float(mean_to_line_average))

    constants = {
        "ohmic_to_spitzer": ohmic_to_spitzer,
        "absorption_depth": absorption_depth,
        "access_law": access_law,
        "confinement_law": confinement_law,
        "pedestal_fraction_h_mode": pedestal_fraction_h_mode,
        "pedestal_fraction_l_mode": pedestal_fraction_l_mode,
        "edge_fraction": edge_fraction,
        "mean_to_line_average": mean_to_line_average,
        "density_laws": density_laws,
    }
    constants_rounded = {name: np.round(values, 3).tolist() for name, values in constants.items()}
    logger.info(f"Laws of the case: {constants_rounded}")
    return CaseLaws(**{name: jnp.asarray(values, jnp.float32) for name, values in constants.items()})
