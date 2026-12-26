"""Shared helpers for the study TrainRunBuilders."""

from collections import defaultdict
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import xarray as xr
from loguru import logger
from popsim.ml import DataLoader, IntegralLoss, TrainConfig
from popsim.ml.checkpointing import (
    CheckpointFormat,
    create_default_checkpoint_manager,
    restore_model,
)
from popsim.ml.dataloading import XarrayPreppedDataset, make_dataloaders
from popsim.ml.eval import EvalData, EvaluationSuite, batched_model_eval_and_loss
from popsim.ml.preprocess_utils import mask_to_largest_group_mask
from popsim.ml.sample_starts import SampleStarts
from popsim.utils import steps_advance_time
from transport_validation_datasets.machine.generic import UNIFORM_TIMEBASE_DT

from transport_study import EPISODE_DIM, RADIAL_DIM, SEGMENT_LENGTH_TRAIN, TIME_COORD, TIME_DIM
from transport_study.config import config
from transport_study.modules.segment_starts import GTF_HORIZON_METHOD, case_sample_starts
from transport_study.orchestration.organize_data import (
    TrainingData,
    get_ds,
    get_train_test_datasets,
    get_train_val_datasets,
    get_transfer_pretrain_datasets,
    merge_parts,
    stack_0d_timeslices,
)
from transport_study.orchestration.target_shots import TargetSplit

# The format every checkpoint of the study is written and restored in, one .npz file per checkpoint.
# orbax's format takes about 40 files per checkpoint, which can be problematic on some filesystems
CHECKPOINT_FORMAT: CheckpointFormat = "minimal"
# Floor on the per-timeslice profile peak used for peak normalization.
# In channel units (1e20 m^-3 for ne, keV for Te) any real profile peaks far above it,
# it only guards degenerate targets from blowing up the 1/scale division
PROFILE_SCALE_FLOOR = 1e-2

# Chi is the profile residual in units of the error bar of the fitted profile (CHI_ERROR_VARS).
# Each error bar is floored at this percentile of its own peak-normalized distribution per device,
# so a single overconfident fit point cannot carry unbounded weight
CHI_SIGMA_FLOOR_PERCENTILE = 5.0
# The profile training loss (huber_profile_loss, the huber of chi) is multiplied by this, so an untrained network scores about 1.
# Measured untrained and before the scale on the shots of the three source devices and 10 DIII-D shots:
# dd-mlp 113, sciml-shape-pca 73, sciml-shape-kmeans 58, dd-randomfeature 165, and sciml-torax-gyrobohm 39
CHI_TRAINING_LOSS_SCALE = 0.01
# Profile gradients count below this rho, in the training losses, the validation chi, the analysis chi,
# and the floors of the gradient error bars alike.
# Beyond it the GP fits extrapolate into the pedestal and scrape-off layer, where the measured gradients are unreliable
GRAD_RHO_MAX = 0.9
# Floor added to |target| in the relative error of the scalar study results, in the signal's units.
# Each sits below the signal's typical size so the error stays relative,
# Wtot medians are 0.03-0.05 MJ on C-Mod and MAST
SCALAR_REL_ERROR_FLOORS = {
    "energy_mhd_MJ": 0.01,
    "power_ohm_MW": 0.1,
    "power_radiated_MW": 0.1,
}

# Profile channel -> (value error bar, gradient error bar) chi divides by.
# Both are the uncertainty of the fitted profile, the target of the losses.
# The _error of a store is that of a new measurement on C-Mod, MAST, and TCV, 2 to 4 times larger,
# while the IDA fits of DIII-D hold the uncertainty of the profile in both
CHI_ERROR_VARS = {
    "n_e_1e20": ("n_e_1e20_latent_error", "n_e_1e20_gradient_error"),
    "t_e_keV": ("t_e_keV_latent_error", "t_e_keV_gradient_error"),
}

# Signals of the equilibrium reconstruction, which the stores hold between reconstructions,
# so their losses count only the timeslices a reconstruction landed on (fresh_equilibrium).
# P_rad comes from bolometry which may be really slow anyway, just counting it on every timeslice.
EQUILIBRIUM_SIGNALS = ("energy_mhd_MJ", "power_ohm_MW")

# Names of the timeslices a loss term counts, the keys of training_counts
EVERY_TIMESLICE = "every_timeslice"
FRESH_EQUILIBRIUM = "fresh_equilibrium"
FRESH_PROFILE = "fresh_profile"

# Power balance signals whose training residuals are divided by the device's typical value (residual_scales),
# so a device with a small stored energy or small powers weighs as much as a large one
RESIDUAL_SCALE_SIGNALS = ("energy_mhd_MJ", "power_ohm_MW", "power_radiated_MW")


def peak_scale(targ: jnp.ndarray) -> jnp.ndarray:
    """Per-timeslice peak of a target profile (..., rho), floored, the scale every profile loss normalizes by."""
    return jnp.maximum(jnp.max(jnp.abs(targ), axis=-1, keepdims=True), PROFILE_SCALE_FLOOR)


def to_mid(arr: jnp.ndarray) -> jnp.ndarray:
    """Grid-point signal (..., rho) averaged to the rho midpoints, where finite-difference gradients live."""
    return 0.5 * (arr[..., :-1] + arr[..., 1:])


def per_sample_device_values(ds_source_idx: jnp.ndarray, values_by_device: dict[str, float], fill: float) -> jnp.ndarray:
    """values_by_device[device] at every sample of that device and fill elsewhere, shaped like ds_source_idx."""
    values = jnp.full(jnp.shape(ds_source_idx), fill)
    for device, value in values_by_device.items():
        values = jnp.where(ds_source_idx == config.ds_source_to_idx[device], value, values)
    return values


def freshness_weight(signal: str, targ) -> jnp.ndarray | float:
    """A loss step's weight on the measured signal: its fresh_equilibrium flag for an EQUILIBRIUM_SIGNALS entry, else 1."""
    if signal in EQUILIBRIUM_SIGNALS:
        return targ[FRESH_EQUILIBRIUM].data
    return 1.0


def anchor_count_scale(
    ds_source_idx: jnp.ndarray, training_counts: dict[str, dict[str, int]], loss_timeslices: str, signal: str
) -> jnp.ndarray:
    """Return the scale of an anchor term at every sample, the timeslices the main loss counts on its device over those of the anchor

    An anchor counted more often than the main loss would outweigh it by that ratio.
    Under this scale an anchor of weight w adds w times its mean error to the mean error of the main loss, on every device.
    loss_timeslices: the timeslices the main loss counts, a key of training_counts
    NaN for a device without counts, so a missing entry fails loudly.
    """
    anchor_timeslices = FRESH_EQUILIBRIUM if signal in EQUILIBRIUM_SIGNALS else EVERY_TIMESLICE
    scales = {device: counts[loss_timeslices] / counts[anchor_timeslices] for device, counts in training_counts.items()}
    return per_sample_device_values(ds_source_idx, scales, jnp.nan)


def relative_error_scale(targ, signal: str):
    """Return |target| plus the SCALAR_REL_ERROR_FLOORS entry of the signal, which its relative error divides by, on any array type"""
    return abs(targ) + SCALAR_REL_ERROR_FLOORS[signal]


def per_sample_sigma_floor(ds_source_idx: jnp.ndarray, sigma_floors: dict[str, dict[str, float]], error_var: str) -> jnp.ndarray:
    """The chi_sigma_floors entry of error_var for each sample's device, shaped (..., 1) to broadcast over rho.

    NaN for a device without floors, so a missing entry fails loudly.
    """
    floors = {device: device_floors[error_var] for device, device_floors in sigma_floors.items()}
    return per_sample_device_values(ds_source_idx, floors, jnp.nan)[..., None]


def per_sample_residual_scale(ds_source_idx: jnp.ndarray, scales: dict[str, dict[str, float]], signal: str) -> jnp.ndarray:
    """The residual_scales entry of signal for each sample's device, the typical value its training residual is divided by.

    NaN for a device without one, so a missing entry fails loudly.
    """
    signal_scales = {device: device_scales[signal] for device, device_scales in scales.items()}
    return per_sample_device_values(ds_source_idx, signal_scales, jnp.nan)


def _value_chi_residual(pred: jnp.ndarray, targ: jnp.ndarray, sigma: jnp.ndarray, floor: jnp.ndarray) -> jnp.ndarray:
    """(pred - targ) / max(sigma, floor) on peak-normalized profiles, signed, at every rho point.

    Profiles and sigma are (..., rho), floor is the peak-normalized sigma floor broadcast to (..., 1).
    """
    scale = peak_scale(targ)
    return (pred - targ) / scale / jnp.maximum(sigma / scale, floor)


def _gradient_chi_residual(
    pred: jnp.ndarray, targ: jnp.ndarray, grad_targ: jnp.ndarray, grad_sigma: jnp.ndarray, floor: jnp.ndarray, rho: jnp.ndarray
) -> jnp.ndarray:
    """(pred' - targ') / max(sigma', floor) on peak-normalized profiles, signed, at the rho midpoints.

    pred' is the finite difference of the prediction,
    targ' and sigma' are the GP-fit gradient and its error bar averaged to the midpoints.
    """
    scale = peak_scale(targ)
    grad_pred = jnp.diff(pred / scale, axis=-1) / jnp.diff(rho, axis=-1)
    return (grad_pred - to_mid(grad_targ) / scale) / jnp.maximum(to_mid(grad_sigma) / scale, floor)


def chi_value(pred: jnp.ndarray, targ: jnp.ndarray, sigma: jnp.ndarray, floor: jnp.ndarray, rho: jnp.ndarray) -> jnp.ndarray:
    """int_0^1 |pred - targ| / max(sigma, floor) drho on peak-normalized profiles."""
    value_chi = _value_chi_residual(pred, targ, sigma, floor)
    return jnp.trapezoid(jnp.abs(value_chi), x=rho, axis=-1)


def chi_gradient(
    pred: jnp.ndarray, targ: jnp.ndarray, grad_targ: jnp.ndarray, grad_sigma: jnp.ndarray, floor: jnp.ndarray, rho: jnp.ndarray
) -> jnp.ndarray:
    """int_0^GRAD_RHO_MAX |pred' - targ'| / max(sigma', floor) drho on peak-normalized profiles, at the rho midpoints."""
    rho_mid = to_mid(rho)
    grad_chi = _gradient_chi_residual(pred, targ, grad_targ, grad_sigma, floor, rho)
    return jnp.trapezoid((rho_mid < GRAD_RHO_MAX) * jnp.abs(grad_chi), x=rho_mid, axis=-1)


def huber_profile_loss(
    pred: jnp.ndarray,
    targ: jnp.ndarray,
    sigma: jnp.ndarray,
    grad_targ: jnp.ndarray,
    grad_sigma: jnp.ndarray,
    value_floor: jnp.ndarray,
    grad_floor: jnp.ndarray,
    rho: jnp.ndarray,
    huber_delta: float,
    huber_delta_grad: float,
    gradient_weight: float,
) -> jnp.ndarray:
    """Training loss of one profile channel per timeslice, the profile and transport studies' shared form: the huber of chi.

    CHI_TRAINING_LOSS_SCALE times
    int_0^1 huber(chi; huber_delta) drho + gradient_weight int_0^GRAD_RHO_MAX huber(chi'; huber_delta_grad) drho,
    chi and chi' the residuals over their floored error bars as in the validation chi (chi_profile_loss),
    so both deltas are in units of the error bar.
    Inside a delta the loss is chi^2 / 2, the Gaussian likelihood,
    so a point with a large error bar pulls the prediction gently but never with zero force.
    Beyond it the loss grows linearly, so a few wild points do not dominate.
    """
    rho_mid = to_mid(rho)
    value_chi = _value_chi_residual(pred, targ, sigma, value_floor)
    grad_chi = _gradient_chi_residual(pred, targ, grad_targ, grad_sigma, grad_floor, rho)
    value_term = jnp.trapezoid(optax.huber_loss(value_chi, delta=huber_delta), x=rho, axis=-1)
    grad_term = jnp.trapezoid((rho_mid < GRAD_RHO_MAX) * optax.huber_loss(grad_chi, delta=huber_delta_grad), x=rho_mid, axis=-1)
    return CHI_TRAINING_LOSS_SCALE * (value_term + gradient_weight * grad_term)


def chi_profile_loss(
    pred: jnp.ndarray,
    targ: jnp.ndarray,
    sigma: jnp.ndarray,
    grad_targ: jnp.ndarray,
    grad_sigma: jnp.ndarray,
    value_floor: jnp.ndarray,
    grad_floor: jnp.ndarray,
    rho: jnp.ndarray,
    gradient_weight: float,
) -> jnp.ndarray:
    """Validation loss of one profile channel per timeslice: value chi plus gradient_weight times gradient chi."""
    value_chi = chi_value(pred, targ, sigma, value_floor, rho)
    grad_chi = chi_gradient(pred, targ, grad_targ, grad_sigma, grad_floor, rho)
    return value_chi + gradient_weight * grad_chi


# A profile point beyond this magnitude diverged, in 1e20 m^-3 and keV, about 100x any measured value.
# A rollout can blow up to finite but astronomical values, which overflowed to inf in the float32 seed merge
DIVERGED_PROFILE_LIMIT = 1e3

# A predicted stored energy [MJ] or power [MW] beyond this magnitude diverged, about 100x any measured value
DIVERGED_SCALAR_LIMIT = 1e3


def replace_diverged_values(pred: jnp.ndarray, targ: jnp.ndarray, limit: float) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Replace every diverged value of a prediction by its target, and return it with whether each value diverged.

    A value diverged when it is non-finite or beyond limit in magnitude.
    For the validation losses, which charge a diverged value divergence_penalty_val instead of passing it through as NaN,
    so one diverged sample cannot turn val/loss.mean NaN.
    Training never replaces a value: a non-finite one leaves the loss of its sample non-finite, so popsim masks the sample,
    where a finite stand-in leaves the gradient NaN and popsim skips the whole step.
    A finite value beyond limit trains like any other.
    """
    # The comparison is False for NaN and inf, so this one check covers them too
    valid = jnp.abs(pred) <= limit
    return jnp.where(valid, pred, targ), ~valid


def replace_diverged_profiles(
    ne_pred: jnp.ndarray, te_pred: jnp.ndarray, ne_targ: jnp.ndarray, te_targ: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """The predicted (..., rho) profiles with every diverged value replaced by its target, and whether each timeslice diverged.

    A value diverged as in replace_diverged_values at DIVERGED_PROFILE_LIMIT,
    and a timeslice diverged when any point of either channel did.
    """
    ne_replaced, ne_diverged = replace_diverged_values(ne_pred, ne_targ, DIVERGED_PROFILE_LIMIT)
    te_replaced, te_diverged = replace_diverged_values(te_pred, te_targ, DIVERGED_PROFILE_LIMIT)
    diverged = jnp.any(ne_diverged, axis=-1) | jnp.any(te_diverged, axis=-1)
    return ne_replaced, te_replaced, diverged


def chi_sigma_floors_of(datasets: list[xr.Dataset], label: str) -> dict[str, float]:
    """The peak-normalized error-bar floor of every CHI_ERROR_VARS variable over one device's fresh profiles in datasets.

    The CHI_SIGMA_FLOOR_PERCENTILE-th percentile of the positive normalized error bars, a property of the fits rather than of any case.
    The error bars of the gradients are those every chi divides by: averaged to the rho midpoints, below GRAD_RHO_MAX alone.
    label names the data in the log and in the error.
    """
    sigma_positive_by_var = defaultdict(list)
    for ds in datasets:
        rho = jnp.asarray(ds[RADIAL_DIM].values)
        rho_mid = np.asarray(to_mid(rho))
        for channel, (value_error_var, gradient_error_var) in CHI_ERROR_VARS.items():
            scale = np.asarray(peak_scale(ds[channel].transpose(..., RADIAL_DIM).values))
            value_sigma = ds[value_error_var].transpose(..., RADIAL_DIM).values / scale
            gradient_error = jnp.asarray(ds[gradient_error_var].transpose(..., RADIAL_DIM).values)
            gradient_sigma = np.asarray(to_mid(gradient_error)) / scale
            gradient_sigma_counted = gradient_sigma[..., rho_mid < GRAD_RHO_MAX]
            for var, sigma in ((value_error_var, value_sigma), (gradient_error_var, gradient_sigma_counted)):
                sigma_positive_by_var[var].append(sigma[np.isfinite(sigma) & (sigma > 0)])
    floors = {}
    for error_vars in CHI_ERROR_VARS.values():
        for var in error_vars:
            sigma_positive = np.concatenate(sigma_positive_by_var[var])
            if not sigma_positive.size:
                raise ValueError(f"{label} has no positive {var} to floor the chi error bars with")
            floors[var] = float(np.percentile(sigma_positive, CHI_SIGMA_FLOOR_PERCENTILE))
    logger.info(f"Chi sigma floors of {label}: " + ", ".join(f"{var}={floor:.5f}" for var, floor in floors.items()))
    return floors


def chi_sigma_floors(device: str) -> dict[str, float]:
    """chi_sigma_floors_of every fresh profile of one device, the floors of the validation and test chi."""
    ds = get_ds(device, "profile_transfer")
    return chi_sigma_floors_of([ds], device)


def _parts_by_device(train_parts: list[xr.Dataset]) -> dict[str, list[xr.Dataset]]:
    """The training parts grouped by their device, each part holds one device's shots (its scalar ds_source)."""
    parts_by_device = defaultdict(list)
    for part in train_parts:
        parts_by_device[str(part["ds_source"].item())].append(part)
    return parts_by_device


def training_chi_sigma_floors(train_parts: list[xr.Dataset]) -> dict[str, dict[str, float]]:
    """chi_sigma_floors_of each device's training parts (profile view), the floors a case's training loss reads.

    Only the case's own training shots enter, never its held-out or test shots.
    """
    parts_by_device = _parts_by_device(train_parts)
    return {device: chi_sigma_floors_of(parts, f"{device} training data") for device, parts in parts_by_device.items()}


def residual_scales(train_parts: list[xr.Dataset]) -> dict[str, dict[str, float]]:
    """Each training device's typical value of every RESIDUAL_SCALE_SIGNALS signal, the median of |signal| over its training timeslices.

    The training losses divide a device's power balance residuals by these (power balance view parts).
    Only the case's own training shots enter, never its held-out or test shots.
    An EQUILIBRIUM_SIGNALS entry counts only its fresh_equilibrium timeslices, the stores hold it forward between reconstructions.
    A typical value that is not positive raises, it could not scale a residual.
    """
    scales = {}
    for device, parts in _parts_by_device(train_parts).items():
        values_by_signal = defaultdict(list)
        for part in parts:
            mask_in_shot = np.isfinite(part[TIME_COORD].transpose(EPISODE_DIM, TIME_DIM).values)
            fresh_equilibrium = part["fresh_equilibrium"].transpose(EPISODE_DIM, TIME_DIM).values
            mask_fresh = mask_in_shot & (fresh_equilibrium == 1)
            for signal in RESIDUAL_SCALE_SIGNALS:
                mask_counted = mask_fresh if signal in EQUILIBRIUM_SIGNALS else mask_in_shot
                signal_values = part[signal].transpose(EPISODE_DIM, TIME_DIM).values
                values_by_signal[signal].append(np.abs(signal_values[mask_counted]))
        device_scales = {}
        for signal in RESIDUAL_SCALE_SIGNALS:
            counted_values = np.concatenate(values_by_signal[signal])
            typical = float(np.median(counted_values)) if counted_values.size else np.nan
            if not typical > 0:
                raise ValueError(f"The {device} training data has no positive typical {signal} ({typical}) to scale its residuals by")
            device_scales[signal] = typical
        logger.info(
            f"Typical training values of {device}: " + ", ".join(f"{signal}={value:.4g}" for signal, value in device_scales.items())
        )
        scales[device] = device_scales
    return scales


def training_counts(power_balance_parts: list[xr.Dataset], profile_parts: list[xr.Dataset]) -> dict[str, dict[str, int]]:
    """Count the training shots of each device and the timeslices each loss counts on them

    Every view holds the same shots, so an empty list only leaves out the counts of its view.
    power_balance_parts: training parts of the power balance view, which give EVERY_TIMESLICE and FRESH_EQUILIBRIUM
    profile_parts: training parts of the profile view, which holds the fresh profiles alone and gives FRESH_PROFILE
    """
    counts: dict[str, dict[str, int]] = defaultdict(dict)
    for device, parts in _parts_by_device(profile_parts).items():
        counts[device]["shots"] = sum(part.sizes[EPISODE_DIM] for part in parts)
        counts[device][FRESH_PROFILE] = sum(int(part[TIME_COORD].notnull().sum()) for part in parts)
    for device, parts in _parts_by_device(power_balance_parts).items():
        counts[device]["shots"] = sum(part.sizes[EPISODE_DIM] for part in parts)
        counts[device][EVERY_TIMESLICE] = sum(int(part[TIME_COORD].notnull().sum()) for part in parts)
        counts[device][FRESH_EQUILIBRIUM] = sum(int((part[FRESH_EQUILIBRIUM] == 1).sum()) for part in parts)
    for device, device_counts in counts.items():
        logger.info(f"Training counts of {device}: " + ", ".join(f"{name}={count}" for name, count in device_counts.items()))
    return dict(counts)


def restore_from_checkpoint(module, checkpoint_dir: str):
    """module with every leaf restored from the best checkpoint in checkpoint_dir, module supplies the pytree structure.

    A missing dir raises instead of being created by the checkpoint manager,
    since it may sit in another study's working dir, which a restore must never write (see orchestration/lineage.py).
    """
    if not Path(checkpoint_dir).is_dir():
        raise FileNotFoundError(f"No checkpoint dir to restore from at {checkpoint_dir}")
    checkpoint_manager = create_default_checkpoint_manager(checkpoint_dir, checkpoint_format=CHECKPOINT_FORMAT)
    return restore_model(checkpoint_manager, module)


def submodule_config_dict(submodule_config: TrainConfig | dict) -> dict:
    """A submodule prereq case's train config as a dict.

    make_train_config nests TrainConfig objects, a config reloaded from yaml or wandb holds plain dicts.
    """
    return submodule_config.model_dump() if isinstance(submodule_config, TrainConfig) else submodule_config


def unstack_samples(da: xr.DataArray) -> xr.DataArray:
    """An evaluation variable back on its (shot, time_idx[, rho]) dims.

    Unstacks the sample MultiIndex and drops the length-1 batch dims, keeping the shot and time dims even at length 1.
    Time-dependent dataloaders suffix every input-side dim with _input,
    the suffix is removed so targets and predictions share one grid.
    """
    da = da.unstack("sample")
    protected_dims = {EPISODE_DIM, TIME_DIM, TIME_DIM + "_input"}
    squeeze_dims = [dim for dim, size in da.sizes.items() if size == 1 and dim not in protected_dims]
    if squeeze_dims:
        da = da.squeeze(dim=squeeze_dims, drop=True)
    renames = {dim: dim.removesuffix("_input") for dim in da.dims if isinstance(dim, str) and dim.endswith("_input")}
    return da.rename(renames) if renames else da


def ds_source_per_shot(ds_source: xr.DataArray, n_shots: int) -> np.ndarray:
    """The device of every shot, from the ds_source coordinate of an evaluation input dataset.

    A single-device evaluation set carries ds_source as a scalar coordinate.
    Otherwise it lives on the sample MultiIndex, and unstacking fills the absent (shot, time) pairs with NaN.
    """
    if "sample" not in ds_source.dims:
        return np.full(n_shots, ds_source.values.item(), dtype=object)
    unstacked = ds_source.unstack("sample").transpose(EPISODE_DIM, ...)
    values = unstacked.values.reshape(n_shots, -1)
    mask_valid = unstacked.notnull().values.reshape(n_shots, -1)
    return np.array([row[np.flatnonzero(mask_row)[0]] for row, mask_row in zip(values, mask_valid, strict=True)], dtype=object)


def scalar_timeslice_errors(pred: xr.DataArray, targ: xr.DataArray, signal: str) -> xr.Dataset:
    """Per-timeslice errors of a predicted scalar signal against its target, on any layout the two share.

    error_abs_ts and error_rel_ts, the relative one against |target| plus the SCALAR_REL_ERROR_FLOORS of the signal.
    A prediction that is non-finite or beyond DIVERGED_SCALAR_LIMIT in magnitude diverged, as in the validation losses.
    Its errors are NaN, never inf, and error_diverged_ts (1 diverged, 0 not, NaN without a target) counts it instead.
    """
    # False for NaN and inf too
    mask_pred_valid = xr.apply_ufunc(np.abs, pred) <= DIVERGED_SCALAR_LIMIT
    error_diverged_ts = (~mask_pred_valid).astype(float).where(targ.notnull())
    error_abs_ts = xr.apply_ufunc(np.abs, pred - targ).where(mask_pred_valid)
    error_rel_ts = error_abs_ts / relative_error_scale(targ, signal)
    return xr.Dataset({"error_abs_ts": error_abs_ts, "error_rel_ts": error_rel_ts, "error_diverged_ts": error_diverged_ts})


def scalar_study_results(eval_data: EvalData, signal: str, pred_var: str) -> xr.Dataset:
    """Final study results of a scalar signal, keeping the shot and ds_source coordinates.

    Target vs predicted signal, the per-timeslice errors of scalar_timeslice_errors,
    and the per-shot time integrals of the absolute and relative error (NaN-padded entries ignored).
    """
    targ = unstack_samples(eval_data.input_ds[signal])
    pred = unstack_samples(eval_data.output_ds[pred_var])
    time_2d = unstack_samples(eval_data.input_ds[TIME_COORD])

    ds_errors = scalar_timeslice_errors(pred, targ, signal)
    ds = xr.Dataset(
        data_vars={
            f"{signal}_targ": targ,
            f"{signal}_pred": pred,
            **ds_errors.data_vars,
            "error_abs_shot": integrate_error_over_time(ds_errors["error_abs_ts"], time_2d),
            "error_rel_shot": integrate_error_over_time(ds_errors["error_rel_ts"], time_2d),
        }
    )
    ds_source = ds_source_per_shot(eval_data.input_ds["ds_source"], ds.sizes[EPISODE_DIM])
    return ds.assign_coords(ds_source=(EPISODE_DIM, ds_source)).drop_vars(["quantile", "input_batch"], errors="ignore")


def target_device_idx() -> int:
    """Global device index of the target device, the reference the CORAL methods align every device to."""
    return config.ds_source_to_idx[config.target_device]


def device_names_by_idx() -> tuple[str, ...]:
    """Every device of the global registry, in the order of its device index"""
    return tuple(config.ds_source_to_idx)


def trapezoid_dropna(y, x):
    """Trapezoid-integrate y over x ignoring NaN pairs, NaN when fewer than 2 valid points."""
    mask = ~np.isnan(x) & ~np.isnan(y)
    if mask.sum() < 2:
        return np.nan
    y_valid, x_valid = y[mask], x[mask]
    sort_idx = np.argsort(x_valid)
    return np.trapezoid(y_valid[sort_idx], x_valid[sort_idx])


def real_timeslice_mask(time_2d: xr.DataArray, time_dim: str = TIME_DIM) -> xr.DataArray:
    """True where a timeslice is a step of its shot, False on the padded tail.

    The time-dep rollout batches pad every shot to a common length by repeating its final timeslice,
    each padded time one time_epsilon after the time before it, and popsim holds the model state over those steps.
    A timeslice is real when the step that reaches it advances time by the rule of popsim (steps_advance_time),
    so the mask drops exactly the timeslices the model did not step to.
    The first timeslice of each shot and a timeslice after a NaN time are real, a timeslice whose time is NaN is not.
    popsim reads its padding only in the dtype it was made in, padded times cast to a wider float read as real steps.
    Every result keeps the time of its loader as it is (float64 under the x64 default of popsim),
    through the seed result to the merged result.
    """
    step_advances = xr.apply_ufunc(
        steps_advance_time,
        time_2d,
        input_core_dims=[[time_dim]],
        output_core_dims=[[time_dim]],
        vectorize=True,
        output_dtypes=[bool],
    )
    reached_by_advance = step_advances.shift({time_dim: 1}, fill_value=False)
    time_before = time_2d.shift({time_dim: 1})
    mask_real = time_2d.notnull() & (time_before.isnull() | reached_by_advance)
    return mask_real.transpose(*time_2d.dims)


def integrate_error_over_time(error_ts: xr.DataArray, time_2d: xr.DataArray) -> xr.DataArray:
    """Per-shot time integral of a per-timeslice error, ignoring NaN-padded entries."""
    return xr.apply_ufunc(
        trapezoid_dropna,
        error_ts,
        time_2d,
        input_core_dims=[[TIME_DIM], [TIME_DIM]],
        vectorize=True,
    )


class TimeAveragedLoss(IntegralLoss):
    """An IntegralLoss divided by the time integral of the 0 / 1 target var weight_var, the loss averaged over that time.

    So an episode scores the mean of its counted timeslices, and a long DIII-D shot weighs no more than a short MAST one.
    The weight integral is floored at one timebase step, so an episode with no counted time scores 0.
    """

    weight_integral: IntegralLoss

    def __init__(self, instantaneous_loss, weight_var: str):
        super().__init__(instantaneous_loss)

        def step_weight(pred, targ):
            return targ[weight_var].data

        self.weight_integral = IntegralLoss(step_weight)

    def __call__(self, predictions, targets, time) -> jnp.ndarray:
        loss_integral = super().__call__(predictions, targets, time)
        counted_time = self.weight_integral(predictions, targets, time)
        return loss_integral / jnp.maximum(counted_time, UNIFORM_TIMEBASE_DT)


def path_names(path: tuple) -> set:
    """The attribute names and dict keys along a pytree path."""
    # GetAttrKey carries .name, DictKey carries .key
    return {getattr(key, "name", None) for key in path} | {getattr(key, "key", None) for key in path}


# The optax AdamW defaults of every optimizer_config.
# b1 and b2 are stored as 1 - b, so a log-uniform sweep spreads its trials evenly over the moment horizons 1 / (1 - b)
ADAMW_DEFAULTS = {"one_minus_b1": 0.1, "one_minus_b2": 1e-3, "eps": 1e-8, "nesterov": False}

# Every optimizer_config key make_exponential_adamw and make_grouped_exponential_adamw read
OPTIMIZER_CONFIG_KEYS = (
    "lr0",
    "lrf_frac",
    "warmup_steps",
    "warmup_start_frac",
    "transition_steps",
    "decay_rate",
    "weight_decay",
    *ADAMW_DEFAULTS,
    "submodule_lr_factors",
)


def make_exponential_adamw(optimizer_config: dict, no_decay_names: tuple[str, ...] = ()) -> optax.GradientTransformation:
    """AdamW on an exponentially decaying learning rate schedule behind a linear warmup.

    The rate rises linearly over the first warmup_steps steps,
    lr0 * warmup_start_frac at the first step and lr0 at step warmup_steps,
    then falls from lr0 by decay_rate every transition_steps and holds at lr0 * lrf_frac.
    The decay counts its steps from the end of the warmup, and warmup_steps 0 is the decay alone.
    lrf_frac <= 1 keeps the final rate at or below lr0
    (optax treats end_value as a floor, an end_value above lr0 would run the whole decay there).
    The moment decays are b1 = 1 - one_minus_b1 and b2 = 1 - one_minus_b2,
    eps is added to the root of the second moment and nesterov switches on the Nesterov first moment.
    Leaves whose pytree path holds one of no_decay_names skip the weight decay.
    """
    lr0 = optimizer_config["lr0"]
    lrf = lr0 * optimizer_config["lrf_frac"]
    lr_warmup_start = lr0 * optimizer_config["warmup_start_frac"]
    schedule = optax.warmup_exponential_decay_schedule(
        init_value=lr_warmup_start,
        peak_value=lr0,
        warmup_steps=optimizer_config["warmup_steps"],
        transition_steps=optimizer_config["transition_steps"],
        decay_rate=optimizer_config["decay_rate"],
        end_value=lrf,
    )
    b1 = 1 - optimizer_config["one_minus_b1"]
    b2 = 1 - optimizer_config["one_minus_b2"]

    def decay_mask(params):
        return jax.tree_util.tree_map_with_path(lambda path, _leaf: not (path_names(path) & set(no_decay_names)), params)

    return optax.adamw(
        learning_rate=schedule,
        b1=b1,
        b2=b2,
        eps=optimizer_config["eps"],
        weight_decay=optimizer_config["weight_decay"],
        mask=decay_mask if no_decay_names else None,
        nesterov=optimizer_config["nesterov"],
    )


def make_grouped_exponential_adamw(optimizer_config: dict, no_decay_names: tuple[str, ...] = ()) -> optax.GradientTransformation:
    """AdamW where selected submodules run a scaled copy of the exponential schedule.

    optimizer_config["submodule_lr_factors"] maps a module attribute name
    (e.g. "p_oh_predictor") to a multiplier on the whole schedule.
    Any trainable leaf whose pytree path contains that attribute follows the scaled schedule,
    everything else the base one.

    Labeling is by pytree path, so it works both for the full-module partition
    and for the transfer-mode last-layer partition
    (frozen leaves are None in the trainable pytree and are never labeled)
    Without the key (or with all factors 1.0) this is exactly make_exponential_adamw.
    no_decay_names passes through to every group.
    """
    factors = optimizer_config.get("submodule_lr_factors") or {}
    factors = {name: factor for name, factor in factors.items() if factor != 1.0}
    if not factors:
        return make_exponential_adamw(optimizer_config, no_decay_names)

    transforms = {"base": make_exponential_adamw(optimizer_config, no_decay_names)}
    for name, factor in factors.items():
        # lrf is a fraction of lr0, so scaling lr0 scales the whole schedule
        scaled_config = {**optimizer_config, "lr0": optimizer_config["lr0"] * factor}
        transforms[name] = make_exponential_adamw(scaled_config, no_decay_names)

    def label_params(params):
        def label(path, _leaf):
            names_on_path = path_names(path)
            return next((name for name in factors if name in names_on_path), "base")

        return jax.tree_util.tree_map_with_path(label, params)

    return optax.multi_transform(transforms, label_params)


def make_loss_eval_suite(loss_fn) -> EvaluationSuite:
    """Validation suite computing the loss mean plus a <=100 point sampled loss vector.

    The datasets are large and uploading the full per-sample loss vector to
    wandb every validation is too much data, so the vector is sorted and
    subsampled evenly - the distribution stays visible without all the data.

    A fresh closure is created and jitted per suite so the compiled forward
    persists across every validation of a training run while its cache stays
    isolated from other cases in the same process. Equinox keys
    eqx.filter_jit's cache off the wrapped function's identity, so jitting a
    shared module-level function would let unrelated cases collide in the
    same cache entry, which can raise instead of just retracing.
    """

    def _eval_and_loss(model, loss_fn, inputs, targets):
        return batched_model_eval_and_loss(model, loss_fn, inputs, targets)

    jit_eval_and_loss = eqx.filter_jit(_eval_and_loss)

    def eval_fn(inp: EvalData) -> dict:
        loss_vecs = []
        for batch in inp.dataloader:
            inputs, targets = batch.get_inputs_and_targets()
            loss_vecs.append(jit_eval_and_loss(inp.model, loss_fn, inputs, targets))
        loss_vec = jnp.concatenate(loss_vecs)
        # Drop padded duplicate samples from the pad_last validation dataloader
        loss_vec = loss_vec[: inp.dataloader.dataset.n_samples]
        loss_vec_mean = loss_vec.mean()
        # Sort and sample at most 100 points evenly for logging
        if loss_vec.shape[0] > 100:
            sorted_indices = jnp.argsort(loss_vec)
            selected_indices = sorted_indices[jnp.linspace(0, loss_vec.shape[0] - 1, num=100, dtype=int)]
            loss_vec = loss_vec[selected_indices]
        return {
            "mean": loss_vec_mean,
            "vec": loss_vec,
        }

    return {"loss": eval_fn}


def mask_to_largest_contiguous_segment(ds: xr.Dataset, training_vars: list[str]) -> xr.Dataset:
    """Keep only each episode's longest contiguous run of non-NaN training vars.

    Everything outside that run (including the time coordinate) is set to NaN,
    which the dataloader treats as leading/trailing padding. Uses POPSIM's
    mask_to_largest_group_mask rather than force_drop_nans because the latter's
    ds.where() would broadcast per-shot vars (hazard etc.) against time.
    """

    def _var_nan(da: xr.DataArray) -> xr.DataArray:
        extra_dims = [d for d in da.dims if d not in (EPISODE_DIM, TIME_DIM)]
        return da.isnull().any(dim=extra_dims) if extra_dims else da.isnull()

    nan_mask = _var_nan(ds[training_vars[0]])
    for var in training_vars[1:]:
        nan_mask = nan_mask | _var_nan(ds[var])
    keep = mask_to_largest_group_mask(~nan_mask, EPISODE_DIM, TIME_DIM)

    out = ds.copy()
    for name, da in ds.data_vars.items():
        if TIME_DIM in da.dims:
            out[name] = da.where(keep)
    if TIME_DIM in ds[TIME_COORD].dims:
        out[TIME_COORD] = ds[TIME_COORD].where(keep)
    return out


def resolve_case_datasets(
    dataloader_config: dict,
    study_type: str,
) -> tuple[list[xr.Dataset], xr.Dataset, list[str], xr.Dataset | None]:
    """Select and prepare the training parts and the val dataset for a case, shared by every study TRB.

    Selection by domain_adaptation:
    - transfer_pretrain: train on historic data only, plus a combined
      historic + target dataset for the normalizer fit
    - None with historic data: standard train/val split for hyperparameter tuning
    - None with exnihilo: target-only training set (verified to hold no source data)
    - weighted / addition / transfer: historic + target training set, target test set as val

    Every branch returns the validation set as the test set: checkpoint
    selection and final evaluation share it (no separate test split, slightly
    optimistic but consistent across cases).

    The training data stays one part per source split plus the target training shots (see organize_data.merge_parts).

    Preparation applied to every training part and the val dataset:
    - drop the time_idx coordinate (duplicate values across shots break
      groupby("shot") on reassembly, the dataloader uses "time" instead)
    - broadcast the per-shot ds_source_idx against time as a float so the
      dataloader can slice, segment, and NaN-pad it like the other inputs,
      and append it to input_vars (the modules consume it to select
      per-device normalization stats)

    Returns (train_parts, ds_val, input_vars, normalizer_fit_ds).
    normalizer_fit_ds is the fit set of the normalizer statistics (see organize_data.stack_0d_timeslices):
    - transfer_pretrain: the historic and the target training timeslices
    - a segmented case (state_vars): the timeslices of its training parts,
      since overlapping segments would count a timeslice several times and forward-filled tails would repeat a shot's last one
    - otherwise None, the loader's own samples (see CaseTrainDataLoader)
    """
    training_data = dataloader_config["training_data"]

    if isinstance(training_data, dict):  # when the config is passed from WandB, it's a dict
        training_data = TrainingData(**training_data)

    normalizer_fit_ds = None
    domain_adaptation = dataloader_config["domain_adaptation"]
    target_split = TargetSplit.from_dataloader_config(dataloader_config)
    if domain_adaptation == "transfer_pretrain":
        logger.info("Using transfer pretrain dataloader (trains on historic data, normalizer fit on historic + target shots)")
        train_parts, normalizer_fit_ds, ds_val = get_transfer_pretrain_datasets(
            training_data=training_data,
            target_split=target_split,
            study_type=study_type,
        )
    elif domain_adaptation is None:
        logger.info("Using standard learning dataloader")
        if not training_data.exnihilo:
            train_parts, ds_val = get_train_val_datasets(
                training_data=training_data,
                study_type=study_type,
            )
        else:
            train_parts, ds_val = get_train_test_datasets(
                training_data=training_data,
                domain_adaptation=None,
                target_split=target_split,
                study_type=study_type,
            )
            # Double check there's no source (non-target) data anywhere in here
            non_target = set(config.dataset_paths.keys()) - {config.target_device}
            if any((part["ds_source"] == src).any() for part in train_parts for src in non_target):
                raise ValueError(
                    "Historic data found in training set for exnihilo training_data option. Please check the dataset construction logic."
                )
    else:
        logger.info(f"Using transfer learning dataloader with domain adaptation {domain_adaptation}")
        train_parts, ds_val = get_train_test_datasets(
            training_data=training_data,
            domain_adaptation=domain_adaptation,
            target_split=target_split,
            study_type=study_type,
        )

    if normalizer_fit_ds is None and "state_vars" in dataloader_config:
        normalizer_fit_ds = stack_0d_timeslices(train_parts)

    input_vars = list(dataloader_config["input_vars"])
    if "ds_source_idx" not in input_vars:
        input_vars.append("ds_source_idx")
    train_parts = [prepared_for_dataloader(part) for part in train_parts]
    ds_val = prepared_for_dataloader(ds_val)
    return train_parts, ds_val, input_vars, normalizer_fit_ds


def prepared_for_dataloader(ds: xr.Dataset) -> xr.Dataset:
    """ds without the time_idx coordinate and with ds_source_idx broadcast against time, see resolve_case_datasets."""
    ds = ds.drop_vars(TIME_DIM, errors="ignore")
    ds["ds_source_idx"] = ds["ds_source_idx"].broadcast_like(ds["ip_MA"]).astype(ds["ip_MA"].dtype)
    return ds


class CaseTrainDataLoader(DataLoader):
    """Every case's training DataLoader, one epoch one pass over the case's own training set.

    shuffle_seed keys the shuffle of every pass, each seed of a case draws its own (Study.launch_train).
    It also carries normalizer_fit_ds, the dataset model_init fits its normalizer statistics on (see normalizer_fit_dataset),
    its own samples unless resolve_case_datasets returned a separate fit set.
    eval_dl is the loader the case validates and tests on, which model_init can attach per-sample caches to,
    since model_init only receives the train dataloader (the profile reservoir states).
    sample_starts rewrites the start of every segment of a pass (segment_starts.case_sample_starts), None for the measured starts.
    """

    def __init__(
        self,
        train_dl: DataLoader,
        shuffle_seed: int,
        normalizer_fit_ds: xr.Dataset | None = None,
        eval_dl: DataLoader | None = None,
        sample_starts: SampleStarts | None = None,
    ):
        # Without a batch an epoch trains nothing
        if len(train_dl) == 0:
            raise ValueError("The training set holds no samples (every target NaN, e.g. no fresh timeslice of fresh_var, or no shots)")
        super().__init__(
            train_dl.dataset,
            batch_size=train_dl.batch_size,
            shuffle=train_dl.shuffle,
            drop_last=train_dl.drop_last,
            pad_last=train_dl.pad_last,
            fill_last=train_dl.fill_last,
            key=jax.random.key(shuffle_seed),
            generate_prng=train_dl.generate_prng,
            sample_starts=sample_starts,
        )
        self.normalizer_fit_ds = self.ds if normalizer_fit_ds is None else normalizer_fit_ds
        self.eval_dl = eval_dl


def module_build_config(model_init_config: dict) -> dict:
    """The model_init_config a TRB builds its module with, a skip_data_init skeleton when a transfer restore overwrites every leaf.

    A skip_data_init skeleton keeps identity normalizer buffers (normalizer_fit_dataset gives None),
    skips every other data-driven init (the profile shape guess)
    and restores nothing, neither a transfer checkpoint nor a submodule prereq,
    since its caller is gonna restore the whole thing anyway.
    A transfer case builds one too: a fit on its few target shots would be ill-conditioned,
    and the statistics restored from its pretrain twin are the right ones.
    """
    if model_init_config.get("transfer_checkpoint"):
        return {**model_init_config, "skip_data_init": True}
    return model_init_config


def transfer_checkpoint_to_restore(model_init_config: dict) -> str | None:
    """The checkpoint of the pretrain twin a model_init restores its built module from, None for none and for a skip_data_init skeleton."""
    if model_init_config.get("skip_data_init", False):
        return None
    return model_init_config.get("transfer_checkpoint")


def normalizer_fit_dataset(train_dl: CaseTrainDataLoader, build_config: dict) -> xr.Dataset | None:
    """The dataset a module build (see module_build_config) fits its normalizer statistics on, None for a skip_data_init skeleton.

    A transfer_pretrain case trains on historic data only, but fits its normalizer on historic + target shots,
    so the transfer case it pretrains for inherits target-aware statistics through the checkpoint restore.
    model_init only receives the train dataloader, so that fit dataset rides on it (CaseTrainDataLoader.normalizer_fit_ds).
    Every other case fits on its own training data, a segmented one on the timeslices of its parts (see resolve_case_datasets).
    """
    if build_config.get("skip_data_init", False):
        return None
    return train_dl.normalizer_fit_ds


# Training windows of the time-dependent studies, in steps of the 1 ms timebase:
# each is SEGMENT_LENGTH_TRAIN (transport_study) steps and shares SEGMENT_OVERLAP_TRAIN of them with the next.
# Initial benchmarking suggests 200-step windows decrease the power balance transformer loss by ~10% relative to 100-step windows,
# and that increasing the overlap to 150 steps does not improve it further (but would double compute cost!)
SEGMENT_OVERLAP_TRAIN = 100

# Time steps of measured past the dataloaders attach to every sample of a case with history_vars, one training window.
# No sweep changes a dataloader, so it is at least the longest buffer of every sweep grid,
# attention_block.history_buffer_len at the largest history_len and history_stride (test_sweep_configs)
HISTORY_LENGTH = SEGMENT_LENGTH_TRAIN

# Largest padded fraction of a training segment, one that reaches further past the end of its shot is dropped.
# Padding costs compute alone: the steppers hold the state over it and the time integral of the loss gives it no weight
MAX_PADDING_FRACTION_TRAIN = 0.5


def get_time_dep_dataloaders(
    dataloader_config: dict,
    study_type: str,
) -> tuple[xr.Dataset, DataLoader, DataLoader, DataLoader]:
    """Dataset and dataloaders shared by the time-dependent (state-carrying) TRBs.

    Used by the power balance and transport predictor TrainRunBuilders, which
    differ only in the study_type their datasets are prepared with,
    and by the p_oh / p_rad TRBs, whose configs carry no state_vars and get time-independent dataloaders.
    Their fresh_var, when set, keeps the training and validation samples to the timeslices where it is 1,
    while the test samples are every timeslice, so the result files score the whole shot.
    """
    train_parts, ds_val, input_vars, normalizer_fit_ds = resolve_case_datasets(dataloader_config, study_type)
    loader_vars = {
        "input_vars": input_vars,
        "target_vars": dataloader_config["target_vars"],
        "extra_vars": dataloader_config.get("extra_vars"),
        "state_init_vars": dataloader_config.get("state_vars"),
    }
    common = {"time_coord": TIME_COORD, "episode_coord": EPISODE_DIM, "convert_xr_to_jnp": False, **loader_vars}

    segment_start_settings = dataloader_config.get("segment_starts")
    sample_starts = None
    if "state_vars" in dataloader_config.keys():
        whole_shot_train_dls = None
        if segment_start_settings is not None and segment_start_settings["method"] == GTF_HORIZON_METHOD:
            # Built before the training parts are consumed, a loader per part so no shot is padded to the length of another device.
            # They hold the whole shots of every part beside the segments for the whole run,
            # so only the variables a rollout reads, with the predicted state variables as the targets
            rollout_vars = {"target_vars": list(segment_start_settings["state_prediction_vars"]), "extra_vars": None}
            rollout_dataloader_config = {**dataloader_config, **rollout_vars}
            whole_shot_train_dls = []
            for part in train_parts:
                part_masked = _masked_whole_episodes(part, dataloader_config, input_vars)
                whole_shot_dl = _whole_episode_dataloader(part_masked, rollout_dataloader_config, input_vars)
                whole_shot_train_dls.append(whole_shot_dl)
        train_dl = segmented_train_dataloader(train_parts, time_dep_train_loader_kwargs(dataloader_config, input_vars))
        if segment_start_settings is not None:
            sample_starts = case_sample_starts(
                segment_start_settings, dataloader_config["shuffle_seed"], train_dl.dataset, whole_shot_train_dls
            )
        # Validation samples are whole episodes
        ds_val = _masked_whole_episodes(ds_val, dataloader_config, input_vars)
        val_dl = _whole_episode_dataloader(ds_val, dataloader_config, input_vars)
        # The validation set doubles as the test set (see resolve_case_datasets)
        test_dl = val_dl
    else:
        # Time-independent samples: each part is stacked into timeslices, so merging the 0D parts costs no padding of note
        ds_train = merge_parts(train_parts)
        ds_val_counted = ds_val
        fresh_var = dataloader_config["fresh_var"]
        if fresh_var is not None:
            ds_train = _targets_on_fresh_timeslices(ds_train, fresh_var, dataloader_config["target_vars"])
            ds_val_counted = _targets_on_fresh_timeslices(ds_val, fresh_var, dataloader_config["target_vars"])
        # The validation shots double as the test shots (see resolve_case_datasets)
        train_dl, val_dl, test_dl = make_dataloaders(
            datasets=(ds_train, ds_val_counted, ds_val),
            **common,
            batch_size=dataloader_config["batch_size"],
            shuffle=[True, False, False],
            # Every loader keeps one compiled shape.
            # Training fills its ragged final batch with samples drawn from the rest of the epoch,
            # evaluation pads it and trims the duplicates
            pad_last=[False, True, True],
            fill_last=[True, False, False],
        )
    train_dl = CaseTrainDataLoader(train_dl, dataloader_config["shuffle_seed"], normalizer_fit_ds, sample_starts=sample_starts)
    return ds_val, train_dl, val_dl, test_dl


def _masked_whole_episodes(ds: xr.Dataset, dataloader_config: dict, input_vars: list[str]) -> xr.Dataset:
    """Mask each episode of ds to its longest contiguous run where every variable a time-dependent case loads holds a value.

    The stores are contiguous in time, but a profile NaN beyond the forward-fill hold of the store
    would either be stitched over or drop the whole episode under drop_segment.
    So only the longest contiguous non-NaN run of each episode is kept, and a rollout simulates a single window.
    """
    episode_vars = sorted(
        v
        for v in {
            *input_vars,
            *dataloader_config["target_vars"],
            *dataloader_config["state_vars"],
            *(dataloader_config.get("extra_vars") or []),
        }
        if v in ds
    )
    return mask_to_largest_contiguous_segment(ds, episode_vars)


def _whole_episode_dataloader(ds_masked: xr.Dataset, dataloader_config: dict, input_vars: list[str]) -> DataLoader:
    """Build the loader of a time-dependent case whose samples are the whole episodes of ds_masked (_masked_whole_episodes)"""
    (episode_dl,) = make_dataloaders(
        datasets=(ds_masked,),
        time_coord=TIME_COORD,
        episode_coord=EPISODE_DIM,
        convert_xr_to_jnp=False,
        input_vars=input_vars,
        target_vars=dataloader_config["target_vars"],
        extra_vars=dataloader_config.get("extra_vars"),
        state_init_vars=dataloader_config["state_vars"],
        batch_size=dataloader_config["batch_size"],
        segment_length=dataloader_config["segment_length_val"],
        segment_overlap=dataloader_config["segment_overlap_val"],
        shuffle=False,
        # drop_slice_any only clears the leading and trailing padding of the masked episodes
        nan_handling="drop_slice_any",
        # Pad the ragged final batch so the jitted eval step keeps one shape, consumers trim the duplicates
        drop_last=False,
        pad_last=True,
        # A whole episode has no past, its history is its first step repeated
        history_vars=dataloader_config.get("history_vars"),
        history_length=HISTORY_LENGTH,
    )
    return episode_dl


def _targets_on_fresh_timeslices(ds: xr.Dataset, fresh_var: str, target_vars: list[str]) -> xr.Dataset:
    """ds with every target var NaN where fresh_var is not 1, so a time-independent loader samples only the fresh timeslices."""
    mask_fresh = ds[fresh_var] == 1
    return ds.assign({name: ds[name].where(mask_fresh) for name in target_vars})


def time_dep_train_loader_kwargs(dataloader_config: dict, input_vars: list[str]) -> dict:
    """popsim make_dataloaders kwargs of a time-dependent case's training dataloader."""
    return {
        "time_coord": TIME_COORD,
        "episode_coord": EPISODE_DIM,
        "input_vars": input_vars,
        "target_vars": dataloader_config["target_vars"],
        "extra_vars": dataloader_config.get("extra_vars"),
        "state_init_vars": dataloader_config["state_vars"],
        "batch_size": dataloader_config["batch_size"],
        "segment_length": dataloader_config["segment_length_train"],
        "segment_overlap": dataloader_config["segment_overlap_train"],
        "max_padding_fraction": dataloader_config["max_padding_fraction_train"],
        "shuffle": True,
        "convert_xr_to_jnp": False,  # Needed to keep the coords for calculating loss
        # Every shot is one contiguous 1 kHz segment (organize_data.check_uniform_timebase),
        # so NaN only marks the trailing padding and the profile slices beyond the store's forward-fill hold.
        # drop_segment discards the segments touching an interior NaN,
        # while the partial segments at the end of a shot are forward-filled with epsilon-padded times and kept,
        # except those padded beyond max_padding_fraction and a segment holding the last step of the shot alone
        "nan_handling": "drop_segment",
        # Keep every batch the same shape so the jitted train step never
        # retraces on a ragged final batch (whose static xr metadata is not comparable across calls).
        # The ragged final batch is filled with segments drawn from the rest of the epoch,
        # so every epoch trains on every segment once
        "fill_last": True,
        # The measured past of every segment, which seeds the history buffer of a transformer:
        # a segment that starts mid-shot gets the steps of the shot before it
        "history_vars": dataloader_config.get("history_vars"),
        "history_length": HISTORY_LENGTH,
    }


def segmented_train_dataloader(train_parts: list[xr.Dataset | None], loader_kwargs: dict) -> DataLoader:
    """Build the training dataloader popsim builds on the parts merged into one dataset, without ever merging them.

    Merged, every shot is NaN-padded to the longest shot of any part (a DIII-D shot is 20x a MAST one).
    Instead each part is segmented alone, and the segments are merged and put back in popsim's order.
    popsim segments every episode alone:
    windows start every segment_length - segment_overlap steps from the first all-finite slice of an episode to its last,
    a window reaching past the last all-finite slice is forward-filled and kept, and a window holding that slice alone is dropped.
    So a shot gets the same windows in its part as in the merged dataset, whatever the length of the time axis.
    A part that gives no sample raises, where the merged dataset would silently hold none of its shots.
    The samples are then concatenated in popsim's window-major order (window, then episode in part order),
    so the shuffled batches are the merged ones too (see tests/modules/test_segmented_dataloader.py).
    The list is consumed: each part is released (set to None) once segmented,
    so the raw parts and the segments never all sit in memory at once.
    """
    part_samples = []
    for part_idx, part in enumerate(train_parts):
        train_parts[part_idx] = None
        part_shots = part[EPISODE_DIM].values.tolist()
        no_samples_message = f"No training samples from training part {part_idx} of {len(part_shots)} shots, the first {part_shots[:10]}"
        try:
            (part_dl,) = make_dataloaders(datasets=(part,), **loader_kwargs)
        except ValueError as error:
            raise ValueError(no_samples_message) from error
        if part_dl.ds.sizes["sample"] == 0:
            raise ValueError(no_samples_message)
        del part
        part_samples.append(part_dl.ds)
        training_metadata = part_dl.metadata

    # The samples of each part are window-major already, its shots in part order,
    # so popsim's merged order is one slice per (window, part)
    windows = np.unique(np.concatenate([samples["input_batch"].values for samples in part_samples]))
    blocks = []
    for window in windows:
        for samples in part_samples:
            window_idxs = samples["input_batch"].values
            start, stop = np.searchsorted(window_idxs, window, side="left"), np.searchsorted(window_idxs, window, side="right")
            if stop > start:
                blocks.append(samples.isel(sample=slice(start, stop)))
    merged_samples = xr.concat(blocks, dim="sample", coords="different", compat="equals")
    del blocks, part_samples
    return DataLoader(
        XarrayPreppedDataset(merged_samples, training_metadata),
        batch_size=loader_kwargs["batch_size"],
        shuffle=loader_kwargs["shuffle"],
        fill_last=loader_kwargs["fill_last"],
    )
