import time
from collections.abc import Callable
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import xarray as xr
from jaxtyping import Array
from loguru import logger
from popsim.ml import DataLoader, TrainRunBuilder
from popsim.ml.dataloading import XarrayPreppedDataset, make_dataloaders
from popsim.ml.eval import EvalData, EvaluationSuite
from popsim.xarray_utils import run_function_with_dim_removed

from transport_study import EPISODE_DIM, RADIAL_DIM, TIME_COORD
from transport_study.modules.model_types import config_with_fitted_widths
from transport_study.modules.normalization import make_normalizer
from transport_study.modules.profile_predictor.dd_randomfeature import (
    RESERVOIR_DIM,
    RESERVOIR_FINGERPRINT_VAR,
    RESERVOIR_STATE_VAR,
    ProfilePredictorRandomFeature,
)
from transport_study.modules.profile_predictor.models import MODEL_CLASS_BY_TYPE
from transport_study.modules.profile_predictor.module import ProfilePredictor
from transport_study.modules.trb_utils import (
    CHI_ERROR_VARS,
    DIVERGED_PROFILE_LIMIT,
    PROFILE_SCALE_FLOOR,
    CaseTrainDataLoader,
    chi_gradient,
    chi_profile_loss,
    chi_value,
    device_names_by_idx,
    ds_source_per_shot,
    huber_profile_loss,
    integrate_error_over_time,
    make_exponential_adamw,
    make_loss_eval_suite,
    module_build_config,
    normalizer_fit_dataset,
    per_sample_device_values,
    per_sample_sigma_floor,
    replace_diverged_profiles,
    resolve_case_datasets,
    restore_from_checkpoint,
    target_device_idx,
    transfer_checkpoint_to_restore,
    unstack_samples,
)
from transport_study.orchestration.organize_data import merge_parts


def _row_sigma_floors(sigma_floors: dict[str, dict[str, float]], row_devices: xr.DataArray, error_var: str) -> xr.DataArray:
    """Return the chi_sigma_floors entry of error_var for the device of each row, on the dim and coords of row_devices"""
    floors = np.array([sigma_floors[device][error_var] for device in row_devices.values])
    return row_devices.copy(data=floors)


def _profile_chi(chi_fn: Callable, profiles: tuple[xr.DataArray, ...], floor: xr.DataArray, rho: np.ndarray) -> xr.DataArray:
    """chi_fn (trb_utils.chi_value or chi_gradient) of every timeslice of the profiles, the floor given per shot.

    Evaluated on the CPU, the whole test set at once would otherwise land on the training GPU.
    """

    def chi_of_arrays(*arrays: np.ndarray) -> np.ndarray:
        *profile_arrays, floor_array = arrays
        with jax.default_device(jax.devices("cpu")[0]):
            chi = chi_fn(*profile_arrays, floor_array[..., None], rho)
        return np.asarray(chi)

    core_dims = [[RADIAL_DIM]] * len(profiles)
    return xr.apply_ufunc(chi_of_arrays, *profiles, floor, input_core_dims=[*core_dims, []])


def profile_on_radial_dim(pred: xr.DataArray, targ: xr.DataArray) -> xr.DataArray:
    """pred with its profile axis named RADIAL_DIM, on the radial points of targ.

    Time-dependent stepper outputs are bare arrays whose profile axis gets a generic auto-generated dim name.
    It is the one dim the target does not have,
    and renaming it keeps the error math from silently outer-broadcasting the radial points of pred against those of targ.
    """
    if RADIAL_DIM in pred.dims:
        return pred
    extra = [d for d in pred.dims if d not in targ.dims]
    if len(extra) != 1 or pred.sizes[extra[0]] != targ.sizes[RADIAL_DIM]:
        raise ValueError(f"Cannot identify the profile axis of the prediction, dims {pred.dims} vs target {targ.dims}")
    return pred.rename({extra[0]: RADIAL_DIM}).assign_coords({RADIAL_DIM: targ[RADIAL_DIM].values})


def profile_timeslice_errors(
    predictions: dict[str, xr.DataArray], targets: xr.Dataset, row_devices: xr.DataArray, loss_config: dict, fresh_only: bool
) -> xr.Dataset:
    """Per-timeslice errors of predicted n_e_1e20 and t_e_keV profiles against their targets.

    The layout is free: rows (the shots of a whole-shot suite, the samples of the lead-time windows), timeslices, and RADIAL_DIM.
    predictions maps each channel to its prediction on RADIAL_DIM (profile_on_radial_dim).
    targets holds the channels, their CHI_ERROR_VARS, their gradients, and with fresh_only fresh_profile, on the dims of the predictions.
    row_devices names the device of every row, which picks the chi_sigma_floors of loss_config.
    Returns:
        - Profile-integrated absolute and relative errors per channel (ne_ / te_ error_abs_ts and error_rel_ts) and their channel means
        - Chi summed over the channels (error_chi_value_ts, error_chi_grad_ts),
          and error_chi_ts = value + gradient_weight * grad, the validation loss less the device weight
        - error_diverged_ts: 1 where the prediction diverged (non-finite or beyond DIVERGED_PROFILE_LIMIT), 0 where not,
          NaN without a target
    With fresh_only a timeslice whose target is no fresh profile scores NaN in every error, and still counts in error_diverged_ts.
    """
    ne_pred, te_pred = predictions["n_e_1e20"], predictions["t_e_keV"]
    ne_targ, te_targ = targets["n_e_1e20"], targets["t_e_keV"]
    gradient_weight = loss_config["gradient_weight"]
    sigma_floors = loss_config["chi_sigma_floors"]

    # A prediction with any point in either channel non-finite or beyond DIVERGED_PROFILE_LIMIT diverged,
    # as in the validation losses (replace_diverged_profiles), the comparison False for NaN and inf too.
    # Its errors are NaN, never inf, and error_diverged_ts counts it instead, outside the freshness mask
    ne_pred_valid = (xr.apply_ufunc(np.abs, ne_pred) <= DIVERGED_PROFILE_LIMIT).all(RADIAL_DIM)
    te_pred_valid = (xr.apply_ufunc(np.abs, te_pred) <= DIVERGED_PROFILE_LIMIT).all(RADIAL_DIM)
    mask_pred_valid = ne_pred_valid & te_pred_valid
    mask_targ_present = ne_targ.notnull().all(RADIAL_DIM) & te_targ.notnull().all(RADIAL_DIM)
    error_diverged_ts = (~mask_pred_valid).astype(float).where(mask_targ_present)
    mask_scored = mask_pred_valid
    if fresh_only:
        # Stale timeslices score NaN, every error below and the shot integrals then skip them
        mask_fresh = targets["fresh_profile"] == 1
        mask_scored = mask_scored & mask_fresh

    # Per-point profile errors
    ne_error_abs_profile = xr.apply_ufunc(np.abs, ne_pred - ne_targ).where(mask_scored)
    te_error_abs_profile = xr.apply_ufunc(np.abs, te_pred - te_targ).where(mask_scored)

    # Softening floor scales with each profile's own peak (per timeslice)
    # instead of a fixed absolute value, so it means the same relative
    # amount for ne and Te on every device (see REL_ERROR_FLOOR_FRAC)
    floor_frac = ProfilePredictorTRB.REL_ERROR_FLOOR_FRAC
    scale_floor = PROFILE_SCALE_FLOOR
    ne_peak = np.maximum(xr.apply_ufunc(np.abs, ne_targ).max(dim=RADIAL_DIM), scale_floor)
    te_peak = np.maximum(xr.apply_ufunc(np.abs, te_targ).max(dim=RADIAL_DIM), scale_floor)

    ne_error_rel_profile = ne_error_abs_profile / (xr.apply_ufunc(np.abs, ne_targ) + floor_frac * ne_peak)
    te_error_rel_profile = te_error_abs_profile / (xr.apply_ufunc(np.abs, te_targ) + floor_frac * te_peak)

    # Integrate profile error over rho for each timeslice
    ne_error_abs_ts = ne_error_abs_profile.integrate(RADIAL_DIM)
    te_error_abs_ts = te_error_abs_profile.integrate(RADIAL_DIM)
    ne_error_rel_ts = ne_error_rel_profile.integrate(RADIAL_DIM)
    te_error_rel_ts = te_error_rel_profile.integrate(RADIAL_DIM)

    # Combined timeslice errors (equal weighting between ne and Te channels)
    error_abs_ts = 0.5 * (ne_error_abs_ts + te_error_abs_ts)
    error_rel_ts = 0.5 * (ne_error_rel_ts + te_error_rel_ts)

    # Chi of the validation loss (chi_profile_loss), summed over the channels
    rho = ne_targ[RADIAL_DIM].values
    chi_value_ts = xr.zeros_like(error_abs_ts)
    chi_grad_ts = xr.zeros_like(error_abs_ts)
    for channel, pred_channel, targ_channel in (("n_e_1e20", ne_pred, ne_targ), ("t_e_keV", te_pred, te_targ)):
        value_error_var, grad_error_var = CHI_ERROR_VARS[channel]
        sigma = targets[value_error_var]
        grad_targ = targets[f"{channel}_gradient"]
        grad_sigma = targets[grad_error_var]
        value_floor = _row_sigma_floors(sigma_floors, row_devices, value_error_var)
        grad_floor = _row_sigma_floors(sigma_floors, row_devices, grad_error_var)
        chi_value_ts = chi_value_ts + _profile_chi(chi_value, (pred_channel, targ_channel, sigma), value_floor, rho)
        chi_grad_ts = chi_grad_ts + _profile_chi(chi_gradient, (pred_channel, targ_channel, grad_targ, grad_sigma), grad_floor, rho)
    error_chi_value_ts = chi_value_ts.where(mask_scored)
    error_chi_grad_ts = chi_grad_ts.where(mask_scored)
    error_chi_ts = error_chi_value_ts + gradient_weight * error_chi_grad_ts

    return xr.Dataset(
        {
            "ne_error_abs_ts": ne_error_abs_ts,
            "te_error_abs_ts": te_error_abs_ts,
            "ne_error_rel_ts": ne_error_rel_ts,
            "te_error_rel_ts": te_error_rel_ts,
            "error_abs_ts": error_abs_ts,
            "error_rel_ts": error_rel_ts,
            "error_chi_value_ts": error_chi_value_ts,
            "error_chi_grad_ts": error_chi_grad_ts,
            "error_chi_ts": error_chi_ts,
            "error_diverged_ts": error_diverged_ts,
        }
    )


def _dataset_reservoir_states(module: ProfilePredictorRandomFeature, dataset: XarrayPreppedDataset, batch_size: int) -> np.ndarray:
    """The reservoir state of every sample of dataset in sample order, (sample, reservoir_size).

    Fixed-size batches in order, the last one padded, so one compiled shape covers every batch.
    """
    sample_dim = dataset.training_metadata.sample_dim

    @eqx.filter_jit
    def batch_states(module: ProfilePredictorRandomFeature, inputs: xr.Dataset) -> Array:
        return run_function_with_dim_removed(
            ProfilePredictorRandomFeature.reservoir_state_of, (module, inputs), sample_dim, in_axes=(None, 0)
        )

    sequential_dl = DataLoader(dataset, batch_size=batch_size, shuffle=False, pad_last=True)
    states = np.empty((len(dataset), module.res_bias.shape[0]), dtype=module.res_bias.dtype)
    n_filled = 0
    for batch in sequential_dl:
        inputs, _ = batch.get_inputs_and_targets()
        batch_states_device = batch_states(module, inputs)
        batch_states_host = np.asarray(batch_states_device)
        n_real = len(batch) - batch.n_padded
        states[n_filled : n_filled + n_real] = batch_states_host[:n_real]
        n_filled += n_real
    return states


def _attach_reservoir_states(module: ProfilePredictorRandomFeature, train_dl: CaseTrainDataLoader) -> None:
    """Cache every training and validation sample's reservoir state on its loader, so no epoch reruns the frozen reservoir.

    Each loader's dataset gains the input variables RESERVOIR_STATE_VAR (sample, RESERVOIR_DIM) and RESERVOIR_FINGERPRINT_VAR (sample),
    which every batch carries (the filled final batch and the NaN retry index the same dataset),
    and ProfilePredictorRandomFeature reads them in place of the reservoir.
    The validation loader is also the test loader (get_dataloaders).
    """
    if train_dl.eval_dl is None:
        raise ValueError("The reservoir state cache needs the loader the case validates on (CaseTrainDataLoader.eval_dl)")
    fingerprint = float(module.frozen_fingerprint())
    time_start = time.perf_counter()
    for loader in (train_dl, train_dl.eval_dl):
        if RESERVOIR_STATE_VAR in loader.ds:
            raise ValueError("The loader already holds cached reservoir states, model_init ran twice on it")
        sample_dim = loader.metadata.sample_dim
        states = _dataset_reservoir_states(module, loader.dataset, train_dl.batch_size)
        fingerprints = np.full(len(loader.dataset), fingerprint)
        # A new Dataset object, the positional tuples skip alignment against the sample MultiIndex
        # and the normalizer_fit_ds that may alias the old one stays untouched
        loader.dataset.ds = loader.ds.assign(
            {RESERVOIR_STATE_VAR: ((sample_dim, RESERVOIR_DIM), states), RESERVOIR_FINGERPRINT_VAR: (sample_dim, fingerprints)}
        )
        # A new list, the training and validation metadata share the old one
        loader.metadata.input_vars = [*loader.metadata.input_vars, RESERVOIR_STATE_VAR, RESERVOIR_FINGERPRINT_VAR]
    n_train = len(train_dl.dataset)
    n_eval = len(train_dl.eval_dl.dataset)
    time_elapsed_s = time.perf_counter() - time_start
    logger.info(f"Cached the reservoir states of {n_train} training and {n_eval} validation samples in {time_elapsed_s:.1f} s")


class ProfilePredictorTRB(TrainRunBuilder):
    """Training run builder for the profile predictor module,
    based on `popsim.modules.profile_predictor.training_run_builder.ProfilePredictorTrainRunBuilder`
    """

    # The organize_data prep its dataloaders load every device with
    STUDY_TYPE: ClassVar[str] = "profile_transfer"

    @staticmethod
    def get_dataloaders(
        dataloader_config: dict,
    ) -> tuple[xr.Dataset, DataLoader, DataLoader, DataLoader]:
        """Dataset and dataloaders for profile predictor training.

        Dataset selection and preparation is the shared
        trb_utils.resolve_case_datasets, this only builds the
        time-independent dataloaders on top.
        The training parts are merged first, cheap since the profile view keeps only the fresh timeslices of each shot.
        """
        train_parts, ds_val, input_vars, normalizer_fit_ds = resolve_case_datasets(dataloader_config, ProfilePredictorTRB.STUDY_TYPE)

        train_dl, val_dl = make_dataloaders(
            datasets=(merge_parts(train_parts), ds_val),
            time_coord=TIME_COORD,
            episode_coord=EPISODE_DIM,
            input_vars=input_vars,
            target_vars=dataloader_config["target_vars"],
            extra_vars=dataloader_config.get("extra_vars"),
            batch_size=dataloader_config["batch_size"],
            shuffle=[True, False],
            convert_xr_to_jnp=False,  # Needed to keep the coords for calculating loss
            # Keep every batch the same shape to avoid an extra XLA compilation
            # for the final partial batch, which is expensive for TORAX models.
            # Training fills its ragged final batch with samples drawn from the rest of the epoch,
            # validation pads it and its consumers trim the duplicates.
            pad_last=[False, True],
            fill_last=[True, False],
        )
        train_dl = CaseTrainDataLoader(train_dl, dataloader_config["shuffle_seed"], normalizer_fit_ds, eval_dl=val_dl)
        # The validation set doubles as the test set (see resolve_case_datasets)
        return ds_val, train_dl, val_dl, val_dl

    @staticmethod
    def model_init(train_dl: DataLoader, model_init_config: dict) -> ProfilePredictor:
        """The profile predictor of a case, restored from the transfer checkpoint when one is set.

        The data-driven init (normalizer statistics, PCA / k-means shape guess) is skipped when a restore will overwrite it
        (see trb_utils.module_build_config): for a transfer case,
        and for a skip_data_init skeleton,
        which the profile submodule of sciml-taue-shape also needs since its dataset cannot support the init.
        A reservoir caches every training and validation sample's state on the loaders (_attach_reservoir_states),
        but not under the embedding feature set, whose trained embedding changes the states.
        """
        # A sweep trial fits its widths here, at the entries wandb picked for it
        model_type = model_init_config["model_type"]
        model_class = MODEL_CLASS_BY_TYPE[model_type]
        model_init_config = config_with_fitted_widths(model_class, model_init_config)
        build_config = module_build_config(model_init_config)
        normalizer = make_normalizer(
            "profile",
            model_init_config["data_normalization"],
            model_init_config["stat_normalization"],
            normalizer_fit_dataset(train_dl, build_config),
            device_names_by_idx(),
            target_device_idx(),
            model_init_config["prng_seed"],
            model_init_config.get("stat_device_weights"),
        )
        rhogrid = np.asarray(train_dl.ds[RADIAL_DIM])
        fit_dl = None if build_config.get("skip_data_init", False) else train_dl
        module = model_class.init(model_type, model_init_config, rhogrid, normalizer, fit_dl)

        transfer_checkpoint = transfer_checkpoint_to_restore(model_init_config)
        if transfer_checkpoint:
            module = restore_from_checkpoint(module, transfer_checkpoint)
        # After the restore, so the cache holds the states of the reservoir that trains.
        # A caller-passed skip_data_init skeleton is restored by its caller, whose leaves would leave the cache stale
        trains_as_built = not model_init_config.get("skip_data_init", False)
        if isinstance(module, ProfilePredictorRandomFeature) and trains_as_built and module.normalizer.device_embedding is None:
            _attach_reservoir_states(module, train_dl)
        return module

    # Softening fraction for the relative-error denominator in study_results.
    # The floor added to abs(targ) is this fraction of the profile's own peak (per timeslice, floored by PROFILE_SCALE_FLOOR),
    # so it reads as the same relative amount for ne and Te on every device
    REL_ERROR_FLOOR_FRAC = 0.1

    @staticmethod
    def get_loss_fn(loss_config: dict) -> Callable[[Any, Any], jnp.ndarray]:
        """Training loss: the huber of chi, the residual of the values and of the gradients in GP-fit error bars (trb_utils.huber_profile_loss).

        Summed over ne and Te, device-weighted.
        The error bars are floored per device at train_chi_sigma_floors, taken from the case's own training data,
        and huber_delta / huber_delta_grad are in units of the error bar.
        The gradient targets are the GP-fit gradients, masked to rho below GRAD_RHO_MAX.
        The swept deltas make this loss unfit for the sweep metric, validation uses get_val_loss_fn.
        """
        device_weights = loss_config.get("device_weights", {})
        sigma_floors = loss_config["train_chi_sigma_floors"]

        def loss_fn(pred, targ):
            rho = pred.ne[RADIAL_DIM].data
            ds_source_idx = targ["ds_source_idx"].data
            sample_weights = per_sample_device_values(ds_source_idx, device_weights, 1.0)
            loss = 0.0
            for channel, pred_channel in (("n_e_1e20", pred.ne.data), ("t_e_keV", pred.te.data)):
                value_error_var, grad_error_var = CHI_ERROR_VARS[channel]
                loss = loss + huber_profile_loss(
                    pred_channel,
                    targ[channel].data,
                    targ[value_error_var].data,
                    targ[f"{channel}_gradient"].data,
                    targ[grad_error_var].data,
                    per_sample_sigma_floor(ds_source_idx, sigma_floors, value_error_var),
                    per_sample_sigma_floor(ds_source_idx, sigma_floors, grad_error_var),
                    rho,
                    loss_config["huber_delta"],
                    loss_config["huber_delta_grad"],
                    loss_config["gradient_weight"],
                )
            return sample_weights * loss

        return loss_fn

    @staticmethod
    def get_val_loss_fn(loss_config: dict) -> Callable[[Any, Any], jnp.ndarray]:
        """Validation loss: chi, the residual in units of the GP-fit error bar (trb_utils.chi_profile_loss).

        Summed over ne and Te, value chi plus gradient_weight times gradient chi, device-weighted.
        The error bars are floored per device at chi_sigma_floors from the loss config.
        Chi reads no huber delta, so the sweep metric val/loss.mean cannot be gamed by shrinking one.
        A diverged (non-finite) prediction scores the chi of its finite points plus divergence_penalty_val,
        so one diverged sample cannot turn val/loss.mean NaN (trb_utils.replace_diverged_profiles).
        """
        device_weights = loss_config.get("device_weights", {})
        gradient_weight = loss_config["gradient_weight"]
        sigma_floors = loss_config["chi_sigma_floors"]
        divergence_penalty_val = loss_config["divergence_penalty_val"]

        def loss_fn(pred, targ):
            rho = pred.ne[RADIAL_DIM].data
            ds_source_idx = targ["ds_source_idx"].data
            sample_weights = per_sample_device_values(ds_source_idx, device_weights, 1.0)
            ne_pred, te_pred, diverged = replace_diverged_profiles(pred.ne.data, pred.te.data, targ["n_e_1e20"].data, targ["t_e_keV"].data)
            loss = divergence_penalty_val * diverged
            for channel, pred_channel in (("n_e_1e20", ne_pred), ("t_e_keV", te_pred)):
                targ_channel = targ[channel].data
                value_error_var, grad_error_var = CHI_ERROR_VARS[channel]
                value_floor = per_sample_sigma_floor(ds_source_idx, sigma_floors, value_error_var)
                grad_floor = per_sample_sigma_floor(ds_source_idx, sigma_floors, grad_error_var)
                loss = loss + chi_profile_loss(
                    pred_channel,
                    targ_channel,
                    targ[value_error_var].data,
                    targ[f"{channel}_gradient"].data,
                    targ[grad_error_var].data,
                    value_floor,
                    grad_floor,
                    rho,
                    gradient_weight,
                )
            return sample_weights * loss

        return loss_fn

    @staticmethod
    def get_optimizer(optimizer_config: dict) -> optax.GradientTransformation:
        # popsim's Trainer chains the gradient guard of the TrainConfig (clip_by_running_norm) before it
        return make_exponential_adamw(optimizer_config)

    @staticmethod
    def get_trainable_getter(model_init_config: dict) -> Callable[[ProfilePredictor], list]:
        """Getter of the trainable leaves of the model, see ProfilePredictor.trainable_leaves"""
        transfer = model_init_config["domain_adaptation"] == "transfer"
        return lambda module: module.trainable_leaves(transfer, model_init_config)

    @staticmethod
    def get_val_eval_suite(suite_config) -> EvaluationSuite:
        """Evaluation suite for validation during training."""
        if suite_config is None:
            return None

        # Shares device_weights / gradient_weight with the training loss_config,
        # but scores chi, which no swept delta can shrink
        return make_loss_eval_suite(ProfilePredictorTRB.get_val_loss_fn(suite_config["loss_config"]))

    @staticmethod
    def get_test_eval_suite(suite_config) -> EvaluationSuite | None:
        """Evaluation suite for testing after training."""
        return ProfilePredictorTRB.make_test_eval_suite(suite_config, fresh_only=False)

    @staticmethod
    def make_test_eval_suite(suite_config, fresh_only: bool) -> EvaluationSuite | None:
        """The test suite, with fresh_only scoring only the timeslices whose target is a fresh profile.

        The transport study keeps forward-filled timeslices for contiguous rollouts,
        its targets there are stale measurements, so it scores with fresh_only.
        The chi reads gradient_weight and chi_sigma_floors from the suite's loss_config.
        None for sweep trials, which run no test evals.
        """
        if not suite_config:
            return None
        loss_config = suite_config["loss_config"]

        def study_results(eval_data: EvalData) -> xr.Dataset:
            """Calculate final study results for profile prediction.
                - Target vs predicted n_e_1e20 and t_e_keV profiles
                - The per-timeslice errors, chi, and diverged flag of profile_timeslice_errors
                - Per-shot time-integrated errors
            Keeps shot and ds_source coordinates for downstream analysis.
            """
            target_names = ["n_e_1e20", "t_e_keV"]
            for channel in ("n_e_1e20", "t_e_keV"):
                target_names += [*CHI_ERROR_VARS[channel], f"{channel}_gradient"]
            if fresh_only:
                target_names.append("fresh_profile")
            targets = xr.Dataset({name: unstack_samples(eval_data.input_ds[name]) for name in target_names})
            ne_targ, te_targ = targets["n_e_1e20"], targets["t_e_keV"]
            time_2d = unstack_samples(eval_data.input_ds[TIME_COORD])
            shots = ne_targ[EPISODE_DIM].values
            ds_source = ds_source_per_shot(eval_data.input_ds["ds_source"], ne_targ.sizes[EPISODE_DIM])
            shot_devices = xr.DataArray(ds_source, dims=EPISODE_DIM, coords={EPISODE_DIM: shots})

            # The time-dependent modules (the transport study) nest their outputs under output.
            output_prefix = "" if "ne" in eval_data.output_ds else "output."
            ne_pred_samples = unstack_samples(eval_data.output_ds[f"{output_prefix}ne"])
            te_pred_samples = unstack_samples(eval_data.output_ds[f"{output_prefix}te"])
            ne_pred = profile_on_radial_dim(ne_pred_samples, ne_targ)
            te_pred = profile_on_radial_dim(te_pred_samples, te_targ)

            predictions = {"n_e_1e20": ne_pred, "t_e_keV": te_pred}
            ds_errors = profile_timeslice_errors(predictions, targets, shot_devices, loss_config, fresh_only)

            # Integrate over time for each shot, handling NaN-padded entries safely
            ne_error_abs_shot = integrate_error_over_time(ds_errors["ne_error_abs_ts"], time_2d)
            te_error_abs_shot = integrate_error_over_time(ds_errors["te_error_abs_ts"], time_2d)
            ne_error_rel_shot = integrate_error_over_time(ds_errors["ne_error_rel_ts"], time_2d)
            te_error_rel_shot = integrate_error_over_time(ds_errors["te_error_rel_ts"], time_2d)

            error_abs_shot = 0.5 * (ne_error_abs_shot + te_error_abs_shot)
            error_rel_shot = 0.5 * (ne_error_rel_shot + te_error_rel_shot)

            ds = xr.Dataset(
                data_vars={
                    "n_e_1e20_targ": ne_targ,
                    "n_e_1e20_pred": ne_pred,
                    "t_e_keV_targ": te_targ,
                    "t_e_keV_pred": te_pred,
                    **ds_errors.data_vars,
                    "ne_error_abs_shot": ne_error_abs_shot,
                    "te_error_abs_shot": te_error_abs_shot,
                    "ne_error_rel_shot": ne_error_rel_shot,
                    "te_error_rel_shot": te_error_rel_shot,
                    "error_abs_shot": error_abs_shot,
                    "error_rel_shot": error_rel_shot,
                }
            )
            return ds.assign_coords(ds_source=(EPISODE_DIM, ds_source)).drop_vars(["quantile", "input_batch"], errors="ignore")

        return {"study_results": study_results}
