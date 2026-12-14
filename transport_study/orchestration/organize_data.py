from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from loguru import logger
from popsim.ml.split_utils import split_dataset_by_fracs
from transport_validation_datasets.machine.generic import UNIFORM_TIMEBASE_DT

from transport_study import EPISODE_DIM, RADIAL_DIM, TIME_COORD, TIME_DIM
from transport_study.config import (
    DEBUG_MAX_SOURCE_SHOTS,
    RHO_GRID,
    TRAIN_VAL_SPLIT,
    config,
    source_devices,
)
from transport_study.modules import plasma_parameters
from transport_study.modules.normalization import (
    NORM_INPUT_VARS,
    PHYSICS_FEATURE_NAMES,
    apply_coral,
    apply_z_score,
    fit_coral_stats,
    fit_z_score_stats,
    flat_columns,
    identity_coral_stats,
    physics_feature_vec,
)
from transport_study.modules.profile_predictor.module import (
    NN_INPUT_NAMES,
    NN_INPUT_SOURCE_VARS,
    nn_input_matrix,
)
from transport_study.orchestration.target_shots import (
    TargetSplit,
    configured_target_split,
    held_out_shot_mask,
    target_shot_split,
)
from transport_study.signals import convert_to_working_units, store_signals_for

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True)
class TrainingData:
    """The source devices a case trains on.

    sources: device keys, stored sorted for stable concatenation and indexing,
             so equal device sets compare and hash equal
    exnihilo: train from scratch on the target device only,
              every source device is loaded and then stripped from the training set again
    """

    # A list rather than a tuple, train configs are YAML-dumped and safe_load rejects python tuples
    sources: list[str]
    exnihilo: bool = False

    def __post_init__(self):
        object.__setattr__(self, "sources", sorted(self.sources))

    def __hash__(self):
        return hash((tuple(self.sources), self.exnihilo))

    def __str__(self) -> str:
        if self.exnihilo:
            return "exnihilo"
        return "_".join(self.sources)

    @property
    def source_idxs(self) -> list:
        """Integer indices for all sources in this TrainingData, looked up from global config."""
        return [config.ds_source_to_idx[s] for s in self.sources]


def parse_training_data(s: str, dataset_paths: dict, target_device: str | None) -> TrainingData:
    """Convert a string like 'cmod_tcv' or 'exnihilo' to a TrainingData object."""
    if s == "exnihilo":
        return TrainingData(sources=source_devices(dataset_paths, target_device), exnihilo=True)
    sources = s.split("_")
    if target_device in sources:
        raise ValueError(
            f"training_data {s!r} names the target device {target_device!r}, whose held-out test shots would land in the training set"
        )
    return TrainingData(sources=sources)


REQUIRED_SIGNALS_POWER_BALANCE = [
    # Targets, the powers those of the p_oh / p_rad submodule cases and anchors of the joint training loss
    "energy_mhd_MJ",
    "power_ohm_MW",
    "power_radiated_MW",
    "fresh_equilibrium",  # The Wtot and P_oh losses count only the timeslices a reconstruction landed on
    # Inputs
    "ip_MA",
    "b_geo",
    "geometric_axis_r",
    "elongation",
    "minor_radius",  # For inverse aspect ratio
    "n_e_line_average_1e20",
    "power_additional_MW",
    # Extra
    "time",  # Data variable holding per-shot time values, promoted to the time coordinate downstream
    "b0",  # Visualization-only beta_tor of normalize_domain, normalized with b0 at r0 as IMAS does
    "elongation_volumetric",  # Derived by add_volumetric_elongation
]


# Profile channels and the gradient and error-bar companions every device store carries.
# For each base signal <v> the companions are <v>_gradient, <v>_error and <v>_gradient_error,
# the GP fit's (C-Mod, MAST, TCV) or IDA's (DIII-D) 1-sigma uncertainties.
PROFILE_BASE_SIGNALS = ["t_e_keV", "n_e_1e20"]
PROFILE_GRAD_SIGNALS = [f"{v}_gradient" for v in PROFILE_BASE_SIGNALS]
PROFILE_ERROR_SIGNALS = [f"{v}_error" for v in PROFILE_BASE_SIGNALS] + [f"{v}_gradient_error" for v in PROFILE_BASE_SIGNALS]

# Unit-integral profile shapes to_rho_grid adds, one per PROFILE_BASE_SIGNALS entry,
# the sciml-shape families fit their shape basis on them
PROFILE_SHAPE_VARS = ["t_e_shape", "n_e_shape"]

# Everything the profile-predictor loss reads from the target side:
# the profiles themselves plus their gradients and error-bars
PROFILE_TARGET_VARS = [*PROFILE_BASE_SIGNALS, *PROFILE_GRAD_SIGNALS, *PROFILE_ERROR_SIGNALS]


REQUIRED_SIGNALS_PROFILE_TRANSFER = [
    # Target-related
    *PROFILE_BASE_SIGNALS,
    *PROFILE_GRAD_SIGNALS,
    *PROFILE_ERROR_SIGNALS,
    "fresh_profile",  # Needed so we only train on time points where the profile data is fresh, avoiding forward-filled.
    # Inputs
    "ip_MA",
    "b0",
    "b_geo",
    "beta_tor_norm",
    "n_e_line_average_1e20",
    "geometric_axis_r",
    "minor_radius",
    "elongation",
    "triangularity_upper",
    "triangularity_lower",
    # Extra
    "time",  # Data variable holding per-shot time values, promoted to the time coordinate downstream
    "energy_mhd_MJ",  # The hazard metric needs it
]

# Union of the profile and power balance needs, minus beta_tor_norm:
# the transport modules derive every beta quantity from the evolving stored-energy state
# instead of a measured beta_tor_norm (see modules/transport_predictor/module.py).
REQUIRED_SIGNALS_TRANSPORT_TRANSFER = [
    # Targets and their companions
    *PROFILE_BASE_SIGNALS,
    *PROFILE_GRAD_SIGNALS,
    *PROFILE_ERROR_SIGNALS,
    "fresh_profile",  # Kept as data (not a filter) so downstream losses or metrics can mask stale forward-filled profiles
    "fresh_equilibrium",  # The stored-energy and ohmic power anchors count only the timeslices a reconstruction landed on
    # Inputs
    "ip_MA",
    "b0",
    "b_geo",
    "n_e_line_average_1e20",
    "geometric_axis_r",
    "minor_radius",
    "elongation",
    "elongation_volumetric",  # Derived by add_volumetric_elongation
    "triangularity_upper",
    "triangularity_lower",
    "power_additional_MW",
    # Extra
    "time",  # Data variable holding per-shot time values, promoted to the time coordinate downstream
    # Seeds the stored-energy state of sciml-taue-shape and the normalizer fit, the hazard metric, an anchor target of its training loss
    "energy_mhd_MJ",
    "power_ohm_MW",  # Anchor target for the sciml-taue-shape training loss
    "power_radiated_MW",  # Anchor target for the sciml-taue-shape training loss
]

# Derived by add_volumetric_elongation, no store holds it
ELONGATION_VOLUMETRIC = "elongation_volumetric"
# What the derivation reads, loaded for it whether or not the study keeps them
VOLUMETRIC_ELONGATION_SOURCES = (
    "beta_tor_norm",
    "energy_mhd_MJ",
    "minor_radius",
    "geometric_axis_r",
    "b0",
    "ip_MA",
    "fresh_equilibrium",
)

REQUIRED_SIGNALS = {
    "profile_transfer": REQUIRED_SIGNALS_PROFILE_TRANSFER,
    "power_balance_transfer": REQUIRED_SIGNALS_POWER_BALANCE,
    "transport_transfer": REQUIRED_SIGNALS_TRANSPORT_TRANSFER,
}

# Per-shot variables add_hazard writes, on (shot,)
HAZARD_VARS = ("hazard", "ip_MA_p95", "energy_mhd_MJ_p95")

# A time step within this of UNIFORM_TIMEBASE_DT is the 1 kHz step, the slack absorbs float32 round-off
TIMEBASE_STEP_TOLERANCE_S = 1e-5

# The row dim of stack_0d_timeslices, one timeslice of one shot per row
TIMESLICE_DIM = "timeslice"


def concat_with_nan_padding(
    datasets: list[xr.Dataset],
    concat_dim: str,
    pad_dim: str = TIME_DIM,
) -> xr.Dataset:
    """Concatenate datasets while padding shorter `pad_dim` with NaNs.

    pad_dim gets an ordinal index when it has none,
    so the outer join of the concat pads the shorter datasets.
    """
    prepared_datasets = []
    for dataset in datasets:
        if pad_dim in dataset.dims and pad_dim not in dataset.coords:
            ds = dataset.assign_coords({pad_dim: np.arange(dataset.sizes[pad_dim])})
        else:
            ds = dataset
        prepared_datasets.append(ds)

    ds_padded = xr.concat(
        prepared_datasets,
        dim=concat_dim,
        join="outer",
        coords="different",
        compat="equals",
        fill_value=np.nan,
    )

    return ds_padded


def check_uniform_timebase(ds: xr.Dataset) -> None:
    """Raise unless every shot is one contiguous run of 1 kHz samples followed by NaN padding.

    The stores hold one contiguous segment per shot,
    which the simple-Euler steppers rely on (a step of dt >~ tau_e is unstable),
    so a gap or an off-grid sample is a broken store, not something to repair here.
    """
    time2d = ds[TIME_COORD].transpose(EPISODE_DIM, TIME_DIM).values
    shots = ds[EPISODE_DIM].values
    mask_finite = np.isfinite(time2d)
    # A finite time after a NaN one means the padding is not trailing
    mask_resumes = ~mask_finite[:, :-1] & mask_finite[:, 1:]
    shots_with_gaps = shots[mask_resumes.any(axis=1)]
    if shots_with_gaps.size:
        raise ValueError(
            f"Shots {shots_with_gaps.tolist()} have NaN times inside the shot, the store is not one contiguous segment per shot"
        )
    dt = np.diff(time2d, axis=1)
    mask_both_finite = mask_finite[:, :-1] & mask_finite[:, 1:]
    mask_off_grid = mask_both_finite & (np.abs(dt - UNIFORM_TIMEBASE_DT) > TIMEBASE_STEP_TOLERANCE_S)
    shots_off_grid = shots[mask_off_grid.any(axis=1)]
    if shots_off_grid.size:
        raise ValueError(f"Shots {shots_off_grid.tolist()} have time steps other than the {UNIFORM_TIMEBASE_DT} s step")


def to_rho_grid(ds: xr.Dataset) -> xr.Dataset:
    """Profiles interpolated onto the shared RHO_GRID, with the t_e / n_e shape variables.

    The store's fit grid covers RHO_GRID on every device, so nothing extrapolates.
    Attrs are stripped: they become static jit metadata in the xarray pytree registration,
    and array-valued ones break the treedef equality check.
    """
    ds_rho = ds.interp({RADIAL_DIM: RHO_GRID})
    for shape_var, profile_var in zip(PROFILE_SHAPE_VARS, PROFILE_BASE_SIGNALS, strict=True):
        ds_rho[shape_var] = ds_rho[profile_var] / ds_rho[profile_var].integrate(RADIAL_DIM)
    return ds_rho.drop_attrs()


def keep_fresh_timeslices(ds: xr.Dataset) -> xr.Dataset:
    """Each shot's fresh profile timeslices, moved to the front of the time axis in time order, and drop the shots without one.

    The time axis is cut to the most fresh slices any shot holds and the rest is NaN,
    so the forward-filled slices (about 98 percent of a DIII-D shot) take no memory.
    time_idx counts the fresh slices of a shot, the time coordinate keeps each slice's time.
    Only the time-dependent variables are reordered:
    a whole-dataset operation would broadcast the per-shot variables (hazard) against time.
    """
    names_per_shot = [name for name in ds.data_vars if TIME_DIM not in ds[name].dims]
    mask_fresh = (ds["fresh_profile"] == 1).transpose(EPISODE_DIM, TIME_DIM).values
    n_fresh = mask_fresh.sum(axis=1)
    n_kept = int(n_fresh.max(initial=0))
    # A stable sort of the stale flags puts each shot's fresh slices first without reordering them
    fresh_first = np.argsort(~mask_fresh, axis=1, kind="stable")[:, :n_kept]
    indexer = xr.DataArray(fresh_first, dims=(EPISODE_DIM, TIME_DIM))
    mask_kept = xr.DataArray(np.arange(n_kept)[np.newaxis, :] < n_fresh[:, np.newaxis], dims=(EPISODE_DIM, TIME_DIM))
    ds_time_dep = ds.drop_vars([*names_per_shot, TIME_DIM], errors="ignore").isel({TIME_DIM: indexer}).where(mask_kept)
    # where leaves coordinates alone, the time coordinate of the slots past a shot's fresh slices must be NaN too
    if TIME_COORD in ds_time_dep.coords:
        ds_time_dep = ds_time_dep.assign_coords({TIME_COORD: ds_time_dep[TIME_COORD].where(mask_kept)})
    ds_time_dep = ds_time_dep.assign_coords({TIME_DIM: np.arange(n_kept)}).isel({EPISODE_DIM: n_fresh > 0})
    return ds_time_dep.merge(ds[names_per_shot], join="left")


def _profile_transfer(ds: xr.Dataset) -> xr.Dataset:
    """Fresh profile timeslices only, on RHO_GRID."""
    ds_fresh = keep_fresh_timeslices(ds)
    return to_rho_grid(ds_fresh)


def _power_balance(ds: xr.Dataset) -> xr.Dataset:
    """Scalar time series as stored, attrs stripped (see to_rho_grid)."""
    return ds.drop_attrs()


def _transport_transfer(ds: xr.Dataset) -> xr.Dataset:
    """Every timeslice on RHO_GRID, without the shape variables.

    No fresh-profile filter: the time-dependent rollouts need contiguous segments,
    so the forward-filled profile timeslices stay in as targets
    and fresh_profile rides along as data for masking downstream.
    Nothing in the transport study reads the shapes:
    the sciml-taue-shape profile submodule is restored with the shape basis its profile prereq case fitted on the profile view.
    """
    return to_rho_grid(ds).drop_vars(PROFILE_SHAPE_VARS)


STUDY_PREPS = {
    "profile_transfer": _profile_transfer,
    "power_balance_transfer": _power_balance,
    "transport_transfer": _transport_transfer,
}


def get_ds(
    source_ds: str,
    study_type: str,
) -> xr.Dataset:
    """Open a device store and prepare it for one study.

    Reads only the store signals the study needs (the power balance study never loads the profiles),
    converts to working units, adds the volumetric elongation where the study takes it,
    keeps the max_ds_size most recent shots
    (and in debug at most DEBUG_MAX_SOURCE_SHOTS of a source device, the target keeps every shot),
    checks every shot is one contiguous 1 kHz segment,
    adds the hazard metric on the full 0D series so every study holds out the same target shots,
    drops the shots without one, then runs the study's prep.

    Args:
        source_ds (str): Identifier for the source dataset.
        study_type (str): Type of study for which to prepare the dataset.

    Returns:
        xr.Dataset: The prepared dataset on (shot, time_idx[, rho_tor_norm])
    """
    if source_ds not in config.dataset_paths:
        raise ValueError(f"Unknown source dataset: {source_ds!r}. Available: {set(config.dataset_paths)}")
    if study_type not in STUDY_PREPS:
        raise ValueError(f"Unknown study type: {study_type}")
    ds_path = Path(config.dataset_paths[source_ds])
    required_signals = REQUIRED_SIGNALS[study_type]
    takes_volumetric_elongation = ELONGATION_VOLUMETRIC in required_signals
    loaded_signals = [name for name in required_signals if name != ELONGATION_VOLUMETRIC]
    if takes_volumetric_elongation:
        # A dict keeps the first of each name in order
        unique_signals = dict.fromkeys([*loaded_signals, *VOLUMETRIC_ELONGATION_SOURCES])
        loaded_signals = list(unique_signals)
    store_signals = store_signals_for(loaded_signals)

    with xr.open_dataset(ds_path) as ds_store:
        ds_selected = ds_store[store_signals].load()

    # Stores are IMAS names in SI, the study works in the suffixed working units
    ds_working = convert_to_working_units(ds_selected)
    if takes_volumetric_elongation:
        ds_working = add_volumetric_elongation(ds_working)
    ds = ds_working[required_signals]
    ds = ds.astype(jax.numpy.float64 if jax.config.jax_enable_x64 else jax.numpy.float32)

    if EPISODE_DIM not in ds.dims:
        raise ValueError(f"Expected dataset to have {EPISODE_DIM} dimension, but it was not found. Found dimensions: {ds.dims}")

    ds = ds.sortby(EPISODE_DIM, ascending=False)  # Most recent shots first
    n_shots_stored = ds.sizes[EPISODE_DIM]
    max_shots = config.max_ds_size
    if config.debug and source_ds != config.target_device:
        max_shots = DEBUG_MAX_SOURCE_SHOTS if max_shots is None else min(max_shots, DEBUG_MAX_SOURCE_SHOTS)
    if max_shots is not None and n_shots_stored > max_shots:
        logger.warning(f"Keeping the {max_shots} most recent of the {n_shots_stored} {source_ds} shots")
        ds = ds.isel({EPISODE_DIM: slice(0, max_shots)})

    check_uniform_timebase(ds)

    ds = add_hazard(ds)
    mask_hazard_valid = ds["hazard"].notnull().values
    if not mask_hazard_valid.all():
        shots_without_hazard = ds[EPISODE_DIM].values[~mask_hazard_valid]
        logger.warning(f"Dropping {shots_without_hazard.size} {source_ds} shots without a hazard metric: {shots_without_hazard.tolist()}")
        ds = ds.isel({EPISODE_DIM: mask_hazard_valid})

    ds = STUDY_PREPS[study_type](ds)

    # From a zarr store the time variable is a data variable, the dataloaders consume it as the time coordinate
    if TIME_COORD not in ds.coords:
        ds = ds.set_coords(TIME_COORD)

    return ds


def add_volumetric_elongation(ds: xr.Dataset) -> xr.Dataset:
    """Add elongation_volumetric = V / (2 pi^2 R_geo a^2), with V the plasma volume read back from the stored beta_tor_norm
    TODO(ZanderKeith): The stores should be updated to save VOL so this derivation is not needed

    The stores built beta_tor_norm from the volume, the plasma current, and the vacuum field of the reconstruction,
    and V is read back with the stored ip and b0, which are measured on every device.
    So V is the reconstruction volume times (Ip b0 of the reconstruction) / (ip b0 of the store), a ratio near 1.
    The value is computed at the fresh equilibrium steps and held forward between them, as the store holds the reconstruction signals:
    between two reconstructions the held beta_tor_norm sits beside a current measured at every step, and that ratio drifts.
    A fresh step whose value is not finite and positive holds the value before it.
    NaN before the first usable step of a shot and wherever the store holds no beta_tor_norm.
    """
    dims = (EPISODE_DIM, TIME_DIM)
    sources = {}
    for name in VOLUMETRIC_ELONGATION_SOURCES:
        source_ordered = ds[name].transpose(*dims)
        sources[name] = source_ordered.values.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        volume_m3 = plasma_parameters.volume_from_beta_tor_norm(
            sources["beta_tor_norm"], sources["energy_mhd_MJ"], sources["minor_radius"], sources["b0"], sources["ip_MA"]
        )
        elongation_step = plasma_parameters.volumetric_elongation(volume_m3, sources["geometric_axis_r"], sources["minor_radius"])

    mask_fresh = sources["fresh_equilibrium"] == 1
    mask_finite = np.isfinite(elongation_step)
    mask_usable = mask_fresh & mask_finite & (elongation_step > 0)
    n_unusable = int((mask_fresh & ~mask_usable).sum())
    if n_unusable:
        logger.warning(
            f"{n_unusable} of {int(mask_fresh.sum())} fresh equilibrium steps give no volumetric elongation and hold the one before"
        )

    # Index of the last usable step at or before each step, -1 where a shot has had none yet
    step_idx = np.arange(elongation_step.shape[1])
    usable_idx = np.where(mask_usable, step_idx, -1)
    last_usable_idx = np.maximum.accumulate(usable_idx, axis=1)
    gather_idx = np.clip(last_usable_idx, 0, None)
    elongation_held = np.take_along_axis(elongation_step, gather_idx, axis=1)
    mask_stored = np.isfinite(sources["beta_tor_norm"])
    mask_held = (last_usable_idx >= 0) & mask_stored
    elongation_volumetric = np.where(mask_held, elongation_held, np.nan)

    template = ds["beta_tor_norm"].transpose(*dims)
    ds_out = ds.copy()
    ds_out[ELONGATION_VOLUMETRIC] = xr.DataArray(elongation_volumetric, coords=template.coords, dims=dims)
    return ds_out


def add_hazard(ds: xr.Dataset) -> xr.Dataset:
    """Add the per-shot hazard metric, the p95 along the shot of (energy_mhd_MJ^2 + ip_MA^2)^0.5,
    each normalized by its dataset maximum, so shots with more stored energy and plasma current rank higher.
    NaNs are ignored.

    Also stores ip_MA and energy_mhd_MJ at the timeslice whose hazard is closest to the p95
    for plotting in parameter space.
    """
    max_energy_mhd = float(ds["energy_mhd_MJ"].max().values)
    max_ip = float(ds["ip_MA"].max().values)
    energy_mhd_scale = 1.0 / max_energy_mhd if max_energy_mhd != 0 else 1.0
    ip_scale = 1.0 / max_ip if max_ip != 0 else 1.0

    energy_mhd_normalized = energy_mhd_scale * ds["energy_mhd_MJ"]
    ip_normalized = ip_scale * ds["ip_MA"]
    hazard_timeseries = (energy_mhd_normalized**2 + ip_normalized**2) ** 0.5
    hazard_p95 = hazard_timeseries.quantile(0.95, dim=TIME_DIM, skipna=True).drop_vars("quantile")
    ds["hazard"] = hazard_p95

    # The timeslice closest to the p95, NaN hazards sit at +inf so a shot with any valid slice picks a valid one
    distance_to_p95 = abs(hazard_timeseries - hazard_p95).fillna(np.inf)
    idx_p95 = distance_to_p95.argmin(dim=TIME_DIM)
    mask_shot_valid = hazard_p95.notnull()
    ip_MA_p95 = ds["ip_MA"].isel({TIME_DIM: idx_p95}).reset_coords(drop=True)
    energy_mhd_MJ_p95 = ds["energy_mhd_MJ"].isel({TIME_DIM: idx_p95}).reset_coords(drop=True)
    ds["ip_MA_p95"] = ip_MA_p95.where(mask_shot_valid)
    ds["energy_mhd_MJ_p95"] = energy_mhd_MJ_p95.where(mask_shot_valid)

    return ds


def normalize_domain(ds: xr.Dataset, method: str = "raw", feature_space: str = "power_balance") -> xr.Dataset:
    """Apply a domain normalization method to a dataset holding every device, for data visualization only.

    Thin wrapper around transport_study.modules.normalization:
    the per-method math (physics features, per-device z-score, CORAL) is exactly the module implementation the models consume,
    fitted on ds and applied to it.
    The dataset is modified in place and returned.

    feature_space selects which model family's features the physics* methods run on,
    so each study visualizes what its own modules consume:
        - "power_balance": the 7 physics features of normalization.physics_feature_vec, fitted over the 7 physical inputs
        - "profile": the 10 dimensionless nn_inputs of the profile predictor
        - "transport": those 10 slots with the beta-derived ones from the measured energy_mhd_MJ, plus paux_norm
    The raw-variable methods ("zscore", "coral") are power-balance inputs by definition.

    Methods:
        - "raw": no normalization, variables stay in their working units
        - "physics": the module's dimensionless features.
          The power-balance space adds beta as a visualization-only extra, the other spaces carry their own beta slot.
        - "zscore": per-device zero mean and unit variance of each variable, `_z` suffix.
          energy_mhd_MJ is a visualization-only extra column.
        - "coral": CORAL alignment of every device's covariance to the target device's over the 7 input vars, `_coral` suffix
        - "physics-coral": the same CORAL alignment over the physics features of the feature space, `_pcoral` suffix
        - "physics-zscore": per-device z-score over the physics features of the feature space, `_pz` suffix
    """
    physics_names: tuple[str, ...]
    physics_source_vars: tuple[str, ...]
    physics_matrix_fn: Callable[[xr.Dataset], np.ndarray] | None
    if feature_space == "transport":
        # Function-level import: the transport predictor module pulls in TORAX,
        # and organize_data is imported by everything
        from transport_study.modules.transport_predictor.module import (
            TRANSPORT_NN_INPUT_NAMES,
            TRANSPORT_NN_INPUT_SOURCE_VARS,
            transport_nn_input_matrix,
        )

        physics_names, physics_source_vars, physics_matrix_fn = (
            TRANSPORT_NN_INPUT_NAMES,
            TRANSPORT_NN_INPUT_SOURCE_VARS,
            transport_nn_input_matrix,
        )
    elif feature_space == "profile":
        physics_names, physics_source_vars, physics_matrix_fn = NN_INPUT_NAMES, NN_INPUT_SOURCE_VARS, nn_input_matrix
    elif feature_space == "power_balance":
        physics_names, physics_source_vars, physics_matrix_fn = PHYSICS_FEATURE_NAMES, NORM_INPUT_VARS, None
    else:
        raise ValueError(f"Unknown feature space: {feature_space}")
    # Broadcast template carrying the full per-sample dims
    reference = ds[NORM_INPUT_VARS[0]]

    def _feature_matrix_for(variables: tuple[str, ...]) -> np.ndarray:
        missing = [var for var in variables if var not in ds]
        if missing:
            raise ValueError(f"Feature matrix needs {missing}, the dataset lacks them")
        return flat_columns(ds, variables)

    def _physics_matrix() -> np.ndarray:
        if physics_matrix_fn is not None:
            return physics_matrix_fn(ds)
        raw = jnp.asarray(_feature_matrix_for(NORM_INPUT_VARS))
        return np.asarray(jax.vmap(physics_feature_vec)(raw))

    def _write_features(matrix: np.ndarray, names: tuple[str, ...], suffix: str) -> None:
        for j, name in enumerate(names):
            ds[f"{name}{suffix}"] = (reference.dims, np.asarray(matrix[:, j], dtype=float).reshape(reference.shape))

    if method == "raw":
        return ds
    if method == "physics":
        physics_matrix = _physics_matrix()
        # Physics slots that are identity mappings of a raw input var already exist as raw vars
        identity_slots = set(physics_source_vars)
        for j, name in enumerate(physics_names):
            if name not in identity_slots:
                ds[name] = (reference.dims, np.asarray(physics_matrix[:, j], dtype=float).reshape(reference.shape))
        if feature_space == "power_balance":
            # beta needs the stored energy, the predicted state rather than a model input, so it is a visualization-only extra.
            # The same fraction the modules call beta, through the store's betan formula with volume_approx.
            volume_m3 = plasma_parameters.volume_approx(ds["geometric_axis_r"], ds["minor_radius"], ds["elongation"])
            beta_tor_norm = plasma_parameters.beta_tor_norm_from_energy_mhd_MJ(
                ds["energy_mhd_MJ"], volume_m3, ds["minor_radius"], ds["b0"], ds["ip_MA"]
            )
            ds["beta"] = plasma_parameters.beta_tor_from_beta_tor_norm(beta_tor_norm, ds["ip_MA"], ds["minor_radius"], ds["b0"])
        return ds

    # Stat-bearing methods key per-device statistics on an integer index built locally from the ds_source coordinate.
    # The modules use the global config.ds_source_to_idx, any consistent indexing gives the same stats.
    registry = {str(device): idx for idx, device in enumerate(dict.fromkeys(np.atleast_1d(ds.coords["ds_source"].values)))}
    source_idx_da = xr.apply_ufunc(np.vectorize(lambda d: registry[str(d)]), ds.coords["ds_source"])
    source_idx = np.asarray(source_idx_da.broadcast_like(reference).values).ravel().astype(int)

    if method == "zscore":
        zscore_vars = (*NORM_INPUT_VARS, "energy_mhd_MJ")
        zscore_inputs = _feature_matrix_for(zscore_vars)
        means, stds = fit_z_score_stats(zscore_inputs, source_idx, len(registry))
        zscore_matrix = apply_z_score(jnp.asarray(zscore_inputs), source_idx, means, stds)
        _write_features(np.asarray(zscore_matrix), zscore_vars, "_z")
        return ds
    if method == "physics-zscore":
        physics_matrix = _physics_matrix()
        means, stds = fit_z_score_stats(physics_matrix, source_idx, len(registry))
        zscore_matrix = apply_z_score(jnp.asarray(physics_matrix), source_idx, means, stds)
        _write_features(np.asarray(zscore_matrix), physics_names, "_pz")
        return ds
    if method not in ("coral", "physics-coral"):
        raise ValueError(f"Unknown normalization method: {method}")

    # Every device aligns to the target device's covariance, all keep the identity transform without the target.
    # Source devices below MIN_CORAL_SHOTS keep the identity transform, so their features pass through raw.
    # Rows with any NaN feature come out all-NaN (the joint transform needs complete rows).
    coral_names: tuple[str, ...]
    if method == "coral":
        coral_names, coral_suffix, coral_inputs = NORM_INPUT_VARS, "_coral", _feature_matrix_for(NORM_INPUT_VARS)
    else:
        coral_names, coral_suffix, coral_inputs = physics_names, "_pcoral", _physics_matrix()
    stats = None
    if config.target_device in registry:
        shot_idx = np.asarray(ds.coords["shot"].broadcast_like(reference).values).ravel()
        stats = fit_coral_stats(coral_inputs, source_idx, len(registry), shot_idx, registry[config.target_device])
    means, transforms = identity_coral_stats(len(registry), len(coral_names)) if stats is None else stats
    batched_apply = jax.vmap(apply_coral, in_axes=(0, 0, None, None))
    coral_matrix = batched_apply(jnp.asarray(coral_inputs), jnp.asarray(source_idx), means, transforms)
    _write_features(np.asarray(coral_matrix), coral_names, coral_suffix)
    return ds


def _source_split_parts(training_data: TrainingData, study_type: str) -> tuple[list[xr.Dataset], list[xr.Dataset]]:
    """Each source device split into training and validation shots by a deterministic hazard sort.

    The TRAIN_VAL_SPLIT highest-hazard shots of every source are its validation set.
    Returns (train_parts, val_parts), one dataset per source in training_data.sources order.
    """
    train_parts, val_parts = [], []
    for source in training_data.sources:
        ds = get_ds(source, study_type)
        # popsim requires a seed, the hazard sort makes the split deterministic and leaves it unused
        train_src, val_src = split_dataset_by_fracs(
            ds,
            fracs=TRAIN_VAL_SPLIT,
            dim=EPISODE_DIM,
            seed=0,
            sortby="hazard",
        )
        src_idx = config.ds_source_to_idx[source]
        train_src["ds_source_idx"] = (
            EPISODE_DIM,
            np.full(train_src.sizes[EPISODE_DIM], src_idx),
        )
        val_src["ds_source_idx"] = (
            EPISODE_DIM,
            np.full(val_src.sizes[EPISODE_DIM], src_idx),
        )
        train_parts.append(train_src.assign_coords(ds_source=source))
        val_parts.append(val_src.assign_coords(ds_source=source))
    if not train_parts:
        raise ValueError("training_data.sources is empty - cannot build train/val datasets")
    return train_parts, val_parts


def merge_parts(parts: list[xr.Dataset]) -> xr.Dataset:
    """Training parts in one dataset along the shot dim, the shorter shots NaN-padded to the longest.

    Only for parts that are small on the time axis (the validation sets, the 0D and the compacted profile views):
    the time-dependent training parts go through trb_utils.segmented_train_dataloader instead.
    """
    return parts[0] if len(parts) == 1 else concat_with_nan_padding(parts, concat_dim=EPISODE_DIM)


def stack_0d_timeslices(parts: list[xr.Dataset]) -> xr.Dataset:
    """The 0D variables of every real timeslice of the parts, one row each along TIMESLICE_DIM.

    The normalizer fit set of the time-dependent cases (see trb_utils.normalizer_fit_dataset).
    The normalizers read 0D signals alone,
    and merged on one time axis every shot would be NaN-padded to the longest shot of any part.
    A padding row holds no value, so dropping it leaves every fitted statistic unchanged.
    Each row keeps its shot as a coordinate, and the per-shot variables are broadcast to every row.
    """
    part_rows = []
    for part in parts:
        part_0d = part.drop_dims(RADIAL_DIM, errors="ignore")
        part_stacked = part_0d.stack({TIMESLICE_DIM: (EPISODE_DIM, TIME_DIM)}).reset_index(TIMESLICE_DIM)
        mask_real_timeslice = np.isfinite(part_stacked[TIME_COORD].values)
        part_rows.append(part_stacked.isel({TIMESLICE_DIM: mask_real_timeslice}))
    return xr.concat(part_rows, dim=TIMESLICE_DIM, data_vars="all", coords="different", compat="equals", join="outer")


def get_train_val_datasets(
    training_data: TrainingData,
    study_type: str = "profile_transfer",
) -> tuple[list[xr.Dataset], xr.Dataset]:
    """The historic training parts and the merged historic validation set (see _source_split_parts).

    There is no test set here because the true test set is the
    high-hazard target device shots, handled separately.
    That means all historic source data can be used for training and validation.
    The training data stays one part per source device,
    so no source is NaN-padded to the time axis of another (see merge_parts).
    """
    train_parts, val_parts = _source_split_parts(training_data, study_type)
    val_ds = merge_parts(val_parts)
    logger.debug("Historic training shots: {}", sum(part.sizes[EPISODE_DIM] for part in train_parts))
    logger.debug("Historic validation shots: {}", val_ds.sizes[EPISODE_DIM])
    return train_parts, val_ds


def get_loaded_shot_count(source_ds: str, study_type: str = "profile_transfer") -> int:
    """Episode count get_ds actually yields for this device.

    This is the shot count the training set really sees, after max_ds_size
    truncation and study-type filtering (e.g. dropping shots without fresh
    profiles), unlike the raw on-disk shot count. Requires loading the dataset
    from disk, so it is not free, but it is only needed once per device when
    building a train config.
    """
    ds = get_ds(source_ds, study_type)
    return int(ds.sizes[EPISODE_DIM])


def _split_target_shots(target_split: TargetSplit, study_type: str):
    """Load the target device and split it into training shots and the held-out test set.

    The split is decided on the power balance view of the target device (see orchestration/target_shots.py),
    then the study's own view is indexed by those shot numbers,
    so every study trains and tests on the same target shots.
    Returns (target_train_parts, test_ds).
    target_train_parts is empty without target training shots,
    since a zero-shot part would still carry the target's full time axis.
    """
    target = config.target_device
    if target is None:
        raise ValueError("config.target_device must be set before transfer learning")

    ds_target = get_ds(target, study_type=study_type)
    ds_power_balance = ds_target if study_type == "power_balance_transfer" else get_ds(target, study_type="power_balance_transfer")
    train_shots, test_shots = target_shot_split(ds_power_balance, target_split)
    split_shots = {*train_shots.tolist(), *test_shots.tolist()}
    missing = sorted(split_shots - set(ds_target[EPISODE_DIM].values.tolist()))
    if missing:
        raise ValueError(f"The {study_type} prep dropped target shots {missing} that the target split uses")

    ds_target["ds_source_idx"] = (
        EPISODE_DIM,
        np.full(ds_target.sizes[EPISODE_DIM], config.ds_source_to_idx[target]),
    )
    ds_target = ds_target.assign_coords(ds_source=target)
    train_ds_target = ds_target.sel({EPISODE_DIM: train_shots})
    test_ds = ds_target.sel({EPISODE_DIM: test_shots})
    assert not (set(train_shots.tolist()) & set(test_shots.tolist())), "Target train and test shot pools overlap - data leakage"
    target_train_parts = [train_ds_target] if train_shots.size else []

    return target_train_parts, test_ds


def device_training_pool_shots(device: str) -> np.ndarray:
    """Shot numbers of the training pool of one device under the loaded config.

    Target device: every shot outside the held-out test set, whatever number and order of them a case trains on.
    Source device: the training shots of the hazard split (_source_split_parts), without its validation shots.
    Both are decided on the power balance view.
    The target split is the same in every study view.
    The profile view drops the shots without a fresh profile timeslice before it splits a source,
    so its training shots of a source can differ from these at the split boundary.
    """
    if device != config.target_device:
        training_data = TrainingData(sources=[device])
        train_parts, _ = _source_split_parts(training_data, "power_balance_transfer")
        return train_parts[0][EPISODE_DIM].values
    ds_power_balance = get_ds(device, study_type="power_balance_transfer")
    shots = ds_power_balance[EPISODE_DIM].values
    target_split = configured_target_split(num_target_shots=0)
    mask_test = held_out_shot_mask(shots, ds_power_balance["hazard"].values, target_split)
    return shots[~mask_test]


def get_train_test_datasets(
    training_data: "TrainingData",
    domain_adaptation: str | None,
    target_split: TargetSplit,
    study_type: str = "profile_transfer",
) -> tuple[list[xr.Dataset], xr.Dataset]:
    """The training parts and the test set of a target learning case.

    If domain adaptation is 'weighted' or 'addition', the training parts are the historic data
    (each source's training then validation shots) followed by the target device's training shots
    (the two methods share them, 'weighted' additionally gets per-device loss weights injected in make_train_config).
    If domain adaptation is 'transfer' or training_data.exnihilo is True, the target training shots are the only part,
    and no source device is loaded.
    target_split picks the target shots included in training and the held-out test set (see orchestration/target_shots.py).

    The test set is always the same set of target device shots.
    There is no validation set here since hyperparameters are not tuned on transfer learning data.
    We treat the test set as a validation set for checkpoint selection, which is slightly optimistic
    but consistent across all models so comparisons are fair.
    """
    target_train_parts, test_ds = _split_target_shots(target_split, study_type)
    if domain_adaptation == "transfer" or training_data.exnihilo:
        train_parts = target_train_parts
    else:
        source_train_parts, source_val_parts = _source_split_parts(training_data, study_type)
        train_parts = [*source_train_parts, *source_val_parts, *target_train_parts]

    logger.debug("Training shots: {}", sum(part.sizes[EPISODE_DIM] for part in train_parts))
    logger.debug("Test shots: {}", test_ds.sizes[EPISODE_DIM])
    return train_parts, test_ds


def get_transfer_pretrain_datasets(
    training_data: "TrainingData",
    target_split: TargetSplit,
    study_type: str = "profile_transfer",
):
    """Datasets for a transfer_pretrain case (the pretrain half of a stat-normalized transfer).

    The case trains on ALL historic data
    (train and val splits together, the source val split is not needed because
    checkpoint selection uses the target test set, like every other domain-adaptation case)
    The timeslices of the historic and the transfer case's target training shots
    exist only to fit the normalization statistics,
    which the transfer case then inherits through the checkpoint restore.

    Returns (train_parts_hist, normalizer_fit_ds, test_ds),
    the historic training parts (each source's training then validation shots),
    and their 0D timeslices with the target's (see stack_0d_timeslices)
    """
    target_train_parts, test_ds = _split_target_shots(target_split, study_type)

    source_train_parts, source_val_parts = _source_split_parts(training_data, study_type)
    train_parts_hist = [*source_train_parts, *source_val_parts]
    normalizer_fit_ds = stack_0d_timeslices([*train_parts_hist, *target_train_parts])

    logger.debug("Transfer pretrain historic shots: {}", sum(part.sizes[EPISODE_DIM] for part in train_parts_hist))
    logger.debug("Transfer pretrain normalizer-fit timeslices: {}", normalizer_fit_ds.sizes[TIMESLICE_DIM])
    logger.debug("Transfer pretrain test shots: {}", test_ds.sizes[EPISODE_DIM])

    return train_parts_hist, normalizer_fit_ds, test_ds
