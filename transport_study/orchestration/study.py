from __future__ import annotations

import fnmatch
import functools
import hashlib
import json
import math
import multiprocessing
import os
import shutil
import time
import tomllib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, ClassVar

import wandb
import xarray as xr
import yaml
from loguru import logger
from popsim.ml import DataLoader, TrainConfig, Trainer
from popsim.ml.checkpointing import checkpoint_step_path, saved_checkpoint_steps
from popsim.ml.launch import (
    build_train_run,
    get_data_train_run_builder_class,
    get_train_run_builder_class,
    launch_agent,
    launch_train,
)
from popsim.ml.train_config import load_dict
from popsim.utils import steps_advance_time
from pydantic import Field, field_serializer, field_validator, model_validator

from transport_study import EPISODE_DIM, PACKAGE_ROOT, TIME_DIM
from transport_study.config import (
    DEBUG_NUM_SEEDS,
    ROLE_TABLES,
    CaseAxis,
    FieldRole,
    Identity,
    Orchestration,
    StudyConfig,
    config,
    env_dataset_paths,
    load_config,
    slurm_mem_MB,
    source_devices,
)
from transport_study.modules.model_types import (
    WIDTH_FIT_KEY,
    DeclaresModelTypes,
    config_with_width_fit,
    sized_width_updates,
)
from transport_study.modules.normalization import (
    EMBEDDING_FEATURE_SET,
    FEATURE_SETS,
    FITTED_STAT_STAGES,
    GLOBAL_STAT_STAGES,
    STAT_STAGES,
)
from transport_study.modules.trb_utils import (
    ADAMW_DEFAULTS,
    CHECKPOINT_FORMAT,
    SEGMENT_LENGTH_TRAIN,
    chi_sigma_floors,
    residual_scales,
    resolve_case_datasets,
    training_chi_sigma_floors,
    training_counts,
)
from transport_study.orchestration.config_lock import (
    CONFIG_LOCK_FILENAME,
    ConfigLock,
    code_commits,
    new_stamp,
    read_config_lock,
    write_config_lock,
    write_toml_atomic,
)
from transport_study.orchestration.lineage import StudyArchive
from transport_study.orchestration.organize_data import (
    TrainingData,
    device_training_pool_shots,
    parse_training_data,
)
from transport_study.orchestration.seed_results import (
    BEST_SEED_ATTR,
    SEED_BEST_EPOCH_ATTR,
    SEED_DIM,
    SEED_HISTORY_FILE,
    SeedHistoryLogger,
    aggregate_seed_results,
    seed_result,
    seed_statistics,
    seeds_merged,
    tested_seed_result,
)
from transport_study.orchestration.slurm_utils import (
    RELAUNCH_GRACE_S,
    LaunchSlots,
    SubmittedJob,
    TrainingDevices,
    cancel_job,
    count_running_jobs,
    cpu_partitions,
    get_pending_job_pending_s,
    get_running_job_elapsed_s,
    get_running_job_names,
    held_job_names,
    launch_agent_parallel,
    launch_collect_results_job,
    launch_train_parallel,
    partition_exists,
)
from transport_study.orchestration.target_shots import (
    BASE_TARGET_SHOT_ORDER,
    EVERY_ORDER_COORD,
    TARGET_SHOT_ORDERS,
    TargetSplit,
)
from transport_study.orchestration.wandb_utils import (
    SWEEP_STAMP_KEY,
    WANDB_READ_ERRORS,
    SweepHistoryPendingError,
    SweepReadError,
    get_best_train_config,
    get_sweep_id,
    get_sweep_trials,
    has_live_agent_run,
    is_trained_to_completion,
    run_clean_sweeps,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np

# Target-shot count for hyperparameter tuning cases. When domain adaptation is
# None no target data is used during training, and during domain adaptation no
# hyperparameter tuning is done, so 0 is the canonical value
HYPERPARAM_TARGET_SHOTS = 0

# The domain adaptation methods of the case grid, None trains and tests on the same devices (a TOML spells it "none").
# A case can also be transfer_pretrain, which no grid lists (see Study.Case.transfer_pretrain_case)
DOMAIN_ADAPTATION_METHODS = (None, "weighted", "addition", "transfer")

# The architecture sizes of the model_size case axis (see model_size_updates).
# BASE_MODEL_SIZE is the size every hyperparam case tunes at, and the only one without a token in str(case)
BASE_MODEL_SIZE = "default"
# Independent target values per trainable parameter at the default size (see model_size_updates),
# the ratio of the compute-optimal language models (Hoffmann et al. 2022), past which more parameters stop paying off.
# Each study counts the target values of the most data one of its cases trains on, with DIII-D as the target (orchestration/model_sizing.py):
# one independent sample per energy confinement time of each device,
# over every shot of the three source devices and the DIII-D training pool.
# The counts are constants, so a study on other devices, or a debug run on fewer shots, trains the same architectures
TARGET_VALUES_PER_PARAMETER = 20
# Trainable parameters of each size as a multiple of the default count.
# max is one parameter per 4 independent target values, a loose upper bound, and smallest is 1/40 of the default count,
# or the count at the width floors of the class where that is larger (DeclaresModelTypes.WIDTH_FLOORS)
PARAMETER_COUNT_MULTIPLES = {"max": 5.0, "double": 2.0, "default": 1.0, "half": 0.5, "quarter": 0.25, "eighth": 0.125, "smallest": 0.025}
MODEL_SIZES = tuple(PARAMETER_COUNT_MULTIPLES)

# Abort the run once a single seed of a case has been launched this many times without a result file,
# guards against deterministically failing jobs being resubmitted forever
MAX_TRAIN_ATTEMPTS = 3

# A case SLURM refused this many times in a row launches after every other case.
# A refusal closes the partition for the pass, so a case whose request is always refused would keep the others off it
MAX_REFUSALS_IN_FRONT = 3

# A sweep is done once the trial target is met AND this fraction of it trained to completion,
# since the tuned config is picked from those runs only (see wandb_utils.is_trained_to_completion)
# Hyperband (eta 2) lets only a few percent of trials run to completion, so demanding much more than that forces extra trials far past the count target
MIN_FINISHED_FRACTION = 0.05

# How long the orchestration loop sleeps between passes over the unfinished cases
ORCHESTRATION_POLL_INTERVAL_S = 20

# The order a pass places the device kinds in: the GPU-only cases first, then the CPU-only ones, which never take a GPU,
# then the CPU-capable ones, which take the GPUs and CPU slots the others leave
DEVICE_LAUNCH_ORDER = (TrainingDevices.GPU_ONLY, TrainingDevices.CPU_ONLY, TrainingDevices.CPU_CAPABLE)

# The training shuffle of every config before launch_train seeds it, the one sweep trials train with
BASE_SHUFFLE_SEED = 0

# Processes reading the result files of collect_results (map_result_files).
# A cold result read over NFS takes about 3 s and is I/O bound, 16 processes cut it about 14x (2026-10-13 benchmark).
# Threads cannot: netCDF4 is not thread-safe (it segfaults), and h5netcdf serializes its reads under one lock
COLLECT_PROCESSES = 16
# collect_results logs its progress every this many cases
COLLECT_PROGRESS_EVERY = 20
# How often the orchestrator checks on the collection job
COLLECT_POLL_INTERVAL_S = 30

# What the base collect_results reads of a result file, never the predicted and target profiles that make up most of it
SUMMARY_RESULT_VARS = ["error_abs_shot", "error_rel_shot", "error_abs_ts", "error_rel_ts", "error_diverged_ts", "time"]

# Measured batches per epoch of each loader config, kept between runs in the study's working dir.
# A fresh config lock starts it over (see Study.batches_per_epoch)
BATCHES_PER_EPOCH_FILENAME = "batches_per_epoch.toml"

# Where reset_study sets the old working dir aside while the fresh study checks its lineage
PREVIOUS_WORKING_DIR_SUFFIX = ".previous"

# A training job is considered stuck once it has run at least this long with no progress (e.g. OpenBLAS or XLA compile-pool deadlocks)
WATCHDOG_MIN_AGE_S = 80 * 60

# A running job writes its train log every epoch (popsim's Epochs bar) and checkpoints at the validation cadence.
# A job that wrote neither for this long counts as stalled.
WATCHDOG_STALL_S = 60 * 60

# wandb heartbeats every ~30s during a live run, so 10 min of silence on a "running" run is already well past any legitimate gap
AGENT_HEARTBEAT_STALL_S = 10 * 60

# A job parked PENDING on a busy spillover or CPU fallback partition can sit in the queue indefinitely.
# After this long, cancel it so the orchestration loop re-queues it (the next pass's LaunchSlots re-decide placement).
# Jobs pending on a primary partition keep their queue position,
# except the jobs of a case that can also train on CPU pending for a GPU
WATCHDOG_PENDING_S = 30 * 60

# A CPU job runs its epochs several times slower, so one validation interval can outlast the GPU stall threshold.
# The stuck-job watchdog scales both of its thresholds by this for jobs on the CPU partitions.
CPU_WATCHDOG_SCALE = 4


# The metric item every study computes, the per-stage statistics its figures, tables, and case reports go with (orchestration.case_metrics)
STAGE_ITEM = "stage"
# The same statistics over each subset of the scored shots (orchestration.shot_subsets)
SUBSETS_ITEM = "subsets"
# The scores of rollouts restarted at measured timeslices against their lead time (orchestration.lead_time), of the time-dependent studies
LEAD_TIME_ITEM = "lead_time"


def orchestrator_job_name(study_name: str) -> str:
    """The SLURM job name of a study's orchestrator wrapper (studies/*/*.sh), reset_study refuses while it is queued or running."""
    return f"{study_name}_orchestrator"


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


def recorded_batches_per_epoch(working_dir: Path) -> dict[str, dict]:
    """The batches per epoch a study recorded in its working dir, by loader config hash (see Study.batches_per_epoch)."""
    path = working_dir / BATCHES_PER_EPOCH_FILENAME
    if not path.exists():
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f)


def model_type_field_choices(model_types: tuple[str, ...]) -> dict[str, tuple]:
    """The FIELD_CHOICES entries of the config fields that name a study's model types."""
    return {
        "model_types": model_types,
        "gpu_only_model_types": model_types,
        "cpu_only_model_types": model_types,
        "train_mem_by_model_type": model_types,
    }


def model_size_updates(
    model_size: str,
    model_class: type[DeclaresModelTypes],
    model_init_config: dict,
    default_parameter_count: float,
) -> dict[str, int]:
    """Widths of a model size, for the model type model_init_config names

    The default size takes the widths of model_init_config fitted to default_parameter_count,
    at its depth and its other entries (sized_width_updates).
    Every other size is that default architecture fitted to PARAMETER_COUNT_MULTIPLES x default_parameter_count.
    The sizes are taken in order from the default to model_size,
    and a width of a smaller size is held at or below that of the next larger size.
    So a smaller size has no wider layer than a larger one, and it trains fewer parameters:
    a size whose widths equal those of its neighbor toward the default raises,
    as when the budgets of both are below the count at the width floors of the class.
    A model type whose class declares no width (it builds no network from its config) has an empty dict at every size.

    default_parameter_count: trainable parameters the default size aims at
    """
    if model_size not in MODEL_SIZES:
        raise ValueError(f"Unknown model size {model_size!r}, must be one of {MODEL_SIZES}")
    model_type = model_init_config["model_type"]
    default_widths = sized_width_updates(model_class, model_type, model_init_config, default_parameter_count)
    default_size_config = {**model_init_config, **default_widths}
    size_multiple = PARAMETER_COUNT_MULTIPLES[model_size]
    default_multiple = PARAMETER_COUNT_MULTIPLES[BASE_MODEL_SIZE]
    size_shrinks = size_multiple < default_multiple
    # The sizes from the one next to the default out to model_size, none for the default itself
    if size_shrinks:
        chain_sizes = [size for size, multiple in PARAMETER_COUNT_MULTIPLES.items() if size_multiple <= multiple < default_multiple]
    else:
        chain_sizes = [size for size, multiple in PARAMETER_COUNT_MULTIPLES.items() if default_multiple < multiple <= size_multiple]
    chain_sizes.sort(key=PARAMETER_COUNT_MULTIPLES.__getitem__, reverse=size_shrinks)
    neighbor_size = BASE_MODEL_SIZE
    neighbor_widths = default_widths
    for chain_size in chain_sizes:
        parameter_count_target = PARAMETER_COUNT_MULTIPLES[chain_size] * default_parameter_count
        fitted_widths = sized_width_updates(model_class, model_type, default_size_config, parameter_count_target)
        if size_shrinks:
            chain_widths = {name: min(width, neighbor_widths[name]) for name, width in fitted_widths.items()}
        else:
            chain_widths = {name: max(width, neighbor_widths[name]) for name, width in fitted_widths.items()}
        if chain_widths and chain_widths == neighbor_widths:
            raise ValueError(
                f"The model sizes '{chain_size}' and '{neighbor_size}' of {model_type} are one architecture, {chain_widths}: "
                f"the widths of {default_size_config} cannot be scaled to "
                f"{PARAMETER_COUNT_MULTIPLES[chain_size]} x {default_parameter_count:.0f} parameters"
            )
        neighbor_size = chain_size
        neighbor_widths = chain_widths
    return neighbor_widths


@contextmanager
def _cpu_only_jax_environment():
    """JAX_PLATFORMS=cpu for the processes spawned inside, which copy this process's environment.

    The result readers need JAX for a few array operations alone (real_timeslice_mask),
    and a GPU client per reader would preallocate the device over again.
    """
    previous = os.environ.get("JAX_PLATFORMS")
    os.environ["JAX_PLATFORMS"] = "cpu"
    try:
        yield
    finally:
        if previous is None:
            del os.environ["JAX_PLATFORMS"]
        else:
            os.environ["JAX_PLATFORMS"] = previous


def map_result_files[CaseRead](read_case: Callable[[Path], CaseRead], result_paths: list[Path]) -> list[CaseRead]:
    """read_case of every result file, in order, on up to COLLECT_PROCESSES processes.

    read_case must be a module-level function of the result path alone, so a fresh process can import it.
    The processes are spawned, never forked, since forking a process that imported JAX can deadlock,
    and on the CPU, since importing study.py initializes JAX.
    A single file is read in this process.
    Logs a progress line every COLLECT_PROGRESS_EVERY cases.
    """
    n_processes = min(COLLECT_PROCESSES, len(result_paths))
    if n_processes <= 1:
        return [read_case(result_path) for result_path in result_paths]
    spawn_context = multiprocessing.get_context("spawn")
    case_reads = []
    with _cpu_only_jax_environment(), ProcessPoolExecutor(n_processes, mp_context=spawn_context) as pool:
        for n_read, case_read in enumerate(pool.map(read_case, result_paths), start=1):
            case_reads.append(case_read)
            if n_read % COLLECT_PROGRESS_EVERY == 0 or n_read == len(result_paths):
                logger.info(f"Collected {n_read} of {len(result_paths)} case results")
    return case_reads


def summarize_result_file(result_path: Path) -> xr.Dataset:
    """The scalar error statistics of one case result file (Study._summarize_case_errors), a map_result_files reader."""
    with xr.open_dataset(result_path) as ds_result:
        ds = ds_result[SUMMARY_RESULT_VARS].load()
    return Study._summarize_case_errors(ds)


def write_netcdf_atomic(ds: xr.Dataset, path: Path | str) -> None:
    """Write ds to path through a temporary file, so a partial file is never visible at path.

    Result and metric files mark work as done by existing, and other processes poll for them.
    Every numeric array is compressed without loss, which takes a case result to about a quarter of its size.
    A higher level saves a few percent more and takes longer.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    encoding = {name: {"zlib": True, "complevel": 1} for name, da in ds.variables.items() if da.ndim > 0 and da.dtype.kind in "fiub"}
    ds.to_netcdf(tmp_path, encoding=encoding)
    tmp_path.replace(path)


def _remove_path(path: Path) -> None:
    """Delete a checkpoint, a dir or a file depending on its format."""
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def _copy_path_atomic(source_path: Path, path: Path) -> None:
    """Copy a checkpoint (a dir or a file) to path through a temporary name, so a partial copy is never visible at path.

    The merge skips a checkpoint copy once path exists, a copy cut short must not pass for done.
    """
    tmp_path = path.with_name(path.name + ".tmp")
    if tmp_path.exists():
        _remove_path(tmp_path)
    if source_path.is_dir():
        shutil.copytree(source_path, tmp_path)
    else:
        shutil.copy2(source_path, tmp_path)
    tmp_path.rename(path)


def _metric_item_file(case_result_dir: Path, item_name: str) -> Path:
    """Cache file of one metric item below the result dir of a case"""
    return case_result_dir / "metrics" / f"{item_name}.nc"


def _seed_checkpoint_dir(model_dir: Path | str, seed: int) -> Path:
    """Where seed s of the case whose checkpoint dir is model_dir trains and keeps its best checkpoint."""
    return Path(model_dir) / f"seed_{seed}"


def _load_study_config(study_config: CaseGridConfig) -> None:
    """Load study_config as the global config, which a process loads once.

    A process that already loaded an equal config passes, a different one raises.
    """
    if not config.initialized:
        load_config(study_config)
    elif study_config != config.get_instance():
        raise RuntimeError(
            f"Study {study_config.study_name} got a different config than the one this process already loaded (study {config.study_name}), "
            "the global config is loaded once per process"
        )


def _open_run(study_config: CaseGridConfig, run_name: str, enable_parallelism: bool) -> None:
    """Open a run of an entry point of a study: its log file, the global config, and the partition checks.

    The caller cleans, trains, and computes nothing before the partitions are checked.
    """
    # One log file per run, the processes that only build a Study (analysis jobs) log to SLURM alone
    run_log_dir = Path(study_config.working_dir_base) / study_config.study_name / "logs"
    run_log_dir.mkdir(parents=True, exist_ok=True)
    run_log_path = run_log_dir / f"{os.getpid()}_{run_name}.log"
    logger.add(run_log_path)
    # The partition checks read the global config
    _load_study_config(study_config)
    if not enable_parallelism:
        return
    if not config.partition:
        raise ValueError("enable_parallelism is True but no SLURM partition is specified in the config")
    missing_cpu_partitions = [partition for partition in cpu_partitions() if not partition_exists(partition)]
    if missing_cpu_partitions:
        raise ValueError(f"CPU partitions {missing_cpu_partitions} are unknown to scontrol")


def _queued_study_job_names(study_config: CaseGridConfig) -> list[str]:
    """Names of the queued or running jobs of a study, its orchestrator wrapper among them.

    A study without a partition never submitted a job.
    Raises when squeue fails, since the state of the jobs is then unknown.
    """
    if not study_config.partition:
        return []
    job_names = get_running_job_names()
    if job_names is None:
        raise RuntimeError(f"squeue failed, so whether a job of study {study_config.study_name} is still queued or running is unknown")
    # Every job name of a study ends with the study name (see train_job_name), but that of its orchestrator wrapper
    study_name = study_config.study_name
    return sorted(name for name in job_names if name.endswith(f".{study_name}") or name == orchestrator_job_name(study_name))


class CaseGridConfig(StudyConfig):
    """Config base for studies built on a case grid (model_type x training_data x ...).

    Holds the case-grid axes every such study shares.
    Study-specific axes (model_types, freeze options, ...) and hyperparam selections stay on the study's own Config subclass.
    Field roles (identity, locked, case axis, orchestration) are explained in transport_study/config.py.
    """

    # A study of the same type under the same working_dir_base whose cases this study borrows (see orchestration/lineage.py)
    parent_study: Identity[str | None] = None
    # Organization for datasets and wandb projects
    working_dir_base: Orchestration[Path] = Field(
        default_factory=lambda: Path(os.environ.get("PTPS_WORKING_DIR_BASE", str(PACKAGE_ROOT / "popsim_studies" / "working_dir")))
    )
    # Case-grid axes shared by every study of this shape
    training_datasets: Annotated[tuple[TrainingData, ...], CaseAxis("training_data")]
    # Feature sets of the network inputs (normalization.FEATURE_SETS)
    data_normalization_methods: Annotated[tuple[str, ...], CaseAxis("data_normalization")] = FEATURE_SETS
    # Stat stages applied to the feature vector (normalization.STAT_STAGES)
    stat_normalization_methods: Annotated[tuple[str, ...], CaseAxis("stat_normalization")] = ("none",)
    domain_adaptation_methods: Annotated[tuple[str | None, ...], CaseAxis("domain_adaptation")] = DOMAIN_ADAPTATION_METHODS
    # The orders a case adds its target training shots in, see orchestration/target_shots.py
    target_shot_orders: Annotated[tuple[str, ...], CaseAxis("target_shot_order")] = (BASE_TARGET_SHOT_ORDER,)
    # The architecture sizes each case trains at, see model_size_updates
    model_sizes: Annotated[tuple[str, ...], CaseAxis("model_size")] = (BASE_MODEL_SIZE,)
    # A case grid always splits its target
    target_pivot_shot: int
    # Hyperparameter tuning case axes shared by every study of this shape
    hyperparam_data_normalization: str = "dimensionless-fgw"
    hyperparam_stat_normalization: str = "none"
    hyperparam_domain_adaptation: str | None = None
    hyperparam_num_target_shots: int = HYPERPARAM_TARGET_SHOTS
    # Optional dict of dataset fractions to use during domain adaptation, only used if domain_adaptation includes "weighted"
    dataset_fractions: dict[str, float] = Field(default_factory=dict)
    # How many independently seeded training runs every production case trains, each its own job (orchestration/seed_results.py).
    # Every case score is the mean over them, with their std as the run-to-run spread, and the best seed's checkpoint is the one restores read.
    # Seed s of a case restores seed s of every case it restores from (Study._seeded_train_config)
    num_seeds: int = Field(default=5, ge=1)

    # Field name -> its valid values.
    # A tuple field must hold valid values only, a dict field valid keys only, a scalar field must be one.
    # The choices of every class in the hierarchy apply, a subclass adds its own (model_type_field_choices among them)
    FIELD_CHOICES: ClassVar[dict[str, tuple]] = {
        "data_normalization_methods": FEATURE_SETS,
        "hyperparam_data_normalization": FEATURE_SETS,
        "stat_normalization_methods": STAT_STAGES,
        "hyperparam_stat_normalization": STAT_STAGES,
        "target_shot_orders": TARGET_SHOT_ORDERS,
        "model_sizes": MODEL_SIZES,
    }

    @model_validator(mode="after")
    def _validate_field_choices(self):
        field_choices: dict[str, tuple] = {}
        for klass in reversed(type(self).__mro__):
            field_choices.update(vars(klass).get("FIELD_CHOICES", {}))
        for field_name, valid in field_choices.items():
            value = getattr(self, field_name)
            values = tuple(value) if isinstance(value, (tuple, dict)) else (value,)
            invalid = [item for item in values if item not in valid]
            if invalid:
                raise ValueError(f"Invalid {field_name}: {invalid}. Must be among {valid}.")
        return self

    @model_validator(mode="after")
    def _apply_debug_seed_limit(self):
        """Cap the seeds of a debug run, see DEBUG_NUM_SEEDS."""
        if self.debug:
            object.__setattr__(self, "num_seeds", min(self.num_seeds, DEBUG_NUM_SEEDS))
        return self

    @field_validator("domain_adaptation_methods", "hyperparam_domain_adaptation")
    @classmethod
    def _validate_domain_adaptation(cls, v: tuple[str | None, ...] | str | None) -> tuple[str | None, ...] | str | None:
        """The TOML spelling "none" becomes None, anything outside DOMAIN_ADAPTATION_METHODS raises."""
        methods = v if isinstance(v, tuple) else (v,)
        converted = tuple(None if da == "none" else da for da in methods)
        invalid = [da for da in converted if da not in DOMAIN_ADAPTATION_METHODS]
        if invalid:
            raise ValueError(f"Invalid domain adaptation: {invalid}. Must be among {DOMAIN_ADAPTATION_METHODS}.")
        return converted if isinstance(v, tuple) else converted[0]

    @model_validator(mode="before")
    @classmethod
    def _coerce_training_datasets(cls, data) -> dict:
        if "training_datasets" not in data:
            return data
        # Field defaults aren't applied yet in a before-validator, so when
        # dataset_paths isn't passed explicitly, mirror its default_factory
        dataset_paths = dict(data.get("dataset_paths") or env_dataset_paths())
        target_device = data.get("target_device")
        data["training_datasets"] = tuple(
            parse_training_data(s, dataset_paths, target_device) if isinstance(s, str) else s for s in data["training_datasets"]
        )
        return data

    # The TOML forms of the axes, which the validators above parse back
    @field_serializer("training_datasets")
    def _serialize_training_datasets(self, v):
        return [str(td) for td in v]

    @field_serializer("domain_adaptation_methods")
    def _serialize_domain_adaptation_methods(self, v):
        return ["none" if da is None else da for da in v]


@dataclass
class ModelTrainSpec:
    """The per-model-type pieces of a TrainConfig, returned by Study.model_train_spec."""

    train_run_builder: str
    dataloader_config: dict
    model_init_config: dict
    # Class of the model type the model init config names, which counts and sizes its networks
    model_class: type[DeclaresModelTypes]
    # Independent target values the networks of the model type are sized on (see Study._apply_model_size):
    # the count of its study, less what the submodules of the model are sized on
    target_value_count: int
    # The timeslices the training loss counts (EVERY_TIMESLICE, FRESH_EQUILIBRIUM, or FRESH_PROFILE of trb_utils)
    loss_timeslices: str


class Study:
    """A class for organizing various components of a study, essentially outlining everything that needs to be done
    to go from raw data to comparison figures.
    - Paths to source data
    - Model checkpoints
    - Results

    Subclasses define a nested Config (CaseGridConfig subclass) and Case
    (Study.Case subclass), the make_train_config hooks
    (base_dataloader_config / base_loss_config / model_train_spec), collect_results, and run_analysis.
    The case grid comes from the Config's case axes (make_cases).
    """

    # Stuff set by subclasses:
    # study's nested Config class (CaseGridConfig subclass)
    Config: ClassVar[type[CaseGridConfig]]
    # directory holding the per-model-type wandb sweep YAMLs
    SWEEP_CONFIG_DIR: ClassVar[Path]
    # study_type passed to organize_data (selects get_ds branch)
    STUDY_TYPE: ClassVar[str]
    # the study's DataVisualization class
    DATA_VISUALIZATION: ClassVar[type]
    # dotted paths of the per-case analysis modules dispatched over SLURM (see orchestration.case_analysis)
    # The metrics module exports METRIC_NAMES and compute_case_timeslice_metrics (see orchestration.case_metrics)
    # The reports module case_report_done and render_case_report (see orchestration.case_reports)
    ANALYSIS_METRICS_MODULE: ClassVar[str]
    ANALYSIS_REPORTS_MODULE: ClassVar[str]
    # The metric items of the study (orchestration.case_metrics.RESULT_METRIC_ITEMS):
    # run_study computes each for every finished case, and run_metrics accepts no other
    METRIC_ITEMS: ClassVar[tuple[str, ...]] = (STAGE_ITEM, SUBSETS_ITEM)

    # Whether the validation loss is chi, which needs the per-device error-bar floors in the loss config
    CHI_VALIDATION_LOSS: ClassVar[bool] = False

    # Whether the training losses divide power balance residuals by each device's typical value (trb_utils.residual_scales)
    RESIDUAL_SCALE_LOSS: ClassVar[bool] = False

    # The model type predicting each signal a training loss anchors (a TRB's ANCHOR_SIGNALS),
    # whose hyperparam case's tuned huber_delta the anchor term uses (see anchor_huber_deltas)
    ANCHOR_DELTA_MODEL_TYPES: ClassVar[dict[str, str]] = {}

    # The swept loss keys a tuned config contributes, indexed strictly (KeyError when a tuned config lacks one),
    # each only into a case whose own base loss config holds it (a transport power balance pseudo-type has no huber_delta_grad)
    TUNED_LOSS_KEYS: ClassVar[tuple[str, ...]] = ()

    @dataclass
    class Case:
        """A unique combination of case-grid axes to compare in this study.

        Each case holds everything needed to train and evaluate a model and to
        compare it to other cases. Subclasses declare their extra fields plus
        the VALID_MODEL_TYPES / STR_TOKEN_FIELDS / HYPERPARAM_FIELDS ClassVars,
        keep a thin __init__ in the class body that sets the extra fields and
        then calls init_common, and alias __hash__ = Study.Case.__hash__
        (a dataclass body without its own __init__ or __hash__ would have them
        regenerated or nulled by the dataclass decorator).

        The axes every study shares:

        training_data: the historic devices trained on
        - device names from config.dataset_paths joined by _, e.g. cmod_tcv, never the target
        - exnihilo: no historic data, the target's training shots alone

        data_normalization: the feature set the networks of the model read (normalization.FEATURE_SET_SLOTS of its model family)
        - engineering: the measured inputs in their working units, and the stored energy (beta_n in the profile family)
        - dimensionless-<last input>: q_star, epsilon, the elongation, rho*, nu*, beta_t, the heating rate per Bohm time,
          and one more input
            - dimensionless-fgw / dimensionless-debye / dimensionless-atomic: an ignorable parameter in the sense of Luce et al. 2008,
              the Greenwald fraction, lambda_D / a, or T / E_R
            - dimensionless-zero: always 0, so its networks have the size of those of the other sets
            - dimensionless-embedding: a number a small trained network gives each device, which has no transfer cases
        The profile and transport families add the two triangularities to every set, and the profile family reads no power

        stat_normalization: the stage applied to the feature vector of every network (normalization.STAT_STAGES),
        fitted on the training data only, named stat_<stage> unless none
        - none: the features as they are
        - zscore-local: per-device zero mean and unit variance
        - zscore-global: zero mean and unit variance over every training device together
        - impute-local: per-device shift by the 10th percentile and scale by the median standard deviation within a shot
        - impute-global: the same two statistics over every training device together
        - coral: per-device covariance alignment to the target device (https://arxiv.org/abs/1612.01939)

        domain_adaptation: how the target device enters training
        - none: train and test on the source devices alone, the hyperparam and baseline cases
        - weighted: the target training shots added with the device weights of weighted_device_shares and make_weighted_device_weights
        - addition: the target training shots added as plain samples
        - transfer: pretrain on the historic data (the pretrain twin, see transfer_pretrain_case),
          restore it and fine-tune the last layers on the target shots
        - transfer_pretrain: the pretrain twin under a fitted stat stage, never a case-grid value

        num_target_shots: target shots in training, never a held-out test shot (orchestration/target_shots.py)

        target_shot_order: the order those shots are added in as num_target_shots grows
        - ascending: the base extrapolation, lowest hazard first, no name token
        - descending: the highest-hazard pool shots first, closest to the test regime
        - chronological: the oldest pool shots first
        - inverse-chronological: the newest pool shots first
        - spanning: the shots whose timeslice footprints span the power balance input and output space
        A grid holds the base order alone at 0 shots and at the whole training pool, where every order picks the same shots

        model_size: the architecture size, one of MODEL_SIZES, each a parameter budget set from the training data (model_size_updates)
        """

        model_type: str
        training_data: TrainingData
        data_normalization: str
        stat_normalization: str
        # None, weighted, addition, transfer, or transfer_pretrain
        # (transfer_pretrain is never a case-grid axis value, it arises only as the
        # pretrain twin of a transfer case under a fitted stat stage, see transfer_pretrain_case)
        domain_adaptation: str | None
        num_target_shots: int  # Target shots included in training (HYPERPARAM_TARGET_SHOTS when domain_adaptation is None)
        # The order the target training shots are added in (see orchestration/target_shots.py),
        # always the base order without target shots in training
        target_shot_order: str
        # The architecture size, BASE_MODEL_SIZE the one every hyperparam case tunes at (see model_size_updates)
        model_size: str
        # Cases this one depends on, run first (None when independent)
        prereqs: list[Study.Case] | None

        # Model types accepted by validate
        VALID_MODEL_TYPES: ClassVar[tuple[str, ...]] = ()
        # (prefix, field name) or (prefix, field name, suppress_value) tokens
        # between the norm_ / stat_ and targ_ tokens of str(case). The 3-tuple form
        # omits the token entirely when the field holds suppress_value, so a
        # new axis whose default reproduces old behavior can be added without
        # renaming every existing case (see ProfileStudy.Case.geometry_builder)
        STR_TOKEN_FIELDS: ClassVar[tuple[tuple[str, str] | tuple[str, str, object], ...]] = ()
        # Per-case fields with a config.hyperparam_<name> counterpart
        HYPERPARAM_FIELDS: ClassVar[tuple[str, ...]] = ()

        def init_common(
            self,
            model_type: str,
            training_data: TrainingData | str,
            data_normalization: str,
            stat_normalization: str,
            domain_adaptation: str | None,
            num_target_shots: int,
            target_shot_order: str,
            model_size: str,
        ):
            """Shared between every subclass __init__: parse, validate, build prereqs."""
            if isinstance(training_data, str):
                training_data = parse_training_data(training_data, dict(config.dataset_paths), config.target_device)
            self.model_type = model_type
            self.training_data = training_data
            self.data_normalization = data_normalization
            self.stat_normalization = stat_normalization
            self.domain_adaptation = domain_adaptation
            self.num_target_shots = num_target_shots
            self.target_shot_order = target_shot_order
            self.model_size = model_size
            self.validate()
            prereqs = self._build_prereqs()
            self.prereqs = prereqs if prereqs else None

        def case_fields(self) -> dict:
            """Every field of the case but its prereqs, the constructor arguments of another case like it."""
            return {field.name: getattr(self, field.name) for field in fields(self) if field.name != "prereqs"}

        def validate(self):
            if self.model_type not in self.VALID_MODEL_TYPES:
                raise ValueError(f"Unknown model type: {self.model_type}")
            if self.data_normalization not in FEATURE_SETS:
                raise ValueError(f"Unknown feature set: {self.data_normalization}")
            if self.stat_normalization not in STAT_STAGES:
                raise ValueError(f"Unknown stat stage: {self.stat_normalization}")
            if self.num_target_shots < 0:
                raise ValueError(f"num_target_shots must be >= 0, got {self.num_target_shots}")
            if self.target_shot_order not in TARGET_SHOT_ORDERS:
                raise ValueError(f"Unknown target shot order: {self.target_shot_order}")
            if self.domain_adaptation not in (*DOMAIN_ADAPTATION_METHODS, "transfer_pretrain"):
                raise ValueError(f"Unknown domain adaptation: {self.domain_adaptation!r}")
            if self.model_size not in MODEL_SIZES:
                raise ValueError(f"Unknown model size: {self.model_size!r}")
            if self.num_target_shots == 0 and self.target_shot_order != BASE_TARGET_SHOT_ORDER:
                raise ValueError(f"target_shot_order {self.target_shot_order} needs target shots in training, this case has none")
            if self.domain_adaptation is None:
                if not self.training_data.exnihilo and self.num_target_shots != HYPERPARAM_TARGET_SHOTS:
                    raise ValueError(
                        "If domain_adaptation is None and training data is not 'exnihilo', num_target_shots must be HYPERPARAM_TARGET_SHOTS since this means we're training and testing on the same dataset"
                    )
            # An axis the model type ignores holds its one pinned value, so every spelling of a case is the grid's
            case_fields = self.case_fields()
            pinned_fields = type(self).pin_inapplicable_axes(case_fields)
            unpinned = {name: value for name, value in case_fields.items() if pinned_fields[name] != value}
            if unpinned:
                raise ValueError(
                    f"{self.model_type} ignores {sorted(unpinned)}, pinned to {[pinned_fields[name] for name in sorted(unpinned)]}"
                )

        def _build_prereqs(self) -> list[Study.Case]:
            """[hyperparam case, model-type prereqs, transfer pretrain case], deduped in order."""
            prereqs = []
            if not self.is_hyperparam_case():
                prereqs.append(self.get_hyperparam_prereq())
            prereqs.extend(self.model_type_prereqs())
            if self.domain_adaptation == "transfer":
                prereqs.append(self.transfer_pretrain_case())
            return list(dict.fromkeys(prereqs))

        def model_type_prereqs(self) -> list[Study.Case]:
            """Extra prereq cases implied by the model type (e.g. submodule predictors)."""
            return []

        def submodule_prereqs(self) -> list[Study.Case]:
            """The model-type prereqs this case restores a checkpoint from, its submodule predictors."""
            return []

        def restored_prereqs(self) -> list[Study.Case]:
            """The prereqs whose checkpoints this case restores: its submodules and its pretrain twin.

            Every other prereq (the hyperparam case, the anchor-delta hyperparam cases) only hands the case its tuned config.
            """
            restored = self.submodule_prereqs()
            if self.domain_adaptation == "transfer":
                restored.append(self.transfer_pretrain_case())
            return restored

        @property
        def trains_on_target_only(self) -> bool:
            """True in the target-only stage, a transfer finetune or an exnihilo case, which trains on the target shots alone"""
            return self.domain_adaptation == "transfer" or self.training_data.exnihilo

        def transfer_pretrain_case(self) -> Study.Case:
            """Return the pretrain twin of this transfer case, the prereq it fine-tunes from

            It trains on historic data only, with checkpoint selection on
            the target test set like every other domain-adaptation case.

            A fitted stat stage (normalization.FITTED_STAT_STAGES) must fit its per-device
            statistics on the combined historic + target data of THIS case
            (a shared source-only pretrain would leave the target device's stats at identity),
            so its twin is a transfer_pretrain case,
            which keeps the num_target_shots of this case and fits the normalizer on historic + target shots.
            Without a stat stage there is nothing to fit,
            so all those transfer cases share one twin, the addition case at 0 target shots.
            """
            if self.stat_normalization in FITTED_STAT_STAGES:
                return self.replace(domain_adaptation="transfer_pretrain")
            return self.replace(domain_adaptation="addition", num_target_shots=0, target_shot_order=BASE_TARGET_SHOT_ORDER)

        def replace(self, **changes) -> Study.Case:
            """Rebuild through the real constructor with some fields changed, so validation and prereqs stay consistent."""
            return type(self)(**{**self.case_fields(), **changes})

        def replace_pinned(self, **changes) -> Study.Case:
            """replace, with every axis the resulting model type ignores pinned (pin_inapplicable_axes).

            The way to another model type's case, a submodule prereq or a hyperparam case of it,
            whose freeze, geometry or objective axes need not apply.
            """
            case_fields = {**self.case_fields(), **changes}
            return type(self)(**type(self).pin_inapplicable_axes(case_fields))

        @classmethod
        def _hyperparam_field_values(cls) -> dict:
            # Every target shot order shares the base order's hyperparam case and sweep,
            # and every model size the tuned config of the plain case
            values = {
                "training_data": Study._hyperparam_training_data(),
                "target_shot_order": BASE_TARGET_SHOT_ORDER,
                "model_size": BASE_MODEL_SIZE,
            }
            for name in cls.HYPERPARAM_FIELDS:
                values[name] = getattr(config, f"hyperparam_{name}")
            return values

        def is_hyperparam_case(self) -> bool:
            # An axis the model type ignores is pinned in its hyperparam case too, whatever the hyperparam value of the axis
            case_fields = self.case_fields()
            hyperparam_values = self._hyperparam_field_values()
            hyperparam_case_fields = type(self).pin_inapplicable_axes({**case_fields, **hyperparam_values})
            return case_fields == hyperparam_case_fields

        def get_hyperparam_prereq(self) -> Study.Case:
            if self.is_hyperparam_case():
                return self
            return self.hyperparam_case_of(self.model_type)

        def hyperparam_case_of(self, model_type: str) -> Study.Case:
            """The study's hyperparam case of another model type, whose tuned config every case of that model type trains with."""
            return self.replace_pinned(model_type=model_type, **self._hyperparam_field_values())

        @classmethod
        def pin_inapplicable_axes(cls, fields: dict) -> dict:
            """A case-grid point's Case fields with every axis it ignores pinned to the one value it always takes.

            The pinned duplicates of a grid point collapse into one case in finalize_cases.
            Subclass overrides pin their own axes on top of this.
            """
            # A copy, the subclasses pin into it and validate compares it against the fields passed in
            pinned = dict(fields)
            # Without target shots in training there is nothing to order
            if fields["num_target_shots"] == 0:
                pinned["target_shot_order"] = BASE_TARGET_SHOT_ORDER
            return pinned

        def _normalization_impossible(self) -> bool:
            """True for a case whose feature set or stat stage cannot be fitted on its data, or repeats another case"""
            # On the target alone CORAL is a duplicate of the case without a stat stage,
            # since it aligns every other device to the target, which keeps the identity,
            # and a global stage is a duplicate of its local one
            if self.training_data.exnihilo and self.stat_normalization in (*GLOBAL_STAT_STAGES, "coral"):
                return True

            # CORAL is the identity without target shots to align to,
            # so a case trained on the sources alone is a duplicate of the one without a stat stage.
            # The hyperparam case stays, every other case is built on it
            source_only = self.domain_adaptation is None and not self.training_data.exnihilo
            if source_only and self.stat_normalization == "coral" and not self.is_hyperparam_case():
                return True

            # The embedding of a target device in no training sample keeps its random start:
            # at 0 target shots, and in a pretrain twin, which hands that number to its finetune
            if self.data_normalization == EMBEDDING_FEATURE_SET:
                pretrains_without_target = self.domain_adaptation in ("transfer", "transfer_pretrain")
                scores_unseen_target = self.domain_adaptation is not None and self.num_target_shots == 0
                if pretrains_without_target or scores_unseen_target:
                    return True

            # A transfer_pretrain case without statistics to fit is a duplicate of the addition case at 0 target shots
            if self.domain_adaptation == "transfer_pretrain" and self.stat_normalization not in FITTED_STAT_STAGES:
                return True

            # No transfer case runs under a global stage, so neither does its pretrain twin
            if self.domain_adaptation in ("transfer", "transfer_pretrain") and self.stat_normalization in GLOBAL_STAT_STAGES:
                return True

            # A stage fitted per device fits nothing of a target it never saw:
            # a local shift and scale leaves the target as it is beside normalized sources,
            # and CORAL falls back to the identity on every device, a duplicate of the case without a stat stage.
            # That covers the transfer_pretrain cases too.
            # The da None cases train and score on the sources alone, so their local stages are well-posed and they stay,
            # and a global stage applies the statistics of the sources to a target it never saw
            stage_fits_each_device = self.stat_normalization in FITTED_STAT_STAGES and self.stat_normalization not in GLOBAL_STAT_STAGES
            return self.domain_adaptation is not None and self.num_target_shots == 0 and stage_fits_each_device

        def is_impossible(self) -> bool:
            """Some cases don't make sense to run. Mark those cases as impossible and raise an error if we try to run them."""
            # Can't do transfer learning or training from nothing with 0 target shots.
            if self.trains_on_target_only and self.num_target_shots == 0:
                return True

            # exnihilo means training from nothing - no source domain to adapt from
            if self.training_data.exnihilo and self.domain_adaptation is not None:
                return True

            if self._normalization_impossible():
                return True

            # A case built on an impossible prereq can never run either
            return any(prereq.is_impossible() for prereq in self.prereqs or ())

        def __str__(self):
            parts = [f"case.{self.model_type}", f"td_{self.training_data}", f"norm_{self.data_normalization}"]
            if self.stat_normalization != "none":
                parts.append(f"stat_{self.stat_normalization}")
            for token in self.STR_TOKEN_FIELDS:
                prefix, field_name = token[0], token[1]
                value = getattr(self, field_name)
                if len(token) == 3 and value == token[2]:
                    continue
                parts.append(f"{prefix}{value}")
            # Omitted at the base size, so the names from before the axis existed stay unchanged
            if self.model_size != BASE_MODEL_SIZE:
                parts.append(f"size_{self.model_size}")
            if self.domain_adaptation or self.training_data.exnihilo:
                parts.append(f"targ_{self.num_target_shots}")
                if self.target_shot_order != BASE_TARGET_SHOT_ORDER:
                    parts.append(f"order_{self.target_shot_order}")
            if self.domain_adaptation:
                parts.append(f"da_{self.domain_adaptation}")
            return ".".join(parts)

        def __hash__(self):
            return hash(tuple(v for k, v in self.__dict__.items() if k != "prereqs"))

    ####################
    # PATHING / NAMING #
    ####################
    # The three paths every read of a case's artifacts goes through, routed to the study the case lives in (case_home)

    def trained_model_dir(self, case: Case) -> Path:
        """The case's checkpoint dir, in the working dir of the study it lives in.

        Once its seeds are merged it holds a copy of the best checkpoint of the best seed, the one every unseeded restore of the case reads.
        A seeded training run reads the checkpoint of its seed instead (see seed_model_dir).
        """
        return self.case_home(case).model_dir / str(case)

    def result_path(self, case: Case) -> Path:
        """The case's result file, in the working dir of the study it lives in, written once its seeds are merged."""
        return self.case_home(case).result_path(str(case))

    def seed_model_dir(self, case: Case, seed: int) -> Path:
        """Where one seed of the case trains, its best checkpoint and the latest one it resumes from.

        The merge keeps the best one here, which seed s of every case restoring this one reads (_seeded_train_config).
        """
        return _seed_checkpoint_dir(self.trained_model_dir(case), seed)

    def seed_result_path(self, case: Case, seed: int) -> Path:
        """The test results of one seed's best checkpoint, until merge_seed_results folds them into the case result."""
        return self.result_path(case).with_name(f"seed_{seed}.nc")

    def pending_seeds(self, case: Case) -> list[int]:
        """The seeds of the case without a seed result yet."""
        return [seed for seed in range(config.num_seeds) if not self.seed_result_path(case, seed).exists()]

    def _latest_checkpoint_info(self, case: Case, seed: int) -> tuple[int, float] | None:
        """(epoch, mtime) of the newest checkpoint of one seed of the case,
        or None if there is none yet.

        A seed's checkpoint dir keeps its best checkpoint plus the latest one, which training resumes from.
        popsim names each checkpoint after its step (here the epoch)
        and renames it into place atomically once fully written,
        so the newest checkpoint's mtime marks the moment that epoch's checkpoint became visible.
        In-progress saves carry a temporary name and are skipped.
        """
        checkpoint_dir = self.seed_model_dir(case, seed)
        saved_epochs = saved_checkpoint_steps(checkpoint_dir, CHECKPOINT_FORMAT)
        if not saved_epochs:
            return None
        newest_epoch = saved_epochs[-1]
        newest_path = checkpoint_step_path(checkpoint_dir, newest_epoch, CHECKPOINT_FORMAT)
        try:
            newest_mtime = newest_path.stat().st_mtime
        except FileNotFoundError:
            # The running job saved a newer checkpoint and pruned this one after the listing
            return self._latest_checkpoint_info(case, seed)
        return newest_epoch, newest_mtime

    def train_log_path(self, case: Case, seed: int) -> Path:
        """The SLURM log of one seed's training jobs, every launch attempt appends to it."""
        return self.log_dir / "logs_train" / f"{self.train_job_name(case, seed)}.log"

    def latest_checkpoint_epoch(self, case: Case, seed: int) -> int | None:
        """Epoch of one seed's newest resume checkpoint, or None if empty."""
        info = self._latest_checkpoint_info(case, seed)
        return info[0] if info else None

    def collected_results_path(self) -> Path:
        """The collected results of every finished case, rebuilt by every run_study."""
        return self.result_dir / "collected_results.nc"

    def metric_item_path(self, case: Case, item_name: str) -> Path:
        """Cache of one metric item of the case, always in the result dir of this study.

        The result file of a borrowed case sits in its home study (see orchestration/lineage.py), which this study never writes.
        An empty dataset marks 'computed, but nothing to score', so an item is done once its file exists.
        """
        return _metric_item_file(self.result_dir / str(case), item_name)

    def cached_metric_item_path(self, case: Case, item_name: str) -> Path | None:
        """Existing cache of one metric item of the case: the one of this study, else, read-only, the one its home study wrote.

        None when neither exists yet.
        """
        home_result_path = self.result_path(case)
        home_cache_path = _metric_item_file(home_result_path.parent, item_name)
        for cache_path in (self.metric_item_path(case, item_name), home_cache_path):
            if cache_path.exists():
                return cache_path
        return None

    def collected_metrics_path(self, item_name: str) -> Path:
        """One metric item of every case that has it, rebuilt by every analysis (case_metrics.collect_metrics)"""
        return self.result_dir / f"collected_{item_name}_metrics.nc"

    def study_complete_path(self) -> Path:
        """Written once run_study finished its analysis, the orchestrator wrappers stop resubmitting on it."""
        return self.result_dir / "study_complete"

    def sweep_checkpoint_dir(self, case: Case) -> Path:
        """Where the sweep trials of a hyperparam case keep their checkpoints, one subdirectory per wandb run id."""
        return Path(self.log_dir) / "sweep_checkpoints" / str(case)

    def tuned_config_path(self, case: Case) -> Path:
        """The tuned hyperparameters of the case's hyperparam case, in the working dir of the study that case lives in."""
        return self.trained_model_dir(case.get_hyperparam_prereq()) / "tuned_config.yaml"

    def wandb_project_name(self, case: Case) -> str:
        """Given a case, return the wandb project name to use for that case"""
        return f"{self.name}.{case}"

    # Job names end with the study name so concurrently running studies with
    # identical case grids never collide in squeue name matching
    # (in-flight checks, watchdog cancels)

    def sweep_job_name(self, case: Case) -> str:
        return f"sweep_{case}.{self.name}"

    def agent_job_name(self, case: Case) -> str:
        return f"agent_{case}.{self.name}"

    def train_job_name(self, case: Case, seed: int) -> str:
        return f"train_{case}.seed_{seed}.{self.name}"

    def analysis_job_name(self, case: Case) -> str:
        return f"analysis_{case}.{self.name}"

    def collect_job_name(self) -> str:
        return f"collect_results.{self.name}"

    def check_prereq_satisfied(self, case: Case) -> bool:
        """Whether every prereq of the case is ready for it to train.

        Every prereq is ready once its seeds are merged into its result.
        A hyperparam prereq that only hands the case its tuned config (not one of Case.restored_prereqs)
        is ready already once that config is written, so its dependents start while its own seeds still train.
        """
        if case.prereqs is None:
            return True
        restored_names = {str(prereq) for prereq in case.restored_prereqs()}
        for prereq in case.prereqs:
            if self.result_path(prereq).exists():
                continue
            tuned_config_only = str(prereq) not in restored_names and prereq.is_hyperparam_case()
            if not (tuned_config_only and self.tuned_config_path(prereq).exists()):
                return False
        return True

    @classmethod
    def clean_working_dir(
        cls,
        cfg: CaseGridConfig,
        enable_parallelism: bool = False,
        clean_models: bool = False,
        clean_results: bool = False,
        clean_figures: bool = False,
    ):
        """Delete the chosen parts of a study's working dir, before the Study is built.

        It runs before Study.__init__ checks the config lock,
        so a study whose lock refuses the current config can still be reset.
        Results are scored from the models, so cleaning models cleans results too.
        It also deletes the lock, since the models it corresponded to are gone,
        and the next init writes a fresh one with a new stamp.
        Cleaning results alone keeps the models and the lock, and the run that follows writes every result again.
        A case whose seeds were merged trains nothing: each seed tests its kept best checkpoint again (launch_train).
        A case not merged yet resumes each seed from its latest checkpoint, as after a job cut short:
        a seed that had trained to its last epoch or stopped early goes straight to its test (popsim),
        and one that had fallen back to its best checkpoint after a divergence trains again from the latest.
        A case trained by this study that its grid no longer holds gets no result back, so the study no longer claims it (lineage).
        """
        if clean_models and not clean_results:
            logger.info("Cleaning models cleans results too, results are scored from the models")
            clean_results = True
        logger.info(f"Clean models: {clean_models}")
        logger.info(f"Clean results: {clean_results}")
        logger.info(f"Clean figures: {clean_figures}")
        if (clean_models or clean_results or clean_figures) and enable_parallelism:
            raise ValueError(
                "Cannot clean models, results, or figures when parallelism is enabled, as this would interfere with jobs currently running or queued."
            )
        working_dir = Path(cfg.working_dir_base) / cfg.study_name
        if clean_models:
            shutil.rmtree(working_dir / "models", ignore_errors=True)
        if clean_results:
            shutil.rmtree(working_dir / "results", ignore_errors=True)
        if clean_figures:
            shutil.rmtree(working_dir / "figures", ignore_errors=True)
        if clean_models:
            (working_dir / CONFIG_LOCK_FILENAME).unlink(missing_ok=True)

    def setup_directories(
        self,
        enable_parallelism: bool = False,
        skip_tuning: bool = True,
        skip_visualization: bool = False,
        clean_sweeps: bool = False,
    ):
        logger.info("SETTING UP DIRECTORIES")
        logger.info(f"Enable parallelism: {enable_parallelism}")
        logger.info(f"Skip hyperparameter tuning: {skip_tuning}")
        logger.info(f"Skip visualization: {skip_visualization}")
        logger.info(f"Clean sweeps: {clean_sweeps}")

        if clean_sweeps and enable_parallelism:
            raise ValueError(
                "Cannot clean sweeps when parallelism is enabled, as this would interfere with agents currently running or queued."
            )

        if (not skip_tuning) and (not enable_parallelism):
            logger.critical(
                "Hyperparameter tuning without parallelism enabled is probably gonna take a long time, are you sure you want to do this?"
            )

        if clean_sweeps:
            # Only this study's own sweeps, a borrowed hyperparam case's sweep belongs to its home study
            own_hyperparam_cases = [case for case in self.cases if case.is_hyperparam_case() and not self.is_borrowed(case)]
            if config.wandb_entity is None:
                logger.warning(
                    "No wandb entity is set (PTPS_WANDB_ENTITY), so the study's wandb sweeps are left in place. A fresh config lock ignores them"
                )
            else:
                run_clean_sweeps({self.wandb_project_name(case) for case in own_hyperparam_cases})
            for case in own_hyperparam_cases:
                shutil.rmtree(self.sweep_checkpoint_dir(case), ignore_errors=True)

        for directory in [self.model_dir, self.result_dir, self.figure_dir]:
            directory.mkdir(parents=True, exist_ok=True)

    #################
    # CASE BUILDING #
    #################
    @classmethod
    def _hyperparam_training_data(cls) -> TrainingData:
        """Every configured source device, the training data of the hyperparam cases."""
        return TrainingData(sources=source_devices(config.dataset_paths, config.target_device))

    def make_cases(self, cfg: StudyConfig) -> list[Case]:
        """Every case of the grid spanned by cfg's case axes, plus their prereqs.

        cfg is an argument rather than the global config so another config's grid can be rebuilt.
        The Case construction still reads the global config, which only matters through locked fields.
        A case on the whole training pool of the target trains on the same shots in every order, so it takes the base order.
        The pool is read from the store, and only for a grid with another order.
        """
        case_axes = cfg.case_axes()
        target_shot_orders = getattr(cfg, case_axes["target_shot_order"])
        pool_size = None
        if set(target_shot_orders) != {BASE_TARGET_SHOT_ORDER}:
            pool_size = self.training_pool_shots(config.target_device).size
        cases = []
        for axis_values in product(*(getattr(cfg, name) for name in case_axes.values())):
            fields = dict(zip(case_axes, axis_values, strict=True))
            # Without adaptation a source-trained case sees no target shots, Case.validate rejects any other count
            source_only = fields["domain_adaptation"] is None and not fields["training_data"].exnihilo
            if source_only and fields["num_target_shots"] != HYPERPARAM_TARGET_SHOTS:
                continue
            if fields["num_target_shots"] == pool_size:
                fields["target_shot_order"] = BASE_TARGET_SHOT_ORDER
            pinned_fields = self.Case.pin_inapplicable_axes(fields)
            cases.append(self.Case(**pinned_fields))
        return self.finalize_cases(cases)

    def finalize_cases(self, cases: list[Case]) -> list[Case]:
        """Unwrap prereq chains into the flat case list, dedupe, sort, drop impossible cases."""
        unwrapped_cases = []

        def _unwrap_prereqs(case):
            unwrapped_cases.append(case)
            if case.prereqs is not None:
                for prereq in case.prereqs:
                    _unwrap_prereqs(prereq)

        for case in cases:
            _unwrap_prereqs(case)

        unique_cases = sorted(set(unwrapped_cases), key=str)
        possible_cases = [case for case in unique_cases if not case.is_impossible()]  # Remove impossible cases

        return possible_cases

    #############
    # EXECUTION #
    #############
    @staticmethod
    def weighted_device_shares(counts_by_device: dict[str, dict[str, int]]) -> dict[str, float]:
        """Return the share of each training device in the loss of a weighted case, which sum to 1

        config.dataset_fractions sets them, taken over the devices the case trains on.
        Without it the share of the target is the fourth root of its share of the training shots, at most 0.5,
        and the sources split the rest evenly.
        A single target shot among 2500 so has 14 percent of the loss, 10 have 25 percent, and 137 have 48 percent.
        A fixed 50 percent would let a few target shots drag the fit toward the low end of the target hazard distribution.
        Without target shots the sources split the whole loss.
        counts_by_device: trb_utils.training_counts of the case
        """
        target = config.target_device
        if config.dataset_fractions:
            fractions = {device: config.dataset_fractions[device] for device in counts_by_device}
            total_fraction = sum(fractions.values())
            return {device: fraction / total_fraction for device, fraction in fractions.items()}
        sources = [device for device in counts_by_device if device != target]
        target_share = 0.0
        if target in counts_by_device:
            total_shots = sum(counts["shots"] for counts in counts_by_device.values())
            target_share = min(0.5, (counts_by_device[target]["shots"] / total_shots) ** 0.25)
        shares = {device: (1 - target_share) / len(sources) for device in sources}
        if target in counts_by_device:
            shares[target] = target_share
        logger.info("Shares of the weighted loss: " + ", ".join(f"{device}={share:.3f}" for device, share in shares.items()))
        return shares

    @staticmethod
    def make_weighted_device_weights(
        device_shares: dict[str, float], counts_by_device: dict[str, dict[str, int]], loss_timeslices: str
    ) -> dict[str, float]:
        """Return the weight of a timeslice of each device under which the loss of a weighted case has the given device shares

        The loss sums over the timeslices it counts, and a DIII-D shot holds many times those of a MAST shot,
        so a weight is the share of the device over its counted timeslices, not over its shots.
        A timeslice counts once here and once per training segment in the time-dependent losses, whose segments overlap by half,
        so there the short shots of MAST get less than their share (14 percent for 17) and the other devices slightly more.
        The weights are scaled to a mean of 1 over the counted timeslices, which keeps the size of the loss comparable across cases.
        device_shares: weighted_device_shares of the case
        counts_by_device: trb_utils.training_counts of the case
        loss_timeslices: the timeslices its training loss counts, a key of training_counts
        """
        total_timeslices = sum(counts[loss_timeslices] for counts in counts_by_device.values())
        return {device: share * total_timeslices / counts_by_device[device][loss_timeslices] for device, share in device_shares.items()}

    @functools.cached_property
    def chi_sigma_floors_by_device(self) -> dict[str, dict[str, float]]:
        """trb_utils.chi_sigma_floors of every configured device, computed once per study since it loads each device's profiles."""
        return {device: chi_sigma_floors(device) for device in config.dataset_paths}

    def training_pool_shots(self, device: str) -> np.ndarray:
        """Shot numbers of the training pool of one device (organize_data.device_training_pool_shots), loaded once per study"""
        if device not in self._training_pool_shots:
            self._training_pool_shots[device] = device_training_pool_shots(device)
        return self._training_pool_shots[device]

    def anchor_huber_deltas(self, case: Case, train_run_builder: str, target_vars: list[str]) -> dict[str, float]:
        """The huber delta of every anchor term in the case's training loss, the TRB's ANCHOR_SIGNALS that target_vars carry.

        Each is the tuned huber_delta of the study's hyperparam case of the model type predicting the signal (ANCHOR_DELTA_MODEL_TYPES),
        so an anchor is exactly as robust as that model's own training. That case is a prereq of every anchored case.
        A missing tuned config raises.
        """
        trb_class = get_train_run_builder_class(train_run_builder)
        anchored_signals = [signal for signal in getattr(trb_class, "ANCHOR_SIGNALS", {}) if signal in target_vars]
        deltas = {}
        for signal in anchored_signals:
            source_case = case.hyperparam_case_of(self.ANCHOR_DELTA_MODEL_TYPES[signal])
            tuned_config_path = self.tuned_config_path(source_case)
            if not tuned_config_path.exists():
                raise FileNotFoundError(
                    f"No tuned config of {source_case} at {tuned_config_path}, the {signal} anchor of {case} takes its huber delta from it"
                )
            tuned_config = TrainConfig.load(str(tuned_config_path))
            deltas[signal] = tuned_config.loss_config["huber_delta"]
        return deltas

    def training_loss_statistics(self, dataloader_config: dict) -> dict[str, dict]:
        """The loss config entries the training losses take from a case's own training data, never its held-out or test shots.

        residual_scales (RESIDUAL_SCALE_LOSS studies) from the power balance view,
        train_chi_sigma_floors (CHI_VALIDATION_LOSS studies) from the profile view,
        and the training_counts of the views the study reads.
        Both read the training parts trb_utils.resolve_case_datasets selects, the ones every TRB trains on,
        and every view holds the same shots.
        Cached by that selection (training data, domain adaptation and target split), which many cases share.
        """
        target_split = TargetSplit.from_dataloader_config(dataloader_config)
        selection = (str(dataloader_config["training_data"]), dataloader_config["domain_adaptation"], target_split)
        if selection not in self._training_statistics_cache:
            statistics: dict[str, dict] = {}
            power_balance_parts: list[xr.Dataset] = []
            profile_parts: list[xr.Dataset] = []
            if self.RESIDUAL_SCALE_LOSS:
                power_balance_parts, _, _, _ = resolve_case_datasets(dataloader_config, "power_balance_transfer")
                statistics["residual_scales"] = residual_scales(power_balance_parts)
            if self.CHI_VALIDATION_LOSS:
                profile_parts, _, _, _ = resolve_case_datasets(dataloader_config, "profile_transfer")
                statistics["train_chi_sigma_floors"] = training_chi_sigma_floors(profile_parts)
            statistics["training_counts"] = training_counts(power_balance_parts, profile_parts)
            self._training_statistics_cache[selection] = statistics
        return self._training_statistics_cache[selection]

    def make_submodule_config(self, case: Case, submodule_type: str) -> TrainConfig:
        """The TrainConfig of a submodule prereq of the case, through make_train_config so it gets its own tuned merge and transfer wiring."""
        return self.make_train_config(case.replace_pinned(model_type=submodule_type))

    def _set_transfer_checkpoint(self, train_config: TrainConfig, transfer_case: Case) -> TrainConfig:
        """Point model_init at the pretrained checkpoint the transfer case fine-tunes from, the twin's merged best.

        launch_train repoints each seed s at the twin's seed s (_seeded_train_config).
        """
        return train_config.model_copy(
            update={
                "model_init_config": {
                    **train_config.model_init_config,
                    "transfer_checkpoint": str(self.trained_model_dir(transfer_case)),
                }
            }
        )

    def training_segment_steps(self, case_fields: dict) -> int:
        """Steps of the training segments of the time-dependent cases holding these case-grid field values"""
        return SEGMENT_LENGTH_TRAIN

    def batches_per_epoch(self, train_config: TrainConfig) -> int:
        """The batches in one pass over the training set of this loader config, the case's optimizer steps per epoch.

        Only the transfer learning rate reads it (_scale_transfer_lr), on the historic training set, which loads every source device.
        A measurement builds the training loader, so it is recorded in the working dir (BATCHES_PER_EPOCH_FILENAME) for later runs.
        The root-most study of the lineage that recorded it wins, like case_home,
        so a child trains its own cases with the value its borrowed cases trained with.
        A fresh config lock deletes the record (_open_config_lock), so a reset study measures again.
        """
        data_trb = get_data_train_run_builder_class(train_config.train_run_builder, train_config.dataloader_config)
        config_json = json.dumps([str(data_trb), train_config.dataloader_config], sort_keys=True, default=str)
        config_hash = hashlib.sha256(config_json.encode()).hexdigest()
        if config_hash not in self._batches_per_epoch_cache:
            recorded = [recorded_batches_per_epoch(archive.working_dir) for archive in reversed(self.archive.chain())]
            batches_per_epoch = next((record[config_hash]["batches_per_epoch"] for record in recorded if config_hash in record), None)
            if batches_per_epoch is None:
                _, train_dl, _, _ = data_trb.get_dataloaders(train_config.dataloader_config)
                batches_per_epoch = len(train_dl)
                self._record_batches_per_epoch(config_hash, data_trb.__name__, batches_per_epoch)
                logger.info(f"{batches_per_epoch} batches per epoch on {data_trb.__name__} loaders of this config")
            self._batches_per_epoch_cache[config_hash] = batches_per_epoch
        return self._batches_per_epoch_cache[config_hash]

    def _record_batches_per_epoch(self, config_hash: str, data_train_run_builder_name: str, batches_per_epoch: int) -> None:
        recorded = recorded_batches_per_epoch(self.working_dir)
        recorded[config_hash] = {"data_train_run_builder": data_train_run_builder_name, "batches_per_epoch": batches_per_epoch}
        write_toml_atomic(self.working_dir / BATCHES_PER_EPOCH_FILENAME, recorded)

    def _scale_transfer_lr(self, case: Case, train_config: TrainConfig) -> TrainConfig:
        """lr0 of a transfer finetune, the tuned lr0 / sqrt(the batches per epoch of the historic training set), whatever the finetune's size.

        The historic training set is the one the pretrain twin of the case trains on,
        every source device's training and validation shots, so the scale is one value per loader family and training data.
        That set is the training set of the addition case at 0 target shots, one measurement for every rung.
        The tuned schedule is kept, only its scale changes.

        Applied after the tuned-config merge so the swept optimizer_config cannot overwrite it.
        """
        historic_split = TargetSplit(num_target_shots=0)
        historic_dataloader_config = {
            **train_config.dataloader_config,
            "training_data": case.training_data,
            "domain_adaptation": "addition",
            **historic_split.dataloader_config(),
        }
        historic_train_config = train_config.model_copy(update={"dataloader_config": historic_dataloader_config})
        batches_per_epoch = self.batches_per_epoch(historic_train_config)
        lr0_transfer = train_config.optimizer_config["lr0"] / math.sqrt(batches_per_epoch)
        logger.info(
            f"Transfer lr0 {lr0_transfer:.3g}, the tuned lr0 / sqrt({batches_per_epoch} batches per epoch of the historic training set)"
        )
        optimizer_config = {**train_config.optimizer_config, "lr0": lr0_transfer}
        return train_config.model_copy(update={"optimizer_config": optimizer_config})

    @staticmethod
    def _extend_target_only_budget(train_config: TrainConfig) -> TrainConfig:
        """Set the epochs and patience of the target-only stage, on the learning-rate decay of a max_epochs run

        popsim resolves transition_frac against the run's own epochs (resolve_transition_frac),
        so scaling it by max_epochs / target_only_max_epochs keeps the decay of every other production run,
        and the epochs past max_epochs train on its decayed tail.
        An absolute transition_steps (the untuned base config) keeps it already.
        """
        optimizer_config = dict(train_config.optimizer_config)
        if "transition_frac" in optimizer_config:
            horizon_ratio = config.max_epochs / config.target_only_max_epochs
            optimizer_config["transition_frac"] = optimizer_config["transition_frac"] * horizon_ratio
        return train_config.model_copy(
            update={
                "max_epochs": config.target_only_max_epochs,
                "patience": config.target_only_patience,
                "optimizer_config": optimizer_config,
            }
        )

    def make_train_config(self, case: Case) -> TrainConfig:
        """Make the TrainConfig for a given case.

        Builds the shared scaffold
        (dataloader/loss/optimizer bases, weighted device weights,
        transfer checkpoint wiring, tuned-config merge, transfer LR scaling, the epochs of the target-only stage)
        around the per-model-type pieces supplied by the model_train_spec hook.
        """
        dataloader_config_case = self.base_dataloader_config(case)
        # launch_train swaps in each seed's own training shuffle
        dataloader_config_base = {**dataloader_config_case, "shuffle_seed": BASE_SHUFFLE_SEED}
        loss_config = self.base_loss_config(case)
        optimizer_config = self.base_optimizer_config()
        spec = self.model_train_spec(case, dataloader_config_base)
        # The training losses' statistics of the case's own training data
        loss_statistics = self.training_loss_statistics(spec.dataloader_config)
        loss_config.update(loss_statistics)
        if case.domain_adaptation == "weighted":
            # val_eval_suite_config references the same dict, so the validation loss takes the weights of the training loss.
            # "addition" adds the same target shots but as normal samples, so it deliberately gets no device_weights entry
            counts = loss_statistics["training_counts"]
            device_shares = self.weighted_device_shares(counts)
            loss_config["device_weights"] = self.make_weighted_device_weights(device_shares, counts, spec.loss_timeslices)
            if case.stat_normalization in GLOBAL_STAT_STAGES:
                # The statistics of a global stage give each device its share of the loss
                spec.model_init_config["stat_device_shares"] = device_shares
        if self.CHI_VALIDATION_LOSS:
            # Read by the chi validation loss, which val_eval_suite_config shares
            loss_config["chi_sigma_floors"] = self.chi_sigma_floors_by_device
        anchor_huber_deltas = self.anchor_huber_deltas(case, spec.train_run_builder, spec.dataloader_config["target_vars"])
        if anchor_huber_deltas:
            loss_config["anchor_huber_deltas"] = anchor_huber_deltas

        train_config_base = TrainConfig(
            project=self.wandb_project_name(case),
            train_run_builder=spec.train_run_builder,
            max_epochs=config.max_epochs,
            epochs_per_val=config.epochs_per_val,
            patience=config.patience,
            min_relative_improvement=config.min_relative_improvement,
            ema_horizon_epochs=config.ema_horizon_epochs,
            grad_clip_ratio=config.grad_clip_ratio,
            grad_clip_window_steps=config.grad_clip_window_steps,
            grad_clip_min_norms=config.grad_clip_min_norms,
            # Where the case's merged best checkpoint is restored from.
            # launch_train points each seed at its own dir, and the wandb agent each sweep trial.
            # A seed s run restores seed s of this dir, a sweep trial the merged best
            checkpoint_dir=str(self.trained_model_dir(case)),
            checkpoint_format=CHECKPOINT_FORMAT,
            dataloader_config=spec.dataloader_config,
            model_init_config=spec.model_init_config,
            loss_config=loss_config,
            optimizer_config=optimizer_config,
            # The test suites score the validation chi too, so they share the same loss_config
            val_eval_suite_config={"loss_config": loss_config},
            test_eval_suite_config={"result_path": str(self.result_path(case)), "loss_config": loss_config},
        )

        if case.domain_adaptation == "transfer":
            # Point model_init at the pretrained checkpoint it fine-tunes from
            train_config_base = self._set_transfer_checkpoint(train_config_base, case.transfer_pretrain_case())

        # Read once, the tuned config of a hyperparam case may be written at any time
        reads_sweep = self._reads_sweep(case)
        train_config = self._apply_tuned_config(case, train_config_base, reads_sweep)
        # Outside _apply_tuned_config, which returns early without a tuned config
        train_config = self._apply_model_size(case, train_config, spec, reads_sweep)

        # A transfer finetune gets a reduced lr0 (see _scale_transfer_lr), exnihilo keeps the tuned one.
        # Applied after the tuned-config merge so the swept optimizer_config cannot overwrite it
        if case.domain_adaptation == "transfer":
            train_config = self._scale_transfer_lr(case, train_config)
        if case.trains_on_target_only:
            train_config = self._extend_target_only_budget(train_config)

        return train_config

    def _apply_tuned_config(self, case: Case, train_config_base: TrainConfig, reads_sweep: bool) -> TrainConfig:
        """Merge the swept hyperparameters of the case's tuned config into its base train config.

        The tuned config contributes the optimizer config wholesale, the TUNED_LOSS_KEYS the base loss config holds
        and the swept model_init entries (tuned_model_init_updates), so the case-specific entries
        (device_weights, the loss statistics, the submodule configs) stay intact.
        The dataloader config is always the base one, no sweep may change it (test_sweep_configs).
        Only the hyperparam case itself may lack its tuned config, while its sweep runs or when skip_tuning writes it from this base.
        Every other case trains after its hyperparam prereq finished, so a missing file is a routing error and raises.

        reads_sweep: the case is a hyperparam case without its tuned config (_reads_sweep)
        """
        if reads_sweep:
            return train_config_base
        tuned_config_path = self.tuned_config_path(case)
        if not tuned_config_path.exists():
            raise FileNotFoundError(f"No tuned config of {case.get_hyperparam_prereq()} at {tuned_config_path}, which {case} trains with")
        tuned_config = TrainConfig.load(str(tuned_config_path))
        logger.info(f"Found tuned hyperparameter config for case {case}, using hyperparameters from that config")

        tuned_loss = {key: tuned_config.loss_config[key] for key in self.TUNED_LOSS_KEYS if key in train_config_base.loss_config}
        train_config = train_config_base.model_copy(
            update={
                "optimizer_config": tuned_config.optimizer_config,
                "loss_config": {**train_config_base.loss_config, **tuned_loss},
            }
        )
        return train_config.model_copy(
            update={
                "model_init_config": {
                    **train_config.model_init_config,
                    **self.tuned_model_init_updates(case, tuned_config),
                }
            }
        )

    def _apply_model_size(self, case: Case, train_config: TrainConfig, spec: ModelTrainSpec, reads_sweep: bool) -> TrainConfig:
        """Set the architecture size of the case in its model init config (see model_size_updates)

        The default size holds target_value_count / TARGET_VALUES_PER_PARAMETER parameters.
        The widths are fitted on the model init config of the case after its tuned merge,
        so at the depth and every other entry its sweep tuned: a model type trains the parameter count of its size whatever the sweep picked.
        No sweep varies a width, so the widths the fit scales are those of the spec.
        A hyperparam case without its tuned config is the base config of its sweep trials, whose swept entries wandb picks in their jobs:
        its config holds a WIDTH_FIT_KEY entry in place of the widths, and model_init fits each trial at its entries (config_with_fitted_widths).

        reads_sweep: the case is a hyperparam case without its tuned config (_reads_sweep)
        """
        default_parameter_count = spec.target_value_count / TARGET_VALUES_PER_PARAMETER
        model_init_config = train_config.model_init_config
        if reads_sweep and spec.model_class.WIDTH_HYPERPARAMETERS:
            sweep_base_model_init = config_with_width_fit(spec.model_class, model_init_config, default_parameter_count)
            logger.info(f"Model size {case.model_size} of case {case}: widths fitted at model init, {sweep_base_model_init[WIDTH_FIT_KEY]}")
            return train_config.model_copy(update={"model_init_config": sweep_base_model_init})
        size_widths = model_size_updates(case.model_size, spec.model_class, model_init_config, default_parameter_count)
        logger.info(f"Model size {case.model_size} of case {case}: {size_widths}")
        return train_config.model_copy(update={"model_init_config": {**model_init_config, **size_widths}})

    @classmethod
    def sweep_config(cls, model_type: str) -> dict:
        """The wandb sweep config of a model type, its yaml in SWEEP_CONFIG_DIR."""
        sweep_config_path = Path(cls.SWEEP_CONFIG_DIR) / f"{model_type}.yaml"
        return load_dict(str(sweep_config_path))

    @classmethod
    def sweep_model_init_parameters(cls, model_type: str) -> dict:
        """The model_init_config parameters of the sweep yaml of a model type, none for a model type whose yaml holds no such entry

        The transport sciml-taue-shape sweeps its optimizer alone, its nets are those of its prereqs.
        """
        sweep_config = cls.sweep_config(model_type)
        model_init_sweep = sweep_config["parameters"].get("model_init_config", {})
        return model_init_sweep.get("parameters", {})

    def base_optimizer_config(self) -> dict:
        """Fallback optimizer hyperparameters for cases run without a tuned config."""
        return {
            "lr0": 5e-4,
            # The locked study fields of the warmup, no sweep varies them (test_sweep_configs).
            # wandb merges the swept keys into this dict, so every trial and with it every tuned config carries the values
            "warmup_steps": config.lr_warmup_steps,
            "warmup_start_frac": config.lr_warmup_start_frac,
            "transition_steps": 1661,
            "decay_rate": 0.1,
            "lrf_frac": 0.2,
            "weight_decay": 2e-4,
            **ADAMW_DEFAULTS,
        }

    def base_dataloader_config(self, case: Case) -> dict:
        """Dataloader settings shared by every model type of this study, starting from target_split_config."""
        raise NotImplementedError

    def target_split_config(self, case: Case) -> dict:
        """The dataloader-config entries that pick a case's training data and its held-out target test set."""
        target_split = TargetSplit(case.num_target_shots, case.target_shot_order)
        return {
            "training_data": case.training_data,
            "domain_adaptation": case.domain_adaptation,
            **target_split.dataloader_config(),
        }

    def base_loss_config(self, case: Case) -> dict:
        """Fallback loss hyperparameters of a case run without a tuned config."""
        raise NotImplementedError

    def model_train_spec(self, case: Case, dataloader_config_base: dict) -> ModelTrainSpec:
        """Per-model-type train_run_builder, dataloader_config, and model_init_config."""
        raise NotImplementedError

    def tuned_model_init_updates(self, case: Case, tuned_config: TrainConfig) -> dict:
        """The model_init_config entries the case's sweep varied, at their tuned values.

        The names come from the model type's sweep yaml (sweep_model_init_parameters), the values from the tuned config,
        indexed strictly since a tuned config holds every swept key.
        A model type without a swept net (the transport sciml-taue-shape) copies nothing.
        """
        swept_names = self.sweep_model_init_parameters(case.model_type)
        return {name: tuned_config.model_init_config[name] for name in swept_names}

    def check_data_requirements(self, case: Case) -> bool:
        """Given a case, check if the required data for that case is available."""
        required = set(case.training_data.sources)
        # Every domain adaptation method reads target shots, transfer_pretrain to fit its normalizer
        if case.training_data.exnihilo or case.domain_adaptation is not None:
            required.add(config.target_device)

        missing = [ds for ds in required if ds not in config.dataset_paths]
        if missing:
            logger.warning(f"Case {case} is missing required datasets: {missing}. Skipping this case.")
            return False

        return True

    def case_by_name(self, case_name: str) -> Case:
        """The study case whose str(case) is case_name."""
        for case in self.cases:
            if str(case) == case_name:
                return case
        raise ValueError(f"Study {self.name} has no case {case_name}")

    def get_unfinished_cases(self) -> list[Case]:
        unfinished = []
        for case in self.cases:
            if not self.result_path(case).exists():
                if not self.check_data_requirements(case):
                    logger.debug(f"Case {case} is missing required data, skipping.")
                    continue
                unfinished.append(case)
        return unfinished

    def kill_stuck_jobs(self, cases: list[Case]):
        """Kill training jobs that are running but making no progress.

        A job counts as deadlocked once it has run at least WATCHDOG_MIN_AGE_S
        with neither a checkpoint nor a train log write in the last WATCHDOG_STALL_S.
        The log advances every epoch, so a slow model whose validation interval outlasts the stall window survives.
        Both thresholds are CPU_WATCHDOG_SCALE times longer for a job on a CPU partition.
        Killing it frees the seed to be relaunched as a fresh process by the normal orchestration loop.
        launch_train's attempt counter only resets on checkpoint progress,
        so a job that keeps deadlocking still hits MAX_TRAIN_ATTEMPTS and aborts the study rather than looping forever.
        """
        elapsed = get_running_job_elapsed_s()
        if not elapsed:
            return
        cpu_job_names: set[str] = set()
        if cpu_partitions():
            # A failed query holds the pass, it must not judge a CPU job at the GPU thresholds
            cpu_partition_list = ",".join(cpu_partitions())
            cpu_elapsed = get_running_job_elapsed_s(partition=cpu_partition_list)
            if cpu_elapsed is None:
                return
            cpu_job_names = set(cpu_elapsed)
        now = time.time()
        for case, seed in product(cases, range(config.num_seeds)):
            job_name = self.train_job_name(case, seed)
            job_elapsed = elapsed.get(job_name)
            watchdog_scale = CPU_WATCHDOG_SCALE if job_name in cpu_job_names else 1
            min_age_s = WATCHDOG_MIN_AGE_S * watchdog_scale
            stall_s = WATCHDOG_STALL_S * watchdog_scale
            if job_elapsed is None or job_elapsed < min_age_s:
                continue
            progress_mtimes = []
            checkpoint_info = self._latest_checkpoint_info(case, seed)
            if checkpoint_info is not None:
                progress_mtimes.append(checkpoint_info[1])
            train_log_path = self.train_log_path(case, seed)
            if train_log_path.exists():
                progress_mtimes.append(train_log_path.stat().st_mtime)
            last_progress = max(progress_mtimes, default=-math.inf)
            if now - last_progress < stall_s:
                continue
            logger.warning(
                f"Job {job_name} has run {job_elapsed}s with no checkpoint or train log progress in "
                f"the last {stall_s}s, likely deadlocked. Killing so it can be resubmitted.\n"
                f"Case:\t{case}, seed {seed}"
            )
            cancel_job(job_name)

    def _kill_stuck_agents(self, cases: list[Case]):
        """Cancel sweep agent jobs whose wandb run has gone stale.

        An agent runs exactly one trial then should exit.
        If the wandb agent wrapper angs after that trial finishes,
        the SLURM job holds a GPU until it hits the hard walltime limit.
        Kill agent jobs old enough to have plausibly finished their trial once
        wandb shows no actively heartbeating run left for the case's project
        """
        elapsed = get_running_job_elapsed_s()
        if not elapsed:
            return
        now = time.monotonic()
        for case in cases:
            if not case.is_hyperparam_case():
                continue
            job_name = self.agent_job_name(case)
            job_elapsed = elapsed.get(job_name)
            if job_elapsed is None or job_elapsed < WATCHDOG_MIN_AGE_S:
                continue
            if now < self._next_agent_check.get(job_name, -math.inf):
                continue
            self._next_agent_check[job_name] = now + config.sweep_poll_interval_s
            try:
                agent_live = has_live_agent_run(self.wandb_project_name(case), self.lock.stamp, AGENT_HEARTBEAT_STALL_S)
            except WANDB_READ_ERRORS as e:
                logger.warning(f"wandb read failed for agent job {job_name}, checking it again at the next poll: {e}")
                continue
            if agent_live:
                continue
            logger.warning(
                f"Agent job {job_name} has run {job_elapsed}s with no actively heartbeating "
                f"wandb run, likely a zombied agent wrapper. Killing so launch_sweep can resubmit.\n"
                f"Case:\t{case}"
            )
            cancel_job(job_name)

    def _kill_long_pending_jobs(self, cases: list[Case]):
        """Cancel jobs stuck PENDING longer than WATCHDOG_PENDING_S where waiting on does not pay off.

        That is a GPU spillover or CPU fallback partition, any case's job can pend there
        indefinitely once other users grab the capacity it was placed on,
        and the primary GPU partition for a case that can also train on CPU.
        Cancelling hands the case back to the normal launch path, where the next pass's LaunchSlots re-decide placement.
        The primary partitions are otherwise exempt:
        jobs there keep their queue position (and accrued age priority)
        instead of cycling to the back every 30 min. A cancelled pending job
        never started training, so its launch attempt is refunded, otherwise a
        busy partition alone could burn MAX_TRAIN_ATTEMPTS and abort the study
        without a single actual training failure. The agent jobs of a case share one name,
        so a cancel forgets every submission of the case (_check_failed_agents).
        """
        fallback = ",".join(p for p in (*config.spillover_partitions, *config.cpu_fallback_partitions) if p and p != config.partition)
        watched = [(fallback, cases)] if fallback else []
        cpu_capable_cases = [case for case in cases if self.training_devices(case) is TrainingDevices.CPU_CAPABLE]
        if cpu_capable_cases and config.partition:
            watched.append((config.partition, cpu_capable_cases))
        for partition, partition_cases in watched:
            pending = get_pending_job_pending_s(partition=partition)
            if not pending:
                continue
            for case in partition_cases:
                train_job_names = [self.train_job_name(case, seed) for seed in range(config.num_seeds)]
                job_names = list(train_job_names)
                if case.is_hyperparam_case():
                    job_names.append(self.agent_job_name(case))
                for job_name in job_names:
                    pending_s = pending.get(job_name)
                    if pending_s is None or pending_s < WATCHDOG_PENDING_S:
                        continue
                    logger.warning(
                        f"Job {job_name} has been pending {pending_s}s on {partition}, "
                        f"cancelling so the orchestration loop can re-queue it.\nCase:\t{case}"
                    )
                    # Scoped to the watched partitions so a same-named job pending elsewhere can never be caught
                    cancel_job(job_name, partition=partition, state="PENDING")
                    # scancel --state=PENDING is a no-op if the job started since
                    # the squeue snapshot, so at worst this refund is one attempt
                    # too generous and the case gets one extra retry
                    if job_name in train_job_names:
                        attempts = self.train_attempts.get(job_name, 0)
                        self.train_attempts[job_name] = max(attempts - 1, 0)
                    else:
                        self.agent_submit_times.pop(job_name, None)

    def training_devices(self, case: Case) -> TrainingDevices:
        """Where the case's training and sweep agents may run (gpu_only_model_types, cpu_only_model_types), GPU only without a cpu_partition."""
        if not config.cpu_partition or case.model_type in config.gpu_only_model_types:
            return TrainingDevices.GPU_ONLY
        if case.model_type in config.cpu_only_model_types:
            return TrainingDevices.CPU_ONLY
        return TrainingDevices.CPU_CAPABLE

    def training_mem(self, case: Case) -> str:
        """The sbatch --mem of the case's training and sweep agent jobs, its model type's in train_mem_by_model_type, else train_mem."""
        return config.train_mem_by_model_type.get(case.model_type, config.train_mem)

    def run_unfinished_cases(self, skip_tuning: bool, enable_parallelism: bool):
        """Loop until every runnable case has a result file.

        Every case trains config.num_seeds seeds, each its own job and seed result (orchestration/seed_results.py).
        Each pass takes one squeue snapshot of this user's job names,
        merges the seeds of every case whose seeds have all finished (merge_seed_results),
        then only picks up the seeds that are actually able to run:
        prereq results on disk and no job for the seed already in flight.
        Blocked and in-flight cases are counted in a single per-pass summary line instead of being visited
        (and logged about) individually. Prereqs are themselves cases in
        self.cases, so a blocked case becomes runnable once its prereq case finishes.
        Nothing needs to recurse into prereq chains here.

        Every training job the study submits is recorded with its job id (submitted_train_jobs).
        A seed whose job has left the queue stays held until RELAUNCH_GRACE_S past the end of that job (slurm_utils.held_job_names).
        Its seed result may already be written but not yet visible across nodes,
        and relaunching in that window submits a duplicate job for a finished seed.
        The hold needs no snapshot to have seen the job, so a seed submitted and finished between two passes is held too.
        A job found in the queue that this orchestrator did not submit, the job of an earlier orchestrator, is recorded and held the same way.
        No seed is launched in the first start_hold_s after the first queue snapshot,
        since such a job may have left the queue just before it, its result not visible yet.
        With parallelism a case still tuning is held until its sweep may be read again (config.sweep_poll_interval_s).

        Borrowed cases (see case_home) are only waited on, their home study trains them.
        The ancestor chain is reloaded every pass, so a reset ancestor stops the loop.
        """
        unfinished = self.get_unfinished_cases()
        launches_held_until = None
        while unfinished:
            self.refresh_lineage()
            self._pass_train_configs = {}
            borrowed = [case for case in unfinished if self.is_borrowed(case)]
            local = [case for case in unfinished if not self.is_borrowed(case)]
            if enable_parallelism:
                running_job_names = get_running_job_names()
                if running_job_names is None:
                    logger.warning("Could not query SLURM job state, waiting before trying again...")
                    time.sleep(ORCHESTRATION_POLL_INTERVAL_S)
                    continue
                self.kill_stuck_jobs(local)
                self._kill_stuck_agents(local)
                self._kill_long_pending_jobs(local)
                held_train_job_names = held_job_names(self.submitted_train_jobs, running_job_names)
                if launches_held_until is None:
                    launches_held_until = time.monotonic() + self.start_hold_s
                    logger.info(
                        f"Launching no seed for {self.start_hold_s} s, "
                        "the results of jobs an earlier orchestrator submitted may not be visible yet"
                    )
            else:
                running_job_names = set()
                held_train_job_names = set()

            runnable = [case for case in local if self.check_prereq_satisfied(case)]
            now = time.monotonic()
            launches_held = launches_held_until is not None and now < launches_held_until
            n_in_flight, n_in_grace = 0, 0
            # Each ready case with the seeds of it to launch
            sweeping, to_launch = [], []
            for case in runnable:
                pending_seeds = self.pending_seeds(case)
                if not pending_seeds:
                    self.merge_seed_results(case)
                    continue
                if enable_parallelism and now < self._next_sweep_poll.get(str(case), -math.inf):
                    sweeping.append(case)
                    continue
                launch_seeds = []
                for seed in pending_seeds:
                    job_name = self.train_job_name(case, seed)
                    if job_name in running_job_names:
                        n_in_flight += 1
                        if job_name not in self.submitted_train_jobs:
                            # The job of an earlier orchestrator, whose seed is held too once the job leaves the queue
                            self.submitted_train_jobs[job_name] = SubmittedJob(None)
                    elif job_name in held_train_job_names or launches_held:
                        n_in_grace += 1
                    else:
                        launch_seeds.append(seed)
                if launch_seeds:
                    to_launch.append((case, launch_seeds))
            n_blocked = len(local) - len(runnable)
            n_ready = sum(len(launch_seeds) for _, launch_seeds in to_launch)
            waiting = Counter(self.case_home(case).name for case in borrowed)
            waiting_summary = "".join(f", {n} waiting on {name}" for name, n in waiting.items())
            logger.opt(colors=True).info(
                f"<bold><green>{len(unfinished)} cases remain</green></bold> "
                f"({n_in_flight} seeds in flight, {n_in_grace} awaiting results, {len(sweeping)} cases tuning, "
                f"{n_ready} seeds of {len(to_launch)} cases ready to launch, {n_blocked} cases blocked on prereqs{waiting_summary})"
            )

            if enable_parallelism:
                self.launch_slots = LaunchSlots()
                self._launch_ready_cases(to_launch, skip_tuning)
                # Sleep for a bit before checking again to avoid spamming slurm
                time.sleep(ORCHESTRATION_POLL_INTERVAL_S)
            else:
                for case, launch_seeds in to_launch:
                    for seed in launch_seeds:
                        # A case still tuning or blocked holds its other seeds, as in _launch_ready_cases
                        if not self.run_case(case, seed, skip_tuning=skip_tuning, enable_parallelism=False):
                            break
                # Nothing runs in the background of a serial run,
                # so only a pass that finished no seed waits (on an ancestor, or between sweep passes)
                finished_this_pass = [
                    case
                    for case, launch_seeds in to_launch
                    if self.result_path(case).exists() or any(self.seed_result_path(case, seed).exists() for seed in launch_seeds)
                ]
                if not finished_this_pass:
                    time.sleep(ORCHESTRATION_POLL_INTERVAL_S)
            unfinished = [case for case in unfinished if not self.result_path(case).exists()]

    def _launch_ready_cases(self, to_launch: list[tuple[Case, list[int]]], skip_tuning: bool):
        """Give each ready seed a partition from the pass's launch_slots and launch it, in the order of _launch_rank.

        The cases still tuning go first, since the most cases wait on them.
        Each reads its wandb project (about 20 s), which every training launch of the pass waits on.
        Among them, and then among the cases that only train,
        a CPU-capable case only takes the primary GPUs the GPU-only cases leave beyond cpu_capable_buffer_gpus,
        and the CPU slots the CPU-only cases leave.
        So it still tries the primary after a GPU-only case found it full, since its GPU buffer may be the smaller one.
        A seed finding no partition holds the remaining cases of its kind asking at least its memory until the next pass,
        and a CPU-capable one finding none holds those CPU-only cases too, since the CPU partitions have no room that size.
        A smaller job of the kind may still fit, so it keeps trying.
        A case that cannot train yet (still tuning, or its prereqs unmet) holds its other seeds.
        """
        launch_order = sorted(to_launch, key=lambda case_seeds: self._launch_rank(case_seeds[0]))
        # The smallest memory request of each kind that found no partition this pass
        held_mem_MB: dict[TrainingDevices, int] = {}
        for case, seeds in launch_order:
            devices = self.training_devices(case)
            mem = self.training_mem(case)
            mem_MB = slurm_mem_MB(mem)
            if mem_MB >= held_mem_MB.get(devices, math.inf):
                continue
            for seed in seeds:
                partition = self.launch_slots.pick(devices, mem)
                if partition is None:
                    logger.info(f"No open slots for the ready {devices.value} cases of {mem} or more, holding them until the next pass")
                    held_kinds = [devices, TrainingDevices.CPU_ONLY] if devices is TrainingDevices.CPU_CAPABLE else [devices]
                    for held_kind in held_kinds:
                        held_mem_MB[held_kind] = min(held_mem_MB.get(held_kind, mem_MB), mem_MB)
                    break
                if not self.run_case(case, seed, skip_tuning=skip_tuning, enable_parallelism=True, partition=partition):
                    break

    def _launch_rank(self, case: Case) -> tuple[bool, bool, int]:
        """Where a ready case goes in a pass's launch order, the cases still tuning first, each kind in DEVICE_LAUNCH_ORDER.

        A case SLURM refused MAX_REFUSALS_IN_FRONT times in a row goes behind all of them.
        """
        devices = self.training_devices(case)
        often_refused = self.refusals_in_a_row[str(case)] >= MAX_REFUSALS_IN_FRONT
        return often_refused, not self._reads_sweep(case), DEVICE_LAUNCH_ORDER.index(devices)

    def _reads_sweep(self, case: Case) -> bool:
        """Whether the case is a hyperparam case without its tuned config yet

        Launching such a case reads its wandb sweep first, and its train config is the base config of its sweep trials,
        which skip_tuning writes as the tuned config.
        """
        return case.is_hyperparam_case() and not self.tuned_config_path(case).exists()

    def run_case(
        self,
        case: Case,
        seed: int,
        skip_tuning: bool,
        enable_parallelism: bool,
        partition: str | None = None,
    ) -> bool:
        """Run one seed of a case of the study, tuning the case's hyperparameters first as needed.

        Returns whether the case is ready to train, so its other seeds may launch too.
        It is not while the case or a prereq is in progress, the orchestration loop tries again later.
        With parallelism the seed's job goes to partition, picked here when None.
        """
        if not self.check_data_requirements(case):
            raise ValueError(f"Case {case} does not have the required data to run. This should have been caught earlier!")
        self._require_local(case)
        # A merged case has no seed results left, its result file is the one to check
        if self.result_path(case).exists():
            logger.warning(f"Case {case} already has results, skipping.")
            return False
        if self.seed_result_path(case, seed).exists():
            logger.warning(f"Seed {seed} of case {case} already has results, skipping.")
            return True
        if not self.check_prereq_satisfied(case):
            logger.debug(f"Case blocked on unmet prereqs, skipping until they finish.\nCase:\t{case}")
            return False
        return self._run_ready_case(case, seed, skip_tuning, enable_parallelism, partition)

    def _run_ready_case(self, case: Case, seed: int, skip_tuning: bool, enable_parallelism: bool, partition: str | None) -> bool:
        """Launch one seed of a case whose prereqs are satisfied, returns whether the case was ready to train."""
        if enable_parallelism and partition is None:
            partition = self.launch_slots.pick(self.training_devices(case), self.training_mem(case))
            if partition is None:
                logger.debug("No resources currently available, waiting before trying again...")
                return False
        if case.is_hyperparam_case() and not self._ensure_hyperparams_ready(case, skip_tuning, enable_parallelism, partition):
            return False
        logger.opt(colors=True).info(f"<bold><cyan>RUNNING CASE, seed {seed}:</cyan></bold>\n{case}")
        self.launch_train(case, seed, enable_parallelism=enable_parallelism, partition=partition)
        return True

    def _ensure_hyperparams_ready(self, case: Case, skip_tuning: bool, enable_parallelism: bool, partition: str | None) -> bool:
        """Ensure tuned config exists. Returns True if ready to proceed to training."""
        self._require_local(case)
        tuned_config_path = self.tuned_config_path(case)
        if tuned_config_path.exists():
            logger.debug(f"Tuned config found at {tuned_config_path}")
            return True
        if skip_tuning:
            logger.info(f"Skipping hyperparameter tuning, writing default config for {case}")
            self.write_tuned_config(case, self.make_train_config(case))
            return True
        # run_unfinished_cases holds the case until then, whether this read succeeds or not
        self._next_sweep_poll[str(case)] = time.monotonic() + config.sweep_poll_interval_s
        try:
            completed_runs, last_progress_at = get_sweep_trials(self.wandb_project_name(case), self.lock.stamp)
            finished_runs = [r for r in completed_runs if is_trained_to_completion(r)]
            min_finished = math.ceil(MIN_FINISHED_FRACTION * config.hyperparam_sweeps)
            if len(completed_runs) < config.hyperparam_sweeps or len(finished_runs) < min_finished:
                logger.info(
                    f"Hyperparameter sweeps incomplete "
                    f"({len(completed_runs)}/{config.hyperparam_sweeps} runs, "
                    f"{len(finished_runs)}/{min_finished} finished)"
                )
                self.launch_sweep(
                    case,
                    enable_parallelism=enable_parallelism,
                    n_completed_runs=len(completed_runs),
                    n_finished_runs=len(finished_runs),
                    last_progress_at=last_progress_at,
                    partition=partition,
                )
                return False
            return self._finalize_sweep(case, enable_parallelism, completed_runs)
        except WANDB_READ_ERRORS as e:
            # A wandb outage or an exhausted rate limit holds this sweep, the orchestrator keeps going
            logger.warning(f"wandb read failed, holding the sweep of case {case} until the next poll: {e}")
            return False

    def _finalize_sweep(self, case: Case, enable_parallelism: bool, completed_runs: list) -> bool:
        """Save best config once sweep runs are done. Returns True if ready."""
        logger.info(f"Hyperparameter sweeps completed with {len(completed_runs)}/{config.hyperparam_sweeps} runs")
        if enable_parallelism:
            # Sweep trials run inside agent jobs, so poll the agent job name.
            # Picking the best config while agents still run would ignore
            # their trials (and the last trials are often the best ones)
            running_jobs = count_running_jobs(self.agent_job_name(case))
            if running_jobs is None:
                logger.info("Could not query the agent jobs, holding the sweep finalization until the next pass")
                return False
            if running_jobs > 0:
                logger.info(f"Found {running_jobs} running agent jobs, waiting for them to complete before proceeding")
                return False
        # Read again now that no agent runs, an agent that exited since the first read would be missing from it
        final_runs, _ = get_sweep_trials(self.wandb_project_name(case), self.lock.stamp)
        # The train config launch_sweep builds the trials from, which holds the types wandb drops
        reference_train_config = self.make_train_config(case)
        try:
            best_train_config = get_best_train_config(final_runs, reference_train_config)
        except SweepHistoryPendingError as e:
            # The trials that ended last are often the best ones, so none is ranked without its history
            logger.info(f"Holding the sweep finalization of case {case} until the next poll: {e}")
            return False
        if best_train_config is None:
            raise RuntimeError(
                f"Hyperparameter sweep for case {case} reports {len(completed_runs)} completed runs "
                f"but no best config could be recovered from wandb project {self.wandb_project_name(case)}. "
                "Only runs trained to completion with a finite val/loss.mean are eligible, "
                "check the project for runs stuck crashing, pruning or diverging."
            )
        self.write_tuned_config(case, best_train_config)
        # The case reads its sweep no more, so nothing holds its training launch
        self._next_sweep_poll.pop(str(case), None)
        # Every trial is over, so their resume checkpoints are no longer needed
        shutil.rmtree(self.sweep_checkpoint_dir(case), ignore_errors=True)
        logger.success(f"Saved best hyperparameter config for {case}")
        return True

    def write_tuned_config(self, case: Case, train_config: TrainConfig):
        """Write train_config as the tuned config of the case, the one every case of its model type merges (_apply_tuned_config)."""
        self._require_local(case)
        tuned_config_path = self.tuned_config_path(case)
        tuned_config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(tuned_config_path, "w") as f:
            yaml.dump(train_config.model_dump(), f, indent=4)

    def launch_sweep(
        self,
        case: Case,
        enable_parallelism: bool = False,
        n_completed_runs: int = 0,
        n_finished_runs: int = 0,
        last_progress_at: float = -math.inf,
        partition: str | None = None,
    ):
        """Launch a wandb hyperparameter sweep for the given case.

        With parallelism, launches at most as many agent jobs as sweep trials still outstanding,
        each agent running one trial (count=1), so no trial past the targets is ever started.
        Outstanding is the larger of the two remaining targets, both net of the agents already running:
        trials to reach hyperparam_sweeps completed runs,
        and trials to reach the quota of trials trained to completion (min_finished) once pruning left it short.
        The cap is the partition's open slots in the pass's launch_slots (LaunchSlots.available),
        and config.max_running_agents agents running or pending per sweep,
        so the bayes search takes in finished trials before it suggests the next ones.
        n_completed_runs, n_finished_runs, last_progress_at: progress of the sweep (_ensure_hyperparams_ready)
        """
        self._require_local(case)
        train_config = self.make_train_config(case)
        # Remove the test_eval_suite_config since that's for final results only.
        # A trial stopped by the wall-clock budget ends preempted, the sweep requeues it,
        # and the next agent resumes it from its own checkpoint subdirectory (popsim keys it by run id).
        # So every trial trains to max_epochs or patience, whatever device and job length it ran on.
        train_config = train_config.model_copy(
            update={
                "test_eval_suite_config": None,
                "max_epochs": min(config.max_epochs, config.hyperparam_max_epochs),
                "resume": True,
                "checkpoint_dir": str(self.sweep_checkpoint_dir(case)),
                "max_wall_seconds": float(config.train_wall_budget_s),
                # Sweep trials are compared on val loss only, one checkpoint like every production seed
                "checkpoint_max_to_keep": 1,
            }
        )
        wandb_project_name = self.wandb_project_name(case)
        try:
            sweep_id = get_sweep_id(wandb_project_name, self.lock.stamp)
        except SweepReadError as e:
            logger.warning(f"{e}\nHolding the agent launches for case {case} until the next pass")
            return
        agent_job_name = self.agent_job_name(case)
        submit_times = self.agent_submit_times.setdefault(agent_job_name, [])
        # One training run per agent
        kwargs_agent = {"count": 1, "entity": config.wandb_entity}

        if not sweep_id:
            logger.info(f"No existing sweep found for case {case}, creating a new sweep")
            sweep_config = {**self.sweep_config(case.model_type), SWEEP_STAMP_KEY: self.lock.stamp}
            sweep_id = wandb.sweep(sweep_config, entity=config.wandb_entity, project=wandb_project_name)

        if enable_parallelism:
            if partition is None:
                partition = config.partition
            running_agents = count_running_jobs(agent_job_name)
            if running_agents is None:
                logger.info(f"Could not query the agent jobs, holding the agent launches for case {case} until the next pass")
                return
            self._check_failed_agents(case, running_agents, last_progress_at)
            min_finished = math.ceil(MIN_FINISHED_FRACTION * config.hyperparam_sweeps)
            outstanding_for_count = config.hyperparam_sweeps - n_completed_runs - running_agents
            outstanding_for_finished = min_finished - n_finished_runs - running_agents
            outstanding_trials = max(outstanding_for_count, outstanding_for_finished)
            mem = self.training_mem(case)
            capacity = self.launch_slots.available(partition, self.training_devices(case), mem)
            agent_room = config.max_running_agents - running_agents
            sweep_jobs = min(capacity, agent_room, outstanding_trials)
            if sweep_jobs <= 0:
                logger.debug(f"No agent jobs needed for case {case} ({running_agents} agents already running)")
                return
            logger.info(f"Launching {sweep_jobs} agent job(s) {agent_job_name} on {partition} for case\n{case}")
            for _ in range(sweep_jobs):
                job_id = launch_agent_parallel(
                    train_config,
                    sweep_id,
                    kwargs_agent,
                    agent_job_name,
                    Path(self.log_dir) / "logs_sweep",
                    partition=partition,
                    mem=mem,
                )
                self._record_submission(case, partition, mem, job_id)
                if job_id is None:
                    break
                submit_time = time.time()
                submit_times.append(submit_time)
        else:
            self._check_failed_agents(case, 0, last_progress_at)
            logger.info("Launching agent serially")
            submit_time = time.time()
            submit_times.append(submit_time)
            launch_agent(train_config, sweep_id, kwargs_agent=kwargs_agent)

    def _record_submission(self, case: Case, partition: str, mem: str, job_id: int | None):
        """Debit the launch slots of the pass by an accepted job of the case, or close the partition and count the refusal without a job_id"""
        if job_id is None:
            self.launch_slots.close(partition)
            self.refusals_in_a_row[str(case)] += 1
        else:
            self.launch_slots.take(partition, mem)
            self.refusals_in_a_row[str(case)] = 0

    def _check_failed_agents(self, case: Case, n_running_agents: int, last_progress_at: float):
        """Raise once more agents of the case failed since its last trial that made progress than one outage can end at once

        An agent failed if it left the queue and no trial finished or was preempted since its submission.
        That covers a trial that crashes and a job that never starts one.
        Only the agents this process submitted count, so a study launched again after a fix starts from none,
        and so does the next orchestrator of a study that was stopped here by several outages.
        n_running_agents: agents of the case still in the queue
        last_progress_at: Unix time the last trial finished or was preempted (wandb_utils.SweepTrials)
        """
        agent_job_name = self.agent_job_name(case)
        submit_times = self.agent_submit_times.setdefault(agent_job_name, [])
        submit_times[:] = [submit_time for submit_time in submit_times if submit_time > last_progress_at]
        n_failed_agents = len(submit_times) - n_running_agents
        most_agents_at_once = min(config.max_running_agents, config.hyperparam_sweeps)
        n_failed_allowed = max(MAX_TRAIN_ATTEMPTS, most_agents_at_once)
        if n_failed_agents > n_failed_allowed:
            raise RuntimeError(
                f"{n_failed_agents} sweep agents of case {case} failed since its last finished trial, at most {n_failed_allowed} may. "
                f"Their logs are in {Path(self.log_dir) / 'logs_sweep'}, "
                f"the trials in wandb project {self.wandb_project_name(case)}"
            )

    def launch_train(self, case: Case, seed: int, enable_parallelism: bool = False, partition: str | None = None):
        """Launch the job of one seed of the given case.

        The job trains the seed and tests its best checkpoint.
        For a case whose seeds are merged already (its result file was deleted, as clean_results does) it only tests:
        the checkpoints are the ones the dependents of the case restored, so they are never trained further.
        A job reads that state again when it starts (launch_train_parallel).
        """
        if case.is_impossible():
            raise ValueError(
                f"Case {case} is not a possible case to run, check the logic in the Case dataclass to see why this is. This should have been caught earlier!"
            )
        self._require_local(case)

        # Only reached when no seed result exists and no job for this seed is
        # in flight or held (see run_unfinished_cases), so every call is a fresh (re)launch.
        # More than MAX_TRAIN_ATTEMPTS launches means the seed fails every time.
        # Exception: a relaunch whose latest checkpoint advanced since the last
        # launch is a resume of a wall-clock-limited job making real progress,
        # so the attempt counter resets rather than counting toward the cap
        train_job_name = self.train_job_name(case, seed)
        attempts = self.train_attempts.get(train_job_name, 0)
        latest_epoch = self.latest_checkpoint_epoch(case, seed)
        prev_epoch = self.train_attempt_epochs.get(train_job_name)
        if latest_epoch is not None and (prev_epoch is None or latest_epoch > prev_epoch):
            attempts = 0
        self.train_attempt_epochs[train_job_name] = latest_epoch
        if attempts >= MAX_TRAIN_ATTEMPTS:
            train_log_path = self.train_log_path(case, seed)
            summary = (
                f"ABORTING STUDY: seed {seed} of a case failed training {attempts} times without producing a result.\n"
                f"Case:      {case}\n"
                f"Job name:  {train_job_name}\n"
                f"Train log: {train_log_path}\n"
                f"(attempts append to the same log, separated by '=== ... job <id> start ===' lines)\n"
                f"Other unfinished cases were not attempted further. Fix the case or remove it, then rerun."
            )
            logger.critical(summary)
            raise RuntimeError(summary)
        self.train_attempts[train_job_name] = attempts + 1

        case_model_dir = self.trained_model_dir(case)
        test_only = seeds_merged(case_model_dir, CHECKPOINT_FORMAT)
        launch_kind = "TEST OF THE KEPT CHECKPOINT" if test_only else "TRAINING"
        logger.opt(colors=True).info(f"<bold><red>LAUNCHING {launch_kind} for seed {seed} of case\n{case}</red></bold>")

        # Every seed of a case launched in one pass shares its train config
        case_train_config = self._pass_train_configs.get(str(case))
        if case_train_config is None:
            case_train_config = self.make_train_config(case)
            self._pass_train_configs[str(case)] = case_train_config
        train_config = self._seeded_train_config(case_train_config, case, seed)
        seed_result_path = self.seed_result_path(case, seed)
        if enable_parallelism:
            if partition is None:
                partition = config.partition
            logger.info(f"Launching job {train_job_name} for case\n{case}")
            mem = self.training_mem(case)
            job_id = launch_train_parallel(
                train_config,
                train_job_name,
                seed_result_path,
                self.result_path(case),
                case_model_dir,
                self.train_log_path(case, seed),
                partition=partition,
                mem=mem,
            )
            if job_id is None:
                # Nothing ran, so a rejected submission does not count toward MAX_TRAIN_ATTEMPTS
                self.train_attempts[train_job_name] = attempts
            else:
                self.submitted_train_jobs[train_job_name] = SubmittedJob(job_id)
            self._record_submission(case, partition, mem, job_id)
        elif test_only:
            seed_ds = tested_seed_result(train_config)
            write_netcdf_atomic(seed_ds, seed_result_path)
        else:
            logger.info("Launching training serially")
            history_logger = SeedHistoryLogger(train_config.checkpoint_dir)
            trainer, _, _, _, result_dict = launch_train(train_config, logger=history_logger)
            if result_dict is None:
                logger.info("Training stopped at the wall-clock budget before finishing, relaunch to resume from the latest checkpoint.")
                return
            seed_ds = seed_result(trainer, result_dict)
            write_netcdf_atomic(seed_ds, seed_result_path)

    def _seeded_train_config(self, train_config: TrainConfig, case: Case, seed: int) -> TrainConfig:
        """train_config as one seed of the case trains it.

        The seed sets the model initialization and the training shuffle.
        It also restores seed s of every case the run restores from,
        the pretrain twin (transfer_checkpoint) and each submodule prereq (submodules),
        so the seed spread holds theirs too.
        Only the direct submodules are repointed, a seed s submodule checkpoint already holds its own seed s submodules.
        Each seed trains into its own checkpoint dir, keeping only its best checkpoint beside the latest one it resumes from.
        It stops cleanly at the wall-clock budget, so the next launch can continue.
        """
        model_init_config = {**train_config.model_init_config, "prng_seed": seed}
        transfer_checkpoint = model_init_config.get("transfer_checkpoint")
        if transfer_checkpoint:
            seed_transfer_dir = _seed_checkpoint_dir(transfer_checkpoint, seed)
            model_init_config["transfer_checkpoint"] = str(seed_transfer_dir)
        if "submodules" in model_init_config:
            seeded_submodules = {}
            for name, submodule_config in model_init_config["submodules"].items():
                seed_submodule_dir = _seed_checkpoint_dir(submodule_config.checkpoint_dir, seed)
                seeded_submodules[name] = submodule_config.model_copy(update={"checkpoint_dir": str(seed_submodule_dir)})
            model_init_config["submodules"] = seeded_submodules
        dataloader_config = {**train_config.dataloader_config, "shuffle_seed": seed}
        return train_config.model_copy(
            update={
                "model_init_config": model_init_config,
                "dataloader_config": dataloader_config,
                "checkpoint_dir": str(self.seed_model_dir(case, seed)),
                "checkpoint_max_to_keep": 1,
                "resume": True,
                "max_wall_seconds": float(config.train_wall_budget_s),
            }
        )

    def merge_seed_results(self, case: Case) -> None:
        """Fold the finished seeds of a case into its result file and keep the best checkpoint of every seed.

        The best checkpoint of the best seed is copied up into trained_model_dir(case),
        the dir every unseeded restore of the case reads (the sweep trials of a case restoring this one).
        Each seed dir keeps its best checkpoint, the one seed s of a case restoring this one reads (_seeded_train_config),
        and its history file, which a seed tested again reads (seed_results.seed_result).
        Everything else in a seed dir is deleted, the resume checkpoints among it.
        Every step is skipped once done, so a merge cut short reruns cleanly at the next pass.
        The result file is written last, it marks the case finished.

        A seed job on another node writes its checkpoint, and this node may not see the file yet when the seed result is there.
        So the merge first looks for the best checkpoint of every seed:
        while one is not visible and its seed result is younger than RELAUNCH_GRACE_S, nothing is merged and the next pass looks again.
        Past that age the checkpoint is lost, and the merge raises FileNotFoundError.
        """
        self._require_local(case)
        per_seed = {}
        for seed in range(config.num_seeds):
            seed_result_path = self.seed_result_path(case, seed)
            per_seed[seed] = xr.load_dataset(seed_result_path)
        case_ds = aggregate_seed_results(per_seed)
        best_seed = int(case_ds.attrs[BEST_SEED_ATTR])
        best_epoch = int(per_seed[best_seed].attrs[SEED_BEST_EPOCH_ATTR])
        best_checkpoint_path = checkpoint_step_path(self.trained_model_dir(case), best_epoch, CHECKPOINT_FORMAT)
        seed_best_checkpoint_paths = {}
        for seed, seed_ds in per_seed.items():
            seed_model_dir = self.seed_model_dir(case, seed)
            seed_best_epoch = int(seed_ds.attrs[SEED_BEST_EPOCH_ATTR])
            seed_best_checkpoint_paths[seed] = checkpoint_step_path(seed_model_dir, seed_best_epoch, CHECKPOINT_FORMAT)
        unseen_seeds = [seed for seed in per_seed if not seed_best_checkpoint_paths[seed].exists()]
        time_now = time.time()
        for seed in unseen_seeds:
            seed_result_path = self.seed_result_path(case, seed)
            seed_result_stat = seed_result_path.stat()
            seed_result_age_s = time_now - seed_result_stat.st_mtime
            if seed_result_age_s >= RELAUNCH_GRACE_S:
                raise FileNotFoundError(
                    f"Seed {seed} of case {case} has a result written {seed_result_age_s:.0f} s ago, "
                    f"but its best checkpoint {seed_best_checkpoint_paths[seed]} does not exist"
                )
        if len(unseen_seeds) > 0:
            unseen_checkpoint_paths = [str(seed_best_checkpoint_paths[seed]) for seed in unseen_seeds]
            logger.info(f"Holding the merge of case {case} until the next pass, not visible yet: {unseen_checkpoint_paths}")
            return
        if not best_checkpoint_path.exists():
            _copy_path_atomic(seed_best_checkpoint_paths[best_seed], best_checkpoint_path)
        for seed in per_seed:
            seed_model_dir = self.seed_model_dir(case, seed)
            seed_kept_paths = (seed_best_checkpoint_paths[seed], seed_model_dir / SEED_HISTORY_FILE)
            for seed_path in seed_model_dir.iterdir():
                if seed_path not in seed_kept_paths:
                    _remove_path(seed_path)
        write_netcdf_atomic(case_ds, self.result_path(case))
        for seed in per_seed:
            self.seed_result_path(case, seed).unlink(missing_ok=True)
        logger.info(f"Merged the {len(per_seed)} seeds of case {case}, seed {best_seed} has the lowest validation loss")

    ##############
    # COLLECTION #
    ##############
    @staticmethod
    def _summarize_case_errors(ds: xr.Dataset) -> xr.Dataset:
        """Reduce a case's result dataset to scalar error statistics.

        Reads the four error variables every study's test eval suite writes (error_{abs,rel}_{shot,ts})
        and emits err_E_D_S scalars where
        E is 'abs' or 'rel',
        D is 'shot' or 'ts',
        S is one of mean, std, med, p25, p75, min, max.
        Each statistic is computed per seed, one case score per seed,
        then reduced by seed_statistics to err_E_D_S (the seed mean), err_E_D_S_best and err_E_D_S_seed_std.
        The errors skip the diverged timeslices, so diverged_ts_mean and diverged_shot_mean ride along,
        the fraction of the timeslices that diverged and of the shots with a diverged timeslice.

        The per-timeslice stats only count timeslices that advance the shot
        clock: the padded rollout tail repeats each shot's final timeslice
        (roughly 40 percent of the array entries in practice), which would
        otherwise weight the per-ts stats heavily toward shot-end error. The
        per-shot integrals need no masking because the padded repeats have
        near-zero dt and contribute nothing to the trapezoid.
        """
        real = real_timeslice_mask(ds["time"])
        errors = {
            "abs_shot": ds["error_abs_shot"],
            "rel_shot": ds["error_rel_shot"],
            "abs_ts": ds["error_abs_ts"].where(real),
            "rel_ts": ds["error_rel_ts"].where(real),
        }
        per_seed = {}
        for error_name, error in errors.items():
            # Every dim but the seeds is reduced, each seed keeps its own statistics
            error_flat = error.stack(point=[dim for dim in error.dims if dim != SEED_DIM])
            per_seed[f"err_{error_name}_mean"] = error_flat.mean("point")
            per_seed[f"err_{error_name}_std"] = error_flat.std("point")
            per_seed[f"err_{error_name}_med"] = error_flat.median("point")
            per_seed[f"err_{error_name}_p25"] = error_flat.quantile(0.25, dim="point").drop_vars("quantile")
            per_seed[f"err_{error_name}_p75"] = error_flat.quantile(0.75, dim="point").drop_vars("quantile")
            per_seed[f"err_{error_name}_min"] = error_flat.min("point")
            per_seed[f"err_{error_name}_max"] = error_flat.max("point")
        diverged_ts = ds["error_diverged_ts"].where(real)
        diverged_shot = diverged_ts.max(TIME_DIM)
        per_seed["diverged_ts_mean"] = diverged_ts.mean((EPISODE_DIM, TIME_DIM))
        per_seed["diverged_shot_mean"] = diverged_shot.mean(EPISODE_DIM)
        # Only the seed index survives as a coordinate
        per_seed_ds = xr.Dataset(per_seed).reset_coords(drop=True)
        return seed_statistics(per_seed_ds, int(ds.attrs[BEST_SEED_ATTR]))

    def write_collected_results(self, enable_parallelism: bool) -> None:
        """Collect the results of every finished case into collected_results.nc.

        With parallelism the collection runs as a CPU job of its own (slurm_utils.launch_collect_results_job),
        its COLLECT_PROCESSES processes reading the result files while the orchestrator waits for the file.
        A job SLURM refuses, or one that ends without writing the file, falls back to collecting here.
        The file of an earlier run goes first: it may cover another grid, and the wait for the job ends once a file exists.
        """
        self.collected_results_path().unlink(missing_ok=True)
        if enable_parallelism and self._collect_results_in_job():
            return
        ds_final = self.collect_results()
        if not ds_final.data_vars:
            raise RuntimeError(f"Study {self.name} has no case result to collect, check its [datasets] table and the logs above")
        write_netcdf_atomic(ds_final, self.collected_results_path())

    def _collect_results_in_job(self) -> bool:
        """Run collect_results in a job of its own and wait for collected_results.nc, returns whether the job wrote it.

        The job counts as failed once it has left the queue and RELAUNCH_GRACE_S has passed since its end (slurm_utils.held_job_names).
        """
        collected_results_path = self.collected_results_path()
        job_id = launch_collect_results_job(self, COLLECT_PROCESSES)
        if job_id is None:
            logger.warning("SLURM refused the collection job, collecting the results here instead")
            return False
        job_name = self.collect_job_name()
        submitted_jobs = {job_name: SubmittedJob(job_id)}
        logger.info(f"Collecting the case results in job {job_id}, waiting for {collected_results_path}")
        while not collected_results_path.exists():
            time.sleep(COLLECT_POLL_INTERVAL_S)
            running_job_names = get_running_job_names()
            if running_job_names is None or job_name in running_job_names:
                continue
            held_names = held_job_names(submitted_jobs, running_job_names)
            if job_name not in held_names and not collected_results_path.exists():
                logger.error(f"Collection job {job_id} ended without writing {collected_results_path}, collecting the results here instead")
                return False
        return True

    def restore_trainer(self, case: Case, seed: int, restore_best_checkpoint: bool = True) -> tuple[Trainer, DataLoader]:
        """Build the trainer of one seed of a case and its test dataloader, with the best checkpoint of the seed restored

        The run is built from the seeded train config, so its model init and every restore inside it
        (the pretrain twin, the submodules) are the ones seed s trained with.
        With restore_best_checkpoint False the trainer holds the model as model_init built it, before any training.
        Nothing is written: a missing seed dir raises FileNotFoundError.
        """
        seed_model_dir = self.seed_model_dir(case, seed)
        if not seed_model_dir.is_dir():
            raise FileNotFoundError(f"Seed {seed} of case {case} has no checkpoint dir at {seed_model_dir}")
        case_train_config = self.make_train_config(case)
        seeded_train_config = self._seeded_train_config(case_train_config, case, seed)
        # Built without resuming, so restore_best_checkpoint False leaves the model as model_init built it
        train_config = seeded_train_config.model_copy(update={"resume": False})
        trainer, _, _, test_dl = build_train_run(train_config)
        if restore_best_checkpoint:
            trainer.restore_best_checkpoint()
        return trainer, test_dl

    @classmethod
    def case_coord_names(cls) -> tuple[str, ...]:
        """Coords describing which case a record belongs to: case_idx, every case-grid axis, and EVERY_ORDER_COORD"""
        return ("case_idx", *cls.Config.case_axes(), EVERY_ORDER_COORD)

    @functools.cached_property
    def base_order_shot_counts(self) -> set[int]:
        """Target shot counts the grid holds in the base order alone, where every order picks the same shots (make_cases)"""
        orders_by_count = defaultdict(set)
        for case in self.cases:
            orders_by_count[case.num_target_shots].add(case.target_shot_order)
        return {shot_count for shot_count, orders in orders_by_count.items() if orders == {BASE_TARGET_SHOT_ORDER}}

    def case_coords(self, case_idx: int, case: Case) -> dict:
        """Build the per-case coordinate values for collect_results."""
        coords = {}
        for name in self.case_coord_names():
            if name == "case_idx":
                coords[name] = case_idx
            elif name == EVERY_ORDER_COORD:
                coords[name] = case.num_target_shots in self.base_order_shot_counts
            elif name == "training_data":
                coords[name] = str(case.training_data)
            elif name == "domain_adaptation":
                # Normalize None -> "none" so the coord stays string-typed
                coords[name] = case.domain_adaptation if case.domain_adaptation is not None else "none"
            else:
                coords[name] = getattr(case, name)
        return coords

    def collect_results(self) -> xr.Dataset:
        """Collect scalar summary statistics per case (one row per case).

        Default implementation for the scalar-summary studies (power balance, transport).
        The profile study overrides it with a per-shot long form.

        Dims: case_idx
        Coords (along case_idx): the case_coord_names fields of each case
        Data variables (along case_idx): err_E_D_S where E is 'abs' or 'rel', D is
        'shot' (time-integrated per shot) or 'ts' (per timeslice), and S is one of
        mean, std, med, p25, p75, min, max. E.g. err_abs_shot_mean, err_rel_ts_p75.
        diverged_D_mean is the diverged fraction (see _summarize_case_errors).
        """
        finished_cases = [(case_idx, case) for case_idx, case in enumerate(self.cases) if self.result_path(case).exists()]
        result_paths = [self.result_path(case) for _, case in finished_cases]
        summaries = map_result_files(summarize_result_file, result_paths)
        results = []
        for (case_idx, case), summary in zip(finished_cases, summaries, strict=True):
            case_coords = self.case_coords(case_idx, case)
            results.append(summary.assign_coords(case_coords))

        if not results:
            logger.warning("No case results found to collect!")
            return xr.Dataset()

        # coords="different" stacks the per-case scalar coords along case_idx.
        # compat pinned explicitly, the xarray default is changing to
        # "override" which is incompatible with coords="different"
        return xr.concat(results, dim="case_idx", coords="different", compat="equals")

    def run_analysis(self, enable_parallelism: bool, item_names: tuple[str, ...], cases: list[Case], recompute: bool) -> None:
        """Compute the metric items of the cases, then collect, plot, and tabulate the whole grid (study-specific).

        item_names are the metric items to compute where missing (orchestration.case_metrics),
        cases the cases to compute them for, the finished ones among them.
        recompute first deletes what this study holds of those items for those cases (case_analysis.run_case_analysis).
        """
        raise NotImplementedError

    def _visualize_data(self):
        self.DATA_VISUALIZATION.hazard_extrapolation(self.figure_dir)
        self.DATA_VISUALIZATION.target_shot_orders(self.figure_dir)
        self.DATA_VISUALIZATION.domain_overlap(self.figure_dir)

    @classmethod
    def run_study(
        cls,
        config: CaseGridConfig | str | Path,
        enable_parallelism: bool | None = False,
        skip_tuning: bool | None = True,
        skip_visualization: bool | None = False,
        clean_sweeps: bool | None = False,
        clean_models: bool | None = False,
        clean_results: bool | None = False,
        clean_figures: bool | None = False,
    ):
        """
        Go from datasets to collected results and figures in one command.

        Requires the dataset paths in the config TOML or environment variables.
        No dataset ships with this repository, build each device's store with `transport_study/datasets/` (see dataset_creation.md).

        *"I hardly lifted a finger" - Engi B*

        Parameters
        ----------
        config : CaseGridConfig | str | Path
            The study config, or a path to its TOML file.
        enable_parallelism : bool | None
            If false, runs the entire study sequentially in one process.
            If true, submits independent training steps with SLURM up to configurable resource limits.
            The idea is you would periodically call this 'run_study' function, and it checks what models still need to be trained and submit jobs for those, until eventually all models are trained and all results are computed.
        skip_tuning : bool | None
            If True, skip hyperparameter tuning steps.
        skip_visualization : bool | None
            If True, skip data visualization steps.
        clean_sweeps : bool | None
            If True, delete any existing wandb sweeps for this project before running.
        clean_models : bool | None
            If True, delete any existing trained models in the working directory before running.
            Also deletes the results and the config lock, so the study starts over under the current config.
            Its sweeps carry the stamp of the deleted lock, so every model type is tuned again.
        clean_results : bool | None
            If True, delete any existing results in the working directory before running.
            Keeps the models and the config lock: a case whose seeds were merged tests the kept best checkpoint of each seed again,
            without training, and a case not merged yet resumes training.
        clean_figures : bool | None
            If True, delete any existing figures in the figure directory before running.
        """
        # Parse with the concrete Config subclass so the local `config` name holds a
        # real config object (it shadows the module-level proxy)
        if isinstance(config, (str, Path)):
            config = cls.Config.from_toml(Path(config))
        _open_run(config, "run_study", bool(enable_parallelism))

        cls.clean_working_dir(
            config,
            enable_parallelism=bool(enable_parallelism),
            clean_models=bool(clean_models),
            clean_results=bool(clean_results),
            clean_figures=bool(clean_figures),
        )
        study = cls(config)
        study.record_case_grid()
        study.warn_changed_code()
        study.setup_directories(
            enable_parallelism=bool(enable_parallelism),
            skip_tuning=bool(skip_tuning),
            skip_visualization=bool(skip_visualization),
            clean_sweeps=bool(clean_sweeps),
        )

        # The files of an earlier run, possibly over another grid, never stand in for this run's
        collected_metrics_paths = [study.collected_metrics_path(item_name) for item_name in cls.METRIC_ITEMS]
        for stale_path in (study.collected_results_path(), *collected_metrics_paths, study.study_complete_path()):
            stale_path.unlink(missing_ok=True)

        if not skip_visualization:
            logger.opt(colors=True).info("<bold><magenta>DATA VISUALIZATION</magenta></bold>")
            study._visualize_data()

        # Returns at once when every case already has a result
        logger.opt(colors=True).info("<bold><magenta>ORCHESTRATION</magenta></bold>")
        study.run_unfinished_cases(skip_tuning=bool(skip_tuning), enable_parallelism=bool(enable_parallelism))
        study.write_collected_results(enable_parallelism=bool(enable_parallelism))

        study.run_analysis(bool(enable_parallelism), cls.METRIC_ITEMS, study.cases, recompute=False)
        study.study_complete_path().touch()

    @classmethod
    def run_metrics(
        cls,
        config: CaseGridConfig | str | Path,
        items: str | tuple[str, ...] | None = None,
        cases: str = "*",
        recompute: bool | None = False,
        enable_parallelism: bool | None = False,
    ):
        """
        Compute metric items of the finished cases of a study, then rewrite its collected metrics, figures, and tables.

        Nothing is trained and no result file of a case is written: an item is computed from the result file of a case and cached in a separate file.
        A new item is one call, and so is a changed one with recompute.
        The collected results are rewritten too, over the case grid of this config.
        Refuses while any job of the study is queued or running.

        Parameters
        ----------
        config : CaseGridConfig | str | Path
            The study config, or a path to its TOML file.
        items : str | tuple[str, ...] | None
            The metric items to compute (METRIC_ITEMS of the study), every one of them when None.
            An item a case already holds is left as it is.
        cases : str
            Shell-style pattern of the case names to compute the items for, every case by default.
            The collected metrics, figures, and tables still cover the whole case grid.
        recompute : bool | None
            If True, delete the caches this study holds of these items for the matched cases first,
            and with the stage item their case reports, which are ranked by the scores it aggregates.
            A borrowed case then reads the cache of its home study where there is one: recompute that one in its home study.
        enable_parallelism : bool | None
            If True, one SLURM analysis job per case computes its missing items, else this process computes them.
        """
        if isinstance(config, (str, Path)):
            config = cls.Config.from_toml(Path(config))
        config_lock_path = Path(config.working_dir_base) / config.study_name / CONFIG_LOCK_FILENAME
        if not config_lock_path.exists():
            raise FileNotFoundError(f"Study {config.study_name} has no config lock at {config_lock_path}, run_study creates the study")
        _open_run(config, "run_metrics", bool(enable_parallelism))
        study_job_names = _queued_study_job_names(config)
        if study_job_names:
            raise RuntimeError(
                f"Study {config.study_name} has jobs queued or running, its metrics are computed once they are gone:\n"
                + "\n".join(study_job_names)
            )

        if items is None:
            item_names = cls.METRIC_ITEMS
        elif isinstance(items, str):
            item_names = (items,)
        else:
            item_names = tuple(items)
        unknown_item_names = [item_name for item_name in item_names if item_name not in cls.METRIC_ITEMS]
        if unknown_item_names:
            raise ValueError(f"{cls.__name__} has no metric items {unknown_item_names}, it has {list(cls.METRIC_ITEMS)}")

        study = cls(config)
        study.warn_changed_code()
        matched_cases = [case for case in study.cases if fnmatch.fnmatchcase(str(case), cases)]
        if not matched_cases:
            raise ValueError(f"No case of study {study.name} matches {cases!r}")
        logger.info(f"Metric items {list(item_names)} for {len(matched_cases)} of {len(study.cases)} cases")

        # The tables join the collected results to the collected metrics by case_idx, so both are written over the grid of this config
        study.write_collected_results(enable_parallelism=bool(enable_parallelism))
        study.run_analysis(bool(enable_parallelism), item_names, matched_cases, recompute=bool(recompute))

    @classmethod
    def reset_study(cls, config: CaseGridConfig | str | Path) -> None:
        """Start a study over from a clean slate, ready for run_study.

        Deletes the whole working dir (models, results, figures, logs and the config lock)
        and the wandb sweeps of the study's own hyperparam cases, then writes a fresh config lock.
        Refuses while any job of the study is queued or running.
        Reset a lineage root-first, so each child's fresh lock records its parent's fresh stamp
        and no child orchestrator can open a parent lock that is about to be replaced.

        Parameters
        ----------
        config : CaseGridConfig | str | Path
            The study config, or a path to its TOML file.
        """
        if isinstance(config, (str, Path)):
            config = cls.Config.from_toml(Path(config))
        study_job_names = _queued_study_job_names(config)
        if study_job_names:
            raise RuntimeError(
                f"Study {config.study_name} has jobs queued or running, cancel them before resetting it:\n" + "\n".join(study_job_names)
            )
        # The old working dir is set aside while the fresh study checks its lineage,
        # so a parent that was not reset first, a locked field that differs, or sweeps that cannot be deleted leave it in place.
        # A set-aside dir without a working dir is a reset that was interrupted, still the study
        working_dir = Path(config.working_dir_base) / config.study_name
        previous_dir = working_dir.with_name(f"{config.study_name}{PREVIOUS_WORKING_DIR_SUFFIX}")
        if previous_dir.exists() and not working_dir.exists():
            previous_dir.rename(working_dir)
        shutil.rmtree(previous_dir, ignore_errors=True)
        if working_dir.exists():
            working_dir.rename(previous_dir)
        try:
            study = cls(config)
            # The old sweeps go before the old dir, so a failed wandb cleanup restores the study to reset it again
            study.setup_directories(clean_sweeps=True)
        except BaseException:
            shutil.rmtree(working_dir, ignore_errors=True)
            if working_dir.exists():
                # An open file (NFS keeps a stub) blocks the removal, the fresh dir moves out of the way instead
                working_dir.rename(working_dir.with_name(f"{config.study_name}.failed_{new_stamp()}"))
            if previous_dir.exists():
                previous_dir.rename(working_dir)
            raise
        shutil.rmtree(previous_dir, ignore_errors=True)

    def __init__(self, cfg: str | Path | CaseGridConfig):
        """
        Initialize this study from its Config object or a path to its TOML file.
        Dataset paths come from the global config's dataset_paths
        (TOML [datasets] table, with the PTPS_DATASET_PATHS JSON env var as defaults).
        """
        # load_config(Path) only knows how to build the base StudyConfig,
        # which forbids this study's extra fields, so parse with the subclass
        if isinstance(cfg, (str, Path)):
            cfg = self.Config.from_toml(Path(cfg))
        _load_study_config(cfg)

        self.name = config.study_name
        # Launch counter per seed (train job name -> count) backing MAX_TRAIN_ATTEMPTS
        self.train_attempts: dict[str, int] = {}
        # Latest-checkpoint epoch per seed (train job name) as of its last launch.
        # A relaunch whose checkpoint advanced past this is a resume making progress, not a failure
        self.train_attempt_epochs: dict[str, int | None] = {}
        # Submissions of each case (str(case)) SLURM refused since it last accepted one (_launch_rank)
        self.refusals_in_a_row: Counter[str] = Counter()
        # Submission times of the sweep agents of each case (agent job name) since its last finished or preempted trial (_check_failed_agents)
        self.agent_submit_times: dict[str, list[float]] = {}
        # Measured batches per epoch per loader config,
        # so repeated make_train_config calls do not reread the records (see batches_per_epoch)
        self._batches_per_epoch_cache: dict[str, int] = {}
        # training_pool_shots per device
        self._training_pool_shots: dict[str, np.ndarray] = {}
        # training_loss_statistics per training-data selection
        self._training_statistics_cache: dict[tuple, dict[str, dict]] = {}
        # The next time each tuning case's sweep progress (str(case))
        # and each agent job's liveness (job name) may be read from wandb again
        self._next_sweep_poll: dict[str, float] = {}
        self._next_agent_check: dict[str, float] = {}
        # Every training job this orchestrator submitted or found in the queue, by job name, until it is resolved (slurm_utils.held_job_names)
        self.submitted_train_jobs: dict[str, SubmittedJob] = {}
        # How long the training loop and the analysis fan-out launch nothing after their first queue snapshot:
        # a job an earlier orchestrator submitted may have left the queue just before it, its results not visible yet
        self.start_hold_s: float = RELAUNCH_GRACE_S
        # The open slots of the current orchestration pass, debited per accepted job (see _launch_ready_cases).
        # It queries nothing until a job needs a partition, and every parallel pass starts a fresh one
        self.launch_slots = LaunchSlots()
        # make_train_config of every case launched in the current pass, which all its seeds share
        self._pass_train_configs: dict[str, TrainConfig] = {}

        self.working_dir = Path(config.working_dir_base) / self.name
        self.model_dir = self.working_dir / "models"
        self.result_dir = self.working_dir / "results"
        self.figure_dir = self.working_dir / "figures"
        self.log_dir = self.working_dir / "logs"

        self.working_dir.mkdir(parents=True, exist_ok=True)
        # Ancestor grids are rebuilt only when their recorded axes change, see _load_archive
        self._ancestor_case_names: dict[tuple, frozenset[str]] = {}
        parent = self._load_parent_archive()
        self.lock = self._open_config_lock(parent)
        self.cases = self.make_cases(config.get_instance())
        self.archive = StudyArchive(
            name=self.name,
            working_dir=self.working_dir,
            stamp=self.lock.stamp,
            parent=parent,
            case_names=frozenset(str(case) for case in self.cases),
            code_commits=self.lock.code_commits,
        )
        # str(case) -> the study it lives in, cleared whenever the ancestor chain is reloaded
        self._case_homes: dict[str, StudyArchive] = {}

        logger.info("INITIALIZING STUDY")
        logger.info(f"Study name: {self.name}")
        logger.info(f"Working directory base: {config.working_dir_base}")
        logger.info(f"Total number of cases: {len(self.cases)}")
        if parent is not None:
            homes = Counter(self.case_home(case).name for case in self.cases)
            logger.info(f"Case homes: {dict(homes)} ({homes[self.name]} train here, the rest are borrowed)")
        logger.info(f"Target pivot shot: {config.target_pivot_shot}, test side {config.target_test_side}")
        logger.info(f"Dataset paths: {config.dataset_paths}")
        logger.info(f"Target device: {config.target_device}")
        for axis_field in config.fields_with_role(FieldRole.CASE_AXIS):
            logger.info(f"{axis_field}: {getattr(config, axis_field)}")

    def _open_config_lock(self, parent: StudyArchive | None) -> ConfigLock:
        """Check the current config against the study's config lock, or write the lock on the study's first run.

        The lock pins the identity and locked fields (see transport_study/config.py),
        so a run under a different setup raises instead of mixing its results with the existing ones.
        A lock is only ever created over an empty study, so deleting one by hand can never vouch for stale results.
        """
        lock_path = self.working_dir / CONFIG_LOCK_FILENAME
        if not lock_path.exists():
            stale_dirs = [directory for directory in (self.model_dir, self.result_dir) if directory.exists() and any(directory.iterdir())]
            if stale_dirs:
                raise RuntimeError(
                    f"Study {self.name} has no config lock, but {[str(d) for d in stale_dirs]} hold artifacts of an unknown setup.\n"
                    "Start the study over with clean_models, or with reset_study for a parallel study."
                )
            lock = ConfigLock(
                config=config.get_instance(),
                study_type=self.STUDY_TYPE,
                stamp=new_stamp(),
                parent_stamp=parent.stamp if parent is not None else None,
                code_commits=code_commits(),
            )
            write_config_lock(lock_path, lock)
            # Batch counts recorded under an earlier setup or dataset do not carry over to a fresh lock
            (self.working_dir / BATCHES_PER_EPOCH_FILENAME).unlink(missing_ok=True)
            return lock

        lock = read_config_lock(lock_path, config.get_instance(), self.STUDY_TYPE)
        changed = config.differing_fields(lock.config, FieldRole.IDENTITY, FieldRole.LOCKED)
        if changed:
            details = "\n".join(f"  {name}: locked {getattr(lock.config, name)!r}, now {getattr(config, name)!r}" for name in changed)
            raise RuntimeError(
                f"Study {self.name} was locked under a different config, these fields changed:\n{details}\n"
                "Revert them, or start the study over under the new config with clean_models, or with reset_study for a parallel study."
            )
        if parent is not None:
            self._check_parent_stamp(self.name, lock.parent_stamp, parent)
        return lock

    def record_case_grid(self) -> None:
        """Rewrite the config lock when the case-grid axes changed, so it records the grid of the latest orchestrator run.

        Descendant studies read that record to know which cases this study will train.
        Only run_study calls this, analysis jobs and plotting entry points never change the record.
        """
        current = config.get_instance()
        if not current.differing_fields(self.lock.config, FieldRole.CASE_AXIS):
            return
        self.lock = replace(self.lock, config=current)
        write_config_lock(self.working_dir / CONFIG_LOCK_FILENAME, self.lock)

    def warn_changed_code(self) -> None:
        """Warn for every study of the lineage whose config lock was created on other code than the running one

        A lock records the code its study was created on, not the code that trained each case,
        so the warning says only that the code changed since then.
        The result file of a case names the code that trained and tested each seed (SEED_TRAINING_CODE_VAR, SEED_TEST_CODE_VAR).
        Nothing is refused: a fix that does not change what a case produces is no reason to retrain.
        Only run_study and run_metrics call this, a job of the study never warns.
        """
        running_commits = code_commits()
        for study in self.archive.chain():
            if study.code_commits != running_commits:
                logger.warning(
                    f"Study {study.name} was created on the code {study.code_commits}, the running code is {running_commits}.\n"
                    "The cases it trained before the code changed are the work of other code than this run."
                )

    ###########
    # LINEAGE #
    ###########
    @staticmethod
    def _check_parent_stamp(child_name: str, recorded_stamp: str | None, parent: StudyArchive) -> None:
        """Raise when the parent was reset after the child's lock recorded its stamp."""
        if recorded_stamp != parent.stamp:
            raise RuntimeError(
                f"Study {parent.name} was reset after study {child_name} was created on top of it, "
                f"so every case {child_name} borrowed or trained from it is stale.\n"
                f"Start {child_name} over on {parent.name}'s current results with clean_models, or with reset_study for a parallel study."
            )

    def _load_parent_archive(self) -> StudyArchive | None:
        """The read-only chain of studies above this one, None without a parent_study."""
        if config.parent_study is None:
            return None
        return self._load_archive(config.parent_study, descendants=(self.name,))

    def _load_archive(self, name: str, descendants: tuple[str, ...]) -> StudyArchive:
        """An ancestor's read-only view, from its config lock, with the chain above it.

        No Study object is built for an ancestor: the global config can only be loaded once per process,
        and Study.__init__ writes into its working dir.
        Its grid is rebuilt here under the global config, which is safe because every locked field is equal.
        """
        if name in descendants:
            raise RuntimeError(f"Study {name} is its own ancestor through {' -> '.join(descendants)}")
        working_dir = Path(config.working_dir_base) / name
        lock_path = working_dir / CONFIG_LOCK_FILENAME
        if not lock_path.exists():
            raise RuntimeError(f"Parent study {name} has no config lock at {lock_path}, run it before its descendants.")
        lock = read_config_lock(lock_path, config.get_instance(), self.STUDY_TYPE)
        changed = config.differing_fields(lock.config, FieldRole.LOCKED)
        if changed:
            details = "\n".join(
                f"  {field}: {name} has {getattr(lock.config, field)!r}, {self.name} has {getattr(config, field)!r}" for field in changed
            )
            raise RuntimeError(
                f"Study {self.name} can only borrow from {name} when every locked config field matches, these differ:\n{details}"
            )

        # read_config_lock built it with the running config's class, a CaseGridConfig
        ancestor_config = lock.config
        assert isinstance(ancestor_config, CaseGridConfig)
        parent = None
        if ancestor_config.parent_study is not None:
            parent = self._load_archive(ancestor_config.parent_study, descendants=(*descendants, name))
            self._check_parent_stamp(name, lock.parent_stamp, parent)

        axes = lock.config.toml_data((FieldRole.CASE_AXIS,))[ROLE_TABLES[FieldRole.CASE_AXIS]]
        grid_key = (name, lock.stamp, json.dumps(axes, sort_keys=True, default=str))
        if grid_key not in self._ancestor_case_names:
            self._ancestor_case_names[grid_key] = frozenset(str(case) for case in self.make_cases(lock.config))
        return StudyArchive(
            name=name,
            working_dir=working_dir,
            stamp=lock.stamp,
            parent=parent,
            case_names=self._ancestor_case_names[grid_key],
            code_commits=lock.code_commits,
        )

    def refresh_lineage(self) -> None:
        """Reload the ancestor chain from the ancestors' config locks, every orchestration pass.

        A reset ancestor stops the run, and a changed ancestor grid moves cases between borrowed and local.
        """
        if self.archive.parent is None:
            return
        parent = self._load_parent_archive()
        assert parent is not None
        self._check_parent_stamp(self.name, self.lock.parent_stamp, parent)
        self.archive = replace(self.archive, parent=parent)
        self._case_homes.clear()

    def case_home(self, case: Case) -> StudyArchive:
        """The study whose working dir holds this case's checkpoints, tuned config and result.

        Root-first: the root-most ancestor that claims the case (has its result, or its current grid holds it),
        this study when no ancestor does.
        A study nearer than the home that holds its own copy means two studies of the chain disagree on the case,
        which raises rather than mixing their artifacts.
        """
        case_name = str(case)
        if case_name in self._case_homes:
            return self._case_homes[case_name]
        chain = self.archive.chain()
        home_idx = next((idx for idx in reversed(range(1, len(chain))) if chain[idx].claims(case_name)), 0)
        home = chain[home_idx]
        for study in chain[:home_idx]:
            own_copy = study.has_result(case_name) or (study is self.archive and (self.model_dir / case_name).exists())
            if own_copy:
                raise RuntimeError(
                    f"Study {study.name} holds its own copy of case {case_name}, but its ancestor {home.name} now claims it.\n"
                    f"Drop the case from {home.name}'s grid, or clean {study.name} so it borrows the case instead."
                )
        self._case_homes[case_name] = home
        return home

    def is_borrowed(self, case: Case) -> bool:
        return self.case_home(case) is not self.archive

    def _require_local(self, case: Case) -> None:
        """Guard on every path that writes a case's artifacts, a borrowed case's home is never written."""
        if self.is_borrowed(case):
            raise RuntimeError(f"Case {case} belongs to study {self.case_home(case).name}, study {self.name} must not write it.")
