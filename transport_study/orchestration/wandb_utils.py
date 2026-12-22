import functools
import math
import subprocess
import sys
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any, NamedTuple

import wandb
from loguru import logger
from popsim.ml import TrainConfig
from popsim.ml.loggers import STOP_REQUESTED_SUMMARY_KEY
from popsim.ml.train_config import restore_config_types
from requests.exceptions import HTTPError, RequestException
from wandb.errors import CommError

from transport_study.config import config

# Reading run state/summary is one graphql request per run, so projects with
# many runs can exhaust the wandb rate limit even after the client's own
# internal retries give up and raise 429
# The limit window is per-minute, so wait it out and restart the read
RATE_LIMIT_RETRIES = 5
RATE_LIMIT_BASE_WAIT_S = 64
API_TIMEOUT_S = 64

# Metric the sweeps optimize. Also used to tell hyperband-pruned trials apart
SWEEP_METRIC = "val/loss.mean"

# Entry of a sweep config holding the stamp of the config lock its study had when it created the sweep.
# A sweep of the same project under another stamp ran another setup, so it is never read
SWEEP_STAMP_KEY = "name"

# States a sweep can be canceled from, wandb refuses to cancel a sweep that ended
CANCELABLE_SWEEP_STATES = ("RUNNING", "PENDING", "PAUSED")

# What a failed wandb read raises: requests errors from the paginators,
# CommError from every call wandb wraps in normalize_exceptions (a 429 among them, in its exc)
WANDB_READ_ERRORS = (RequestException, CommError)

# wandb serves the last logged values of a run up to some minutes after the run ended.
# A sweep is not ranked while the served history of a trial trained to completion stops short of its last value,
# unless the trial ended longer ago than this
HISTORY_SERVE_WAIT_S = 600


class SweepReadError(RuntimeError):
    """A project's sweeps could not be read, so whether it has an active sweep is unknown."""


class SweepHistoryPendingError(RuntimeError):
    """wandb does not serve the whole sweep metric history of a trial trained to completion yet, so the best trial is unknown"""


def _is_rate_limit(error: Exception) -> bool:
    """Whether a wandb read failed on HTTP 429, raised as an HTTPError or as a CommError wrapping one."""
    http_error = error.exc if isinstance(error, CommError) else error
    return isinstance(http_error, HTTPError) and http_error.response is not None and http_error.response.status_code == 429


def retry_rate_limited(fn):
    """Retry a function that raised HTTP 429 from the wandb API, with exponential backoff.

    Only 429 is retried, everything else propagates unchanged. The wrapped
    function must be safe to rerun from the top (the readers and the sweep cleanup here are).
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        for attempt in range(RATE_LIMIT_RETRIES):
            try:
                return fn(*args, **kwargs)
            except (HTTPError, CommError) as e:
                if not _is_rate_limit(e) or attempt == RATE_LIMIT_RETRIES - 1:
                    raise
                wait_s = RATE_LIMIT_BASE_WAIT_S * 1.2**attempt
                logger.warning(f"wandb rate limit (429) in {fn.__name__}, retrying in {wait_s}s")
                time.sleep(wait_s)
        raise AssertionError("unreachable")

    return wrapper


def wandb_entity() -> str:
    """The entity every study sweep, agent and API read uses."""
    if config.wandb_entity is None:
        raise ValueError("config.wandb_entity (PTPS_WANDB_ENTITY) is not set")
    return config.wandb_entity


def _project_runs(project: str, filters: dict | None = None) -> list:
    """Every run of a project that matches the wandb filters, empty when the project does not exist yet."""
    entity = wandb_entity()
    try:
        return list(wandb.Api(timeout=API_TIMEOUT_S).runs(f"{entity}/{project}", filters=filters))
    except ValueError:
        # wandb raises ValueError for a project that does not exist
        logger.warning(f"No wandb project found for {project}")
        return []


def _project_sweeps(project: str) -> list:
    """Every sweep of a project, empty when the project does not exist yet."""
    entity = wandb_entity()
    project_obj = wandb.Api(timeout=API_TIMEOUT_S).project(project, entity=entity)
    try:
        return list(project_obj.sweeps())
    except ValueError:
        logger.warning(f"No wandb project found for {project}")
        return []


def _stamped_sweeps(project: str, stamp: str) -> list:
    """Every sweep of a project created under the config lock with this stamp"""
    return [sweep for sweep in _project_sweeps(project) if sweep.config.get(SWEEP_STAMP_KEY) == stamp]


def _stamped_runs(project: str, stamp: str) -> list:
    """Every trial of the sweeps of a project created under the config lock with this stamp"""
    sweep_ids = [sweep.id for sweep in _stamped_sweeps(project, stamp)]
    if len(sweep_ids) == 0:
        return []
    return _project_runs(project, filters={"sweep": {"$in": sweep_ids}})


class SweepTrials(NamedTuple):
    """Progress of the sweep of a project (get_sweep_trials)

    completed_runs: the trials that count toward the hyperparam_sweeps trial target
    last_progress_at: Unix time the last trial finished or was preempted, minus infinity before the first one
    """

    completed_runs: list[Any]
    last_progress_at: float


@retry_rate_limited
def get_sweep_trials(project: str, stamp: str) -> SweepTrials:
    """Read the progress of the sweep a project holds under the stamp of the config lock

    Only a finished trial counts.
    A trial pruned by hyperband finishes too: the agent ends it at the next epoch (popsim CooperativeStopAgent).
    A crashed or failed trial was killed or raised, so another one replaces it.
    Without a value of the sweep metric it carries no information and is deleted,
    with one it stays for the bayes search.
    """
    now = datetime.now(UTC)
    completed_runs = []
    last_progress_at = -math.inf
    for run in _stamped_runs(project, stamp):
        run_state = run.state
        if run_state == "finished":
            completed_runs.append(run)
        if run_state in ("finished", "preempting", "preempted"):
            ended_at = now.timestamp() - _heartbeat_age_s(run, now)
            last_progress_at = max(last_progress_at, ended_at)
        elif run_state in ("crashed", "failed") and SWEEP_METRIC not in run.summary:
            run.delete()
    return SweepTrials(completed_runs, last_progress_at)


def is_trained_to_completion(run) -> bool:
    """Whether a trial ran until training itself ended it.

    That is max_epochs, early stopping or divergence.
    A trial cut by the wall-clock budget ends preempted (popsim launch.finish_sweep_run),
    and counts once the agent that resumes it finishes it.
    A trial the sweep stopped (hyperband pruning) still ends "finished" on the server,
    so popsim marks it in the run summary.
    """
    return run.state == "finished" and not run.summary.get(STOP_REQUESTED_SUMMARY_KEY, False)


def _heartbeat_age_s(run, now: datetime) -> float:
    """Seconds from the last heartbeat of a run to now, infinity for a run without a heartbeat

    The last heartbeat of a run that ended is the time it ended, to within the heartbeat interval.
    """
    heartbeat_at = run.heartbeat_at
    if heartbeat_at is None:
        return math.inf
    heartbeat_dt = datetime.fromisoformat(heartbeat_at)
    # wandb timestamps are UTC, with or without the Z suffix
    if heartbeat_dt.tzinfo is None:
        heartbeat_dt = heartbeat_dt.replace(tzinfo=UTC)
    heartbeat_age = now - heartbeat_dt
    return heartbeat_age.total_seconds()


def _logged_value(value) -> float:
    """A value of the sweep metric as a float, NaN for a non-finite one

    wandb returns a logged NaN or infinity as a float or as a string, depending on the client.
    """
    is_finite = isinstance(value, int | float) and math.isfinite(value)
    return float(value) if is_finite else math.nan


def _logged_sweep_metric(run) -> list[float]:
    """Every value of the sweep metric in the history wandb serves for a run, in logged order, NaN for a non-finite one"""
    history_rows = run.scan_history(keys=[SWEEP_METRIC])
    return [_logged_value(row[SWEEP_METRIC]) for row in history_rows]


def _history_served_whole(run, logged_values: list[float]) -> bool:
    """Whether the history wandb serves for a run ends at the last value of the sweep metric the run logged

    A trial trained to completion validated at least once, so a history without a row is not served yet.
    The run summary holds the last logged value, and a history that ends at another value is served in part.
    wandb fills both after the run ended, so a history and a summary that are equally far behind read as whole.
    """
    if len(logged_values) == 0 or SWEEP_METRIC not in run.summary:
        return False
    summary_value = _logged_value(run.summary[SWEEP_METRIC])
    last_served_value = logged_values[-1]
    both_non_finite = math.isnan(summary_value) and math.isnan(last_served_value)
    return both_non_finite or summary_value == last_served_value


def _lowest_finite_value(logged_values: list[float]) -> float:
    """Lowest finite value of the sweep metric a run logged, NaN when none is finite

    The run summary holds the last logged value instead,
    which for an early-stopped trial is patience validations past its best.
    """
    finite_values = [value for value in logged_values if math.isfinite(value)]
    return min(finite_values, default=math.nan)


@retry_rate_limited
def get_best_train_config(completed_runs: list, reference_train_config: TrainConfig) -> TrainConfig | None:
    """Train config of the best trial of completed_runs (get_sweep_trials), None when no trial is eligible.

    Only trials trained to completion with a finite sweep metric are eligible.
    A hyperband-pruned trial never completed a full training run.
    Each trial ranks by the lowest val/loss.mean it logged,
    the value the bayes search fits and the checkpoint a production run is tested at.
    wandb returns a run config as JSON, where every dict key is a string.
    reference_train_config is the train config of the case, which launch_sweep derives the trial config from:
    the trial values are returned with its types (popsim restore_config_types), a swept value always the one of the trial.
    Raises SweepHistoryPendingError while wandb does not serve the whole history of a trial trained to completion
    (_history_served_whole) that ended less than HISTORY_SERVE_WAIT_S ago: it may be the best trial.
    Past the wait such a trial ranks by the values wandb does serve, and is not eligible without a finite one.
    """
    trained_runs = [run for run in completed_runs if is_trained_to_completion(run)]
    run_logged_values = {run.id: _logged_sweep_metric(run) for run in trained_runs}
    now = datetime.now(UTC)
    awaited_run_names = []
    overdue_run_names = []
    for run in trained_runs:
        if _history_served_whole(run, run_logged_values[run.id]):
            continue
        heartbeat_age_s = _heartbeat_age_s(run, now)
        if heartbeat_age_s < HISTORY_SERVE_WAIT_S:
            awaited_run_names.append(run.name)
        else:
            overdue_run_names.append(run.name)
    if len(awaited_run_names) > 0:
        raise SweepHistoryPendingError(
            f"wandb does not serve the whole {SWEEP_METRIC} history yet of the trials {awaited_run_names}, "
            f"which ended less than {HISTORY_SERVE_WAIT_S} s ago"
        )
    if len(overdue_run_names) > 0:
        logger.warning(
            f"wandb still does not serve the whole {SWEEP_METRIC} history of the trials {overdue_run_names}, "
            f"{HISTORY_SERVE_WAIT_S} s after they ended. Ranking them by the values it serves"
        )
    run_minima = {run.id: _lowest_finite_value(run_logged_values[run.id]) for run in trained_runs}
    ranked_runs = [run for run in trained_runs if math.isfinite(run_minima[run.id])]
    if len(ranked_runs) == 0:
        return None
    best_run = min(ranked_runs, key=lambda run: run_minima[run.id])
    logger.info(f"Best run is {best_run.name} with minimum val loss {run_minima[best_run.id]}")
    reference_dump = reference_train_config.model_dump()
    best_config_restored = restore_config_types(reference_dump, best_run.config)
    return TrainConfig(**best_config_restored)


@retry_rate_limited
def get_sweep_id(project: str, stamp: str) -> str | None:
    """Id of the active sweep a project holds under the stamp of the config lock, None when it has none.

    A failed read raises SweepReadError instead of reading as "no sweep".
    The caller would create a duplicate sweep, and two active sweeps abort the next pass.
    Rate limit errors (429) propagate to the retry decorator.
    Several active sweeps raise ValueError, no choice between them is safe.
    """
    try:
        study_sweeps = _stamped_sweeps(project, stamp)
    except WANDB_READ_ERRORS as e:
        if _is_rate_limit(e):
            raise
        raise SweepReadError(f"Could not read the sweeps of {project}: {e}") from e

    active_sweeps = [s for s in study_sweeps if s.state in ["RUNNING", "PENDING"]]
    if len(active_sweeps) > 1:
        raise ValueError(
            f"Multiple active sweeps found for project {project}, cannot determine which to launch. "
            f"Active sweeps: {[s.id for s in active_sweeps]}. Cancel the extras (wandb sweep --cancel) "
            "or rerun with clean_sweeps=True before continuing."
        )
    if len(active_sweeps) == 0:
        return None
    return active_sweeps[0].id


@retry_rate_limited
def has_live_agent_run(project: str, stamp: str, stall_s: float) -> bool:
    """Whether any trial of the sweep a project holds under the stamp of the config lock is actively being trained right now.

    A run stays "running" server-side until wandb's own heartbeat timeout
    trips, so a node that died mid-trial without a clean exit would still
    read as "running" long after it stopped. Requiring a recent heartbeat on
    top of state=="running" catches that case too.
    """
    now = datetime.now(UTC)
    for run in _stamped_runs(project, stamp):
        heartbeat_age_s = _heartbeat_age_s(run, now)
        if run.state == "running" and heartbeat_age_s < stall_s:
            return True
    return False


@retry_rate_limited
def run_clean_sweeps(projects: Iterable[str]):
    """Cancel every active sweep of each project whatever its stamp, then delete the runs of the project

    A failed read, cancel, or delete raises, so no caller goes on beside a sweep that is still there.
    """
    entity = wandb_entity()
    for project in projects:
        project_sweeps = _project_sweeps(project)
        for sweep in project_sweeps:
            if sweep.state not in CANCELABLE_SWEEP_STATES:
                continue
            logger.info(f"Cancelling sweep {sweep.id} for project {project}")
            # The interpreter's own wandb CLI, PATH may resolve to another install
            result = subprocess.run(
                [sys.executable, "-m", "wandb", "sweep", "--cancel", f"{entity}/{project}/{sweep.id}"],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode != 0:
                raise RuntimeError(f"Cancelling sweep {sweep.id} for project {project} failed: {result.stderr}")
        if project_sweeps:
            for run in _project_runs(project):
                run.delete()
