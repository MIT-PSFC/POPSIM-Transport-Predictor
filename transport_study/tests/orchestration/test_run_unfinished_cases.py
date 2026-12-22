"""Tests for the orchestration loop's case pickup logic.

The loop must only pick up cases that are able to run: prereq results on disk
and no training job for the case already in flight. Blocked cases wait without
being visited (which previously spammed the logs every pass).
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import requests
import xarray as xr
from popsim.ml import TrainConfig
from popsim.ml.checkpointing import checkpoint_step_path

from transport_study.config import config, slurm_mem_MB
from transport_study.modules.trb_utils import CHECKPOINT_FORMAT
from transport_study.orchestration import slurm_utils
from transport_study.orchestration import study as study_module
from transport_study.orchestration.seed_results import BEST_SEED_ATTR
from transport_study.orchestration.slurm_utils import (
    RELAUNCH_GRACE_S,
    JobEnd,
    TrainingDevices,
)
from transport_study.orchestration.study import Study, write_netcdf_atomic
from transport_study.orchestration.wandb_utils import HISTORY_SERVE_WAIT_S, SweepTrials
from transport_study.tests.orchestration.fake_wandb import (
    REFERENCE_TRAIN_CONFIG,
    FakeRun,
)
from transport_study.tests.stubs import StubCase, open_launch_slots, with_seed_attrs


@pytest.fixture
def fake_clock(monkeypatch):
    """Virtual clock that only advances on sleep, so grace windows cost no wall time.

    It stands in for the wall clock too, which sacct job ends are compared against.
    """
    clock = SimpleNamespace(t=0.0)
    monkeypatch.setattr(study_module.time, "monotonic", lambda: clock.t)
    monkeypatch.setattr(study_module.time, "time", lambda: clock.t)
    monkeypatch.setattr(study_module.time, "sleep", lambda s: setattr(clock, "t", clock.t + s))
    return clock


@pytest.fixture
def quiet_scheduler(monkeypatch):
    """Neutral SLURM stand-ins: no elapsed jobs, a partition always available, no job sacct knows of."""
    monkeypatch.setattr(study_module, "get_running_job_elapsed_s", lambda partition=None: {})
    monkeypatch.setattr(study_module, "LaunchSlots", open_launch_slots("test_partition"))
    monkeypatch.setattr(slurm_utils, "job_end_states", lambda job_ids: {})


# The train config every stubbed make_train_config returns
STUB_TRAIN_CONFIG = TrainConfig(
    project="stub_project",
    train_run_builder="stub.module.StubTRB",
    max_epochs=1,
    epochs_per_val=1,
    dataloader_config={},
    model_init_config={},
    loss_config={},
    optimizer_config={},
)


def set_queue_snapshots(monkeypatch, snapshots):
    """Serve one squeue snapshot per pass, then an empty queue forever."""
    remaining = iter(snapshots)
    monkeypatch.setattr(study_module, "get_running_job_names", lambda: next(remaining, set()))


def record_and_finish_cases(monkeypatch, study: Study, order: list[str]):
    """Replace run_case with a stand-in that records pickup order and finishes the case."""

    def run_case(case, seed, skip_tuning, enable_parallelism, partition=None):
        order.append(str(case))
        result_path = study.result_path(case)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.touch()
        return True

    monkeypatch.setattr(study, "run_case", run_case)


def test_blocked_case_waits_for_prereq(make_stub_study, monkeypatch):
    """A case with an unmet prereq is not picked up until its prereq finishes.
    A serial pass that finished a case starts the next one at once, nothing runs in the background to wait for."""
    prereq = StubCase(name="case.prereq")
    dependent = StubCase(name="case.dependent", prereqs=[prereq])
    study = make_stub_study([dependent, prereq])
    sleeps: list[float] = []
    monkeypatch.setattr(study_module.time, "sleep", sleeps.append)

    order: list[str] = []
    record_and_finish_cases(monkeypatch, study, order)

    study.run_unfinished_cases(skip_tuning=True, enable_parallelism=False)

    assert order == ["case.prereq", "case.dependent"]
    assert sleeps == []


def test_in_flight_case_not_picked_up(make_stub_study, monkeypatch, fake_clock, quiet_scheduler):
    """With parallelism, a case whose training job is queued or running is skipped."""
    case_a = StubCase(name="case.a")
    case_b = StubCase(name="case.b")
    study = make_stub_study([case_a, case_b])
    set_queue_snapshots(monkeypatch, [{study.train_job_name(case_a, 0)}])

    order: list[str] = []
    record_and_finish_cases(monkeypatch, study, order)

    study.run_unfinished_cases(skip_tuning=True, enable_parallelism=True)

    assert order == ["case.b", "case.a"]


def test_result_lag_does_not_relaunch(make_stub_study, monkeypatch, fake_clock, quiet_scheduler):
    """A seed whose job left the queue is not relaunched while its result file is still propagating across nodes.

    The job is one an earlier orchestrator submitted, which this one finds in the queue.
    It holds the seed for RELAUNCH_GRACE_S from the pass that found the job gone, and drops the case once its result becomes visible.
    """
    case_a = StubCase(name="case.a")
    study = make_stub_study([case_a])
    job_name = study.train_job_name(case_a, 0)

    def snapshots():
        yield {job_name}  # pass 1: job in flight
        yield set()  # pass 2: job gone, result not yet visible (filesystem lag)
        result_path = study.result_path(case_a)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.touch()
        while True:  # pass 3 onward: the result has landed
            yield set()

    snapshot_iter = snapshots()
    monkeypatch.setattr(study_module, "get_running_job_names", lambda: next(snapshot_iter))

    order: list[str] = []
    record_and_finish_cases(monkeypatch, study, order)

    study.run_unfinished_cases(skip_tuning=True, enable_parallelism=True)

    assert order == []


def test_relaunch_after_grace_when_no_result(make_stub_study, monkeypatch, fake_clock, quiet_scheduler):
    """A seed whose job exits without ever producing a result (e.g. a wall-budget stop) is relaunched,
    but only RELAUNCH_GRACE_S after the pass that found the job of an earlier orchestrator gone."""
    case_a = StubCase(name="case.a")
    study = make_stub_study([case_a])
    job_name = study.train_job_name(case_a, 0)
    set_queue_snapshots(monkeypatch, [{job_name}])

    launch_times: list[float] = []
    order: list[str] = []
    record_and_finish_cases(monkeypatch, study, order)
    finish_case = study.run_case

    def run_case(case, seed, skip_tuning, enable_parallelism, partition=None):
        launch_times.append(fake_clock.t)
        return finish_case(case, seed, skip_tuning=skip_tuning, enable_parallelism=enable_parallelism)

    monkeypatch.setattr(study, "run_case", run_case)

    study.run_unfinished_cases(skip_tuning=True, enable_parallelism=True)

    assert len(launch_times) == 1
    # The second pass found the job gone
    assert launch_times[0] >= study_module.ORCHESTRATION_POLL_INTERVAL_S + RELAUNCH_GRACE_S


def test_new_orchestrator_launches_no_seed_in_first_grace(make_stub_study, monkeypatch, fake_clock, quiet_scheduler):
    """A job an earlier orchestrator submitted may have left the queue just before the first snapshot, its result not visible yet.

    Nothing is in the queue, so nothing tells the two seeds apart:
    the result of case.a becomes visible during the hold and the case is never launched,
    case.b has no result and is launched once the hold has passed.
    """
    case_a = StubCase(name="case.a")
    case_b = StubCase(name="case.b")
    study = make_stub_study([case_a, case_b])
    study.start_hold_s = RELAUNCH_GRACE_S

    def snapshots():
        yield set()
        yield set()
        result_path = study.result_path(case_a)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.touch()
        while True:
            yield set()

    snapshot_iter = snapshots()
    monkeypatch.setattr(study_module, "get_running_job_names", lambda: next(snapshot_iter))
    launch_times: list[float] = []
    order: list[str] = []
    record_and_finish_cases(monkeypatch, study, order)
    finish_case = study.run_case

    def run_case(case, seed, skip_tuning, enable_parallelism, partition=None):
        launch_times.append(fake_clock.t)
        return finish_case(case, seed, skip_tuning=skip_tuning, enable_parallelism=enable_parallelism)

    monkeypatch.setattr(study, "run_case", run_case)

    study.run_unfinished_cases(skip_tuning=True, enable_parallelism=True)

    assert order == ["case.b"]
    assert launch_times[0] >= RELAUNCH_GRACE_S


def test_tuning_case_reads_its_sweep_once_per_poll_interval(make_stub_study, monkeypatch, fake_clock, quiet_scheduler):
    """A case still tuning reads its wandb project once per config.sweep_poll_interval_s, not every pass,
    and a failed read (wandb outage, exhausted rate limit) holds the case instead of ending the orchestrator."""
    case_a = StubCase(name="case.a", hyperparam=True)
    study = make_stub_study([case_a])
    set_queue_snapshots(monkeypatch, [])
    monkeypatch.setattr(study, "check_data_requirements", lambda case: True)
    monkeypatch.setattr(study, "tuned_config_path", lambda case: study.working_dir / "untuned.yaml")
    monkeypatch.setattr(study, "launch_sweep", lambda case, **kwargs: None)

    read_times: list[float] = []

    def read_sweep(project, stamp):
        read_times.append(fake_clock.t)
        if len(read_times) == 1:
            raise requests.ConnectionError("wandb unreachable")
        if len(read_times) == 3:
            result_path = study.result_path(case_a)
            result_path.parent.mkdir(parents=True, exist_ok=True)
            result_path.touch()
        return SweepTrials([], -math.inf)

    monkeypatch.setattr(study_module, "get_sweep_trials", read_sweep)

    study.run_unfinished_cases(skip_tuning=False, enable_parallelism=True)

    assert len(read_times) == 3
    read_gaps = np.diff(read_times)
    assert (read_gaps >= config.sweep_poll_interval_s).all()


def test_sweep_finalization_waits_for_unserved_trial_history(make_stub_study, monkeypatch):
    """A finished trial whose val loss history wandb does not serve yet holds the finalization, and is ranked once it is served"""
    case_a = StubCase(name="case.a", hyperparam=True)
    study = make_stub_study([case_a])
    monkeypatch.setattr(study, "make_train_config", lambda _case: REFERENCE_TRAIN_CONFIG)
    run_older = FakeRun("older", [0.5], ended_s_ago=2 * HISTORY_SERVE_WAIT_S)
    run_last_unserved = FakeRun("last", [0.2], served_rows=0)
    sweep_runs = [run_older, run_last_unserved]
    monkeypatch.setattr(study_module, "get_sweep_trials", lambda project, stamp: SweepTrials(sweep_runs, -math.inf))

    assert not study._finalize_sweep(case_a, enable_parallelism=False, completed_runs=sweep_runs)
    assert not study.tuned_config_path(case_a).exists()

    sweep_runs[1] = FakeRun("last", [0.2])
    assert study._finalize_sweep(case_a, enable_parallelism=False, completed_runs=sweep_runs)
    tuned_config_path = study.tuned_config_path(case_a)
    tuned_config = TrainConfig.load(str(tuned_config_path))
    assert tuned_config.project == "last"


def test_scheduler_failure_launches_nothing(make_stub_study, monkeypatch, quiet_scheduler):
    """When squeue fails the loop must hold off launching rather than assume no jobs."""
    case_a = StubCase(name="case.a")
    study = make_stub_study([case_a])
    set_queue_snapshots(monkeypatch, [None])  # first pass: squeue failed

    order: list[str] = []
    record_and_finish_cases(monkeypatch, study, order)
    sleeps: list[float] = []
    monkeypatch.setattr(study_module.time, "sleep", sleeps.append)

    study.run_unfinished_cases(skip_tuning=True, enable_parallelism=True)

    assert order == ["case.a"]
    # One sleep for the failed pass, one for the pass that launched the case
    assert len(sleeps) == 2


@pytest.mark.parametrize(("job_id", "expected_attempts"), [(None, 0), (7, 1)])
def test_rejected_submission_refunds_train_attempt(make_stub_study, monkeypatch, job_id, expected_attempts):
    """A training job SLURM never accepted must not count toward MAX_TRAIN_ATTEMPTS and closes its partition for the pass,
    an accepted one is recorded for the hold."""
    case = StubCase("case.a")
    study = make_stub_study([case])
    monkeypatch.setattr(study, "make_train_config", lambda _case: STUB_TRAIN_CONFIG)
    monkeypatch.setattr(study_module, "launch_train_parallel", lambda *args, **kwargs: job_id)
    closed_partitions = []
    monkeypatch.setattr(study.launch_slots, "close", closed_partitions.append)

    study.launch_train(case, 0, enable_parallelism=True, partition="test_partition")

    assert closed_partitions == ([] if job_id else ["test_partition"])

    train_job_name = study.train_job_name(case, 0)
    assert study.train_attempts.get(train_job_name, 0) == expected_attempts
    recorded_job = study.submitted_train_jobs.get(train_job_name)
    assert (recorded_job.job_id if recorded_job else None) == job_id


def test_case_always_refused_does_not_hold_partition(make_stub_study, monkeypatch, fake_clock, quiet_scheduler):
    """SLURM refuses every agent of the tuning case.a, which closes the one partition for the pass

    After 3 passes case.a goes last, so case.b launches in the fourth.
    """
    case_refused = StubCase(name="case.a", hyperparam=True)
    case_accepted = StubCase(name="case.b")
    study = make_stub_study([case_refused, case_accepted])
    monkeypatch.setattr(study, "check_data_requirements", lambda case: True)
    monkeypatch.setattr(study, "make_train_config", lambda case: STUB_TRAIN_CONFIG)
    monkeypatch.setattr(study_module, "get_sweep_trials", lambda project, stamp: SweepTrials([], -math.inf))
    monkeypatch.setattr(study_module, "get_sweep_id", lambda project, stamp: "stub_sweep")
    monkeypatch.setattr(study_module, "count_running_jobs", lambda job_name: 0)
    launches = []

    def refuse_agent(*args, **kwargs):
        launches.append("agent")

    def accept_seed(*args, **kwargs):
        launches.append("seed")
        return 7

    monkeypatch.setattr(study_module, "launch_agent_parallel", refuse_agent)
    monkeypatch.setattr(study_module, "launch_train_parallel", accept_seed)

    class OnePartitionSlots(open_launch_slots("test_partition")):
        """The one partition of a pass, full once it is closed"""

        closed = False

        def pick(self, devices, mem):
            return None if self.closed else "test_partition"

        def close(self, partition_name):
            self.closed = True

    launches_by_pass = []
    for _ in range(4):
        launches.clear()
        study.launch_slots = OnePartitionSlots()
        study._launch_ready_cases([(case_refused, [0]), (case_accepted, [0])], skip_tuning=False)
        launches_by_pass.append(list(launches))

    assert launches_by_pass == [["agent"], ["agent"], ["agent"], ["seed", "agent"]]


def test_seed_finished_between_two_passes_is_not_relaunched(make_stub_study, monkeypatch, fake_clock, quiet_scheduler):
    """The gap of the first apsdpp launch: a seed submitted and finished between two squeue snapshots, never seen in flight.

    Its accepted submission holds it, and its result landing during the hold finishes the case.
    The other ways a gone job stays held are tested on slurm_utils.held_job_names itself.
    """
    case_a = StubCase(name="case.a")
    study = make_stub_study([case_a])
    monkeypatch.setattr(study, "check_data_requirements", lambda case: True)
    monkeypatch.setattr(study, "make_train_config", lambda _case: STUB_TRAIN_CONFIG)
    monkeypatch.setattr(slurm_utils, "job_end_states", lambda job_ids: {7: JobEnd("COMPLETED", 15.0)})
    launches: list[str] = []

    def accept_job(train_config, job_name, *args, **kwargs):
        launches.append(job_name)
        return 7

    monkeypatch.setattr(study_module, "launch_train_parallel", accept_job)

    def snapshots():
        yield set()  # pass 1: nothing queued, the seed launches
        yield set()  # pass 2: its job came and went between the snapshots, the result not yet visible
        result_path = study.result_path(case_a)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.touch()
        while True:
            yield set()

    snapshot_iter = snapshots()
    monkeypatch.setattr(study_module, "get_running_job_names", lambda: next(snapshot_iter))

    study.run_unfinished_cases(skip_tuning=True, enable_parallelism=True)

    assert launches == [study.train_job_name(case_a, 0)]


def test_study_stops_after_more_failed_agents_than_one_outage_ends(make_stub_study, monkeypatch, fake_clock):
    """4 agents run at once, so 4 may fail and the fifth failure stops the study, counted again from each trial that made progress"""
    case_a = StubCase(name="case.a", hyperparam=True)
    study = make_stub_study([case_a], max_running_agents=4, hyperparam_sweeps=100)
    agent_job_name = study.agent_job_name(case_a)

    # 4 agents killed at once, then 4 more in the queue
    study.agent_submit_times[agent_job_name] = [10.0] * 4 + [20.0] * 4
    study._check_failed_agents(case_a, n_running_agents=4, last_progress_at=-math.inf)
    # One of the second round fails too
    with pytest.raises(RuntimeError, match="5 sweep agents"):
        study._check_failed_agents(case_a, n_running_agents=3, last_progress_at=-math.inf)

    # A trial of the second round finished after both rounds were submitted
    study._check_failed_agents(case_a, n_running_agents=0, last_progress_at=30.0)
    assert study.agent_submit_times[agent_job_name] == []


def test_failing_agents_stop_study(make_stub_study, monkeypatch, fake_clock, quiet_scheduler):
    """Agents that leave no trial, as with a broken environment, are relaunched a limited number of times"""
    case_a = StubCase(name="case.a", hyperparam=True)
    study = make_stub_study([case_a], max_running_agents=4, hyperparam_sweeps=100)
    set_queue_snapshots(monkeypatch, [])
    monkeypatch.setattr(study, "check_data_requirements", lambda case: True)
    monkeypatch.setattr(study, "make_train_config", lambda case: STUB_TRAIN_CONFIG)
    monkeypatch.setattr(study_module, "get_sweep_trials", lambda project, stamp: SweepTrials([], -math.inf))
    monkeypatch.setattr(study_module, "get_sweep_id", lambda project, stamp: "stub_sweep")
    monkeypatch.setattr(study_module, "count_running_jobs", lambda job_name: 0)
    agent_launch_times = []

    def launch_agent_job(*args, **kwargs):
        agent_launch_times.append(fake_clock.t)
        return len(agent_launch_times)

    monkeypatch.setattr(study_module, "launch_agent_parallel", launch_agent_job)

    with pytest.raises(RuntimeError, match="sweep agents of case"):
        study.run_unfinished_cases(skip_tuning=False, enable_parallelism=True)

    # The first round is forgiven as an outage, the second is not
    assert len(agent_launch_times) == 8


def test_tuning_case_launches_before_ready_seeds(make_stub_study, monkeypatch):
    """A CPU-capable case still tuning goes ahead of a GPU-only case that only trains"""
    case_train = StubCase(name="case.a", model_type="gpu_type")
    case_tuning = StubCase(name="case.b", model_type="flexible_type", hyperparam=True)
    study = make_stub_study([case_train, case_tuning], partition="gpu", cpu_partition="cpu", gpu_only_model_types=("gpu_type",))
    monkeypatch.setattr(study, "launch_slots", open_launch_slots("gpu")())
    launches = []
    monkeypatch.setattr(study, "run_case", lambda case, seed, **kwargs: launches.append(str(case)))

    study._launch_ready_cases([(case_train, [0]), (case_tuning, [0])], skip_tuning=False)

    assert launches == ["case.b", "case.a"]


def test_cases_launch_gpu_only_then_cpu_only_then_cpu_capable(make_stub_study, monkeypatch):
    """One GPU slot opens per pass.

    The GPU-only case.b takes it ahead of the alphabetically earlier cases, GPU-only case.c holds for the next pass,
    the CPU-only case.d goes to the CPU partition next, and the CPU-capable case.a goes there too instead of waiting.
    """
    cpu_capable = StubCase(name="case.a", model_type="flexible_type")
    gpu_only = [StubCase(name="case.b", model_type="gpu_type"), StubCase(name="case.c", model_type="gpu_type")]
    cpu_only = StubCase(name="case.d", model_type="cpu_type")
    study = make_stub_study(
        [cpu_capable, *gpu_only, cpu_only],
        partition="gpu",
        cpu_partition="cpu",
        gpu_only_model_types=("gpu_type",),
        cpu_only_model_types=("cpu_type",),
    )
    gpu_slots = SimpleNamespace(open=1)

    class OneGpuPerPass:
        """LaunchSlots stand-in, the one GPU of a pass taken by the first pick that may take a GPU."""

        def pick(self, devices, mem):
            if devices is not TrainingDevices.CPU_ONLY and gpu_slots.open > 0:
                gpu_slots.open -= 1
                return "gpu"
            return None if devices is TrainingDevices.GPU_ONLY else "cpu"

    launches: list[tuple[str, str]] = []

    def run_case(case, seed, skip_tuning, enable_parallelism, partition=None):
        launches.append((str(case), partition))
        result_path = study.result_path(case)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.touch()
        return True

    monkeypatch.setattr(study_module, "LaunchSlots", OneGpuPerPass)
    monkeypatch.setattr(study_module, "get_running_job_names", lambda: set())
    monkeypatch.setattr(study_module, "get_running_job_elapsed_s", lambda partition=None: {})
    monkeypatch.setattr(study_module.time, "sleep", lambda s: setattr(gpu_slots, "open", 1))
    monkeypatch.setattr(study, "run_case", run_case)

    study.run_unfinished_cases(skip_tuning=True, enable_parallelism=True)

    assert launches == [("case.b", "gpu"), ("case.d", "cpu"), ("case.a", "cpu"), ("case.c", "gpu")]


def test_dependent_starts_on_tuned_config_but_restore_waits_for_merge(make_stub_study):
    """A hyperparam prereq that only hands a case its tuned config is ready once that config is written.

    A case restoring a checkpoint from the same hyperparam case waits for its merged result.
    """
    hyperparam = StubCase(name="case.hyperparam", hyperparam=True)
    tuned_only = StubCase(name="case.tuned_only", prereqs=[hyperparam])
    restoring = StubCase(name="case.restoring", prereqs=[hyperparam], restored=[hyperparam])
    study = make_stub_study([hyperparam, tuned_only, restoring])
    assert not study.check_prereq_satisfied(tuned_only)

    tuned_config_path = study.tuned_config_path(hyperparam)
    tuned_config_path.parent.mkdir(parents=True, exist_ok=True)
    tuned_config_path.touch()
    assert study.check_prereq_satisfied(tuned_only)
    assert not study.check_prereq_satisfied(restoring)

    result_path = study.result_path(hyperparam)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.touch()
    assert study.check_prereq_satisfied(restoring)


def test_case_finding_no_room_holds_only_cases_asking_as_much_memory(make_stub_study, monkeypatch):
    """The CPU partition has room for 12G jobs but not 80G ones in the first pass, for both in the next.

    The 80G case.a finds no slot, but the 12G case.b after it launches in the same pass instead of waiting behind it.
    """
    big = StubCase(name="case.a", model_type="big_type")
    small = StubCase(name="case.b", model_type="small_type")
    study = make_stub_study(
        [big, small],
        partition="gpu",
        cpu_partition="cpu",
        cpu_only_model_types=("big_type", "small_type"),
        train_mem_by_model_type={"big_type": "80G", "small_type": "12G"},
    )
    room = SimpleNamespace(largest_mem_MB=slurm_mem_MB("40G"))

    class SmallJobsFirstPass:
        """LaunchSlots stand-in, the CPU partition taking jobs up to room.largest_mem_MB."""

        def pick(self, devices, mem):
            return "cpu" if slurm_mem_MB(mem) <= room.largest_mem_MB else None

    launches: list[str] = []

    def run_case(case, seed, skip_tuning, enable_parallelism, partition=None):
        launches.append(str(case))
        result_path = study.result_path(case)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.touch()
        return True

    monkeypatch.setattr(study_module, "LaunchSlots", SmallJobsFirstPass)
    monkeypatch.setattr(study_module, "get_running_job_names", lambda: set())
    monkeypatch.setattr(study_module, "get_running_job_elapsed_s", lambda partition=None: {})
    monkeypatch.setattr(study_module.time, "sleep", lambda s: setattr(room, "largest_mem_MB", slurm_mem_MB("100G")))
    monkeypatch.setattr(study, "run_case", run_case)

    study.run_unfinished_cases(skip_tuning=True, enable_parallelism=True)

    assert launches == ["case.b", "case.a"]


def test_every_seed_trains_and_their_merge_finishes_the_case(make_stub_study, monkeypatch):
    """Each seed of a case is its own launch.

    Once every seed has its result the loop merges them into the case result,
    copying the best checkpoint of the best seed up into the case dir, and only then does a dependent case start.
    """
    prereq = StubCase(name="case.prereq")
    dependent = StubCase(name="case.dependent", prereqs=[prereq])
    study = make_stub_study([dependent, prereq], num_seeds=2)
    monkeypatch.setattr(study_module.time, "sleep", lambda s: None)
    launches: list[tuple[str, int]] = []

    def train_seed(case, seed, skip_tuning, enable_parallelism, partition=None):
        launches.append((str(case), seed))
        seed_model_dir = study.seed_model_dir(case, seed)
        seed_model_dir.mkdir(parents=True)
        checkpoint_path = checkpoint_step_path(seed_model_dir, 3, CHECKPOINT_FORMAT)
        checkpoint_path.touch()
        # Seed 1 validates best
        seed_ds = with_seed_attrs(xr.Dataset({"error_abs_ts": ("shot", [float(seed)])}), val_loss=1.0 - seed, best_epoch=3)
        write_netcdf_atomic(seed_ds, study.seed_result_path(case, seed))
        return True

    monkeypatch.setattr(study, "run_case", train_seed)
    study.run_unfinished_cases(skip_tuning=True, enable_parallelism=False)

    assert launches == [("case.prereq", 0), ("case.prereq", 1), ("case.dependent", 0), ("case.dependent", 1)]
    prereq_result = xr.load_dataset(study.result_path(prereq))
    assert prereq_result["error_abs_ts"].sel(seed=1).item() == 1.0
    assert prereq_result.attrs[BEST_SEED_ATTR] == 1
    # The best checkpoint of the best seed sits in the case dir, where every unseeded restore of the case reads
    prereq_model_dir = study.trained_model_dir(prereq)
    best_checkpoint_path = checkpoint_step_path(prereq_model_dir, 3, CHECKPOINT_FORMAT)
    prereq_model_names = sorted(path.name for path in prereq_model_dir.iterdir())
    assert prereq_model_names == [best_checkpoint_path.name, "seed_0", "seed_1"]
    assert not study.seed_result_path(prereq, 0).exists()
