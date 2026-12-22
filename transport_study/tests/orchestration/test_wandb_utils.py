"""Which sweep trials count, which of them gives the tuned config, and the cleanup of the sweeps of a study"""

import time
from types import SimpleNamespace

import pytest

from transport_study.orchestration import wandb_utils
from transport_study.orchestration.wandb_utils import (
    HISTORY_SERVE_WAIT_S,
    SweepHistoryPendingError,
    get_best_train_config,
    get_sweep_id,
    get_sweep_trials,
    run_clean_sweeps,
)
from transport_study.tests.orchestration.fake_wandb import (
    REFERENCE_TRAIN_CONFIG,
    FakeApi,
    FakeRun,
    fake_sweep,
)


def test_best_trial_ranks_by_history_minimum():
    # Early stopped past its best: last 0.4, minimum 0.2
    run_overfit = FakeRun("overfit", [0.5, 0.2, 0.3, 0.4])
    run_steady = FakeRun("steady", [0.35, 0.3])
    best_config = get_best_train_config([run_steady, run_overfit], REFERENCE_TRAIN_CONFIG)
    # The whole trial config, with the int keys JSON turned into strings
    assert best_config == REFERENCE_TRAIN_CONFIG.model_copy(update={"project": "overfit"})


def test_only_finite_trials_trained_to_completion_rank():
    run_pruned = FakeRun("pruned", [0.01], pruned=True)
    run_crashed = FakeRun("crashed", [0.01], state="crashed")
    run_diverged = FakeRun("diverged", ["NaN", float("nan")])
    # A NaN logged after the best epoch must not hide the minimum
    run_eligible = FakeRun("eligible", [0.6, 0.5, "NaN"])
    best_config = get_best_train_config([run_pruned, run_crashed, run_diverged, run_eligible], REFERENCE_TRAIN_CONFIG)
    assert best_config.project == "eligible"
    assert get_best_train_config([run_pruned, run_crashed, run_diverged], REFERENCE_TRAIN_CONFIG) is None


def test_unserved_history_holds_ranking_until_wait_passes():
    waited_s = 2 * HISTORY_SERVE_WAIT_S
    run_ranked = FakeRun("ranked", [0.5], ended_s_ago=waited_s)
    # A trial trained to completion validated at least once, so its empty history is one wandb does not serve yet
    run_unserved = FakeRun("unserved", [0.2], served_rows=0)
    with pytest.raises(SweepHistoryPendingError, match="unserved"):
        get_best_train_config([run_unserved], REFERENCE_TRAIN_CONFIG)
    # It may be the best trial, so an older ranked trial does not stand in for it
    with pytest.raises(SweepHistoryPendingError, match="unserved"):
        get_best_train_config([run_ranked, run_unserved], REFERENCE_TRAIN_CONFIG)
    # A history that stops short of the last logged value may miss the minimum
    run_served_in_part = FakeRun("served_in_part", [0.6, 0.55, 0.2], served_rows=2)
    with pytest.raises(SweepHistoryPendingError, match="served_in_part"):
        get_best_train_config([run_ranked, run_served_in_part], REFERENCE_TRAIN_CONFIG)
    # A pruned trial is never ranked, so its history is not waited for
    run_pruned_unserved = FakeRun("pruned", [0.2], pruned=True, served_rows=0)
    best_config = get_best_train_config([run_ranked, run_pruned_unserved], REFERENCE_TRAIN_CONFIG)
    assert best_config.project == "ranked"
    # Past the wait a trial ranks by the values wandb serves, and one without a served value has no metric
    run_never_served = FakeRun("never_served", [0.2], served_rows=0, ended_s_ago=waited_s)
    run_stuck_in_part = FakeRun("stuck_in_part", [0.6, 0.55, 0.2], served_rows=2, ended_s_ago=waited_s)
    assert get_best_train_config([run_never_served], REFERENCE_TRAIN_CONFIG) is None
    best_config = get_best_train_config([run_never_served, run_stuck_in_part, run_ranked], REFERENCE_TRAIN_CONFIG)
    assert best_config.project == "ranked"
    best_config = get_best_train_config([run_stuck_in_part], REFERENCE_TRAIN_CONFIG)
    assert best_config.project == "stuck_in_part"


def _serve_project(monkeypatch, sweeps: list, runs: list):
    """Let every wandb read of wandb_utils see one project with these sweeps and runs"""
    fake_api = FakeApi(sweeps, runs)
    monkeypatch.setattr(wandb_utils, "wandb_entity", lambda: "stub-entity")
    monkeypatch.setattr(wandb_utils.wandb, "Api", lambda timeout: fake_api)


def test_only_finished_trials_of_stamp_count(monkeypatch):
    """A pruned trial counts, a killed one does not even with a metric, and a sweep under another stamp is not read"""
    runs = [
        FakeRun("trained", [0.5], ended_s_ago=300.0, sweep_name="new"),
        FakeRun("pruned", [0.9], pruned=True, ended_s_ago=200.0, sweep_name="new"),
        FakeRun("cut", [0.8], state="preempted", ended_s_ago=100.0, sweep_name="new"),
        FakeRun("killed", [0.1], state="crashed", ended_s_ago=10.0, sweep_name="new"),
        FakeRun("killed_before_validation", [], state="failed", sweep_name="new"),
        FakeRun("old_setup", [0.01], ended_s_ago=5.0, sweep_name="old"),
        FakeRun("old_setup_failed", [], state="failed", sweep_name="old"),
    ]
    _serve_project(monkeypatch, [fake_sweep("new", "stamp_b"), fake_sweep("old", "stamp_a")], runs)

    trials = get_sweep_trials("stub_project", "stamp_b")

    assert [run.id for run in trials.completed_runs] == ["trained", "pruned"]
    # The preempted trial is the last that made progress, the killed one ended later
    assert time.time() - trials.last_progress_at == pytest.approx(100.0, abs=5.0)
    assert [run.id for run in runs if run.deleted] == ["killed_before_validation"]
    assert get_sweep_id("stub_project", "stamp_b") == "new"
    assert get_sweep_id("stub_project", "stamp_c") is None


@pytest.mark.parametrize("cancel_returncode", [0, 1])
def test_clean_sweeps_cancels_active_sweeps_or_raises(monkeypatch, cancel_returncode):
    """wandb refuses to cancel an ended sweep, so only active ones are canceled, and a failed cancel keeps every run"""
    runs = [FakeRun("trial", [0.5], sweep_name="active")]
    _serve_project(monkeypatch, [fake_sweep("active", "stamp_a"), fake_sweep("ended", "stamp_a", state="CANCELED")], runs)
    canceled_paths = []

    def cancel_sweep(command, **kwargs):
        canceled_paths.append(command[-1])
        return SimpleNamespace(returncode=cancel_returncode, stderr="stub error")

    monkeypatch.setattr(wandb_utils.subprocess, "run", cancel_sweep)

    if cancel_returncode == 0:
        run_clean_sweeps(["stub_project"])
    else:
        with pytest.raises(RuntimeError, match="stub error"):
            run_clean_sweeps(["stub_project"])

    assert canceled_paths == ["stub-entity/stub_project/active"]
    assert runs[0].deleted == (cancel_returncode == 0)
