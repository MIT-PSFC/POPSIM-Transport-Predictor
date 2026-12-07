"""The tuned config comes from the sweep trial with the lowest val loss it ever logged, among trials trained to completion."""

import pytest

from transport_study.orchestration.wandb_utils import (
    HISTORY_SERVE_WAIT_S,
    SweepHistoryPendingError,
    get_best_train_config,
)
from transport_study.tests.orchestration.fake_wandb import (
    REFERENCE_TRAIN_CONFIG,
    FakeRun,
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
