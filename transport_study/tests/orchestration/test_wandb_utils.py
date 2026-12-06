"""The tuned config comes from the sweep trial with the lowest val loss it ever logged, among trials trained to completion."""

import json

from popsim.ml import TrainConfig
from popsim.ml.loggers import STOP_REQUESTED_SUMMARY_KEY

from transport_study.orchestration.wandb_utils import (
    SWEEP_METRIC,
    get_best_train_config,
)

# The int keys of a TORAX config are what JSON cannot hold
REFERENCE_TRAIN_CONFIG = TrainConfig(
    project="test-wandb-utils",
    train_run_builder="some_module.SomeTrainRunBuilder",
    max_epochs=4,
    epochs_per_val=1,
    dataloader_config={"target_vars": ["n_e_1e20", "t_e_keV"]},
    model_init_config={"nn_width": 8, "torax_config": {"profile_conditions": {"T_e": {0: {0: 0.3, 1: 0.2}}}}},
    loss_config={"huber_delta": 0.5},
    optimizer_config={"lr0": 1e-3, "submodule_lr_factors": {"p_oh_predictor": 0.1}},
)


class FakeRun:
    """A wandb run whose summary holds the last logged val loss and whose config is JSON, as wandb's are."""

    def __init__(self, run_id: str, history: list, state: str = "finished", pruned: bool = False):
        self.id = run_id
        self.name = run_id
        self.state = state
        config_trial = REFERENCE_TRAIN_CONFIG.model_dump() | {"project": run_id}
        config_json = json.dumps(config_trial)
        self.config = json.loads(config_json)
        self.summary = {SWEEP_METRIC: history[-1], STOP_REQUESTED_SUMMARY_KEY: pruned}
        self.history = history

    def scan_history(self, keys: list[str]) -> list[dict]:
        return [{SWEEP_METRIC: value} for value in self.history]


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
