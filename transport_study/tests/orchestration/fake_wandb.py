"""Fake wandb runs of a sweep, shared by the tests of the trial ranking and of the sweep finalization"""

import json
from datetime import UTC, datetime, timedelta

from popsim.ml import TrainConfig
from popsim.ml.loggers import STOP_REQUESTED_SUMMARY_KEY

from transport_study.orchestration.wandb_utils import SWEEP_METRIC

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
    """A wandb run whose summary holds the last logged val loss and whose config is JSON, as wandb's are.

    history is every val loss the run logged, of which wandb serves the first served_rows, all of them at None.
    The summary holds no val loss while no row is served.
    The run ended ended_s_ago seconds before it was built.
    """

    def __init__(
        self,
        run_id: str,
        history: list,
        state: str = "finished",
        pruned: bool = False,
        served_rows: int | None = None,
        ended_s_ago: float = 0.0,
    ):
        self.id = run_id
        self.name = run_id
        self.state = state
        config_trial = REFERENCE_TRAIN_CONFIG.model_dump() | {"project": run_id}
        config_json = json.dumps(config_trial)
        self.config = json.loads(config_json)
        self.served_history = history if served_rows is None else history[:served_rows]
        self.summary = {STOP_REQUESTED_SUMMARY_KEY: pruned}
        if len(self.served_history) > 0:
            self.summary[SWEEP_METRIC] = history[-1]
        time_built = datetime.now(UTC)
        time_since_end = timedelta(seconds=ended_s_ago)
        time_ended = time_built - time_since_end
        self.heartbeat_at = time_ended.isoformat()

    def scan_history(self, keys: list[str]) -> list[dict]:
        return [{SWEEP_METRIC: value} for value in self.served_history]
