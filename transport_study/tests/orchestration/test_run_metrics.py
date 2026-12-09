"""Study.run_metrics: refused under a queued job of the study, and the analysis covers the matched cases alone"""

import pytest
import xarray as xr

from transport_study.orchestration import study as study_module
from transport_study.orchestration.study import STAGE_ITEM, write_netcdf_atomic
from transport_study.power_balance_transfer.power_balance_study import PowerBalanceStudy

DATASET_PATHS = {"cmod-low": "path/to/cmod_low.nc", "cmod-high": "path/to/cmod_high.nc"}
OTHER_ITEM = "other"


@pytest.fixture
def study_config(tmp_path) -> PowerBalanceStudy.Config:
    settings = dict(
        study_name="test_metrics",
        dataset_paths=dict(DATASET_PATHS),
        target_device="cmod-high",
        working_dir_base=tmp_path / "working_dir_base",
        training_datasets=("cmod-low",),
        model_types=("dd-mlp", "dd-transformer"),
        domain_adaptation_methods=("none",),
        num_target_shots_options=(0,),
        target_test_set_size=60,
        partition="fake_partition",
        wandb_entity=None,
    )
    return PowerBalanceStudy.Config(**settings)


@pytest.fixture
def study(study_config, monkeypatch) -> PowerBalanceStudy:
    """A study of two model types whose every case holds a result file and two metric items, with nothing queued"""
    monkeypatch.setattr(PowerBalanceStudy, "METRIC_ITEMS", (STAGE_ITEM, OTHER_ITEM))
    monkeypatch.setattr(study_module, "get_running_job_names", lambda: set())
    study = PowerBalanceStudy(study_config)
    for case in study.cases:
        write_netcdf_atomic(xr.Dataset(), study.result_path(case))
        for item_name in PowerBalanceStudy.METRIC_ITEMS:
            write_netcdf_atomic(xr.Dataset(), study.metric_item_path(case, item_name))
    return study


def test_run_metrics_refuses_queued_job_of_study(study, study_config, monkeypatch):
    monkeypatch.setattr(study_module, "get_running_job_names", lambda: {"analysis_case.x.test_metrics"})
    with pytest.raises(RuntimeError, match="queued or running"):
        PowerBalanceStudy.run_metrics(study_config, items=STAGE_ITEM, recompute=True)
    assert all(study.metric_item_path(case, STAGE_ITEM).exists() for case in study.cases)


def test_run_metrics_analyzes_matched_cases_alone(study, study_config, monkeypatch):
    analyzed: list[tuple[tuple[str, ...], list[str], bool]] = []

    def record_analysis(self, enable_parallelism, item_names, cases, recompute):
        analyzed.append((item_names, [str(case) for case in cases], recompute))

    monkeypatch.setattr(PowerBalanceStudy, "run_analysis", record_analysis)
    monkeypatch.setattr(PowerBalanceStudy, "write_collected_results", lambda self, enable_parallelism: None)

    PowerBalanceStudy.run_metrics(study_config, items=STAGE_ITEM, cases="case.dd-mlp.*", recompute=True)

    matched_names = [str(case) for case in study.cases if case.model_type == "dd-mlp"]
    assert 0 < len(matched_names) < len(study.cases)
    assert analyzed == [((STAGE_ITEM,), matched_names, True)]
