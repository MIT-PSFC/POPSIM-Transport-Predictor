"""Metric items of a case.

The subsets item on hand-built records, each subset against a hand count,
the join of the lead-time window starts to those records,
and the lead-time item of a small power balance study trained on synthetic stores, against the result file of the case.
"""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pytest
import xarray as xr

from transport_study import EPISODE_DIM, TIME_COORD, TIME_DIM
from transport_study.modules.trb_utils import real_timeslice_mask
from transport_study.orchestration.case_metrics import (
    StagedTimesliceMetrics,
    _modern_record_mask,
    _subset_metrics,
    _window_start_records,
    case_timeslice_metrics,
    compute_missing_metric_items,
)
from transport_study.orchestration.lead_time import (
    LEAD_BIN_DIM,
    LEAD_BIN_HIGH_COORD,
)
from transport_study.orchestration.seed_results import BEST_SEED_ATTR, SEED_DIM
from transport_study.orchestration.shot_subsets import SUBSET_NAMES
from transport_study.orchestration.study import LEAD_TIME_ITEM
from transport_study.power_balance_transfer.power_balance_study import PowerBalanceStudy
from transport_study.power_balance_transfer.study_metrics import (
    LEAD_TIME_BIN_EDGES_MS,
    LEAD_TIME_START_SPACING_STEPS,
    LEAD_TIME_WINDOW_STEPS,
    load_stage_dataset,
)
from transport_study.tests.datasets.synthetic_store import write_synthetic_store
from transport_study.tests.serial_runs import run_case_seeds
from transport_study.tests.stubs import StubCase

# The module _subset_metrics reads the metric names of the study from
METRIC_NAMES = ("score",)

SEEDS = np.array([0, 1])
BEST_SEED = 1
# One row per scored shot: device, shot number, NBI, ECRF, and the score of each of its records for the best seed.
# Shot 10 is a shot of both devices. No shot has neither heating system.
SHOT_ROWS = (
    ("devA", 10, True, False, (1.0, 2.0)),
    ("devA", 30, False, True, (3.0,)),
    ("devB", 10, True, True, (4.0, 6.0)),
    ("devB", 20, True, False, (8.0,)),
)
# Shot 30 of devA and shot 20 of devB are newer than their pools
POOL_SHOTS = {"devA": np.array([5, 20]), "devB": np.array([15])}
# The other seed scores this many times the best seed
OTHER_SEED_FACTOR = 3.0


@dataclass
class ScoreMetrics(StagedTimesliceMetrics):
    METRIC_PREFIX: ClassVar[str] = "metric_"

    metric_score: np.ndarray


def _ts_metrics() -> ScoreMetrics:
    """Records of SHOT_ROWS, every one a flattop timeslice without auxiliary heating"""
    columns: dict[str, list] = {name: [] for name in ("ds_source", "shot", "has_nbi", "has_ecrf", "score")}
    for device, shot, has_nbi, has_ecrf, scores in SHOT_ROWS:
        for score in scores:
            columns["ds_source"].append(device)
            columns["shot"].append(shot)
            columns["has_nbi"].append(has_nbi)
            columns["has_ecrf"].append(has_ecrf)
            columns["score"].append(score)
    n_records = len(columns["shot"])
    score_best = np.array(columns["score"])
    score_per_seed = np.stack([OTHER_SEED_FACTOR * score_best, score_best], axis=1)
    return ScoreMetrics(
        shot=np.array(columns["shot"]),
        ds_source=np.array(columns["ds_source"]),
        time=1e-3 * np.arange(n_records),
        stage=np.full(n_records, "flattop"),
        aux_heated=np.zeros(n_records, dtype=bool),
        has_nbi=np.array(columns["has_nbi"]),
        has_ecrf=np.array(columns["has_ecrf"]),
        seeds=SEEDS,
        best_seed=BEST_SEED,
        metric_score=score_per_seed,
    )


@pytest.fixture
def study(make_stub_study, monkeypatch):
    """Stub study that scores METRIC_NAMES and whose training pools are POOL_SHOTS"""
    study = make_stub_study([StubCase(name="case.test")])
    study.ANALYSIS_METRICS_MODULE = __name__
    monkeypatch.setattr(study, "training_pool_shots", lambda device: POOL_SHOTS[device])
    return study


def test_subset_means_and_shot_counts_match_hand_count(study):
    subsets_ds = _subset_metrics(study, study.cases[0], _ts_metrics())

    assert subsets_ds["subset"].values.tolist() == list(SUBSET_NAMES)
    # Scores of the best seed over the shots of each subset, by hand from SHOT_ROWS and POOL_SHOTS
    expected_scores = {
        "all": [1.0, 2.0, 3.0, 4.0, 6.0, 8.0],
        "ecrf": [3.0, 4.0, 6.0],
        "nbi": [1.0, 2.0, 4.0, 6.0, 8.0],
        "ecrf_and_nbi": [4.0, 6.0],
        "no_ecrf_no_nbi": [],
        "ecrf_no_nbi": [3.0],
        "nbi_no_ecrf": [1.0, 2.0, 8.0],
        "modern": [3.0, 8.0],
    }
    expected_shot_counts = {
        "all": 4,
        "ecrf": 2,
        "nbi": 3,
        "ecrf_and_nbi": 1,
        "no_ecrf_no_nbi": 0,
        "ecrf_no_nbi": 1,
        "nbi_no_ecrf": 2,
        "modern": 2,
    }
    for subset in SUBSET_NAMES:
        subset_ds = subsets_ds.sel(subset=subset, stage="flattop")
        scores = expected_scores[subset]
        assert int(subset_ds["shot_count"]) == expected_shot_counts[subset], subset
        assert float(subset_ds["score_count_best"]) == len(scores), subset
        if not scores:
            assert np.isnan(subset_ds["score_mean_best"]), subset
            assert np.isnan(subset_ds["score_mean"]), subset
            continue
        best_mean = np.mean(scores)
        other_mean = OTHER_SEED_FACTOR * best_mean
        np.testing.assert_allclose(subset_ds["score_mean_best"], best_mean, err_msg=subset)
        np.testing.assert_allclose(subset_ds["score_mean"], 0.5 * (best_mean + other_mean), err_msg=subset)
        np.testing.assert_allclose(subset_ds["score_mean_seed_std"], (other_mean - best_mean) / np.sqrt(2.0), err_msg=subset)

    # No record is a rampup timeslice, so that stage is empty in every subset
    assert float(subsets_ds["score_count_best"].sel(stage="rampup").sum()) == 0


def test_every_shot_modern_without_pool_shot(study, monkeypatch):
    monkeypatch.setattr(study, "training_pool_shots", lambda device: np.array([], dtype=int))

    mask_modern = _modern_record_mask(study, _ts_metrics())

    assert mask_modern.all()


def test_scored_shot_never_counts_as_pool_shot(study, monkeypatch):
    """Scored shot 30 of devA in the pool would leave no shot of devA modern, left out of it shot 30 is newer than pool shot 20"""
    pools_with_scored_shot = {"devA": np.array([5, 20, 30]), "devB": POOL_SHOTS["devB"]}
    monkeypatch.setattr(study, "training_pool_shots", lambda device: pools_with_scored_shot[device])

    mask_modern = _modern_record_mask(study, _ts_metrics())

    # Records in SHOT_ROWS order: two of devA shot 10, one of devA shot 30, two of devB shot 10, one of devB shot 20
    np.testing.assert_array_equal(mask_modern, [False, False, True, False, False, True])


def test_window_starts_join_records_of_their_device_and_shot():
    """A start is the record of its device and shot at its time, and no record where that shot has none at that time.

    Records in SHOT_ROWS order, 1 [ms] apart: two of devA shot 10, one of devA shot 30, two of devB shot 10, one of devB shot 20.
    """
    start_devices = np.array(["devA", "devB", "devA", "devB", "devA"], dtype=object)
    start_shots = np.array([10, 10, 10, 30, 30])
    # The third start is at the time of a record of devB shot 10, and devB has no shot 30
    start_times = np.array([1e-3, 3e-3, 3e-3, 2e-3, 2e-3 + 1e-9])

    record_positions = _window_start_records(_ts_metrics(), start_devices, start_shots, start_times)

    assert record_positions.tolist() == [1, 3, -1, -1, 2]


@pytest.mark.slow
def test_lead_time_item_matches_result_file_of_trained_case(tmp_path, make_synthetic_study):
    """Lead-time item of a trained dd-mlp case against values read from its result file.

    The stores hold a stored energy that grows in time, every timeslice a fresh equilibrium, in shots of 30 to 50 steps.
    Checked for every stage-free ("all") bin:
    1. the pairs: a start every LEAD_TIME_START_SPACING_STEPS steps of each scored shot, paired with every later step of the shot
    2. persistence: the mean |energy(target) - energy(start)| over those pairs, from the targets of the result file
    3. the model: a window from the first step of a shot is the whole-shot rollout,
       so where every pair of a bin starts there the score of each seed is its mean whole-shot error over the target steps
    The stages rampup, flattop, and rampdown split the pairs of every bin.
    """
    store_paths = {}
    for device in ("cmod", "mast"):
        store_paths[device] = tmp_path / f"{device}.zarr"
        write_synthetic_store(store_paths[device], internal=False, time_growth=0.5)
    study = make_synthetic_study(
        PowerBalanceStudy, store_paths, "dd-mlp", "none", 20, 10, debug=True, data_normalization_methods=("dimensionless-fgw",)
    )
    (case,) = study.cases
    run_case_seeds(study, case)
    result_ds = xr.load_dataset(study.result_path(case))
    # The stage dataset is cached per device name, and the stores of this test are its own
    load_stage_dataset.cache_clear()
    ts_metrics = case_timeslice_metrics(study, result_ds)

    compute_missing_metric_items(study, case, (LEAD_TIME_ITEM,), ts_metrics)
    lead_ds = xr.load_dataset(study.metric_item_path(case, LEAD_TIME_ITEM))

    seeds = result_ds[SEED_DIM].values.tolist()
    best_seed = int(result_ds.attrs[BEST_SEED_ATTR])
    assert len(seeds) == 2
    n_bins = len(LEAD_TIME_BIN_EDGES_MS) - 1
    assert lead_ds[LEAD_BIN_DIM].values.tolist() == list(LEAD_TIME_BIN_EDGES_MS[:-1])
    assert lead_ds[LEAD_BIN_HIGH_COORD].values.tolist() == list(LEAD_TIME_BIN_EDGES_MS[1:])

    # Pairs by brute force from the result file, a step of the stores is 1 [ms]
    pair_counts = np.zeros(n_bins)
    first_start_pair_counts = np.zeros(n_bins)
    lead_sums = np.zeros(n_bins)
    persistence_sums = np.zeros(n_bins)
    model_sums = {seed: np.zeros(n_bins) for seed in seeds}
    mask_real = real_timeslice_mask(result_ds[TIME_COORD]).transpose(EPISODE_DIM, TIME_DIM).values
    energy_targ = result_ds["energy_mhd_MJ_targ"].transpose(EPISODE_DIM, TIME_DIM).values
    error_abs = result_ds["error_abs_ts"].transpose(SEED_DIM, EPISODE_DIM, TIME_DIM).values
    for shot_position in range(result_ds.sizes[EPISODE_DIM]):
        n_steps = int(mask_real[shot_position].sum())
        for start_step in range(0, n_steps - 1, LEAD_TIME_START_SPACING_STEPS):
            for target_step in range(start_step + 1, min(start_step + LEAD_TIME_WINDOW_STEPS, n_steps)):
                lead_ms = target_step - start_step
                bin_position = int(np.searchsorted(LEAD_TIME_BIN_EDGES_MS, lead_ms, side="right")) - 1
                if bin_position < 0 or bin_position >= n_bins:
                    continue
                pair_counts[bin_position] += 1
                first_start_pair_counts[bin_position] += start_step == 0
                lead_sums[bin_position] += lead_ms
                persistence_sums[bin_position] += abs(energy_targ[shot_position, target_step] - energy_targ[shot_position, start_step])
                for seed_position, seed in enumerate(seeds):
                    model_sums[seed][bin_position] += error_abs[seed_position, shot_position, target_step]
    mask_pairs = pair_counts > 0
    assert mask_pairs.any()

    lead_all = lead_ds.sel(stage="all")
    # 1.
    np.testing.assert_array_equal(lead_all["pair_count"].values, pair_counts)
    np.testing.assert_allclose(lead_all["lead_ms_mean"].values[mask_pairs], lead_sums[mask_pairs] / pair_counts[mask_pairs])
    assert np.isnan(lead_all["score_mean"].values[~mask_pairs]).all()
    # 2. The targets of the result file are float32
    expected_persistence = persistence_sums[mask_pairs] / pair_counts[mask_pairs]
    assert (expected_persistence > 0).all()
    np.testing.assert_allclose(lead_all["persistence_mean"].values[mask_pairs], expected_persistence, rtol=1e-4)
    # 3.
    mask_first_start = mask_pairs & (first_start_pair_counts == pair_counts)
    assert mask_first_start.any()
    seed_means = np.stack([model_sums[seed][mask_first_start] / pair_counts[mask_first_start] for seed in seeds])
    best_seed_position = seeds.index(best_seed)
    np.testing.assert_allclose(lead_all["score_mean"].values[mask_first_start], seed_means.mean(axis=0), rtol=1e-4)
    np.testing.assert_allclose(lead_all["score_mean_best"].values[mask_first_start], seed_means[best_seed_position], rtol=1e-4)
    np.testing.assert_allclose(lead_all["score_mean_seed_std"].values[mask_first_start], seed_means.std(axis=0, ddof=1), rtol=1e-3)
    np.testing.assert_array_equal(lead_all["diverged_mean"].values[mask_pairs], 0.0)

    stage_pair_counts = lead_ds["pair_count"].sel(stage=["rampup", "flattop", "rampdown"]).sum("stage")
    np.testing.assert_array_equal(stage_pair_counts.values, pair_counts)
