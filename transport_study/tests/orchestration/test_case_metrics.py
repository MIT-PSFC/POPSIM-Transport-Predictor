"""Subsets metric item on hand-built records: each subset against a hand count"""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pytest

from transport_study.orchestration.case_metrics import (
    StagedTimesliceMetrics,
    _modern_record_mask,
    _subset_metrics,
)
from transport_study.orchestration.shot_subsets import SUBSET_NAMES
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
