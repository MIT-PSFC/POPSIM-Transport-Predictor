"""Lead-time figures of a collected lead-time item: which cases share a figure"""

import shutil
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from transport_study.orchestration.comparison_figures import lead_time_figures
from transport_study.orchestration.lead_time import (
    LEAD_BIN_DIM,
    LEAD_BIN_EDGES_MS,
    TRAINING_SEGMENT_MS,
)
from transport_study.orchestration.stages import STAGE_AGG_NAMES
from transport_study.power_balance_transfer.plotting import LAYOUT

OUTPUT_DIR = Path(__file__).parents[1] / "test_outputs" / "orchestration" / "test_comparison_figures"

# model type, training data, domain adaptation, target shots
CASE_ROWS = (
    ("dd-mlp", "cmod", "none", 0),
    ("sciml-taue-nn", "cmod", "none", 0),
    ("dd-mlp", "cmod", "weighted", 10),
    ("sciml-taue-nn", "cmod", "weighted", 10),
    ("dd-mlp", "cmod", "weighted", 100),
    ("dd-mlp", "exnihilo", "none", 10),
)


def _collected_lead_time_metrics() -> xr.Dataset:
    """Collected lead-time item of CASE_ROWS: a score that grows with the lead time, below persistence up to the training segment"""
    n_cases, n_stages = len(CASE_ROWS), len(STAGE_AGG_NAMES)
    bin_lows = np.array(LEAD_BIN_EDGES_MS[:-1], dtype=float)
    bin_highs = np.array(LEAD_BIN_EDGES_MS[1:], dtype=float)
    lead_ms = 0.5 * (bin_lows + bin_highs)
    case_scale = 1.0 + 0.3 * np.arange(n_cases)[:, None, None]
    stage_scale = 1.0 + 0.1 * np.arange(n_stages)[None, :, None]
    persistence = 0.02 * lead_ms[None, None, :] * stage_scale * np.ones((n_cases, 1, 1))
    score = persistence * case_scale * (lead_ms[None, None, :] / TRAINING_SEGMENT_MS) ** 0.5
    dims = ("case_idx", "stage", LEAD_BIN_DIM)
    ds = xr.Dataset(
        {
            "score_mean": (dims, score),
            "score_mean_seed_std": (dims, 0.1 * score),
            "persistence_mean": (dims, persistence),
            "lead_ms_mean": (dims, np.broadcast_to(lead_ms, score.shape)),
        },
        coords={"case_idx": np.arange(n_cases), "stage": list(STAGE_AGG_NAMES), LEAD_BIN_DIM: list(LEAD_BIN_EDGES_MS[:-1])},
    )
    case_coords = {
        "model_type": [row[0] for row in CASE_ROWS],
        "training_data": [row[1] for row in CASE_ROWS],
        "domain_adaptation": [row[2] for row in CASE_ROWS],
        "num_target_shots": [row[3] for row in CASE_ROWS],
        "data_normalization": ["normalized-fgw"] * n_cases,
        "stat_normalization": ["none"] * n_cases,
        "freeze_submodules": [False] * n_cases,
        "multiobjective": [False] * n_cases,
        "dedicated_p_rad": [True] * n_cases,
        "target_shot_order": ["ascending"] * n_cases,
        "model_size": ["default"] * n_cases,
    }
    return ds.assign_coords({name: ("case_idx", values) for name, values in case_coords.items()})


@pytest.mark.slow
def test_lead_time_figure_per_target_shots_and_combination_of_other_fields():
    """Model types of one training set, adaptation, and number of target shots share a figure, named by those"""
    figure_dir = OUTPUT_DIR / "test_lead_time_figure_per_target_shots_and_combination_of_other_fields"
    shutil.rmtree(figure_dir, ignore_errors=True)
    ds_collected = _collected_lead_time_metrics()

    lead_time_figures(ds_collected, LAYOUT, "Stored energy error [MJ]", TRAINING_SEGMENT_MS, figure_dir)

    figure_names = sorted(path.name for path in figure_dir.glob("*.png"))
    fixed_tokens = "freeze_False.mo_False.prad_True.order_ascending.size_default"
    assert figure_names == [
        f"td_cmod.norm_normalized-fgw.stat_none.da_none.{fixed_tokens}.targ_0.png",
        f"td_cmod.norm_normalized-fgw.stat_none.da_weighted.{fixed_tokens}.targ_10.png",
        f"td_cmod.norm_normalized-fgw.stat_none.da_weighted.{fixed_tokens}.targ_100.png",
        f"td_exnihilo.norm_normalized-fgw.stat_none.da_none.{fixed_tokens}.targ_10.png",
    ]
