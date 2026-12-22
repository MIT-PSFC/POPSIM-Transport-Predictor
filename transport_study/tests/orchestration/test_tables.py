"""Tests for the generic per-axis comparison table writer and the shot subset tables it writes"""

from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from transport_study.orchestration.shot_subsets import SUBSET_NAMES
from transport_study.orchestration.stages import STAGE_AGG_NAMES
from transport_study.orchestration.tables import (
    ComparisonTableSpec,
    write_case_comparison_tables,
    write_subset_comparison_tables,
)

SPEC = ComparisonTableSpec(
    axis_names=("a", "num_target_shots"),
    case_field_order=("a", "b", "num_target_shots"),
    field_tokens={"a": "a_{}", "b": "b_{}", "num_target_shots": "targ_{}"},
    columns=(("metric", "metric"),),
    stage_metrics=("metric",),
    headline_metric="metric",
)


def _example_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "a": ["x", "y", "x", "x"],
            "b": ["b1", "b1", "b1", "b1"],
            "num_target_shots": [0, 0, 10, 5],
            "case_idx": [0, 1, 2, 3],
            "metric": [1.0, 2.5, 0.5, float("nan")],
        }
    )


def test_writes_case_stats_csv(tmp_path):
    write_case_comparison_tables(_example_frame(), SPEC, tmp_path)
    csv_path = tmp_path / "tables" / "case_stats.csv"
    assert csv_path.exists()
    df = pd.read_csv(csv_path)
    assert len(df) == 4
    assert list(df.columns) == ["a", "b", "num_target_shots", "case_idx", "metric"]


def test_group_table_content_and_numeric_ordering(tmp_path):
    write_case_comparison_tables(_example_frame(), SPEC, tmp_path)

    # Three rows share (a=x, b=b1) so the num_target_shots axis gets a table,
    # with the shot counts sorted as numbers (5 before 10) and the NaN metric rendered as a dash
    table_path = tmp_path / "tables" / "num_target_shots" / "a_x.b_b1.md"
    expected = (
        "# num_target_shots comparison\n"
        "\n"
        "Fixed: a=x, b=b1\n"
        "\n"
        "| num_target_shots | metric |\n"
        "|---|---|\n"
        "| 0 | 1 |\n"
        "| 5 | - |\n"
        "| 10 | 0.5 |\n"
    )
    assert table_path.read_text() == expected


def test_column_without_value_left_out_of_table(tmp_path):
    """A column stays while one row of the table holds a value, a column of dashes alone goes"""
    spec = replace(SPEC, columns=(("metric", "metric"), ("empty", "empty"), ("partial", "partial")))
    df = _example_frame().assign(empty=np.nan, partial=[np.nan, np.nan, 3.0, np.nan])
    write_case_comparison_tables(df, spec, tmp_path)

    table_lines = (tmp_path / "tables" / "num_target_shots" / "a_x.b_b1.md").read_text().splitlines()
    assert table_lines[4:] == [
        "| num_target_shots | metric | partial |",
        "|---|---|---|",
        "| 0 | 1 | - |",
        "| 5 | - | - |",
        "| 10 | 0.5 | 3 |",
    ]
    csv_columns = pd.read_csv(tmp_path / "tables" / "case_stats.csv").columns
    assert "empty" in csv_columns


def test_singleton_groups_skipped(tmp_path):
    write_case_comparison_tables(_example_frame(), SPEC, tmp_path)

    # Along the a axis only (b1, targ 0) has two members
    a_tables = sorted(p.name for p in (tmp_path / "tables" / "a").glob("*.md"))
    assert a_tables == ["b_b1.targ_0.md"]


def test_empty_frame_writes_nothing(tmp_path):
    write_case_comparison_tables(_example_frame().iloc[:0], SPEC, tmp_path)
    assert not (tmp_path / "tables").exists()


SUBSET_SPEC = ComparisonTableSpec(
    axis_names=("model_type",),
    case_field_order=("model_type", "training_data", "domain_adaptation", "num_target_shots"),
    field_tokens={"model_type": "{}", "training_data": "td_{}", "domain_adaptation": "da_{}", "num_target_shots": "targ_{}"},
    columns=(("score", "score_mean_all"),),
    stage_metrics=("score",),
    headline_metric="score",
    excluded_model_types=("prereq",),
)


def _collected_subsets() -> xr.Dataset:
    """Collected subsets item of two main model types and a prereq type, training_data and domain_adaptation coords shared by every case.

    At the "all" stage the score of case c over subset k is 10 c + k, and 99 at every other stage.
    The subset holds 2 k shots in every case, so none in the first subset.
    """
    n_cases, n_subsets, n_stages = 3, len(SUBSET_NAMES), len(STAGE_AGG_NAMES)
    case_offsets = 10.0 * np.arange(n_cases)[:, None]
    subset_offsets = np.arange(n_subsets)[None, :]
    score_mean = np.full((n_cases, n_subsets, n_stages), 99.0)
    score_mean[:, :, STAGE_AGG_NAMES.index("all")] = case_offsets + subset_offsets
    subset_shot_counts = 2 * np.arange(n_subsets)
    shot_count = np.broadcast_to(subset_shot_counts, (n_cases, n_subsets))
    score_seed_std = np.full(score_mean.shape, 0.25)
    dims = ("case_idx", "subset", "stage")
    return xr.Dataset(
        {
            "score_mean": (dims, score_mean),
            "score_mean_best": (dims, score_mean - 0.5),
            "score_mean_seed_std": (dims, score_seed_std),
            "shot_count": (("case_idx", "subset"), shot_count),
        },
        coords={
            "case_idx": np.arange(n_cases),
            "subset": list(SUBSET_NAMES),
            "stage": list(STAGE_AGG_NAMES),
            "model_type": ("case_idx", ["m1", "m2", "prereq"]),
            "num_target_shots": ("case_idx", [0, 0, 0]),
            "training_data": "cmod",
            "domain_adaptation": "none",
        },
    )


def test_subset_table_holds_headline_metric_and_shot_count_of_subsets_with_shots(tmp_path):
    write_subset_comparison_tables(_collected_subsets(), SUBSET_SPEC, tmp_path)

    table_lines = (tmp_path / "tables" / "model_type" / "td_cmod.da_none.targ_0.md").read_text().splitlines()
    headers = [cell.strip() for cell in table_lines[4].strip("|").split("|")]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in table_lines[6:]]
    cells_by_model = {row[0]: dict(zip(headers[1:], row[1:], strict=True)) for row in rows}
    # The prereq type is left out, and the scores are those of the "all" stage
    assert set(cells_by_model) == {"m1", "m2"}
    modern_idx = SUBSET_NAMES.index("modern")
    # No case without adaptation is scored on the target
    assert cells_by_model["m1"]["scored on"] == "source"
    # The first subset holds a score but no shot
    assert "all shots" not in headers
    assert cells_by_model["m1"]["ecrf shots"] == "2"
    assert cells_by_model["m2"]["score mean, modern"] == f"{10 + modern_idx}"
    assert cells_by_model["m2"]["modern seed std"] == "0.25"
    assert cells_by_model["m2"]["modern shots"] == f"{2 * modern_idx}"
    # The csv also keeps the value of the best seed
    df = pd.read_csv(tmp_path / "tables" / "case_stats.csv")
    assert df["score_mean_best_modern"].tolist() == [modern_idx - 0.5, 10 + modern_idx - 0.5]
