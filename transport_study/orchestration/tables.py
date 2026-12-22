"""Generic per-axis comparison tables for study results.

For every case axis (a case-grid field worth comparing across) and every
combination of the remaining case fields, one markdown table comparing the
cases that differ only along that axis, plus a flat case_stats.csv with one
row per case for ad hoc analysis.

Each study declares a ComparisonTableSpec in its tables module.
The same spec gives the tables of the shot subsets (write_subset_comparison_tables):
the headline metric and the scored shot count of every subset, read from the collected subsets item alone.
Every stats frame says on which devices a case is scored (SCORED_ON_COLUMN), since scores on source and on target shots are not comparable.
The studies whose collect_results is the per-case scalar summary (dims case_idx) build their stats frame here too,
the profile study builds its own from its long-form per-shot records.
Everything downstream of that frame (grouping, markdown, csv) is shared here.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from loguru import logger

from transport_study.orchestration.shot_subsets import SUBSET_NAMES, scored_on_source_mask
from transport_study.orchestration.stages import STAGE_AGG_NAMES


@dataclass(frozen=True)
class ComparisonTableSpec:
    """Study-specific vocabulary for the comparison tables.

    axis_names: case fields a table can compare across (subset of case_field_order)
    case_field_order: every case-grid field, in filename and csv column order
    field_tokens: per-field filename token template (e.g. "td_{}"), mirroring
        the case-string vocabulary so table filenames read like case names
    columns: (table header, dataframe column) pairs
    stage_metrics: the metrics of the collected metrics dataset, merged in as <metric>_mean<suffix>_<stage> columns
    headline_metric: the one of them the shot subset tables report
    excluded_model_types: submodule prereq case types, whose errors are not comparable to the main models
    """

    axis_names: tuple[str, ...]
    case_field_order: tuple[str, ...]
    field_tokens: dict[str, str]
    columns: tuple[tuple[str, str], ...]
    stage_metrics: tuple[str, ...]
    headline_metric: str
    excluded_model_types: tuple[str, ...] = ()


# Column of a stats frame, "source" or "target", the devices of the shots a case is scored on, and its table column
SCORED_ON_COLUMN = "scored_on"
SCORED_ON_TABLE_COLUMN = ("scored on", SCORED_ON_COLUMN)

# The three seed values of a per-stage mean (orchestration.seed_results.seed_statistics)
SEED_SUFFIXES = ("", "_best", "_seed_std")


def add_scored_on(df: pd.DataFrame) -> pd.DataFrame:
    """Return a per-case frame with its SCORED_ON_COLUMN, from its training_data and domain_adaptation columns"""
    mask_source_scored = scored_on_source_mask(df["training_data"].to_numpy(), df["domain_adaptation"].to_numpy())
    return df.assign(**{SCORED_ON_COLUMN: np.where(mask_source_scored, "source", "target")})


def merge_stage_metrics(df: pd.DataFrame, metrics_ds: xr.Dataset, metric_names: tuple[str, ...]) -> pd.DataFrame:
    """Merge the per-stage means from a collected metrics dataset (dims case_idx x stage)
    into a per-case frame as <metric>_mean<suffix>_<stage> columns, one per SEED_SUFFIXES entry:
    the seed mean, the best seed's and the seed std.
    NaN for cases without valid metrics."""
    column_sources = [
        (f"{metric}_mean{suffix}_{stage}", f"{metric}_mean{suffix}", stage)
        for metric in metric_names
        for suffix in SEED_SUFFIXES
        for stage in STAGE_AGG_NAMES
    ]
    if metrics_ds.data_vars and "case_idx" in metrics_ds.dims:
        stage_cols = {column: metrics_ds[var].sel(stage=stage).values for column, var, stage in column_sources}
        stage_df = pd.DataFrame({"case_idx": metrics_ds["case_idx"].values, **stage_cols})
        return df.merge(stage_df, on="case_idx", how="left")
    for column, _, _ in column_sources:
        df[column] = np.nan
    return df


# Integral error medians of the per-case scalar summary (Study.collect_results)
SUMMARY_ERROR_VARS = ("err_rel_shot_med", "err_abs_shot_med")


def summary_case_stats_frame(results_ds: xr.Dataset, metrics_ds: xr.Dataset, spec: ComparisonTableSpec) -> pd.DataFrame:
    """One row per main-model case of a per-case scalar summary.

    Columns: the case-grid coords, SCORED_ON_COLUMN, the integral error medians,
    and the per-stage time-averaged metrics (NaN for cases without valid metrics).
    """
    df = results_ds[list(SUMMARY_ERROR_VARS)].to_dataframe().reset_index()
    # Case coords shared by every case (e.g. freeze_submodules with a single configured option)
    # are scalar in the collected file and may not survive to_dataframe as columns, broadcast them back
    for field in spec.case_field_order:
        if field not in df.columns:
            df[field] = results_ds[field].item()
    df = df[[*spec.case_field_order, "case_idx", *SUMMARY_ERROR_VARS]]
    df = add_scored_on(df)
    df = merge_stage_metrics(df, metrics_ds, spec.stage_metrics)
    return df[~df["model_type"].isin(spec.excluded_model_types)]


def write_summary_comparison_tables(results_ds: xr.Dataset, metrics_ds: xr.Dataset, spec: ComparisonTableSpec, figure_dir: Path):
    """write_case_comparison_tables over the summary_case_stats_frame of a per-case scalar summary."""
    if not results_ds.data_vars or "case_idx" not in results_ds.dims:
        logger.warning("No collected results available, skipping comparison tables")
        return
    df = summary_case_stats_frame(results_ds, metrics_ds, spec)
    write_case_comparison_tables(df, spec, figure_dir)


def subset_case_stats_frame(subsets_ds: xr.Dataset, spec: ComparisonTableSpec) -> pd.DataFrame:
    """One row per main-model case of a collected subsets item (dims case_idx x subset x stage).

    Columns: the case-grid coords, SCORED_ON_COLUMN, and for every subset the headline metric over every stage of its shots
    as <metric>_mean<suffix>_<subset>, one per SEED_SUFFIXES entry, beside shot_count_<subset>, NaN for a subset without a shot.
    """
    n_cases = subsets_ds.sizes["case_idx"]
    columns = {"case_idx": subsets_ds["case_idx"].values}
    for field in spec.case_field_order:
        # A case coord shared by every case is scalar in the collected file
        field_values = np.atleast_1d(subsets_ds[field].values)
        columns[field] = np.broadcast_to(field_values, (n_cases,))
    all_stage_ds = subsets_ds.sel(stage="all")
    for subset in SUBSET_NAMES:
        subset_ds = all_stage_ds.sel(subset=subset)
        for suffix in SEED_SUFFIXES:
            columns[f"{spec.headline_metric}_mean{suffix}_{subset}"] = subset_ds[f"{spec.headline_metric}_mean{suffix}"].values
        shot_counts = subset_ds["shot_count"].values
        columns[f"shot_count_{subset}"] = np.where(shot_counts > 0, shot_counts, np.nan)
    df = pd.DataFrame(columns)
    df = add_scored_on(df)
    mask_excluded = df["model_type"].isin(spec.excluded_model_types)
    return df[~mask_excluded]


def write_subset_comparison_tables(subsets_ds: xr.Dataset, spec: ComparisonTableSpec, figure_dir: Path):
    """Write the comparison tables (write_case_comparison_tables) of the subset_case_stats_frame of a collected subsets item.

    Each table holds, per subset with a scored shot, the seed mean of the headline metric, its std over the seeds,
    and the scored shot count, the first of the three headers naming the metric.
    The case_stats.csv beside the tables also holds the value of the best seed.
    """
    if not subsets_ds.data_vars or "case_idx" not in subsets_ds.dims:
        logger.warning("No collected subsets metrics available, skipping the shot subset tables")
        return
    df = subset_case_stats_frame(subsets_ds, spec)
    subset_columns = [SCORED_ON_TABLE_COLUMN]
    for subset in SUBSET_NAMES:
        subset_columns.append((f"{spec.headline_metric} mean, {subset}", f"{spec.headline_metric}_mean_{subset}"))
        subset_columns.append((f"{subset} seed std", f"{spec.headline_metric}_mean_seed_std_{subset}"))
        subset_columns.append((f"{subset} shots", f"shot_count_{subset}"))
    subset_spec = replace(spec, columns=tuple(subset_columns))
    write_case_comparison_tables(df, subset_spec, figure_dir)


def _fmt(value) -> str:
    if isinstance(value, str):
        return value
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "-"
    return f"{value:.4g}"


def _group_filename(spec: ComparisonTableSpec, axis: str, group_key: tuple) -> str:
    fields = [f for f in spec.case_field_order if f != axis]
    tokens = [spec.field_tokens[field].format(value) for field, value in zip(fields, group_key, strict=True)]
    return ".".join(tokens) + ".md"


def _axis_sort_key(axis: str, value):
    # Shot counts sort numerically, every other axis by its string
    return int(value) if axis == "num_target_shots" else str(value)


def _write_group_table(spec: ComparisonTableSpec, axis: str, group_key: tuple, group: pd.DataFrame, out_path: Path):
    """Write the markdown table of one group, a row per case, without the columns that hold no value in any row"""
    fields = [f for f in spec.case_field_order if f != axis]
    cells_by_header = {header: [_fmt(value) for value in group[column]] for header, column in spec.columns}
    columns = [(header, column) for header, column in spec.columns if set(cells_by_header[header]) != {"-"}]
    lines = [
        f"# {axis} comparison",
        "",
        "Fixed: " + ", ".join(f"{field}={value}" for field, value in zip(fields, group_key, strict=True)),
        "",
        "| " + " | ".join([axis, *(header for header, _ in columns)]) + " |",
        "|" + "---|" * (len(columns) + 1),
    ]
    group = group.sort_values(axis, key=lambda s: s.map(lambda v: _axis_sort_key(axis, v)))
    for _, row in group.iterrows():
        cells = [str(row[axis]), *(_fmt(row[col]) for _, col in columns)]
        lines.append("| " + " | ".join(cells) + " |")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


def write_case_comparison_tables(df: pd.DataFrame, spec: ComparisonTableSpec, figure_dir: Path):
    """One markdown table per (axis, combination of the remaining case fields)
    with at least two member cases, plus a flat case_stats.csv of every case."""
    if df.empty:
        logger.warning("No cases in the per-case stats frame, skipping comparison tables")
        return
    out_dir = Path(figure_dir) / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.sort_values(list(spec.case_field_order)).to_csv(out_dir / "case_stats.csv", index=False)

    n_tables = 0
    for axis in spec.axis_names:
        group_fields = [f for f in spec.case_field_order if f != axis]
        for group_key, group in df.groupby(group_fields):
            if len(group) < 2:
                continue
            _write_group_table(spec, axis, group_key, group, out_dir / axis / _group_filename(spec, axis, group_key))
            n_tables += 1
    logger.info(f"Saved {n_tables} comparison tables to {out_dir}")
