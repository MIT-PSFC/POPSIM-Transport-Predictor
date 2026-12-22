"""Study analysis drivers.

Every study dispatches its per-case analysis (the metric items of orchestration.case_metrics + the case report)
as one SLURM CPU job per case: numpy and matplotlib work, and for the lead-time item the rollouts of the restored seeds.
The driver loop here is study-agnostic,
the per-study pieces come from the ANALYSIS_METRICS_MODULE / ANALYSIS_REPORTS_MODULE ClassVars
through orchestration.case_metrics and orchestration.case_reports, and the report check of the reports module is also read here.
run_summary_analysis is the whole analysis of the studies whose collect_results is the per-case scalar summary.
"""

import shutil
import sys
import time
from importlib import import_module
from pathlib import Path

import xarray as xr
from loguru import logger

from transport_study import PACKAGE_ROOT
from transport_study.config import FieldRole, config, slurm_mem_MB
from transport_study.orchestration.case_metrics import (
    case_timeslice_metrics,
    collect_metrics,
    compute_missing_metric_items,
)
from transport_study.orchestration.case_reports import (
    case_report_dirs,
    generate_case_report,
)
from transport_study.orchestration.comparison_figures import (
    ComparisonFamily,
    ComparisonLayout,
    comparison_figures,
    lead_time_figures,
)
from transport_study.orchestration.config_lock import CONFIG_LOCK_FILENAME
from transport_study.orchestration.slurm_utils import (
    SubmittedJob,
    get_running_job_names,
    held_job_names,
    launch_case_analysis_parallel,
)
from transport_study.orchestration.study import LEAD_TIME_ITEM, STAGE_ITEM, SUBSETS_ITEM
from transport_study.orchestration.tables import (
    ComparisonTableSpec,
    write_subset_comparison_tables,
    write_summary_comparison_tables,
)
from transport_study.plot_style import FIGURE_THEMES, figure_theme, theme_figure_dir

# Resubmission cap per case and how often the driver rechecks for finished cases
ANALYSIS_MAX_ATTEMPTS = 3
ANALYSIS_POLL_INTERVAL_S = 30


def _analysis_case_done(study, case, item_names: tuple[str, ...], figure_dir: Path) -> bool:
    """Whether a finished case needs no more analysis work for these metric items.

    Each item has its cache, and the report that comes with the stage item is on disk in every figure theme,
    unless the stage cache is the empty 'nothing valid' marker or the case is borrowed (no report here).
    """
    cache_paths = {item_name: study.cached_metric_item_path(case, item_name) for item_name in item_names}
    if any(cache_path is None for cache_path in cache_paths.values()):
        return False
    if STAGE_ITEM not in item_names or study.is_borrowed(case):
        return True
    stage_ds = xr.load_dataset(cache_paths[STAGE_ITEM])
    if not stage_ds.data_vars:
        return True
    reports_module = import_module(study.ANALYSIS_REPORTS_MODULE)
    report_dirs = case_report_dirs(figure_dir, case)
    return all(reports_module.case_report_done(case_dir) for case_dir in report_dirs.values())


def compute_case_analysis(study, case, item_names: tuple[str, ...]) -> None:
    """Compute the missing metric items of one case, and with the stage item render its report.

    The work of one analysis job, and of the serial path.
    The result file is scored once for every item and the report,
    and a case without a result file, or with nothing left to do, is not read at all.
    The stage item and the report come first, so an item that fails after them costs neither.
    """
    result_path = study.result_path(case)
    if not result_path.exists() or _analysis_case_done(study, case, item_names, study.figure_dir):
        return
    result_ds = xr.load_dataset(result_path)
    ts_metrics = case_timeslice_metrics(study, result_ds)
    if STAGE_ITEM in item_names:
        compute_missing_metric_items(study, case, (STAGE_ITEM,), ts_metrics)
        generate_case_report(study, case, study.figure_dir, result_ds, ts_metrics)
    compute_missing_metric_items(study, case, item_names, ts_metrics)


def _analysis_job_mem(study, case, item_names: tuple[str, ...]) -> str:
    """Return the sbatch --mem of the analysis job of a case.

    config.analysis_mem, or the memory of a training job of the case (Study.training_mem)
    where that is more and the job computes the lead-time item, which restores every seed of the case over its data.
    """
    if LEAD_TIME_ITEM not in item_names or study.cached_metric_item_path(case, LEAD_TIME_ITEM) is not None:
        return config.analysis_mem
    training_mem = study.training_mem(case)
    return max(config.analysis_mem, training_mem, key=slurm_mem_MB)


def run_case_analysis_parallel(study, cases: list, item_names: tuple[str, ...]) -> None:
    """Fan the per-case analysis of the cases out over SLURM, for these metric items.

    Submits CPU jobs for finished cases that still need analysis
    (via launch_case_analysis_parallel, which targets config.analysis_partition)
    and polls until every case is done or has exhausted its attempts.
    At most config.max_analysis_jobs analysis jobs are queued (running or pending) at once,
    so a study with hundreds of cases does not flood the scheduler.
    More jobs are submitted as earlier ones finish.
    Only a job SLURM accepted counts as an attempt, a rejected submission is retried on the next pass.
    A case whose job left the queue is held until RELAUNCH_GRACE_S past the job's end (slurm_utils.held_job_names), like the training loop,
    since its outputs may be written but not yet visible on this node (NFS caches the missing file).
    An analysis job found in the queue that this orchestrator did not submit is recorded and held the same way,
    and no job is launched in the first study.start_hold_s after the first queue snapshot,
    since such a job may have left the queue just before it, its outputs not visible yet.
    Cases that exhaust their attempts fall back to the study's serial analysis path afterwards.
    """
    partition = config.analysis_partition or config.partition
    pending = [
        case for case in cases if study.result_path(case).exists() and not _analysis_case_done(study, case, item_names, study.figure_dir)
    ]
    if not pending:
        return
    logger.info(
        f"Launching parallel analysis for {len(pending)} cases on partition {partition} (at most {config.max_analysis_jobs} jobs at once)"
    )

    attempts: dict[str, int] = {}
    # Every analysis job submitted or found in the queue, by job name, until it is resolved (slurm_utils.held_job_names)
    submitted_jobs: dict[str, SubmittedJob] = {}
    launches_held_until = None
    while pending:
        running_job_names = get_running_job_names()
        if running_job_names is None:
            logger.warning("Could not query SLURM job state, waiting before trying again...")
            time.sleep(ANALYSIS_POLL_INTERVAL_S)
            continue
        # The done check follows the queue snapshot,
        # so a job finishing during the (slow, hundreds of cases) check counts as done or as queued, never as a relaunch.
        pending = [case for case in pending if not _analysis_case_done(study, case, item_names, study.figure_dir)]
        if not pending:
            break

        held_analysis_job_names = held_job_names(submitted_jobs, running_job_names)
        if launches_held_until is None:
            launches_held_until = time.monotonic() + study.start_hold_s
        launches_held = time.monotonic() < launches_held_until
        in_flight, in_grace, launchable = [], [], []
        for case in pending:
            job_name = study.analysis_job_name(case)
            if job_name in running_job_names:
                in_flight.append(case)
                if job_name not in submitted_jobs:
                    # The job of an earlier orchestrator, whose case is held too once the job leaves the queue
                    submitted_jobs[job_name] = SubmittedJob(None)
            elif job_name in held_analysis_job_names or launches_held:
                in_grace.append(case)
            elif attempts.get(str(case), 0) < ANALYSIS_MAX_ATTEMPTS:
                launchable.append(case)
        capacity = max(config.max_analysis_jobs - len(in_flight), 0)
        for case in launchable[:capacity]:
            job_mem = _analysis_job_mem(study, case, item_names)
            job_id = launch_case_analysis_parallel(study, case, item_names, job_mem)
            # SLURM refused the job, the remaining cases wait for the next pass
            if job_id is None:
                break
            attempts[str(case)] = attempts.get(str(case), 0) + 1
            submitted_jobs[study.analysis_job_name(case)] = SubmittedJob(job_id)
            in_flight.append(case)

        if not in_flight and not in_grace and not launchable:
            logger.error(
                f"{len(pending)} analysis cases did not finish after {ANALYSIS_MAX_ATTEMPTS} attempts each, "
                "they will be computed serially instead"
            )
            break
        logger.info(f"{len(pending)} analysis cases remain ({len(in_flight)} jobs in flight, {len(in_grace)} awaiting results)")

        time.sleep(ANALYSIS_POLL_INTERVAL_S)

    if not pending:
        logger.info("Parallel analysis finished for all cases")


def log_section(title: str) -> None:
    logger.opt(colors=True).info(f"<bold><magenta>{title.upper()}</magenta></bold>")


def _delete_case_analysis(study, cases: list, item_names: tuple[str, ...]) -> None:
    """Delete what this study holds of the metric items of the cases, and with the stage item their reports.

    A report is ranked by the per-timeslice scores the stage item aggregates, so it is rendered again with it.
    The cache a home study holds of a borrowed case stays, it belongs to that study.
    """
    for case in cases:
        for item_name in item_names:
            item_path = study.metric_item_path(case, item_name)
            item_path.unlink(missing_ok=True)
        if STAGE_ITEM in item_names:
            report_dirs = case_report_dirs(study.figure_dir, case)
            for case_dir in report_dirs.values():
                shutil.rmtree(case_dir, ignore_errors=True)


def run_case_analysis(study, enable_parallelism: bool, item_names: tuple[str, ...], cases: list, recompute: bool) -> dict[str, xr.Dataset]:
    """Compute the metric items of the cases where missing, with their reports, then collect every item of the study over its grid.

    recompute first deletes what the study holds of those items for those cases (_delete_case_analysis), so each is computed again.
    With parallelism the per-case work fans out over SLURM,
    and the serial pass after it computes what the jobs left, skipping the finished cases.
    Returns the collected metrics of each of study.METRIC_ITEMS (case_metrics.collect_metrics), empty for an item no case holds.
    """
    if recompute:
        _delete_case_analysis(study, cases, item_names)
    if enable_parallelism:
        run_case_analysis_parallel(study, cases, item_names)
    log_section("Case metrics and reports")
    for case in cases:
        compute_case_analysis(study, case, item_names)
    return {item_name: collect_metrics(study, item_name) for item_name in study.METRIC_ITEMS}


def figure_inputs_changed_at(study) -> float:
    """Return the last change [unix s] of anything the figures over the cases of a study are drawn from

    That is the result and the metric caches of every case, the case grid in the config lock, and the loaded code of this package.
    The collected results and metrics are rebuilt from those by every run, so their age says nothing.
    The lock records the grid of the latest run_study, so a run over another grid returns the present time.
    """
    if config.differing_fields(study.lock.config, FieldRole.CASE_AXIS):
        return time.time()
    input_paths = [study.working_dir / CONFIG_LOCK_FILENAME]
    for case in study.cases:
        cache_paths = [study.cached_metric_item_path(case, item_name) for item_name in study.METRIC_ITEMS]
        case_paths = [study.result_path(case), *cache_paths]
        input_paths.extend(path for path in case_paths if path is not None and path.exists())
    # By path and not by name, since the study module a run starts from is loaded as __main__
    modules = list(sys.modules.values())
    for module in modules:
        source_file = getattr(module, "__file__", None)
        if source_file is None:
            continue
        source_path = Path(source_file)
        if source_path.is_relative_to(PACKAGE_ROOT):
            input_paths.append(source_path)
    return max(path.stat().st_mtime for path in input_paths)


def comparison_family_figures(
    ds: xr.Dataset,
    layout: ComparisonLayout,
    families: tuple[ComparisonFamily, ...],
    figure_dir: Path,
    inputs_changed_at: float,
    relative_dir: str = "",
) -> None:
    """Draw every comparison family in every figure theme (comparison_figures), under relative_dir of the directory of the theme

    inputs_changed_at: figure_inputs_changed_at of the study, a newer figure is kept
    """
    for family in families:
        log_section(f"{family.title}, {relative_dir}" if relative_dir else family.title)
        for theme in FIGURE_THEMES:
            theme_dir = theme_figure_dir(figure_dir, theme)
            with figure_theme(theme):
                comparison_figures(ds, layout, family, theme_dir / relative_dir, inputs_changed_at)


def run_subset_analysis(
    study,
    subsets_ds: xr.Dataset,
    subset_layout: ComparisonLayout,
    families: tuple[ComparisonFamily, ...],
    table_spec: ComparisonTableSpec,
    inputs_changed_at: float,
) -> None:
    """Write the comparison figures and tables of the collected subsets item.

    The figures are those of the families on subset_layout, a column per shot subset with a scored shot,
    under the SUBSETS_ITEM directory of each figure theme, and the tables are under that of the figure dir.
    Nothing is written while no case holds the item.
    """
    if not subsets_ds.data_vars:
        logger.warning("No case holds a subsets item, skipping the shot subset figures and tables")
        return
    comparison_family_figures(subsets_ds, subset_layout, families, study.figure_dir, inputs_changed_at, SUBSETS_ITEM)
    log_section("Shot subset tables")
    write_subset_comparison_tables(subsets_ds, table_spec, study.figure_dir / SUBSETS_ITEM)


def run_summary_analysis(
    study,
    enable_parallelism: bool,
    item_names: tuple[str, ...],
    cases: list,
    recompute: bool,
    layout: ComparisonLayout,
    subset_layout: ComparisonLayout,
    families: tuple[ComparisonFamily, ...],
    table_spec: ComparisonTableSpec,
    figures_from_metrics: bool = False,
) -> None:
    """Analysis of a study whose collect_results is the per-case scalar summary (dims case_idx).

    The metric items and reports of the cases (run_case_analysis), then the comparison figures and the per-axis comparison tables,
    the same over the shot subsets (run_subset_analysis),
    and for a study with the lead-time item its figures (comparison_figures.lead_time_figures), under the LEAD_TIME_ITEM directory.
    Every figure is drawn in every figure theme, under the directory of the theme (plot_style.theme_figure_dir),
    unless the one on disk is newer than everything it is drawn from (figure_inputs_changed_at).
    The figures read the collected results, or with figures_from_metrics the collected stage item.
    """
    collected_metrics = run_case_analysis(study, enable_parallelism, item_names, cases, recompute)
    # Stage-resolved time-averaged errors of every finished case
    metrics_ds = collected_metrics[STAGE_ITEM]
    results_ds = xr.load_dataset(study.collected_results_path())
    figures_ds = metrics_ds if figures_from_metrics else results_ds
    inputs_changed_at = figure_inputs_changed_at(study)
    comparison_family_figures(figures_ds, layout, families, study.figure_dir, inputs_changed_at)

    log_section("Comparison tables")
    write_summary_comparison_tables(results_ds, metrics_ds, table_spec, study.figure_dir)

    run_subset_analysis(study, collected_metrics[SUBSETS_ITEM], subset_layout, families, table_spec, inputs_changed_at)

    if LEAD_TIME_ITEM in collected_metrics:
        log_section("Lead-time figures")
        score_label = import_module(study.ANALYSIS_METRICS_MODULE).LEAD_TIME_SCORE_LABEL
        lead_time_ds = collected_metrics[LEAD_TIME_ITEM]
        for theme in FIGURE_THEMES:
            lead_time_dir = theme_figure_dir(study.figure_dir, theme) / LEAD_TIME_ITEM
            with figure_theme(theme):
                lead_time_figures(lead_time_ds, layout, score_label, study.training_segment_steps, lead_time_dir, inputs_changed_at)
