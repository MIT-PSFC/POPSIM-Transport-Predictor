"""Case-comparison figures of power balance transfer study results (see orchestration.comparison_figures).

A 2x2 grid with one row per error kind (absolute / relative)
and one column per error domain (per-shot time-integrated / per-timeslice),
each line the seed mean of the domain mean with the seed std as its error bar.
Consumes the per-case scalar summary of PowerBalanceStudy.collect_results (collected_results.nc):
dims case_idx, the case-grid coords and the err_E_D_S data vars.
The shot subset grid has one row per time-averaged metric (see study_metrics) and one column per shot subset,
from the collected subsets item (collected_subsets_metrics.nc).
"""

from dataclasses import replace

import numpy as np
import xarray as xr

from transport_study.modules.model_types import model_labels
from transport_study.modules.power_balance.models import (
    COMPONENT_MODEL_TYPES,
    MODEL_CLASSES,
)
from transport_study.modules.segment_starts import (
    BASE_HORIZON_METHOD,
    LONG_HORIZON_METHOD,
    NOISE_HORIZON_METHOD,
)
from transport_study.orchestration.comparison_figures import (
    DA_COLORS,
    DA_LABELS,
    DEDICATED_P_RAD_COLORS,
    DEDICATED_P_RAD_LABELS,
    EXNIHILO_JOINING_CASES,
    FREEZE_COLORS,
    FREEZE_LABELS,
    GTF_START_MIX_COLORS,
    GTF_START_MIX_LABELS,
    HORIZON_COLORS,
    HORIZON_LABELS,
    MODEL_COLORS,
    MODEL_SIZE_COLORS,
    MODEL_SIZE_LABELS,
    MULTIOBJECTIVE_COLORS,
    MULTIOBJECTIVE_LABELS,
    NORM_COLORS,
    NORM_LABELS,
    ORDER_COLORS,
    ORDER_LABELS,
    STAT_COLORS,
    STAT_LABELS,
    SUBSET_LABELS,
    TD_COLORS,
    TD_LABELS,
    ComparisonFamily,
    ComparisonLayout,
    JoiningCases,
    item_series_stats,
)

# Rows of the comparison grid: error kind
METRIC_LABELS = {
    "err_abs": "Absolute error",
    "err_rel": "Relative error",
}

# Columns of the comparison grid: error domain
DOMAIN_LABELS = {
    "shot": "Per shot (time-integrated)",
    "ts": "Per timeslice",
}

# Label of every model type, as its class declares it
MODEL_LABELS = model_labels(MODEL_CLASSES)


def summary_series_stats(ds: xr.Dataset, metric: str, domain: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-case seed mean and seed std of one error kind's mean over one domain of a per-case scalar summary."""
    return ds[f"{metric}_{domain}_mean"].values, ds[f"{metric}_{domain}_mean_seed_std"].values


LAYOUT = ComparisonLayout(
    row_labels=METRIC_LABELS,
    col_labels=DOMAIN_LABELS,
    cell_size=(4.6, 3.4),
    series_stats=summary_series_stats,
    grid_fields=(
        "model_type",
        "training_data",
        "data_normalization",
        "stat_normalization",
        "domain_adaptation",
        "freeze_submodules",
        "multiobjective",
        "dedicated_p_rad",
        "horizon_method",
        "start_noise_width",
        "gtf_alpha_final",
        "gtf_start_mix",
        "gtf_alpha_coin",
        "target_shot_order",
        "model_size",
    ),
    field_tokens={
        "model_type": "{}",
        "training_data": "td_{}",
        "data_normalization": "norm_{}",
        "stat_normalization": "stat_{}",
        "domain_adaptation": "da_{}",
        "freeze_submodules": "freeze_{}",
        "multiobjective": "mo_{}",
        "dedicated_p_rad": "prad_{}",
        "horizon_method": "hz_{}",
        "start_noise_width": "nw_{}",
        "gtf_alpha_final": "alpha_{}",
        "gtf_start_mix": "mix_{}",
        "gtf_alpha_coin": "coin_{}",
        "target_shot_order": "order_{}",
        "model_size": "size_{}",
    },
    value_labels={
        "model_type": MODEL_LABELS,
        "training_data": TD_LABELS,
        "data_normalization": NORM_LABELS,
        "stat_normalization": STAT_LABELS,
        "domain_adaptation": DA_LABELS,
        "freeze_submodules": FREEZE_LABELS,
        "multiobjective": MULTIOBJECTIVE_LABELS,
        "dedicated_p_rad": DEDICATED_P_RAD_LABELS,
        "horizon_method": HORIZON_LABELS,
        "gtf_start_mix": GTF_START_MIX_LABELS,
        "target_shot_order": ORDER_LABELS,
        "model_size": MODEL_SIZE_LABELS,
    },
    excluded_model_types=COMPONENT_MODEL_TYPES,
)

# Rows of the shot subset grid, the per-timeslice means of the metrics of study_metrics
SUBSET_METRIC_LABELS = {
    "rel": "Relative error",
    "abs": "Absolute error [MJ]",
    "diverged": "Diverged fraction",
}

SUBSET_LAYOUT = replace(
    LAYOUT,
    row_labels=SUBSET_METRIC_LABELS,
    col_labels=SUBSET_LABELS,
    cell_size=(3.4, 2.9),
    series_stats=item_series_stats,
)

# The methods without a gtf start hold the pinned gtf axes, so they join the figures of every gtf mix
MEASURED_START_JOINING_CASES = JoiningCases(
    "horizon_method",
    (BASE_HORIZON_METHOD, LONG_HORIZON_METHOD, NOISE_HORIZON_METHOD),
    ("gtf_alpha_final", "gtf_start_mix", "gtf_alpha_coin"),
)
# The data method is a gtf start at a final measured share of 1, whatever the gtf method, mix, and coin
DATA_METHOD_JOINING_CASES = JoiningCases("horizon_method", (BASE_HORIZON_METHOD,), ("horizon_method", "gtf_start_mix", "gtf_alpha_coin"))

COMPARISON_FAMILIES = (
    ComparisonFamily(
        "training_dataset_comparison", "training_data", "Training dataset comparison", TD_COLORS, joining_cases=(EXNIHILO_JOINING_CASES,)
    ),
    ComparisonFamily("model_comparison", "model_type", "Model comparison", MODEL_COLORS),
    ComparisonFamily("data_normalization_comparison", "data_normalization", "Feature set comparison", NORM_COLORS),
    # Only renders in a study that varies the stat stage
    ComparisonFamily("stat_normalization_comparison", "stat_normalization", "Stat stage comparison", STAT_COLORS, min_series=2),
    # The no-adaptation baseline only exists at num_target_shots = 0 for non-exnihilo training data,
    # so it typically shows up as a single point rather than a trend
    ComparisonFamily("domain_adaptation_comparison", "domain_adaptation", "Domain adaptation comparison", DA_COLORS),
    # Without target shots every case takes the base order, so the other orders start at 1 target shot
    ComparisonFamily("target_shot_order_comparison", "target_shot_order", "Target shot order comparison", ORDER_COLORS, min_series=2),
    # These only render in a child study that varies them
    ComparisonFamily("freeze_submodules_comparison", "freeze_submodules", "Frozen vs unfrozen submodules", FREEZE_COLORS, min_series=2),
    ComparisonFamily("multiobjective_comparison", "multiobjective", "Multiobjective comparison", MULTIOBJECTIVE_COLORS, min_series=2),
    ComparisonFamily(
        "dedicated_p_rad_comparison", "dedicated_p_rad", "With vs without a dedicated P_rad", DEDICATED_P_RAD_COLORS, min_series=2
    ),
    ComparisonFamily(
        "horizon_method_comparison",
        "horizon_method",
        "Training segment start comparison",
        HORIZON_COLORS,
        min_series=2,
        joining_cases=(MEASURED_START_JOINING_CASES,),
    ),
    # Only the noise method varies its width
    ComparisonFamily("start_noise_width_comparison", "start_noise_width", "Width of the start noise", min_series=2),
    ComparisonFamily(
        "gtf_alpha_final_comparison",
        "gtf_alpha_final",
        "Final measured share of a GTF start",
        min_series=2,
        joining_cases=(DATA_METHOD_JOINING_CASES,),
    ),
    ComparisonFamily("gtf_start_mix_comparison", "gtf_start_mix", "Blended vs sampled GTF start", GTF_START_MIX_COLORS, min_series=2),
    # Only the blend mix of a gtf method flips the coin
    ComparisonFamily(
        "gtf_alpha_coin_comparison", "gtf_alpha_coin", "Probability of a measured start under the blended GTF mix", min_series=2
    ),
    # Only renders in a study that varies the model size, borrowing the tuned-size cases from its primary
    ComparisonFamily("model_size_comparison", "model_size", "Model size comparison", MODEL_SIZE_COLORS, min_series=2),
)
