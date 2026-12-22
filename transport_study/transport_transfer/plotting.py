"""Case-comparison figures of transport transfer study results (see orchestration.comparison_figures).

A grid with one row per metric (combined chi, relative error, diverged fraction, see study_metrics)
and one column per shot stage (all, rampup, flattop, flattop ohmic, flattop aux, rampdown),
each line the seed mean with the seed std as its error bar.
Consumes the stage-resolved collected metrics (collected_stage_metrics.nc, dims case_idx x stage),
over the transport case-grid fields.
The shot subset grid has the same rows and one column per shot subset, from the collected subsets item (collected_subsets_metrics.nc).
"""

from dataclasses import replace

from transport_study.modules.model_types import model_labels
from transport_study.modules.transport_predictor.models import (
    MODEL_CLASSES,
    SUBMODULE_MODEL_TYPES,
)
from transport_study.orchestration.comparison_figures import (
    DA_COLORS,
    DA_LABELS,
    EXNIHILO_JOINING_CASES,
    HORIZON_COMPARISON_FAMILIES,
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
    STAGE_LABELS,
    STAT_COLORS,
    STAT_LABELS,
    SUBSET_LABELS,
    TD_COLORS,
    TD_LABELS,
    ComparisonFamily,
    ComparisonLayout,
    item_series_stats,
)
from transport_study.orchestration.stages import STAGE_AGG_NAMES

# Label of every model type, as its class declares it
MODEL_LABELS = model_labels(MODEL_CLASSES)

# Rows of the comparison grid
METRIC_LABELS = {
    "combined": "Chi (value + gradient)",
    "rel": "Relative error",
    "diverged": "Diverged fraction",
}

LAYOUT = ComparisonLayout(
    row_labels=METRIC_LABELS,
    col_labels={stage: STAGE_LABELS[stage] for stage in STAGE_AGG_NAMES},
    cell_size=(3.4, 2.9),
    series_stats=item_series_stats,
    grid_fields=(
        "model_type",
        "training_data",
        "data_normalization",
        "stat_normalization",
        "domain_adaptation",
        "freeze_submodules",
        "geometry_builder",
        "multiobjective",
        "horizon_method",
        "start_noise_width",
        "gtf_alpha_blend",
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
        "geometry_builder": "geom_{}",
        "multiobjective": "mo_{}",
        "horizon_method": "hz_{}",
        "start_noise_width": "nw_{}",
        "gtf_alpha_blend": "blend_{}",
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
        "multiobjective": MULTIOBJECTIVE_LABELS,
        "horizon_method": HORIZON_LABELS,
        "target_shot_order": ORDER_LABELS,
        "model_size": MODEL_SIZE_LABELS,
    },
    excluded_model_types=SUBMODULE_MODEL_TYPES,
)

SUBSET_LAYOUT = replace(LAYOUT, col_labels=SUBSET_LABELS)

COMPARISON_FAMILIES = (
    ComparisonFamily(
        "training_dataset_comparison", "training_data", "Training dataset comparison", TD_COLORS, joining_cases=(EXNIHILO_JOINING_CASES,)
    ),
    ComparisonFamily("model_comparison", "model_type", "Model comparison", MODEL_COLORS),
    ComparisonFamily("data_normalization_comparison", "data_normalization", "Feature set comparison", NORM_COLORS),
    # Only renders in a study that varies the stat stage
    ComparisonFamily("stat_normalization_comparison", "stat_normalization", "Stat stage comparison", STAT_COLORS, min_series=2),
    ComparisonFamily("domain_adaptation_comparison", "domain_adaptation", "Domain adaptation comparison", DA_COLORS),
    # Without target shots and on the whole training pool every case takes the base order,
    # so the other orders start at 1 target shot and end before the whole pool
    ComparisonFamily("target_shot_order_comparison", "target_shot_order", "Target shot order comparison", ORDER_COLORS, min_series=2),
    # Only renders in a study that varies it (hs1_transport_multiobjective)
    ComparisonFamily("multiobjective_comparison", "multiobjective", "Multiobjective comparison", MULTIOBJECTIVE_COLORS, min_series=2),
    *HORIZON_COMPARISON_FAMILIES,
    # Only renders in a study that varies the model size, borrowing the tuned-size cases from its primary
    ComparisonFamily("model_size_comparison", "model_size", "Model size comparison", MODEL_SIZE_COLORS, min_series=2),
)
