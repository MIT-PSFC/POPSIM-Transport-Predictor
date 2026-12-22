"""Per-axis comparison tables for transport transfer study results.

For every case axis (model type, training dataset, feature set, stat stage, domain adaptation,
geometry builder, multiobjective, the horizon axes, number of target shots, target shot order, and model size)
and every combination of the remaining axes,
one markdown table comparing the cases that differ only along that axis.
Columns combine the stage-resolved TIME-AVERAGED errors from
collected_stage_metrics.nc (per-timeslice means, free of the shot-duration confound
in the raw time-integrated per-shot errors) with the time-integrated medians
from collected_results.nc.
The headline metric also gets its best seed's value and its std over the seeds (orchestration.seed_results).

A flat case_stats.csv with one row per case and every column is written next to the tables for ad hoc analysis.
The frame, table and csv writing is the shared orchestration.tables machinery, this module only declares the spec.
"""

from transport_study.modules.transport_predictor.models import SUBMODULE_MODEL_TYPES
from transport_study.orchestration.tables import SCORED_ON_TABLE_COLUMN, ComparisonTableSpec
from transport_study.transport_transfer.study_metrics import METRIC_NAMES

CASE_FIELD_ORDER = (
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
    "num_target_shots",
    "target_shot_order",
    "model_size",
)

SPEC = ComparisonTableSpec(
    # freeze_submodules only has one value in practice so it stays a grouping
    # field rather than an axis
    axis_names=(
        "model_type",
        "training_data",
        "data_normalization",
        "stat_normalization",
        "domain_adaptation",
        "geometry_builder",
        "multiobjective",
        "horizon_method",
        "start_noise_width",
        "gtf_alpha_blend",
        "gtf_alpha_coin",
        "num_target_shots",
        "target_shot_order",
        "model_size",
    ),
    case_field_order=CASE_FIELD_ORDER,
    # Filename tokens per grouping field, mirroring the case-string vocabulary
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
        "num_target_shots": "targ_{}",
        "target_shot_order": "order_{}",
        "model_size": "size_{}",
    },
    columns=(
        SCORED_ON_TABLE_COLUMN,
        ("combined chi (time avg)", "combined_mean_all"),
        ("best", "combined_mean_best_all"),
        ("seed std", "combined_mean_seed_std_all"),
        ("rampup", "combined_mean_rampup"),
        ("flattop", "combined_mean_flattop"),
        ("flattop ohmic", "combined_mean_flattop_ohmic"),
        ("flattop aux", "combined_mean_flattop_aux"),
        ("rampdown", "combined_mean_rampdown"),
        ("value chi (time avg)", "value_mean_all"),
        ("grad chi (time avg)", "grad_mean_all"),
        ("rel err (time avg)", "rel_mean_all"),
        ("abs err (time avg)", "abs_mean_all"),
        ("diverged", "diverged_mean_all"),
        ("rel err (integral, med)", "err_rel_shot_med"),
        ("abs err (integral, med)", "err_abs_shot_med"),
    ),
    stage_metrics=METRIC_NAMES,
    headline_metric="combined",
    # Submodule prereq cases predict other signals, their errors are not comparable to the main models
    excluded_model_types=SUBMODULE_MODEL_TYPES,
)
