"""Per-axis comparison tables for power balance transfer study results.

For every case axis (model type, training dataset, feature set, stat stage, domain
adaptation, frozen submodules, multiobjective, dedicated P_rad, number of target shots, target shot order, model size)
and every combination of the remaining axes,
one markdown table comparing the cases that differ only along that axis.
Columns combine the stage-resolved TIME-AVERAGED errors from
collected_stage_metrics.nc (per-timeslice means, free of the shot-duration confound
in the raw time-integrated per-shot errors) with the time-integrated
medians from collected_results.nc.
The headline metric also gets its best seed's value and its std over the seeds (orchestration.seed_results).

A flat case_stats.csv with one row per case and every column is written next to the tables for ad hoc analysis.
The frame, table and csv writing is the shared orchestration.tables machinery, this module only declares the spec.
"""

from transport_study.modules.power_balance.models import COMPONENT_MODEL_TYPES
from transport_study.orchestration.tables import ComparisonTableSpec
from transport_study.power_balance_transfer.study_metrics import METRIC_NAMES

CASE_FIELD_ORDER = (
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
    "num_target_shots",
    "target_shot_order",
    "model_size",
)

SPEC = ComparisonTableSpec(
    axis_names=(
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
        "multiobjective": "mo_{}",
        "dedicated_p_rad": "prad_{}",
        "horizon_method": "hz_{}",
        "start_noise_width": "nw_{}",
        "gtf_alpha_final": "alpha_{}",
        "gtf_start_mix": "mix_{}",
        "gtf_alpha_coin": "coin_{}",
        "num_target_shots": "targ_{}",
        "target_shot_order": "order_{}",
        "model_size": "size_{}",
    },
    columns=(
        ("rel err (time avg)", "rel_mean_all"),
        ("best", "rel_mean_best_all"),
        ("seed std", "rel_mean_seed_std_all"),
        ("rampup", "rel_mean_rampup"),
        ("flattop", "rel_mean_flattop"),
        ("flattop ohmic", "rel_mean_flattop_ohmic"),
        ("flattop aux", "rel_mean_flattop_aux"),
        ("rampdown", "rel_mean_rampdown"),
        ("abs err (time avg) [MJ]", "abs_mean_all"),
        ("diverged", "diverged_mean_all"),
        ("rel err (integral, med)", "err_rel_shot_med"),
        ("abs err (integral, med)", "err_abs_shot_med"),
    ),
    stage_metrics=METRIC_NAMES,
    headline_metric="rel",
    # Submodule prereq cases predict other signals, their errors are not comparable to the main models
    excluded_model_types=COMPONENT_MODEL_TYPES,
)
