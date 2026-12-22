"""Case-comparison figures of profile transfer study results (see orchestration.comparison_figures).

A grid with one row per chi metric (value / gradient / combined, see study_metrics)
and one column per shot stage (all, rampup, flattop, flattop ohmic, flattop aux, rampdown),
each line the seed mean with the seed std as its error bar.
Consumes the stage-resolved collected metrics (collected_stage_metrics.nc, dims case_idx x stage).
freeze_shapes_comparison plots the frozen - unfrozen difference on the same grid.
The shot subset grid has the same rows and one column per shot subset, from the collected subsets item (collected_subsets_metrics.nc).
"""

from dataclasses import replace
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from loguru import logger

from transport_study.modules.model_types import model_labels
from transport_study.modules.profile_predictor.models import (
    MODEL_CLASSES,
    MODEL_TYPES_WITH_GEOMETRY,
    MODEL_TYPES_WITH_SHAPES,
)
from transport_study.orchestration.comparison_figures import (
    DA_COLORS,
    DA_LABELS,
    DIVERGED_THRESHOLD,
    EXNIHILO_JOINING_CASES,
    MODEL_COLORS,
    MODEL_SIZE_COLORS,
    MODEL_SIZE_LABELS,
    NORM_COLORS,
    NORM_LABELS,
    ORDER_COLORS,
    ORDER_LABELS,
    ORDER_MARKERS,
    SOURCE_SCORED_SUFFIX,
    STAGE_LABELS,
    STAT_COLORS,
    STAT_LABELS,
    SUBSET_LABELS,
    TD_COLORS,
    TD_LABELS,
    ComparisonFamily,
    ComparisonLayout,
    coord_values,
    drawn_field_mask,
    field_mask,
    figure_is_current,
    finalize_grid,
    grid_figure,
    item_series_stats,
    mask_select,
    source_scored_cases,
)
from transport_study.orchestration.stages import STAGE_AGG_NAMES
from transport_study.plot_style import LABEL_FONTSIZE, TEXT_COLOR, ThemedColor

# Label of every model type, as its class declares it
MODEL_LABELS = model_labels(MODEL_CLASSES)

GEOM_COLORS = {
    "circular": ThemedColor("#0095ff", "#0096ff"),
    "miller": ThemedColor("#ffb347", "#a3560a"),
}

GEOM_LABELS = {
    "circular": "Circular",
    "miller": "Miller",
}

# Rows of the comparison grids, the chi metrics and the fraction of timeslices they skip
METRIC_LABELS = {
    "value": "Value loss",
    "grad": "Gradient loss",
    "combined": "Combined loss",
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
        "freeze_shapes",
        "geometry_builder",
        "target_shot_order",
        "model_size",
    ),
    field_tokens={
        "model_type": "{}",
        "training_data": "td_{}",
        "data_normalization": "norm_{}",
        "stat_normalization": "stat_{}",
        "domain_adaptation": "da_{}",
        "freeze_shapes": "freeze_{}",
        "geometry_builder": "geom_{}",
        "target_shot_order": "order_{}",
        "model_size": "size_{}",
    },
    value_labels={
        "model_type": MODEL_LABELS,
        "training_data": TD_LABELS,
        "data_normalization": NORM_LABELS,
        "stat_normalization": STAT_LABELS,
        "domain_adaptation": DA_LABELS,
        "geometry_builder": GEOM_LABELS,
        "target_shot_order": ORDER_LABELS,
        "model_size": MODEL_SIZE_LABELS,
    },
)

SUBSET_LAYOUT = replace(LAYOUT, col_labels=SUBSET_LABELS)

COMPARISON_FAMILIES = (
    ComparisonFamily(
        "training_dataset_comparison", "training_data", "Training dataset comparison", TD_COLORS, joining_cases=(EXNIHILO_JOINING_CASES,)
    ),
    ComparisonFamily("model_comparison", "model_type", "Model comparison", MODEL_COLORS),
    # The no-adaptation baseline is scored on source shots for non-exnihilo training data, so it is not drawn beside the adapted cases
    ComparisonFamily("domain_adaptation_comparison", "domain_adaptation", "Domain adaptation comparison", DA_COLORS),
    ComparisonFamily("data_normalization_comparison", "data_normalization", "Feature set comparison", NORM_COLORS),
    # Only renders in a study that varies the stat stage
    ComparisonFamily("stat_normalization_comparison", "stat_normalization", "Stat stage comparison", STAT_COLORS, min_series=2),
    # Only the model types that build a geometry carry the geometry_builder axis, the others are pinned to circular
    ComparisonFamily(
        "geometry_builder_comparison",
        "geometry_builder",
        "Geometry builder comparison",
        GEOM_COLORS,
        MODEL_TYPES_WITH_GEOMETRY,
        min_series=2,
    ),
    # Without target shots and on the whole training pool every case takes the base order, and the lines of all orders share it
    ComparisonFamily("target_shot_order_comparison", "target_shot_order", "Target shot order comparison", ORDER_COLORS, min_series=2),
    # Only renders in a study that varies the model size, borrowing the tuned-size cases from its primary
    ComparisonFamily("model_size_comparison", "model_size", "Model size comparison", MODEL_SIZE_COLORS, min_series=2),
)


def _freeze_diff(frozen_by_shot: dict, unfrozen_by_shot: dict, shot) -> float:
    """Frozen minus unfrozen metric at one num_target_shots value, NaN when
    either side is missing, non-finite, or diverged."""
    f, u = frozen_by_shot[shot], unfrozen_by_shot[shot]
    if not np.isfinite(f) or not np.isfinite(u) or f > DIVERGED_THRESHOLD or u > DIVERGED_THRESHOLD:
        return np.nan
    return f - u


def freeze_shapes_comparison(metrics_ds: xr.Dataset, figure_dir: Path, inputs_changed_at: float):
    """Effect of freezing shapes: (frozen - unfrozen) metric difference vs num_target_shots.

    One line per combination of the other case-grid fields, one figure per model type that has shapes.
    Positive difference means the unfrozen model is better.
    Both cases of a difference are scored on the same shots, so the source-scored lines stay, marked in the legend.
    inputs_changed_at: a figure on disk newer than this time [unix s] is kept (comparison_figures.figure_is_current)
    """
    if not metrics_ds.data_vars or "case_idx" not in metrics_ds.dims:
        logger.warning("No stage-resolved metrics available, skipping freeze shapes comparison figures")
        return
    out_dir = Path(figure_dir) / "comparison" / "freeze_shapes_comparison"
    da_linestyles = {"none": ":", "weighted": "-", "addition": (0, (3, 1, 1, 1)), "transfer": "--", "transfer_pretrain": "-."}

    for model_type in coord_values(metrics_ds, "model_type"):
        if model_type not in MODEL_TYPES_WITH_SHAPES:
            continue
        save_path = out_dir / f"{model_type}.png"
        if figure_is_current(save_path, inputs_changed_at):
            continue
        mask_model_type = field_mask(metrics_ds, "model_type", model_type)
        model_sub = mask_select(metrics_ds, mask_model_type)
        # A case field with one value in the study is a scalar coord, so every mask goes through field_mask
        mask_frozen = field_mask(model_sub, "freeze_shapes", True)
        norms = coord_values(model_sub, "data_normalization")
        stats = coord_values(model_sub, "stat_normalization")
        geoms = coord_values(model_sub, "geometry_builder")
        orders = coord_values(model_sub, "target_shot_order")
        line_fields = product(
            coord_values(model_sub, "training_data"),
            norms,
            stats,
            coord_values(model_sub, "domain_adaptation"),
            geoms,
            orders,
        )
        fig, axes = grid_figure(LAYOUT)
        drew = False
        for td, dn, stat, da, geom, order in line_fields:
            combo_mask = (
                field_mask(model_sub, "training_data", td)
                & field_mask(model_sub, "data_normalization", dn)
                & field_mask(model_sub, "stat_normalization", stat)
                & field_mask(model_sub, "domain_adaptation", da)
                & field_mask(model_sub, "geometry_builder", geom)
            )
            # A line exists for the cases of its order, those every order trains alike only join one
            mask_order = field_mask(model_sub, "target_shot_order", order)
            if not (combo_mask & mask_order).any():
                continue
            mask_order_drawn = drawn_field_mask(model_sub, "target_shot_order", order)
            combo_mask = combo_mask & mask_order_drawn
            frozen = mask_select(model_sub, combo_mask & mask_frozen)
            unfrozen = mask_select(model_sub, combo_mask & ~mask_frozen)
            if frozen.sizes.get("case_idx", 0) == 0 or unfrozen.sizes.get("case_idx", 0) == 0:
                continue

            frozen_shots = np.atleast_1d(frozen["num_target_shots"].values)
            unfrozen_shots = np.atleast_1d(unfrozen["num_target_shots"].values)
            shared = sorted(set(frozen_shots.tolist()) & set(unfrozen_shots.tolist()))

            color = TD_COLORS.get(td, TEXT_COLOR).active
            linestyle = da_linestyles.get(da, "-")
            label = f"{TD_LABELS.get(td, td)} / {DA_LABELS.get(da, da)}"
            if len(norms) > 1:
                label = f"{label} / {NORM_LABELS.get(dn, dn)}"
            if len(stats) > 1:
                label = f"{label} / {STAT_LABELS.get(stat, stat)}"
            if len(geoms) > 1:
                label = f"{label} / {GEOM_LABELS.get(geom, geom)}"
            if len(orders) > 1:
                label = f"{label} / {ORDER_LABELS.get(order, order)}"
            if source_scored_cases(frozen).all():
                label = f"{label}{SOURCE_SCORED_SUFFIX}"

            for row, metric in enumerate(METRIC_LABELS):
                for col, stage in enumerate(STAGE_AGG_NAMES):
                    frozen_means = np.atleast_1d(frozen.sel(stage=stage)[f"{metric}_mean"].values).astype(float)
                    unfrozen_means = np.atleast_1d(unfrozen.sel(stage=stage)[f"{metric}_mean"].values).astype(float)
                    frozen_by_shot = dict(zip(frozen_shots.tolist(), frozen_means.tolist(), strict=True))
                    unfrozen_by_shot = dict(zip(unfrozen_shots.tolist(), unfrozen_means.tolist(), strict=True))
                    diffs = np.array([_freeze_diff(frozen_by_shot, unfrozen_by_shot, s) for s in shared])
                    if np.isfinite(diffs).any():
                        axes[row, col].plot(
                            shared,
                            diffs,
                            color=color,
                            linestyle=linestyle,
                            linewidth=1.6,
                            marker=ORDER_MARKERS.get(order, "o"),
                            markersize=4,
                            label=label,
                        )
                        drew = True

        if not drew:
            plt.close(fig)
            save_path.unlink(missing_ok=True)
            continue
        for ax in axes.flat:
            ax.axhline(0, color=TEXT_COLOR.active, linewidth=0.8, linestyle=":")
        for row, metric in enumerate(METRIC_LABELS):
            axes[row, 0].set_ylabel(
                f"Delta {METRIC_LABELS[metric].lower()}\n(frozen - unfrozen)",
                fontsize=LABEL_FONTSIZE - 1,
            )
        model_label = MODEL_LABELS[model_type]
        title = f"Shape freezing effect - {model_label} (positive: unfrozen better)"
        finalize_grid(fig, axes, model_sub, title, save_path)
    logger.info(f"Saved freeze shapes comparison figures to {out_dir}")
