"""Case-comparison figures shared by every study.

Every figure is a grid of panels with the number of target-device shots in training on a semilog x axis.
A ComparisonLayout holds one study's panel rows and columns and its case-grid vocabulary
(each study declares one for its headline grid and one with a column per shot subset),
a ComparisonFamily one kind of comparison:
a line per value of its series field, a figure per combination of the remaining case-grid fields.
No figure of a ComparisonFamily draws a case scored on source shots beside cases scored on the target (shot_subsets.scored_on_source_mask),
and the title of a figure of source-scored cases says so.
A figure is drawn again only when something it is drawn from has changed since (figure_is_current).
The lead-time figures (lead_time_figures) instead put the lead time of a restarted rollout on the x axis, a line per model type.
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from loguru import logger
from matplotlib.font_manager import FontProperties
from transport_validation_datasets.machine.generic import UNIFORM_TIMEBASE_DT

from transport_study.modules.segment_starts import (
    BASE_HORIZON_METHOD,
    LONG_HORIZON_METHOD,
    NOISE_HORIZON_METHOD,
)
from transport_study.orchestration.shot_subsets import scored_on_source_mask
from transport_study.orchestration.target_shots import EVERY_ORDER_COORD
from transport_study.plot_style import (
    DEVICE_COLORS,
    LABEL_FONTSIZE,
    LEGEND_FONTSIZE,
    TEXT_COLOR,
    TICK_FONTSIZE,
    ThemedColor,
    style_axis,
)

TITLE_FONTSIZE = 14
# The figure legend sits below the panels (_layout_grid), with at most this many entries per row
LEGEND_MAX_COLUMNS = 4
# Space [in] around the title and the legend, and the narrowest gap between two tick labels
FIGURE_PAD_IN = 0.12
TICK_LABEL_GAP_IN = 0.04

# Metric value above which a case is treated as diverged: its point is replaced by a marker at the top of the panel
DIVERGED_THRESHOLD = 1e3
DIVERGED_MARKER_LABEL = f"Above {DIVERGED_THRESHOLD:.0f}, off the axis"

DA_COLORS = {
    "none": ThemedColor("#c0c0c0", "#333333"),
    "weighted": ThemedColor("#ad2cfe", "#74369c"),
    "addition": ThemedColor("#ff2ea6", "#f241a9"),
    "transfer": ThemedColor("#00ff5e", "#0fab47"),
    "transfer_pretrain": ThemedColor("#00a33c", "#126e35"),
}

DA_LABELS = {
    "none": "No adaptation",
    "weighted": "Weighted",
    "addition": "Addition",
    "transfer": "Transfer",
    "transfer_pretrain": "Transfer pretrain",
}

# The feature sets of every study (normalization.FEATURE_SETS).
# In each theme any two are at least 10 apart in OKLab x 100 under protanopia and deuteranopia (Machado et al. 2009),
# and at least 17 apart under normal vision
NORM_COLORS = {
    "engineering": ThemedColor("#e60000", "#9e0807"),
    "dimensionless-fgw": ThemedColor("#608062", "#0fc319"),
    "dimensionless-debye": ThemedColor("#cc913d", "#aa6e14"),
    "dimensionless-atomic": ThemedColor("#b21ba6", "#fc3aea"),
    "dimensionless-zero": ThemedColor("#0039e6", "#1b44c3"),
    "dimensionless-embedding": ThemedColor("#73f3ff", "#1a929f"),
}

NORM_LABELS = {
    "engineering": "Engineering",
    "dimensionless-fgw": "Dimensionless, f_GW",
    "dimensionless-debye": "Dimensionless, lambda_D / a",
    "dimensionless-atomic": "Dimensionless, T / E_R",
    "dimensionless-zero": "Dimensionless, 0",
    "dimensionless-embedding": "Dimensionless, device embedding",
}

# The stat stages of every study (normalization.STAT_STAGES),
# in each theme any two at least 11 apart in OKLab x 100 under protanopia and deuteranopia (Machado et al. 2009)
STAT_COLORS = {
    "none": ThemedColor("#c0c0c0", "#676767"),
    "zscore-local": ThemedColor("#0095ff", "#0493fa"),
    "zscore-global": ThemedColor("#694c99", "#5109c6"),
    "impute-local": ThemedColor("#ffff00", "#b1b031"),
    "impute-global": ThemedColor("#b21600", "#990c01"),
    "coral": ThemedColor("#ff8c1a", "#c86504"),
}

STAT_LABELS = {
    "none": "No stat stage",
    "zscore-local": "Per-device z-score",
    "zscore-global": "Global z-score",
    "impute-local": "Per-device impute",
    "impute-global": "Global impute",
    "coral": "CORAL",
}

# The target shot orders (see orchestration/target_shots.py)
ORDER_COLORS = {
    "ascending": ThemedColor("#d1d1d1", "#3a3a3a"),
    "descending": ThemedColor("#c96d15", "#9a550e"),
    "chronological": ThemedColor("#57d757", "#01ab01"),
    "inverse-chronological": ThemedColor("#b037ea", "#9b01e7"),
    "spanning": ThemedColor("#0d8baa", "#0693b6"),
}

ORDER_LABELS = {
    "ascending": "Lowest hazard first",
    "descending": "Highest hazard first",
    "chronological": "Oldest first",
    "inverse-chronological": "Newest first",
    "spanning": "Spanning",
}

# Markers that tell the orders apart where the line color already encodes another field
ORDER_MARKERS = {
    "ascending": "o",
    "descending": "v",
    "chronological": "s",
    "inverse-chronological": "^",
    "spanning": "D",
}

# Every training_data value of the four devices, a single device in its DEVICE_COLORS color.
# No study draws two sets of one color: a set never holds the target device,
# so only one set of three devices exists per study, and never both a pair and the pair of the other two devices.
# In each theme any two colors are at least 18 apart in OKLab x 100 under normal vision
# and at least 11 apart under protanopia and deuteranopia (Machado et al. 2009)
_CMOD_TCV_COLOR = ThemedColor("#ef6ebe", "#950e74")
_CMOD_MAST_COLOR = ThemedColor("#11b1ff", "#16b4ff")
_CMOD_D3D_COLOR = ThemedColor("#8958a1", "#b324f5")
_ALL_HISTORIC_COLOR = ThemedColor("#9af566", "#93b084")
TD_COLORS = {
    **DEVICE_COLORS,
    "cmod_tcv": _CMOD_TCV_COLOR,
    "d3d_mast": _CMOD_TCV_COLOR,
    "cmod_mast": _CMOD_MAST_COLOR,
    "d3d_tcv": _CMOD_MAST_COLOR,
    "cmod_d3d": _CMOD_D3D_COLOR,
    "mast_tcv": _CMOD_D3D_COLOR,
    "cmod_mast_tcv": _ALL_HISTORIC_COLOR,
    "cmod_d3d_mast": _ALL_HISTORIC_COLOR,
    "cmod_d3d_tcv": _ALL_HISTORIC_COLOR,
    "d3d_mast_tcv": _ALL_HISTORIC_COLOR,
    "exnihilo": ThemedColor("#d9d9d9", "#333333"),
}

TD_LABELS = {
    "cmod": "C-Mod",
    "d3d": "DIII-D",
    "mast": "MAST",
    "tcv": "TCV",
    "cmod_tcv": "C-Mod + TCV",
    "d3d_mast": "DIII-D + MAST",
    "cmod_mast": "C-Mod + MAST",
    "d3d_tcv": "DIII-D + TCV",
    "cmod_d3d": "C-Mod + DIII-D",
    "mast_tcv": "MAST + TCV",
    "cmod_mast_tcv": "All historic",
    "cmod_d3d_mast": "All historic",
    "cmod_d3d_tcv": "All historic",
    "d3d_mast_tcv": "All historic",
    "exnihilo": "Ex nihilo",
}

# One color per model type, the same in every study.
# The hue names the paradigm (HSV hue [degrees]): warm for a data-driven model type, cool for a SciML one.
# In each theme any two model types drawn in one figure are at least 11 apart in OKLab x 100 under protanopia and deuteranopia,
# and at least 18 apart under normal vision
PARADIGM_HUE_RANGES = {"dd": (0.0, 70.0), "sciml": (70.0, 300.0)}
MODEL_COLORS = {
    "dd-mlp": ThemedColor("#ebe61b", "#b5ad02"),
    "dd-transformer": ThemedColor("#f87103", "#b84100"),
    "dd-randomfeature": ThemedColor("#c86556", "#981b10"),
    "dd-reservoir": ThemedColor("#bf0000", "#770100"),
    "dd-cnn": ThemedColor("#fff4d9", "#9c9175"),
    "sciml-taue-scalinglaw": ThemedColor("#29d2c4", "#05ad9e"),
    "sciml-taue-nn": ThemedColor("#5f8df3", "#1241a8"),
    "sciml-shape-pca": ThemedColor("#32cc3f", "#08910e"),
    "sciml-shape-kmeans": ThemedColor("#5df9f4", "#41bcba"),
    "sciml-taue-shape": ThemedColor("#8eff61", "#44c307"),
    "sciml-torax-constant": ThemedColor("#cda5e6", "#bc56ff"),
    "sciml-torax-gyrobohm": ThemedColor("#2795ac", "#017a9f"),
    "sciml-torax-qlknn": ThemedColor("#9d5bf4", "#5d04e2"),
}

# Boolean case axes: the default value first, then the alternative
FREEZE_COLORS = {False: ThemedColor("#0095ff", "#0096ff"), True: ThemedColor("#ff8c1a", "#a3560a")}
FREEZE_LABELS = {False: "Unfrozen submodules", True: "Frozen submodules"}
MULTIOBJECTIVE_COLORS = {False: ThemedColor("#c0c0c0", "#949494"), True: ThemedColor("#c77dff", "#7c42a8")}
MULTIOBJECTIVE_LABELS = {False: "Single objective", True: "Multiobjective"}
DEDICATED_P_RAD_COLORS = {True: ThemedColor("#0095ff", "#0096ff"), False: ThemedColor("#ff8c1a", "#a3560a")}
DEDICATED_P_RAD_LABELS = {True: "Dedicated P_rad", False: "P_rad in tau_E"}
# The horizon_method axis of the time-dependent studies (segment_starts.HORIZON_METHODS): the measured starts cool, the gtf method warm
HORIZON_COLORS = {
    "data": ThemedColor("#8f8f8f", "#353535"),
    "long": ThemedColor("#52b0ff", "#057fe8"),
    "noise": ThemedColor("#30d2ac", "#1ca787"),
    "gtf": ThemedColor("#ffc21a", "#9f7300"),
}
HORIZON_LABELS = {
    "data": "Measured start",
    "long": "Measured start, long segments",
    "noise": "Noised start",
    "gtf": "Generalized teacher forcing",
}
# The model_size axis in order of size: the smaller sizes on a blue to green ramp, the default gray, the larger ones warm
MODEL_SIZE_COLORS = {
    "smallest": ThemedColor("#3a66e0", "#0034c6"),
    "eighth": ThemedColor("#52b0ff", "#0486f2"),
    "quarter": ThemedColor("#30d2ac", "#00a78b"),
    "half": ThemedColor("#d4f7b4", "#293c16"),
    "default": ThemedColor("#8f8f8f", "#666666"),
    "double": ThemedColor("#ffc21a", "#bd8b0c"),
    "max": ThemedColor("#ff5a1f", "#c33505"),
}
MODEL_SIZE_LABELS = {
    "smallest": "1/40 of default parameters, or the width floors",
    "eighth": "1/8 of default parameters",
    "quarter": "1/4 of default parameters",
    "half": "1/2 of default parameters",
    "default": "Default size",
    "double": "2x default parameters",
    "max": "5x default parameters",
}

# Columns of the stage-resolved grids (collected_stage_metrics.nc, see orchestration.case_metrics)
STAGE_LABELS = {
    "all": "All",
    "rampup": "Rampup",
    "flattop": "Flattop",
    "flattop_ohmic": "Flattop (ohmic)",
    "flattop_aux": "Flattop (aux)",
    "rampdown": "Rampdown",
}


# Columns of the subset-resolved grids (collected_subsets_metrics.nc), in the order of shot_subsets.SUBSET_NAMES
SUBSET_LABELS = {
    "all": "All shots",
    "ecrf": "ECRF",
    "nbi": "NBI",
    "ecrf_and_nbi": "ECRF and NBI",
    "no_ecrf_no_nbi": "No ECRF, no NBI",
    "ecrf_no_nbi": "ECRF, no NBI",
    "nbi_no_ecrf": "NBI, no ECRF",
    "modern": "Modern",
}


# The persistence line of the lead-time figures, no model type has a gray
PERSISTENCE_COLOR = ThemedColor("#c0c0c0", "#666666")
# Size of one panel of the lead-time figures [in]
LEAD_TIME_CELL_SIZE = (3.4, 2.9)


def item_series_stats(ds: xr.Dataset, metric: str, column: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-case seed mean and seed std of the per-timeslice mean of one metric in one column of a collected metric item.

    A column is a stage of the stage item (dims case_idx x stage),
    and a shot subset of the subsets item (dims case_idx x subset x stage), over every stage of its shots.
    """
    column_ds = ds.sel(subset=column, stage="all") if "subset" in ds.dims else ds.sel(stage=column)
    return column_ds[f"{metric}_mean"].values, column_ds[f"{metric}_mean_seed_std"].values


@dataclass(frozen=True)
class ComparisonLayout:
    """One study's comparison grid and case-grid vocabulary.

    row_labels / col_labels: panel rows and columns, name -> axis label
    cell_size: (width, height) of one panel in inches
    series_stats(ds, row, col): per-case (seed means, seed stds) of one panel, the std drawn as the error bar
    grid_fields: every case-grid field a figure compares along or holds fixed
    field_tokens: per-field filename token template (e.g. "td_{}"), mirroring the case-string vocabulary
    value_labels: per-field value -> display label, in titles and legends
    excluded_model_types: submodule prereq case types, whose errors are not comparable to the main models
    """

    row_labels: dict[str, str]
    col_labels: dict[str, str]
    cell_size: tuple[float, float]
    series_stats: Callable[[xr.Dataset, str, str], tuple[np.ndarray, np.ndarray]]
    grid_fields: tuple[str, ...]
    field_tokens: dict[str, str]
    value_labels: dict[str, dict] = field(default_factory=dict)
    excluded_model_types: tuple[str, ...] = ()


@dataclass(frozen=True)
class JoiningCases:
    """Cases drawn in the figures of a family beside the cases of each figure.

    A case whose field holds one of values joins every figure whose fixed fields it matches, the free_fields aside.
    """

    field: str
    values: tuple
    free_fields: tuple[str, ...]


# exnihilo only exists without adaptation, so it joins the adapted ladders of the historic sets
EXNIHILO_JOINING_CASES = JoiningCases("training_data", ("exnihilo",), ("domain_adaptation",))


@dataclass(frozen=True)
class ComparisonFamily:
    """A line per series_field value, a figure per combination of the remaining grid fields.

    series_colors None colors the values present with tab10.
    model_types restricts the cases to those model types, None keeps every main model.
    Figures with fewer than min_series lines are skipped.
    joining_cases also draws cases that sit in other figures of the family (JoiningCases).
    """

    name: str
    series_field: str
    title: str
    series_colors: dict[Any, ThemedColor] | None = None
    model_types: tuple[str, ...] | None = None
    min_series: int = 1
    joining_cases: tuple[JoiningCases, ...] = ()


# The methods without a gtf start hold the pinned gtf axes, so they join the figures of every pair of gtf shares
MEASURED_START_JOINING_CASES = JoiningCases(
    "horizon_method",
    (BASE_HORIZON_METHOD, LONG_HORIZON_METHOD, NOISE_HORIZON_METHOD),
    ("gtf_alpha_blend", "gtf_alpha_coin"),
)
# The data method is a gtf start at a blended share of 1, whatever the coin
DATA_METHOD_JOINING_CASES = JoiningCases("horizon_method", (BASE_HORIZON_METHOD,), ("horizon_method", "gtf_alpha_coin"))

# Comparison families of the horizon axes, drawn in the studies of time-dependent models.
# Each only renders in a study that varies its axis
HORIZON_COMPARISON_FAMILIES = (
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
        "gtf_alpha_blend_comparison",
        "gtf_alpha_blend",
        "Measured share of a blended GTF start",
        min_series=2,
        joining_cases=(DATA_METHOD_JOINING_CASES,),
    ),
    ComparisonFamily("gtf_alpha_coin_comparison", "gtf_alpha_coin", "Probability of a measured GTF start", min_series=2),
)


# End of a title or a label of cases scored on source shots
SOURCE_SCORED_SUFFIX = " (scored on source shots)"


def coord_values(ds: xr.Dataset, name: str) -> list:
    return sorted(set(np.atleast_1d(ds[name].values).tolist()))


def field_mask(ds: xr.Dataset, field_name: str, value) -> np.ndarray:
    """Boolean case_idx mask for field == value.

    Case coords shared by every case (e.g. freeze_submodules with a single configured option)
    are scalar in the collected file, so the comparison is broadcast back to the case_idx length.
    """
    matches = np.atleast_1d(ds[field_name].values) == value
    return np.broadcast_to(matches, (ds.sizes["case_idx"],))


def drawn_field_mask(ds: xr.Dataset, field_name: str, value) -> np.ndarray:
    """Return field_mask, for a target shot order with the cases every order trains alike

    A grid holds those cases in the base order alone (EVERY_ORDER_COORD), and they are points of every order.
    """
    mask = field_mask(ds, field_name, value)
    if field_name != "target_shot_order":
        return mask
    return mask | field_mask(ds, EVERY_ORDER_COORD, True)


def source_scored_cases(ds: xr.Dataset) -> np.ndarray:
    """Boolean case_idx mask of the cases scored on source shots (shot_subsets.scored_on_source_mask)"""
    mask_source_scored = scored_on_source_mask(ds["training_data"].values, ds["domain_adaptation"].values)
    return np.broadcast_to(mask_source_scored, (ds.sizes["case_idx"],))


def mask_select(ds: xr.Dataset, mask) -> xr.Dataset:
    return ds.isel(case_idx=np.asarray(mask))


def grid_figure(layout: ComparisonLayout) -> tuple[plt.Figure, np.ndarray]:
    n_rows, n_cols = len(layout.row_labels), len(layout.col_labels)
    cell_width, cell_height = layout.cell_size
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(cell_width * n_cols, cell_height * n_rows), sharex=True, squeeze=False)
    for row, row_label in enumerate(layout.row_labels.values()):
        for col, col_label in enumerate(layout.col_labels.values()):
            ax = axes[row, col]
            style_axis(ax)
            if row == 0:
                ax.set_title(col_label, fontsize=LABEL_FONTSIZE)
            if col == 0:
                ax.set_ylabel(row_label, fontsize=LABEL_FONTSIZE)
            if row == n_rows - 1:
                ax.set_xlabel("Target shots in training", fontsize=LABEL_FONTSIZE)
    return fig, axes


def plot_series(ax, shots: np.ndarray, means: np.ndarray, stds: np.ndarray, color, label: str, linestyle: str = "-") -> bool:
    """One comparison member on one axis.

    An errorbar line over num_target_shots.
    A case above DIVERGED_THRESHOLD leaves the line, a triangle at the top of the panel takes its place.
    Returns whether anything was drawn.
    """
    shots = np.atleast_1d(shots)
    means = np.atleast_1d(means).astype(float).copy()
    stds = np.atleast_1d(stds).astype(float).copy()
    diverged = means > DIVERGED_THRESHOLD
    means[diverged] = np.nan
    stds[diverged] = np.nan

    if not np.isfinite(means).any() and not diverged.any():
        return False
    order = np.argsort(shots)
    ax.errorbar(
        shots[order],
        means[order],
        yerr=stds[order],
        label=label,
        color=color,
        linestyle=linestyle,
        marker="o",
        markersize=4,
        linewidth=1.6,
        capsize=3,
        capthick=1.0,
    )
    if diverged.any():
        shots_diverged = shots[diverged]
        heights = np.full(shots_diverged.shape, 0.96)
        ax.plot(shots_diverged, heights, linestyle="", marker="^", markersize=6, color=color, transform=ax.get_xaxis_transform())
        # The legend explains the marker once, in the color of the text
        ax.plot([], [], linestyle="", marker="^", markersize=6, color=TEXT_COLOR.active, label=DIVERGED_MARKER_LABEL)
    return True


def figure_is_current(save_path: Path, inputs_changed_at: float) -> bool:
    """Whether a figure on disk is newer than everything it is drawn from, whose last change is inputs_changed_at [unix s]"""
    return save_path.exists() and save_path.stat().st_mtime > inputs_changed_at


def finalize_grid(fig, axes, sub: xr.Dataset, title: str, save_path: Path):
    """Set the shared x ticks of the target shots, add the legend and the title, and save the figure"""
    shots = np.atleast_1d(sub["num_target_shots"].values)
    tick_shots = sorted({int(s) for s in shots})
    for ax in axes.flat:
        ax.set_xscale("symlog", linthresh=1)
        # A line across the panel fixes the limits at the margins of the linear scale, which cut the last point here
        ax.autoscale(axis="x")
        if tick_shots:
            ax.set_xticks(tick_shots)
            ax.set_xticklabels([str(s) for s in tick_shots])
            ax.minorticks_off()
    _layout_grid(fig, axes, title)
    _hide_overlapping_tick_labels(fig, axes)
    _save_figure(fig, save_path)


def _text_width_in(fig, text: str, fontsize: float) -> float:
    """Return the width [in] of one line of text"""
    renderer = fig.canvas.get_renderer()
    font = FontProperties(size=fontsize)
    width_px, _, _ = renderer.get_text_width_height_descent(text, font, ismath=False)
    return width_px / fig.dpi


def _wrapped_title(fig, title: str) -> str:
    """Break a title into lines no wider than the figure, at its spaces"""
    max_width_in = fig.get_figwidth() - 2 * FIGURE_PAD_IN
    lines: list[str] = []
    for word in title.split(" "):
        longer_line = f"{lines[-1]} {word}" if lines else word
        if lines and _text_width_in(fig, longer_line, TITLE_FONTSIZE) > max_width_in:
            lines.append(word)
        else:
            lines[-1:] = [longer_line]
    return "\n".join(lines)


def _legend_within_figure(fig, handles: list, labels: list[str]):
    """Draw the figure legend at the bottom, in as many columns as fit the width of the figure"""
    renderer = fig.canvas.get_renderer()
    for legend_columns in range(min(len(labels), LEGEND_MAX_COLUMNS), 0, -1):
        legend = fig.legend(handles, labels, loc="lower center", ncols=legend_columns, fontsize=LEGEND_FONTSIZE)
        legend_width_px = legend.get_window_extent(renderer).width
        if legend_width_px <= fig.bbox.width or legend_columns == 1:
            return legend
        legend.remove()


def _hide_overlapping_tick_labels(fig, axes) -> None:
    """Blank the x tick labels that would touch the next one, from the right, so the largest shot count keeps its label"""
    for ax in axes[-1]:
        # Reading the limits applies the pending autoscale, which the transform below needs
        ax.get_xlim()
        tick_labels = [label.get_text() for label in ax.get_xticklabels()]
        ticks = np.asarray(ax.get_xticks(), dtype=float)
        tick_heights = np.zeros(len(ticks))
        tick_points = np.column_stack([ticks, tick_heights])
        tick_centers_in = ax.get_xaxis_transform().transform(tick_points)[:, 0] / fig.dpi
        right_limit_in = np.inf
        for tick_idx in reversed(range(len(ticks))):
            half_width_in = _text_width_in(fig, tick_labels[tick_idx], TICK_FONTSIZE) / 2
            if tick_centers_in[tick_idx] + half_width_in > right_limit_in:
                tick_labels[tick_idx] = ""
            else:
                right_limit_in = tick_centers_in[tick_idx] - half_width_in - TICK_LABEL_GAP_IN
        ax.set_xticks(ticks, tick_labels)


def _layout_grid(fig, axes, title: str) -> None:
    """Add the figure legend below the panels and the title above them

    The figure grows by their height, so the panels keep their size however long the title and the legend are.
    """
    handles, labels = [], []
    for ax in axes.flat:
        ax.tick_params(labelsize=TICK_FONTSIZE)
        ax_handles, ax_labels = ax.get_legend_handles_labels()
        for handle, label in zip(ax_handles, ax_labels, strict=True):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    # The marker of the diverged cases is no series, so its entry is the last one
    if DIVERGED_MARKER_LABEL in labels:
        marker_idx = labels.index(DIVERGED_MARKER_LABEL)
        handles.append(handles.pop(marker_idx))
        labels.append(labels.pop(marker_idx))
    renderer = fig.canvas.get_renderer()
    legend_height_in = 0.0
    if handles:
        legend = _legend_within_figure(fig, handles, labels)
        legend_height_in = legend.get_window_extent(renderer).height / fig.dpi + FIGURE_PAD_IN
    title_wrapped = _wrapped_title(fig, title)
    title_text = fig.suptitle(title_wrapped, fontsize=TITLE_FONTSIZE, va="top")
    # tight_layout would add its height to the space kept free for it here
    title_text.set_in_layout(False)
    title_height_in = title_text.get_window_extent(renderer).height / fig.dpi + 2 * FIGURE_PAD_IN
    figure_height_in = fig.get_figheight() + legend_height_in + title_height_in
    fig.set_figheight(figure_height_in)
    title_text.set_y(1 - FIGURE_PAD_IN / figure_height_in)
    fig.tight_layout(rect=(0, legend_height_in / figure_height_in, 1, 1 - title_height_in / figure_height_in))


def _save_figure(fig, save_path: Path) -> None:
    """Save a figure through a temporary file and close it, so a figure cut short is never taken for a current one"""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = save_path.with_name(save_path.name + ".tmp")
    fig.savefig(tmp_path, dpi=200, format="png")
    tmp_path.replace(save_path)
    plt.close(fig)


def _series_colors(family: ComparisonFamily, series_values: list) -> dict:
    if family.series_colors is not None:
        return {value: color.active for value, color in family.series_colors.items()}
    cmap = plt.colormaps["tab10"].resampled(max(len(series_values), 1))
    return {value: cmap(i) for i, value in enumerate(series_values)}


def _main_model_cases(ds: xr.Dataset, layout: ComparisonLayout, model_types: tuple[str, ...] | None) -> xr.Dataset:
    """Cases of the main models of a collected dataset, without the excluded model types of the layout.

    model_types restricts them further, None keeps every main model.
    """
    excluded = set(layout.excluded_model_types)
    kept_model_types = [mt for mt in coord_values(ds, "model_type") if mt not in excluded]
    if model_types is not None:
        kept_model_types = [mt for mt in kept_model_types if mt in model_types]
    mask_models = np.isin(np.atleast_1d(ds["model_type"].values), kept_model_types)
    return mask_select(ds, np.broadcast_to(mask_models, (ds.sizes["case_idx"],)))


def _joining_mask(ds: xr.Dataset, joining: JoiningCases) -> np.ndarray:
    """Boolean case_idx mask of the cases joining names, whatever their other fields"""
    field_values = np.atleast_1d(ds[joining.field].values)
    mask_values = np.isin(field_values, joining.values)
    return np.broadcast_to(mask_values, (ds.sizes["case_idx"],))


def _present_combinations(ds: xr.Dataset, fields: list[str]) -> list[tuple]:
    """Return the sorted value combinations of the fields that a case holds, far fewer than the product of the values of each field"""
    n_cases = ds.sizes["case_idx"]
    # A field with one value across the grid is a scalar in the collected file
    field_columns = [np.broadcast_to(ds[name].values, (n_cases,)).tolist() for name in fields]
    combinations = set(zip(*field_columns, strict=True))
    return sorted(combinations)


def _fixed_fields_description(layout: ComparisonLayout, fixed_fields: list[str], fixed_values: list[list], combo: tuple) -> str:
    """Title part naming the value of each fixed field that varies across the study"""
    return " / ".join(
        f"{fixed_field}: {layout.value_labels.get(fixed_field, {}).get(value, value)}"
        for fixed_field, values, value in zip(fixed_fields, fixed_values, combo, strict=True)
        if len(values) > 1
    )


def _columns_with_data(ds: xr.Dataset, layout: ComparisonLayout) -> dict[str, str]:
    """Return the col_labels of the columns with a finite value in any row, such as the shot subsets with a scored shot"""
    columns = {}
    for col_name, col_label in layout.col_labels.items():
        row_means = [layout.series_stats(ds, row_name, col_name)[0] for row_name in layout.row_labels]
        column_means = np.asarray(row_means, dtype=float)
        if np.isfinite(column_means).any():
            columns[col_name] = col_label
    return columns


def comparison_figures(ds: xr.Dataset, layout: ComparisonLayout, family: ComparisonFamily, figure_dir: Path, inputs_changed_at: float):
    """Every figure of one comparison family, ds being the per-case collected results or metrics (dims case_idx).

    The cases every target shot order trains alike are drawn in the figures and on the lines of each order (drawn_field_mask),
    and a figure exists only for the cases of its combination.
    Where a figure holds cases scored on the target, those scored on source shots are left out.
    A column without a value is left out too, and the file of a combination with nothing to compare is deleted.
    inputs_changed_at: a figure on disk newer than this time [unix s] is kept (figure_is_current)
    """
    if not ds.data_vars or "case_idx" not in ds.dims:
        logger.warning(f"No collected cases available, skipping {family.name} figures")
        return
    ds_models = _main_model_cases(ds, layout, family.model_types)
    if ds_models.sizes["case_idx"] == 0:
        return

    out_dir = Path(figure_dir) / "comparison" / family.name
    series_values = coord_values(ds_models, family.series_field)
    series_colors = _series_colors(family, series_values)
    series_labels = layout.value_labels.get(family.series_field, {})
    fixed_fields = [f for f in layout.grid_fields if f != family.series_field]
    fixed_values = [coord_values(ds_models, f) for f in fixed_fields]

    mask_source_scored = source_scored_cases(ds_models)
    masks_joining = [_joining_mask(ds_models, joining) for joining in family.joining_cases]
    for combo in _present_combinations(ds_models, fixed_fields):
        mask_drawn = np.ones(ds_models.sizes["case_idx"], dtype=bool)
        masks_joining_combo = list(masks_joining)
        for fixed_field, value in zip(fixed_fields, combo, strict=True):
            mask_field = drawn_field_mask(ds_models, fixed_field, value)
            mask_drawn = mask_drawn & mask_field
            for joining_idx, joining in enumerate(family.joining_cases):
                if fixed_field not in joining.free_fields:
                    masks_joining_combo[joining_idx] = masks_joining_combo[joining_idx] & mask_field
        # A figure exists for the cases of the combination, the joining cases and those every order trains alike only join one
        filename = ".".join(layout.field_tokens[f].format(value) for f, value in zip(fixed_fields, combo, strict=True))
        save_path = out_dir / f"{filename}.png"
        if figure_is_current(save_path, inputs_changed_at):
            continue
        for mask_joining_combo in masks_joining_combo:
            mask_drawn = mask_drawn | mask_joining_combo
        mask_target_scored = mask_drawn & ~mask_source_scored
        source_scored_figure = not mask_target_scored.any()
        sub = mask_select(ds_models, mask_drawn if source_scored_figure else mask_target_scored)
        present = [value for value in series_values if value in coord_values(sub, family.series_field)]
        col_labels = _columns_with_data(sub, layout)
        if len(present) < family.min_series or not col_labels:
            # A figure of an earlier run would show cases this one leaves out
            save_path.unlink(missing_ok=True)
            continue

        fig, axes = grid_figure(replace(layout, col_labels=col_labels))
        for series_value in present:
            mask_series = drawn_field_mask(sub, family.series_field, series_value)
            series_sub = mask_select(sub, mask_series)
            shots = series_sub["num_target_shots"].values
            color = series_colors.get(series_value, TEXT_COLOR.active)
            label = series_labels.get(series_value, str(series_value))
            for row, row_name in enumerate(layout.row_labels):
                for col, col_name in enumerate(col_labels):
                    means, stds = layout.series_stats(series_sub, row_name, col_name)
                    plot_series(axes[row, col], shots, means, stds, color, label)
        # The title names only the fields that vary across the study, the filename keeps every field
        fixed_desc = _fixed_fields_description(layout, fixed_fields, fixed_values, combo)
        title = f"{family.title} - {fixed_desc}" if fixed_desc else family.title
        if source_scored_figure:
            title = f"{title}{SOURCE_SCORED_SUFFIX}"
        finalize_grid(fig, axes, sub, title, save_path)
    logger.info(f"Saved {family.name} figures to {out_dir}")


def lead_time_figures(
    ds: xr.Dataset,
    layout: ComparisonLayout,
    score_label: str,
    training_segment_steps: Callable[[dict], int],
    figure_dir: Path,
    inputs_changed_at: float,
):
    """Figures of a collected lead-time item (dims case_idx, stage, lead_bin): the score of a restarted rollout against its lead time.

    A column per stage of the window starts, the score on a log axis above the diverged fraction, which the score skips.
    A line per model type, the seed mean at the mean lead time of the pairs of each bin with the seed std as the error bar,
    and one dashed line for persistence, scored on the same windows for every model of a figure.
    The dotted vertical line marks the rollout length the models of a figure trained on:
    training_segment_steps returns it in steps of the timebase for the fixed field values of the figure.
    A figure per number of target shots and combination of the other case-grid fields, under figure_dir.
    inputs_changed_at: a figure on disk newer than this time [unix s] is kept (figure_is_current)
    """
    if not ds.data_vars or "case_idx" not in ds.dims:
        logger.warning("No case holds a lead-time item, skipping the lead-time figures")
        return
    ds_models = _main_model_cases(ds, layout, None)
    if ds_models.sizes["case_idx"] == 0:
        return
    model_labels = layout.value_labels.get("model_type", {})
    stages = ds_models["stage"].values.tolist()
    grid_fields = [f for f in layout.grid_fields if f != "model_type"]
    fixed_fields = [*grid_fields, "num_target_shots"]
    fixed_values = [coord_values(ds_models, f) for f in fixed_fields]
    cell_width, cell_height = LEAD_TIME_CELL_SIZE

    for combo in _present_combinations(ds_models, fixed_fields):
        mask = np.ones(ds_models.sizes["case_idx"], dtype=bool)
        for fixed_field, value in zip(fixed_fields, combo, strict=True):
            mask = mask & field_mask(ds_models, fixed_field, value)
        grid_tokens = [layout.field_tokens[f].format(value) for f, value in zip(grid_fields, combo, strict=False)]
        filename = ".".join([*grid_tokens, f"targ_{combo[-1]}"])
        save_path = Path(figure_dir) / f"{filename}.png"
        if figure_is_current(save_path, inputs_changed_at):
            continue
        sub = mask_select(ds_models, mask)
        figure_fields = dict(zip(fixed_fields, combo, strict=True))
        segment_steps = training_segment_steps(figure_fields)
        training_segment_ms = 1e3 * UNIFORM_TIMEBASE_DT * segment_steps

        figure_size = (cell_width * len(stages), 2 * cell_height)
        fig, axes = plt.subplots(2, len(stages), figsize=figure_size, sharex=True, sharey="row", squeeze=False)
        drew = False
        for col, stage in enumerate(stages):
            ax, ax_diverged = axes[:, col]
            for stage_ax in (ax, ax_diverged):
                style_axis(stage_ax)
                stage_ax.axvline(training_segment_ms, color=TEXT_COLOR.active, linestyle=":", linewidth=1.0, alpha=0.6)
            ax.set_title(STAGE_LABELS[stage], fontsize=LABEL_FONTSIZE)
            ax.set_yscale("log")
            ax_diverged.set_xlabel("Lead time [ms]", fontsize=LABEL_FONTSIZE)
            stage_sub = sub.sel(stage=stage)
            persistence_drawn = False
            for model_type in coord_values(stage_sub, "model_type"):
                # One case per model type in a figure
                mask_model_type = field_mask(stage_sub, "model_type", model_type)
                case_ds = mask_select(stage_sub, mask_model_type).isel(case_idx=0)
                lead_ms = case_ds["lead_ms_mean"].values
                if not persistence_drawn:
                    persistence_means = case_ds["persistence_mean"].values
                    persistence_stds = np.zeros_like(persistence_means)
                    persistence_drawn = plot_series(
                        ax, lead_ms, persistence_means, persistence_stds, PERSISTENCE_COLOR.active, "Persistence", "--"
                    )
                color = MODEL_COLORS.get(model_type, TEXT_COLOR).active
                label = model_labels.get(model_type, str(model_type))
                drew |= plot_series(ax, lead_ms, case_ds["score_mean"].values, case_ds["score_mean_seed_std"].values, color, label)
                diverged_means = case_ds["diverged_mean"].values
                diverged_stds = case_ds["diverged_mean_seed_std"].values
                drew |= plot_series(ax_diverged, lead_ms, diverged_means, diverged_stds, color, label)
        axes[0, 0].set_ylabel(score_label, fontsize=LABEL_FONTSIZE)
        axes[1, 0].set_ylabel("Diverged fraction", fontsize=LABEL_FONTSIZE)
        if not drew:
            plt.close(fig)
            save_path.unlink(missing_ok=True)
            continue
        fixed_desc = _fixed_fields_description(layout, fixed_fields, fixed_values, combo)
        title = f"Lead time - {fixed_desc}" if fixed_desc else "Lead time"
        if source_scored_cases(sub).all():
            title = f"{title}{SOURCE_SCORED_SUFFIX}"
        _layout_grid(fig, axes, title)
        _save_figure(fig, save_path)
    logger.info(f"Saved the lead-time figures to {figure_dir}")
