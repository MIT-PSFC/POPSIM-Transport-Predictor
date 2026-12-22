from pathlib import Path
from typing import ClassVar

import matplotlib.pyplot as plt
import netCDF4  # noqa: F401
import numpy as np
import xarray as xr
from loguru import logger
from matplotlib import patches
from scipy.spatial import ConvexHull

from transport_study import EPISODE_DIM, RADIAL_DIM, TIME_DIM
from transport_study.config import config, source_devices
from transport_study.orchestration.organize_data import (
    STAT_STAGE_SUFFIXES,
    TrainingData,
    concat_with_nan_padding,
    get_ds,
    get_train_test_datasets,
    get_train_val_datasets,
    normalize_domain,
)
from transport_study.orchestration.target_shots import (
    TargetSplit,
    target_shot_roles,
    target_shot_split,
)
from transport_study.plot_style import (
    BACKGROUND_COLOR,
    FACE_COLOR,
    LEGEND_STYLE,
    TEXT_COLOR,
    style_axis,
)

TITLE_FONTSIZE = 22
LABEL_FONTSIZE = 18
TICK_FONTSIZE = 16
LEGEND_FONTSIZE = 16

# Marker shape/size per dataset split. Shared across all devices so device is encoded by
# color and split (train/val/test) is encoded by marker.
DATASET_SHAPES = {
    "train": ("s", 120),
    "val": ("o", 160),
    "test": ("*", 240),
}


def _all_devices() -> list[str]:
    """Source devices followed by the target device (if it has a dataset path)."""
    devices = source_devices(config.dataset_paths, config.target_device)
    target = config.target_device
    if target and config.dataset_paths.get(target):
        devices.append(target)
    return devices


def device_colors() -> dict[str, str]:
    """Assign each device a distinct color, deterministic in sorted device order.

    Device-agnostic: works for any number of source datasets plus the target.
    """
    devices = sorted(_all_devices())
    cmap = plt.get_cmap("tab10" if len(devices) <= 10 else "hsv")
    if len(devices) <= 10:
        return {d: cmap(i) for i, d in enumerate(devices)}
    return {d: cmap(frac) for d, frac in zip(devices, np.linspace(0.0, 0.9, len(devices)), strict=True)}


def stage_var_groups(
    feature_set: str, var_pairs: list[tuple[str, str]], stat_stages: tuple[str, ...]
) -> dict[tuple[str, str], list[list[str]]]:
    """Return the VAR_GROUPS entries of a feature set, one per stat stage, its features named as normalize_domain names them"""
    var_groups = {}
    for stat_stage in stat_stages:
        suffix = STAT_STAGE_SUFFIXES.get(stat_stage, "")
        var_groups[(feature_set, stat_stage)] = [[f"{x_var}{suffix}", f"{y_var}{suffix}"] for x_var, y_var in var_pairs]
    return var_groups


def _td(devices: list[str]) -> TrainingData:
    """Build a TrainingData from an explicit device list (no underscore splitting)."""
    return TrainingData(sources=list(devices))


def hazard_extrapolation_plot(
    save_path: Path | str,
    ds_list: list[xr.Dataset],
    ds_type_list: list[str],
    source_colors: dict[str, str],
    x_var: str = "ip_MA",
    y_var: str = "energy_mhd_MJ",
):
    """
    Scatter each shot in x_var-y_var (hazard) space.

    Color encodes the data source device, marker encodes the dataset split
    (train/val/test). Uses the per-shot p95 values get_ds adds through `add_hazard`.

    Args:
        save_path: Path to save the generated figure.
        ds_list: xarray Datasets to plot. Each has a coordinate "ds_source".
        ds_type_list: Dataset split for each dataset in ds_list ("train"/"val"/"test").
        source_colors: Mapping from device name to plot color.
        x_var: Variable on the x-axis (default "ip_MA").
        y_var: Variable on the y-axis (default "energy_mhd_MJ").
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor(BACKGROUND_COLOR)
    ax.set_facecolor(FACE_COLOR)

    all_x = []
    all_y = []
    all_sources = []
    all_ds_types = []

    for dataset_idx, ds in enumerate(ds_list):
        x_vals = np.atleast_1d(ds[f"{x_var}_p95"].values).flatten()
        y_vals = np.atleast_1d(ds[f"{y_var}_p95"].values).flatten()
        source_vals = ds.coords["ds_source"].values

        if np.isscalar(source_vals) or source_vals.size == 1:
            source_vals = np.full_like(x_vals, source_vals, dtype=object)
        else:
            source_vals = np.atleast_1d(source_vals).flatten()

        ds_type = ds_type_list[dataset_idx] if dataset_idx < len(ds_type_list) else "unknown"

        all_x.extend(x_vals)
        all_y.extend(y_vals)
        all_sources.extend(source_vals)
        all_ds_types.extend([ds_type] * len(x_vals))

    all_x = np.array(all_x)
    all_y = np.array(all_y)
    all_sources = np.array(all_sources)
    all_ds_types = np.array(all_ds_types)

    valid_mask = ~(np.isnan(all_x) | np.isnan(all_y))
    all_x = all_x[valid_mask]
    all_y = all_y[valid_mask]
    all_sources = all_sources[valid_mask]
    all_ds_types = all_ds_types[valid_mask]

    x_max = all_x.max() * 1.1 if all_x.size > 0 else 1
    y_max = all_y.max() * 1.1 if all_y.size > 0 else 1

    handles = []
    for ds_type in np.unique(all_ds_types):
        mask = all_ds_types == ds_type
        marker, size = DATASET_SHAPES.get(ds_type.lower(), ("o", 60))

        for source in np.unique(all_sources[mask]):
            sub_mask = mask & (all_sources == source)
            scatter = ax.scatter(
                all_x[sub_mask],
                all_y[sub_mask],
                c=[source_colors.get(source, "black")],
                marker=marker,
                label=f"{ds_type} - {source}",
                s=size,
                alpha=0.7,
                edgecolors="black",
                linewidths=0.5,
            )
            handles.append(scatter)

    ax.set_xlabel(x_var, fontsize=LABEL_FONTSIZE, color=TEXT_COLOR)
    ax.set_ylabel(y_var, fontsize=LABEL_FONTSIZE, color=TEXT_COLOR)
    ax.set_title(
        f"Hazard Extrapolation in {x_var}-{y_var} Space",
        fontsize=TITLE_FONTSIZE,
        color=TEXT_COLOR,
    )

    if handles:
        legend = ax.legend(title="Split / Data Source", loc="upper left", framealpha=0.9)
        legend.get_title().set_color(TEXT_COLOR)
        for text in legend.get_texts():
            text.set_color(TEXT_COLOR)
        legend.get_frame().set_facecolor(FACE_COLOR)
        legend.get_frame().set_edgecolor(TEXT_COLOR)

    ax.tick_params(axis="both", colors=TEXT_COLOR, labelsize=TICK_FONTSIZE)
    ax.grid(True, color="gray", linestyle="--", linewidth=0.3)
    for spine in ax.spines.values():
        spine.set_color(TEXT_COLOR)
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def domain_plot(
    ds: xr.Dataset,
    var_groups: list[list[str]],
    title: str,
    save_path: Path | str,
    source_colors: dict[str, str],
):
    """Make a 2x2 grid of scatter plots showing where each device lives in different
    input-variable spaces, colored by data source, with IQR ellipse and convex hull."""

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.patch.set_facecolor(BACKGROUND_COLOR)

    # Median value per shot (across time_idx) for the scatter points.
    for var in {var for group in var_groups for var in group}:
        ds[f"{var}_median"] = ds[var].median(dim="time_idx", skipna=True)

    for ax in axes.flatten():
        ax.set_facecolor(FACE_COLOR)

    for i, (x_var, y_var) in enumerate(var_groups):
        x_vals = np.atleast_1d(ds[f"{x_var}_median"].values).flatten()
        y_vals = np.atleast_1d(ds[f"{y_var}_median"].values).flatten()
        source_vals = ds.coords["ds_source"].values

        if np.isscalar(source_vals) or source_vals.size == 1:
            source_vals = np.full_like(x_vals, source_vals, dtype=object)
        else:
            source_vals = np.atleast_1d(source_vals).flatten()

        valid_mask = ~(np.isnan(x_vals) | np.isnan(y_vals))
        x_vals = x_vals[valid_mask]
        y_vals = y_vals[valid_mask]
        source_vals = source_vals[valid_mask]

        ax = axes[i // 2, i % 2]
        for source in np.unique(source_vals):
            device_mask = source_vals == source
            color = source_colors.get(source, "black")
            ax.scatter(
                x_vals[device_mask],
                y_vals[device_mask],
                c=[color],
                label=source,
                alpha=0.7,
                edgecolors="black",
                linewidths=0.5,
            )

            # Ellipse (IQR) and convex hull computed from the full timeseries, not just medians.
            device_mask_xr = ds.coords["ds_source"] == source
            x_all = ds[x_var].where(device_mask_xr, drop=True).values.flatten()
            y_all = ds[y_var].where(device_mask_xr, drop=True).values.flatten()

            valid_full = ~(np.isnan(x_all) | np.isnan(y_all))
            x_all = x_all[valid_full]
            y_all = y_all[valid_full]

            if len(x_all) == 0 or len(y_all) == 0:
                continue

            x_median_full = np.median(x_all)
            y_median_full = np.median(y_all)
            x_q75, x_q25 = np.percentile(x_all, [75, 25])
            y_q75, y_q25 = np.percentile(y_all, [75, 25])
            x_iqr = x_q75 - x_q25
            y_iqr = y_q75 - y_q25

            if x_iqr > 0 and y_iqr > 0:
                ellipse = patches.Ellipse(
                    (x_median_full, y_median_full),
                    width=x_iqr,
                    height=y_iqr,
                    fill=False,
                    edgecolor=color,
                    alpha=0.5,
                    linewidth=2,
                    linestyle="--",
                )
                ax.add_patch(ellipse)

            if len(x_all) >= 3:
                try:
                    points = np.column_stack((x_all, y_all))
                    hull = ConvexHull(points)
                    hull_points = points[hull.vertices]
                    hull_points = np.vstack([hull_points, hull_points[0]])
                    ax.plot(
                        hull_points[:, 0],
                        hull_points[:, 1],
                        color=color,
                        alpha=0.3,
                        linewidth=1,
                        linestyle="-",
                    )
                    hull_polygon = patches.Polygon(
                        hull_points[:-1],
                        closed=True,
                        facecolor=color,
                        alpha=0.05,
                        edgecolor="none",
                    )
                    ax.add_patch(hull_polygon)
                except Exception:
                    # Skip hull if computation fails (e.g. collinear points)
                    pass

        ax.set_xlabel(x_var, fontsize=LABEL_FONTSIZE, color=TEXT_COLOR)
        ax.set_ylabel(y_var, fontsize=LABEL_FONTSIZE, color=TEXT_COLOR)
        ax.set_title(f"{x_var} vs {y_var}", fontsize=TITLE_FONTSIZE, color=TEXT_COLOR)
        ax.tick_params(axis="both", colors=TEXT_COLOR, labelsize=TICK_FONTSIZE)
        ax.grid(True, color="gray", linestyle="--", linewidth=0.3)
        for spine in ax.spines.values():
            spine.set_color(TEXT_COLOR)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        legend = fig.legend(
            handles,
            labels,
            title="Data Source",
            loc="center left",
            bbox_to_anchor=(1.0, 0.5),
            framealpha=0.9,
            fontsize=LEGEND_FONTSIZE * 1.2,
            title_fontsize=LEGEND_FONTSIZE * 1.2,
        )
        legend.get_title().set_color(TEXT_COLOR)
        for text in legend.get_texts():
            text.set_color(TEXT_COLOR)
        legend.get_frame().set_facecolor(FACE_COLOR)
        legend.get_frame().set_edgecolor(TEXT_COLOR)

    fig.suptitle(title, fontsize=TITLE_FONTSIZE, color=TEXT_COLOR)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


# Marker, size, and color of the target shots a target shot order figure does not pick
UNPICKED_ROLE_STYLES = {
    "dropped": ("x", 14, "#5a5a5a"),
    "pool": ("o", 10, "#9a9a9a"),
    "test": ("*", 40, "#ff4d4d"),
}
# Picked shots are colored by pick rank, the first pick darkest
PICK_RANK_CMAP = "plasma"
# A column numbers its picks up to this many
MAX_NUMBERED_PICKS = 10


def target_shot_order_figure(ds_power_balance: xr.Dataset, shot_counts: list[int], target_shot_order: str, fig_path: Path):
    """Draw the target shots one order picks for training at each shot count, around the configured pivot shot.

    One column per shot count, and two rows:
    shot number against hazard with the pivot cuts (dashed),
    and P_aux against stored energy, which splits ohmic from heated shots.
    Test shots are red stars, unpicked pool shots grey dots, and dropped shots grey crosses.
    The pivot is circled in white.
    Picked shots are squares colored by pick rank, the first pick darkest,
    and numbered in a column of at most MAX_NUMBERED_PICKS picks.
    ds_power_balance holds hazard, energy_mhd_MJ_p95, power_additional_MW, and the SPAN_SIGNALS of the spanning order.
    """
    shots = ds_power_balance[EPISODE_DIM].values
    hazard = ds_power_balance["hazard"].values
    roles = target_shot_roles(shots, hazard)
    mask_pivot = shots == config.target_pivot_shot
    energy_mhd_MJ_p95 = ds_power_balance["energy_mhd_MJ_p95"].values
    power_additional_MW_p95 = ds_power_balance["power_additional_MW"].quantile(0.95, dim=TIME_DIM, skipna=True).values
    planes = (
        (shots, hazard, "shot", "hazard"),
        (power_additional_MW_p95, energy_mhd_MJ_p95, "power_additional_MW (p95)", "energy_mhd_MJ (hazard p95)"),
    )
    position_by_shot = {shot: position for position, shot in enumerate(shots.tolist())}

    fig, axes = plt.subplots(len(planes), len(shot_counts), figsize=(3.8 * len(shot_counts), 3.4 * len(planes)), squeeze=False)
    fig.patch.set_facecolor(BACKGROUND_COLOR)
    for col, num_target_shots in enumerate(shot_counts):
        target_split = TargetSplit(num_target_shots, target_shot_order)
        train_shots, _ = target_shot_split(ds_power_balance, target_split)
        picked_idx = np.array([position_by_shot[shot] for shot in train_shots.tolist()], dtype=int)
        pick_rank = np.arange(1, picked_idx.size + 1)
        mask_unpicked = np.ones(shots.size, dtype=bool)
        mask_unpicked[picked_idx] = False
        for row, (x_values, y_values, x_label, y_label) in enumerate(planes):
            ax = axes[row, col]
            style_axis(ax)
            for role, (marker, size, color) in UNPICKED_ROLE_STYLES.items():
                mask_role = mask_unpicked & (roles == role)
                if mask_role.any():
                    ax.scatter(x_values[mask_role], y_values[mask_role], c=color, marker=marker, s=size, linewidths=0.8, label=role)
            ax.scatter(x_values[mask_pivot], y_values[mask_pivot], facecolors="none", edgecolors="white", s=120, label="pivot")
            ax.scatter(
                x_values[picked_idx],
                y_values[picked_idx],
                c=pick_rank,
                cmap=PICK_RANK_CMAP,
                vmin=1,
                vmax=max(picked_idx.size, 2),
                marker="s",
                s=30,
                edgecolors="white",
                linewidths=0.4,
                label="picked",
            )
            if picked_idx.size <= MAX_NUMBERED_PICKS:
                for rank, idx in zip(pick_rank, picked_idx, strict=True):
                    ax.annotate(
                        str(rank), (x_values[idx], y_values[idx]), color=TEXT_COLOR, fontsize=8, xytext=(3, 3), textcoords="offset points"
                    )
            ax.set_xlabel(x_label, color=TEXT_COLOR)
            if col == 0:
                ax.set_ylabel(y_label, color=TEXT_COLOR)
        axes[0, col].axhline(hazard[mask_pivot][0], color=TEXT_COLOR, linestyle="--", linewidth=0.8)
        if config.target_test_side != "any":
            axes[0, col].axvline(config.target_pivot_shot, color=TEXT_COLOR, linestyle="--", linewidth=0.8)
        shot_noun = "shot" if num_target_shots == 1 else "shots"
        axes[0, col].set_title(f"{num_target_shots} target {shot_noun}", color=TEXT_COLOR)
    axes[0, 0].legend(loc="upper left", **LEGEND_STYLE)
    pivot_title = f"pivot {config.target_pivot_shot}, test side {config.target_test_side}"
    fig.suptitle(f"{config.target_device} training shots, {target_shot_order} order, {pivot_title}", color=TEXT_COLOR)
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def _combined_raw_dataset(study_type: str) -> xr.Dataset:
    """Concatenate every device (sources + target) into one dataset with a per-shot
    ds_source coordinate, the hazard/p95 metrics come with get_ds.

    Only the variables off the radial grid are kept: the plots read 0D signals alone,
    and NaN-padding every device's profiles to the longest device's time axis would take tens of GB.
    """
    datasets = []
    for device in _all_devices():
        ds = get_ds(device, study_type=study_type)
        ds = ds.drop_vars([name for name in ds.data_vars if RADIAL_DIM in ds[name].dims])
        ds = ds.assign_coords(ds_source=device)
        datasets.append(ds)

    if not datasets:
        raise ValueError("No dataset paths provided in config, cannot build domain-overlap dataset.")

    if len(datasets) == 1:
        return datasets[0]
    return concat_with_nan_padding(datasets, concat_dim=EPISODE_DIM)


class DataVisualizationBase:
    """Device-agnostic visualizations of the datasets used in training and testing.

    Adapts to an arbitrary number of source datasets and a single distinct target
    dataset, both read from `config.dataset_paths` / `config.target_device`.
    Subclasses set STUDY_TYPE and VAR_GROUPS (variable pairs to plot per feature set and stat stage),
    and FEATURE_SPACE, the model family whose features the plots show.
    """

    STUDY_TYPE: ClassVar[str]
    # Variable pairs of each domain overlap figure, keyed by the (feature_set, stat_stage) of normalize_domain
    VAR_GROUPS: ClassVar[dict[tuple[str, str], list[list[str]]]]
    # Model family whose features normalize_domain builds
    FEATURE_SPACE: ClassVar[str] = "power_balance"

    @classmethod
    def hazard_extrapolation(cls, figure_dir: Path | str):
        """Plot where each dataset lands in hazard (ip_MA-energy_mhd_MJ) space.

        Generates:
        1. One plot per source device (train/val).
        2. One plot with all source devices combined (train/val), if >1 source.
        3. One plot putting the target device (test split) in context of all source
           devices (train split), if a target dataset is available.
        """
        save_dir = Path(figure_dir) / "data_visualization" / "hazard_extrapolation"
        colors = device_colors()
        sources = source_devices(config.dataset_paths, config.target_device)
        target = config.target_device

        # 1. Each source device on its own.
        for source in sources:
            fig_path = save_dir / f"{source}_hazard_extrapolation.png"
            if fig_path.exists():
                continue
            train_parts, val_ds = get_train_val_datasets(training_data=_td([source]), study_type=cls.STUDY_TYPE)
            hazard_extrapolation_plot(
                save_path=fig_path,
                ds_list=[*train_parts, val_ds],
                ds_type_list=[*["train"] * len(train_parts), "val"],
                source_colors=colors,
            )

        # 2. All source devices combined.
        if len(sources) > 1:
            fig_path = save_dir / f"{'_'.join(sources)}_hazard_extrapolation.png"
            if not fig_path.exists():
                train_parts, val_ds = get_train_val_datasets(training_data=_td(sources), study_type=cls.STUDY_TYPE)
                hazard_extrapolation_plot(
                    save_path=fig_path,
                    ds_list=[*train_parts, val_ds],
                    ds_type_list=[*["train"] * len(train_parts), "val"],
                    source_colors=colors,
                )

        # 3. Target device (test set) in context of all source training data.
        if target and config.dataset_paths.get(target):
            if not sources:
                logger.warning("No source devices available, skipping target-in-context hazard plot.")
                return
            fig_path = save_dir / f"target_{target}_in_context_hazard_extrapolation.png"
            if not fig_path.exists():
                # num_target_shots=0 keeps the target purely in the test split so it reads
                # as one distinct target dataset against the source training data.
                train_parts, test_ds = get_train_test_datasets(
                    training_data=_td(sources),
                    domain_adaptation="addition",
                    target_split=TargetSplit(0),
                    study_type=cls.STUDY_TYPE,
                )
                hazard_extrapolation_plot(
                    save_path=fig_path,
                    ds_list=[*train_parts, test_ds],
                    ds_type_list=[*["train"] * len(train_parts), "test"],
                    source_colors=colors,
                )

    @classmethod
    def target_shot_orders(cls, figure_dir: Path | str):
        """Plot which target shots each configured order trains on (target_shot_order_figure), one figure per order.

        The columns are the positive num_target_shots options.
        get_ds has already removed the dropped shots, so the figures hold none.
        """
        target = config.target_device
        shot_counts = sorted(n for n in config.num_target_shots_options if n > 0)
        if not target or not shot_counts:
            return
        save_dir = Path(figure_dir) / "data_visualization" / "target_shot_orders"
        fig_paths = {order: save_dir / f"{target}_order_{order}.png" for order in config.target_shot_orders}
        if all(fig_path.exists() for fig_path in fig_paths.values()):
            return

        # The split is decided on the power balance view in every study (see orchestration/target_shots.py)
        ds_power_balance = get_ds(target, "power_balance_transfer")
        for order, fig_path in fig_paths.items():
            if not fig_path.exists():
                target_shot_order_figure(ds_power_balance, shot_counts, order, fig_path)

    @classmethod
    def domain_overlap(cls, figure_dir: Path | str):
        """Show how the input parameter space of every device overlaps, per normalization."""
        save_dir = Path(figure_dir) / "data_visualization" / "domain_overlap"
        colors = device_colors()

        # Each study plots exactly the feature sets and stat stages its VAR_GROUPS declares
        figure_paths = {}
        for feature_set, stat_stage in cls.VAR_GROUPS:
            figure_name = feature_set if stat_stage == "none" else f"{feature_set}_{stat_stage}"
            figure_paths[(feature_set, stat_stage)] = save_dir / f"domain_overlap_{figure_name}.png"
        if all(fig_path.exists() for fig_path in figure_paths.values()):
            return

        combined = _combined_raw_dataset(cls.STUDY_TYPE)

        for (feature_set, stat_stage), fig_path in figure_paths.items():
            if fig_path.exists():
                continue
            method = feature_set if stat_stage == "none" else f"{feature_set}, {stat_stage}"
            try:
                ds_combined = combined.copy(deep=True)
                ds_norm = normalize_domain(ds_combined, feature_set, stat_stage, cls.FEATURE_SPACE)
                domain_plot(
                    ds=ds_norm,
                    var_groups=cls.VAR_GROUPS[(feature_set, stat_stage)],
                    title=f"Domain overlap ({method})",
                    save_path=fig_path,
                    source_colors=colors,
                )
            except Exception:
                logger.exception(f"Skipping domain overlap plot for '{method}' normalization")
