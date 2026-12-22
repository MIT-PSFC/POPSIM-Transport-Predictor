"""Which cases share a figure, how a figure is laid out and kept, and how far apart the colors drawn in one figure are"""

import os
import shutil
from dataclasses import replace
from itertools import combinations, pairwise
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from matplotlib.colors import to_rgb

from transport_study.modules.power_balance import models as power_balance_models
from transport_study.modules.profile_predictor import models as profile_models
from transport_study.modules.transport_predictor import models as transport_models
from transport_study.modules.trb_utils import SEGMENT_LENGTH_TRAIN
from transport_study.orchestration import comparison_figures as comparison_figures_module
from transport_study.orchestration.comparison_figures import (
    DA_COLORS,
    DEDICATED_P_RAD_COLORS,
    FREEZE_COLORS,
    HORIZON_COLORS,
    MODEL_COLORS,
    MODEL_SIZE_COLORS,
    MULTIOBJECTIVE_COLORS,
    NORM_COLORS,
    ORDER_COLORS,
    STAT_COLORS,
    TD_COLORS,
    comparison_figures,
    lead_time_figures,
)
from transport_study.orchestration.lead_time import LEAD_BIN_DIM
from transport_study.orchestration.shot_subsets import SUBSET_NAMES
from transport_study.orchestration.stages import STAGE_AGG_NAMES
from transport_study.orchestration.target_shots import EVERY_ORDER_COORD
from transport_study.plot_style import FIGURE_THEMES, ThemedColor, figure_theme
from transport_study.power_balance_transfer.plotting import (
    COMPARISON_FAMILIES,
    LAYOUT,
    SUBSET_LAYOUT,
)
from transport_study.power_balance_transfer.study_metrics import LEAD_TIME_BIN_EDGES_MS
from transport_study.profile_transfer.plotting import GEOM_COLORS

OUTPUT_DIR = Path(__file__).parents[1] / "test_outputs" / "orchestration" / "test_comparison_figures"

# The colors one figure may draw together
PALETTES = {
    "domain_adaptation": DA_COLORS,
    "data_normalization": NORM_COLORS,
    "stat_normalization": STAT_COLORS,
    "target_shot_order": ORDER_COLORS,
    # Two sets of one color are never drawn together
    "training_data": {color: color for color in TD_COLORS.values()},
    "freeze": FREEZE_COLORS,
    "multiobjective": MULTIOBJECTIVE_COLORS,
    "dedicated_p_rad": DEDICATED_P_RAD_COLORS,
    "horizon_method": HORIZON_COLORS,
    "model_size": MODEL_SIZE_COLORS,
    "geometry_builder": GEOM_COLORS,
    "power_balance_models": {model_type: MODEL_COLORS[model_type] for model_type in power_balance_models.MODEL_TYPES},
    "profile_models": {model_type: MODEL_COLORS[model_type] for model_type in profile_models.MODEL_TYPES},
    "transport_models": {model_type: MODEL_COLORS[model_type] for model_type in transport_models.MODEL_TYPES},
}
# Linear RGB as a dichromat sees it, at severity 1 (Machado et al. 2009, table 1)
COLOR_VISION_MATRICES = {
    "normal": np.eye(3),
    "protanopia": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
    "deuteranopia": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
}
# Smallest distance [OKLab x 100] of two colors drawn together
MIN_COLOR_DISTANCES = {"normal": 15.0, "protanopia": 10.0, "deuteranopia": 10.0}

# Length [ms] of the training segment of every case of CASE_ROWS
TRAINING_SEGMENT_MS = 200.0

# model type, training data, domain adaptation, target shots
CASE_ROWS = (
    ("dd-mlp", "cmod", "none", 0),
    ("sciml-taue-nn", "cmod", "none", 0),
    ("dd-mlp", "cmod", "weighted", 10),
    ("sciml-taue-nn", "cmod", "weighted", 10),
    ("dd-mlp", "cmod", "weighted", 100),
    ("dd-mlp", "exnihilo", "none", 10),
)


def _collected_lead_time_metrics() -> xr.Dataset:
    """Collected lead-time item of CASE_ROWS: a score that grows with the lead time, below persistence up to the training segment"""
    n_cases, n_stages = len(CASE_ROWS), len(STAGE_AGG_NAMES)
    bin_lows = np.array(LEAD_TIME_BIN_EDGES_MS[:-1], dtype=float)
    bin_highs = np.array(LEAD_TIME_BIN_EDGES_MS[1:], dtype=float)
    lead_ms = 0.5 * (bin_lows + bin_highs)
    case_scale = 1.0 + 0.3 * np.arange(n_cases)[:, None, None]
    stage_scale = 1.0 + 0.1 * np.arange(n_stages)[None, :, None]
    persistence = 0.02 * lead_ms[None, None, :] * stage_scale * np.ones((n_cases, 1, 1))
    score = persistence * case_scale * (lead_ms[None, None, :] / TRAINING_SEGMENT_MS) ** 0.5
    dims = ("case_idx", "stage", LEAD_BIN_DIM)
    ds = xr.Dataset(
        {
            "score_mean": (dims, score),
            "score_mean_seed_std": (dims, 0.1 * score),
            "diverged_mean": (dims, np.full(score.shape, 0.02)),
            "diverged_mean_seed_std": (dims, np.full(score.shape, 0.01)),
            "persistence_mean": (dims, persistence),
            "lead_ms_mean": (dims, np.broadcast_to(lead_ms, score.shape)),
        },
        coords={"case_idx": np.arange(n_cases), "stage": list(STAGE_AGG_NAMES), LEAD_BIN_DIM: list(LEAD_TIME_BIN_EDGES_MS[:-1])},
    )
    case_coords = {
        "model_type": [row[0] for row in CASE_ROWS],
        "training_data": [row[1] for row in CASE_ROWS],
        "domain_adaptation": [row[2] for row in CASE_ROWS],
        "num_target_shots": [row[3] for row in CASE_ROWS],
        "data_normalization": ["dimensionless-fgw"] * n_cases,
        "stat_normalization": ["none"] * n_cases,
        "freeze_submodules": [False] * n_cases,
        "multiobjective": [False] * n_cases,
        "dedicated_p_rad": [True] * n_cases,
        "horizon_method": ["data"] * n_cases,
        "start_noise_width": [0.1] * n_cases,
        "gtf_alpha_blend": [1.0] * n_cases,
        "gtf_alpha_coin": [0.0] * n_cases,
        "target_shot_order": ["ascending"] * n_cases,
        "model_size": ["default"] * n_cases,
    }
    return ds.assign_coords({name: ("case_idx", values) for name, values in case_coords.items()})


# Shot ladder of the DIII-D studies, whose training pool holds 137 shots
SHOT_LADDER = (0, 1, 2, 3, 10, 20, 30, 70, 137)
FAMILIES = {family.name: family for family in COMPARISON_FAMILIES}
# Every case field of the layout that the collected cases below hold fixed
FIXED_CASE_FIELDS = {
    "model_type": "dd-mlp",
    "training_data": "cmod_mast_tcv",
    "data_normalization": "dimensionless-fgw",
    "stat_normalization": "none",
    "domain_adaptation": "weighted",
    "freeze_submodules": False,
    "multiobjective": False,
    "dedicated_p_rad": True,
    "horizon_method": "gtf",
    "start_noise_width": 0.1,
    "gtf_alpha_blend": 0.25,
    "gtf_alpha_coin": 0.25,
    "target_shot_order": "ascending",
    "model_size": "default",
}


def _collected_cases(cases: list[dict]) -> xr.Dataset:
    """Collected results of the cases, each the fields it changes of FIXED_CASE_FIELDS, with an error of case_idx + 1 in every panel"""
    n_cases = len(cases)
    ds = xr.Dataset(coords={"case_idx": np.arange(n_cases)})
    for name, fixed_value in {**FIXED_CASE_FIELDS, "num_target_shots": 0}.items():
        ds = ds.assign_coords({name: ("case_idx", np.array([case.get(name, fixed_value) for case in cases]))})
    mask_every_order = np.isin(ds["num_target_shots"].values, (SHOT_LADDER[0], SHOT_LADDER[-1]))
    ds = ds.assign_coords({EVERY_ORDER_COORD: ("case_idx", mask_every_order)})
    for metric in LAYOUT.row_labels:
        for domain in LAYOUT.col_labels:
            ds[f"{metric}_{domain}_mean"] = ("case_idx", np.arange(n_cases) + 1.0)
            ds[f"{metric}_{domain}_mean_seed_std"] = ("case_idx", np.full(n_cases, 0.1))
    return ds


@pytest.fixture
def drawn_figures(monkeypatch):
    """Return a function that draws a family and gives its figures by file name, laid out but not written"""
    figures = {}
    monkeypatch.setattr(comparison_figures_module, "_save_figure", lambda fig, save_path: figures.update({save_path.name: fig}))

    def draw(ds, layout, family_name: str) -> dict:
        figures.clear()
        with figure_theme("dark"):
            comparison_figures(ds, layout, FAMILIES[family_name], Path("unused"), inputs_changed_at=0.0)
        return dict(figures)

    yield draw
    plt.close("all")


def _drawn_points(ax) -> dict[str, tuple[list, list]]:
    """Return the x and y values of every labeled line of a panel, by its label"""
    points = {}
    for container in ax.containers:
        line = container.lines[0]
        points[container.get_label()] = (line.get_xdata().tolist(), line.get_ydata().tolist())
    return points


def test_source_scored_cases_not_drawn_beside_target_scored(drawn_figures):
    """The no-adaptation case of a source set is left out of the adapted ladders, and a figure of such cases alone says so"""
    cases = [{"domain_adaptation": "none"}, {"num_target_shots": 1}, {"num_target_shots": 1, "domain_adaptation": "addition"}]
    ds = _collected_cases(cases)

    adaptation_figures = drawn_figures(ds, LAYOUT, "domain_adaptation_comparison")
    (fig,) = adaptation_figures.values()
    assert set(_drawn_points(fig.axes[0])) == {"Weighted", "Addition"}
    assert "source shots" not in fig.get_suptitle()

    model_figures = drawn_figures(ds, LAYOUT, "model_comparison")
    titles = {name: fig.get_suptitle().replace("\n", " ") for name, fig in model_figures.items()}
    source_scored = {name for name, title in titles.items() if title.endswith("(scored on source shots)")}
    assert source_scored == {name for name in titles if "da_none" in name}
    assert len(titles) == 3 and len(source_scored) == 1


def test_orders_share_cases_every_order_trains_alike(drawn_figures):
    """The spanning order starts and ends at the ascending cases of 0 shots and of the whole pool, on its line and in its figures"""
    ascending_cases = [{"num_target_shots": n} for n in SHOT_LADDER]
    spanning_cases = [{"num_target_shots": n, "target_shot_order": "spanning"} for n in SHOT_LADDER[1:-1]]
    ds = _collected_cases([*ascending_cases, *spanning_cases])

    (order_fig,) = drawn_figures(ds, LAYOUT, "target_shot_order_comparison").values()
    points = _drawn_points(order_fig.axes[0])
    assert points["Spanning"][0] == list(SHOT_LADDER) == points["Lowest hazard first"][0]
    # The errors count the cases, 1 the ascending case at 0 shots and 9 the one on the whole pool
    assert points["Spanning"][1] == [1, *range(10, 17), 9]

    model_figures = drawn_figures(ds, LAYOUT, "model_comparison")
    (spanning_name,) = [name for name in model_figures if "order_spanning" in name]
    (shots, _), *_ = _drawn_points(model_figures[spanning_name].axes[0]).values()
    assert shots == list(SHOT_LADDER)


def test_no_figure_of_shared_cases_alone(drawn_figures):
    """An order without a case of a model type gets no figure from the cases every order trains alike"""
    cases = [{}, {"num_target_shots": 1, "target_shot_order": "spanning", "model_type": "dd-transformer"}]
    order_names = drawn_figures(_collected_cases(cases), LAYOUT, "training_dataset_comparison")
    assert sorted(name.split(".")[0] + (".spanning" if "spanning" in name else "") for name in order_names) == [
        "dd-mlp",
        "dd-transformer.spanning",
    ]


def test_diverged_case_marked_at_top_of_panel(drawn_figures):
    ds = _collected_cases([{"num_target_shots": n} for n in (0, 1, 2)])
    ds["err_abs_shot_mean"][1] = 1e6

    (fig,) = drawn_figures(ds, LAYOUT, "model_comparison").values()
    ax_diverged, ax_clean = fig.axes[:2]
    (_, means), *_ = _drawn_points(ax_diverged).values()
    np.testing.assert_array_equal(means, [1.0, np.nan, 3.0])
    marked_shots = [line.get_xdata().tolist() for line in ax_diverged.lines if line.get_marker() == "^" and len(line.get_xdata())]
    assert marked_shots == [[1]]
    assert not [line for line in ax_clean.lines if line.get_marker() == "^"]
    legend_labels = [text.get_text() for text in fig.legends[0].get_texts()]
    assert legend_labels == ["Data-driven MLP", "Above 1000, off the axis"]


def test_only_subsets_with_shots_drawn(drawn_figures):
    ds = _collected_cases([{"num_target_shots": n} for n in (0, 1)])
    subsets_with_shots = ("all", "nbi", "nbi_no_ecrf")
    values = np.full((2, len(SUBSET_NAMES), len(STAGE_AGG_NAMES)), np.nan)
    values[:, [SUBSET_NAMES.index(subset) for subset in subsets_with_shots]] = 0.5
    ds = ds.drop_vars(list(ds.data_vars)).assign_coords(subset=list(SUBSET_NAMES), stage=list(STAGE_AGG_NAMES))
    for metric in SUBSET_LAYOUT.row_labels:
        for suffix in ("mean", "mean_seed_std"):
            ds[f"{metric}_{suffix}"] = (("case_idx", "subset", "stage"), values)

    (fig,) = drawn_figures(ds, SUBSET_LAYOUT, "model_comparison").values()
    column_titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert column_titles == [SUBSET_LAYOUT.col_labels[subset] for subset in subsets_with_shots]


@pytest.mark.parametrize("layout", [LAYOUT, replace(LAYOUT, cell_size=(3.4, 2.9))], ids=["wide", "narrow"])
def test_title_legend_and_tick_labels_fit(drawn_figures, layout):
    """Title and legend stay inside the figure and off the panels, and no two tick labels touch, on the full shot ladder"""
    orders = tuple(ORDER_COLORS)
    cases = [{"num_target_shots": n, "target_shot_order": order} for n in SHOT_LADDER for order in orders]
    # A second value of each field, so the title names all of them
    cases.append(dict.fromkeys(("model_type", "training_data", "data_normalization", "stat_normalization", "domain_adaptation"), "other"))
    figures = drawn_figures(_collected_cases(cases), layout, "target_shot_order_comparison")
    (fig,) = figures.values()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    title_box = fig._suptitle.get_window_extent(renderer)
    legend_box = fig.legends[0].get_window_extent(renderer)
    panel_boxes = [ax.get_tightbbox(renderer) for ax in fig.axes]
    for box in (title_box, legend_box):
        assert box.x0 >= 0 and box.x1 <= fig.bbox.width
        assert box.y0 >= 0 and box.y1 <= fig.bbox.height
    assert title_box.y0 >= max(box.y1 for box in panel_boxes)
    assert legend_box.y1 <= min(box.y0 for box in panel_boxes)

    tick_labels = [label for label in fig.axes[-1].get_xticklabels() if label.get_text()]
    assert tick_labels[0].get_text() == "0" and tick_labels[-1].get_text() == "137"
    tick_boxes = [label.get_window_extent(renderer) for label in tick_labels]
    assert all(left.x1 < right.x0 for left, right in pairwise(tick_boxes))


def test_figure_newer_than_its_inputs_kept(tmp_path):
    """A figure on disk is drawn again only once something it is drawn from is newer"""
    ds = _collected_cases([{"num_target_shots": n} for n in (0, 1)])
    family = FAMILIES["model_comparison"]
    with figure_theme("dark"):
        comparison_figures(ds, LAYOUT, family, tmp_path, inputs_changed_at=0.0)
        (fig_path,) = tmp_path.rglob("*.png")
        drawn_at = 1000.0
        os.utime(fig_path, (drawn_at, drawn_at))
        comparison_figures(ds, LAYOUT, family, tmp_path, inputs_changed_at=drawn_at - 1)
        assert fig_path.stat().st_mtime == drawn_at
        comparison_figures(ds, LAYOUT, family, tmp_path, inputs_changed_at=drawn_at + 1)
        assert fig_path.stat().st_mtime > drawn_at
    assert [path.name for path in fig_path.parent.iterdir()] == [fig_path.name]


def test_figure_without_enough_lines_deleted(tmp_path):
    """A comparison left with one line keeps no figure of an earlier run"""
    cases = [{"num_target_shots": n, "target_shot_order": order} for n in (1, 2) for order in ("ascending", "spanning")]
    family = FAMILIES["target_shot_order_comparison"]
    with figure_theme("dark"):
        comparison_figures(_collected_cases(cases), LAYOUT, family, tmp_path, inputs_changed_at=0.0)
        (fig_path,) = tmp_path.rglob("*.png")
        inputs_changed_at = fig_path.stat().st_mtime + 1
        comparison_figures(_collected_cases(cases[::2]), LAYOUT, family, tmp_path, inputs_changed_at)
    assert not fig_path.exists()


def _base_segment_steps(case_fields: dict) -> int:
    return SEGMENT_LENGTH_TRAIN


def _seen_linear_rgb(color: str, vision: str) -> np.ndarray:
    """Return the linear RGB of a color as seen with one of COLOR_VISION_MATRICES"""
    srgb = np.array(to_rgb(color))
    linear_rgb = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    seen_rgb = COLOR_VISION_MATRICES[vision] @ linear_rgb
    return np.clip(seen_rgb, 0.0, 1.0)


def _oklab(linear_rgb: np.ndarray) -> np.ndarray:
    """Return the OKLab coordinates times 100 (Ottosson 2020)"""
    rgb_to_lms = np.array(
        [[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]]
    )
    lms_to_lab = np.array(
        [
            [0.2104542553, 0.7936177850, -0.0040720468],
            [1.9779984951, -2.4285922050, 0.4505937099],
            [0.0259040371, 0.7827717662, -0.8086757660],
        ]
    )
    lms_cube_root = np.cbrt(rgb_to_lms @ linear_rgb)
    return 100.0 * lms_to_lab @ lms_cube_root


@pytest.mark.parametrize("theme", FIGURE_THEMES)
@pytest.mark.parametrize("palette_name", PALETTES)
def test_colors_of_one_figure_told_apart(palette_name, theme):
    """Any two colors drawn together stay apart in every theme, under normal vision, protanopia, and deuteranopia"""
    palette = PALETTES[palette_name]
    for vision, min_distance in MIN_COLOR_DISTANCES.items():
        lab_colors = {}
        for name, themed_color in palette.items():
            color = getattr(themed_color, theme)
            seen_rgb = _seen_linear_rgb(color, vision)
            lab_colors[name] = _oklab(seen_rgb)
        for name_a, name_b in combinations(lab_colors, 2):
            distance = np.linalg.norm(lab_colors[name_a] - lab_colors[name_b])
            assert distance >= min_distance, f"{name_a} and {name_b} are {distance:.1f} apart under {vision}"


@pytest.mark.slow
@pytest.mark.parametrize("theme", FIGURE_THEMES)
def test_palette_swatches(theme):
    """Draw a line per color of every palette, as seen under each color vision, for a look by eye"""
    visions = tuple(COLOR_VISION_MATRICES)
    with figure_theme(theme):
        fig, axes = plt.subplots(len(PALETTES), len(visions), figsize=(11, 1.5 * len(PALETTES)), layout="constrained")
        for row, (palette_name, palette) in enumerate(PALETTES.items()):
            for col, vision in enumerate(visions):
                ax = axes[row, col]
                for position, (name, themed_color) in enumerate(palette.items()):
                    linear_rgb = _seen_linear_rgb(themed_color.active, vision)
                    srgb = np.where(linear_rgb <= 0.0031308, 12.92 * linear_rgb, 1.055 * linear_rgb ** (1 / 2.4) - 0.055)
                    ax.plot([0, 1], [position, position + 1], color=tuple(srgb), marker="o", linewidth=2)
                    # The training sets are keyed by their color
                    if col == 0 and not isinstance(name, ThemedColor):
                        ax.text(1.03, position + 1, str(name), fontsize=6, va="center")
                ax.set_xlim(-0.05, 1.8 if col == 0 else 1.05)
                ax.set_xticks([])
                ax.set_yticks([])
            axes[row, 0].set_ylabel(palette_name, fontsize=6)
        for col, vision in enumerate(visions):
            axes[0, col].set_title(vision)
        fig_path = OUTPUT_DIR / "test_palette_swatches" / f"{theme}.png"
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)


@pytest.mark.slow
def test_lead_time_figure_per_target_shots_and_combination_of_other_fields():
    """Model types of one training set, adaptation, and number of target shots share a figure, named by those"""
    figure_dir = OUTPUT_DIR / "test_lead_time_figure_per_target_shots_and_combination_of_other_fields"
    shutil.rmtree(figure_dir, ignore_errors=True)
    ds_collected = _collected_lead_time_metrics()

    with figure_theme("dark"):
        lead_time_figures(ds_collected, LAYOUT, "Stored energy error [MJ]", _base_segment_steps, figure_dir, inputs_changed_at=0.0)

    figure_names = sorted(path.name for path in figure_dir.glob("*.png"))
    fixed_tokens = "freeze_False.mo_False.prad_True.hz_data.nw_0.1.blend_1.0.coin_0.0.order_ascending.size_default"
    assert figure_names == [
        f"td_cmod.norm_dimensionless-fgw.stat_none.da_none.{fixed_tokens}.targ_0.png",
        f"td_cmod.norm_dimensionless-fgw.stat_none.da_weighted.{fixed_tokens}.targ_10.png",
        f"td_cmod.norm_dimensionless-fgw.stat_none.da_weighted.{fixed_tokens}.targ_100.png",
        f"td_exnihilo.norm_dimensionless-fgw.stat_none.da_none.{fixed_tokens}.targ_10.png",
    ]
