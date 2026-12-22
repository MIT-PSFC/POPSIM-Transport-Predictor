"""Which cases share a lead-time figure, and how far apart the colors drawn in one figure are"""

import shutil
from itertools import combinations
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
    lead_time_figures,
)
from transport_study.orchestration.lead_time import LEAD_BIN_DIM
from transport_study.orchestration.stages import STAGE_AGG_NAMES
from transport_study.plot_style import FIGURE_THEMES, ThemedColor, figure_theme
from transport_study.power_balance_transfer.plotting import LAYOUT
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
        lead_time_figures(ds_collected, LAYOUT, "Stored energy error [MJ]", _base_segment_steps, figure_dir)

    figure_names = sorted(path.name for path in figure_dir.glob("*.png"))
    fixed_tokens = "freeze_False.mo_False.prad_True.hz_data.nw_0.1.blend_1.0.coin_0.0.order_ascending.size_default"
    assert figure_names == [
        f"td_cmod.norm_dimensionless-fgw.stat_none.da_none.{fixed_tokens}.targ_0.png",
        f"td_cmod.norm_dimensionless-fgw.stat_none.da_weighted.{fixed_tokens}.targ_10.png",
        f"td_cmod.norm_dimensionless-fgw.stat_none.da_weighted.{fixed_tokens}.targ_100.png",
        f"td_exnihilo.norm_dimensionless-fgw.stat_none.da_none.{fixed_tokens}.targ_10.png",
    ]
