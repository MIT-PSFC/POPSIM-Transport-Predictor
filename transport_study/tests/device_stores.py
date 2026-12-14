"""Device stores of PTPS_DATASET_PATHS and the ratio figures of the slow tests that compare a conversion with them"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

from transport_study.config import env_dataset_paths
from transport_study.plot_style import (
    BACKGROUND_COLOR,
    LABEL_FONTSIZE,
    LEGEND_FONTSIZE,
    LEGEND_STYLE,
    TEXT_COLOR,
    style_axis,
)
from transport_study.signals import convert_to_working_units, store_signals_for

DEVICE_PATHS = env_dataset_paths()
# Dark-surface blue and orange, the first two categorical hues
SERIES_COLORS = ("#338ced", "#e76624")
HISTOGRAM_BINS = 80


def load_device_store(device: str, study_signals: list[str]) -> xr.Dataset:
    """Load the given study signals of one device store in working units"""
    store_signals = store_signals_for(study_signals)
    with xr.open_dataset(DEVICE_PATHS[device]) as ds_store:
        ds_selected = ds_store[store_signals].load()
    return convert_to_working_units(ds_selected)


def ratio_histogram(ax, ratios_by_label: dict[str, np.ndarray], xlabel: str, log_ratio: bool) -> None:
    """Draw the histogram of one or two ratios on a dark axis, the median of each in its legend entry"""
    style_axis(ax)
    colors = SERIES_COLORS[: len(ratios_by_label)]
    for color, (label, ratio) in zip(colors, ratios_by_label.items(), strict=True):
        mask_finite = np.isfinite(ratio)
        ratio_finite = ratio[mask_finite & (ratio > 0)]
        values = np.log10(ratio_finite) if log_ratio else ratio_finite
        low, high = np.percentile(values, [0.5, 99.5])
        bins = np.linspace(low, high, HISTOGRAM_BINS)
        median = np.median(ratio_finite)
        ax.hist(values, bins=bins, histtype="step", linewidth=2, color=color, label=f"{label}, median {median:.3g}")
    ax.set_xlabel(f"log10 {xlabel}" if log_ratio else xlabel, color=TEXT_COLOR, fontsize=LABEL_FONTSIZE)
    ax.set_ylabel("Timeslices", color=TEXT_COLOR, fontsize=LABEL_FONTSIZE)
    ax.legend(fontsize=LEGEND_FONTSIZE, **LEGEND_STYLE)


def save_device_figure(fig, output_dir: Path, request: pytest.FixtureRequest, device: str, title: str) -> None:
    """Write the figure of one device as <output_dir>/<class of the test>/<method of the test>/<device>.png"""
    figure_dir = output_dir / request.cls.__name__ / request.node.originalname
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(BACKGROUND_COLOR)
    fig.suptitle(f"{device}: {title}", color=TEXT_COLOR, fontsize=LABEL_FONTSIZE + 2)
    fig.tight_layout()
    fig.savefig(figure_dir / f"{device}.png", dpi=120)
    plt.close(fig)
