"""History buffer of the power balance transformer under the study dataloaders.

The buffer of a training segment starts as the measured Wtot of the steps before the segment,
and the buffer of a whole-shot validation sample as its first step repeated.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from transport_study import EPISODE_DIM, TIME_COORD
from transport_study.modules.power_balance.trb import PowerBalanceTRB
from transport_study.plot_style import (
    BACKGROUND_COLOR,
    LABEL_FONTSIZE,
    LEGEND_FONTSIZE,
    LEGEND_STYLE,
    TEXT_COLOR,
    style_axis,
)
from transport_study.tests.datasets.synthetic_store import write_synthetic_store

OUTPUT_DIR = Path(__file__).parents[2] / "test_outputs" / "modules" / "power_balance" / "test_transformer_history"
SEGMENT_LENGTH = 10
SEGMENT_STRIDE = 5


def _sample_histories(env, dl) -> np.ndarray:
    """History buffer the env seeds for every sample of a dataloader, on (sample, history_len)"""
    env_input, _ = dl.dataset.get_inputs_and_targets()
    histories = []
    for sample_idx in range(dl.ds.sizes["sample"]):
        observations = env_input.initial_state.isel(sample=sample_idx)
        inputs = env_input.inputs.isel(sample=sample_idx)
        state = env.create_state(observations, inputs)
        history = np.asarray(state.history)
        histories.append(history)
    return np.stack(histories)


def _plot_buffer_seed(time_s, wtot_MJ, start, history_measured, output_path: Path) -> None:
    """Plot the measured Wtot of a shot around a segment start, with the measured buffer seed and the first step repeated"""
    history_len = history_measured.size
    history_steps = np.arange(start - history_len, start)
    time_ms = 1e3 * time_s
    fig, ax = plt.subplots(figsize=(9, 4.5), facecolor=BACKGROUND_COLOR)
    ax.plot(time_ms, wtot_MJ, color="0.7", linewidth=1.5, label="Measured Wtot of the shot")
    segment_end = min(start + SEGMENT_LENGTH, wtot_MJ.size)
    segment_steps = np.arange(start, segment_end)
    ax.plot(time_ms[segment_steps], wtot_MJ[segment_steps], color="tab:green", linewidth=3, label="Training segment")
    ax.plot(time_ms[history_steps], history_measured, "o", color="tab:orange", markersize=5, label="Buffer seed: measured past")
    first_step_repeated = np.full(history_len, wtot_MJ[start])
    ax.plot(time_ms[history_steps], first_step_repeated, "x", color="tab:red", markersize=5, label="First step of the segment repeated")
    ax.axvline(time_ms[start], color=TEXT_COLOR, linestyle=":", linewidth=1)
    ax.set_xlabel("Time [ms]", fontsize=LABEL_FONTSIZE, color=TEXT_COLOR)
    ax.set_ylabel("Wtot [MJ]", fontsize=LABEL_FONTSIZE, color=TEXT_COLOR)
    ax.set_title("History buffer of the power balance transformer at a mid-shot segment start", color=TEXT_COLOR)
    style_axis(ax)
    ax.legend(fontsize=LEGEND_FONTSIZE, loc="upper left", **LEGEND_STYLE)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def test_buffer_starts_as_measured_wtot_before_segment(tmp_path, make_synthetic_power_balance_study):
    # Stores whose Wtot grows in time, so the measured past of a segment differs from its first step repeated
    store_paths = {device: tmp_path / "stores" / f"{device}.zarr" for device in ("cmod", "mast")}
    for store_path in store_paths.values():
        write_synthetic_store(store_path, internal=False, time_growth=0.5)
    segment_overlap = SEGMENT_LENGTH - SEGMENT_STRIDE
    study = make_synthetic_power_balance_study(store_paths, "transformer", "addition", SEGMENT_LENGTH, segment_overlap)
    case = next(case for case in study.cases if case.model_type == "transformer" and not case.multiobjective)
    train_config = study.make_train_config(case)
    _, train_dl, val_dl, _ = PowerBalanceTRB.get_dataloaders(train_config.dataloader_config)
    env = PowerBalanceTRB.model_init(train_dl, train_config.model_init_config)
    history_len = env.module.history_len

    histories_train = _sample_histories(env, train_dl)
    sample_shots = train_dl.ds[EPISODE_DIM].values
    sample_starts = train_dl.ds["input_batch"].values * SEGMENT_STRIDE
    sample_wtot = train_dl.ds["energy_mhd_MJ"].values
    sample_time = train_dl.ds[TIME_COORD].values

    num_mid_shot_samples = 0
    plotted_start = -1
    for shot in np.unique(sample_shots):
        (shot_sample_idxs,) = np.nonzero(sample_shots == shot)
        # The measured series of the shot, put back together from its overlapping segments, the earliest segment of a step kept
        last_start = sample_starts[shot_sample_idxs].max()
        num_steps = int(last_start) + SEGMENT_LENGTH
        wtot_MJ = np.full(num_steps, np.nan)
        time_s = np.full(num_steps, np.nan)
        for sample_idx in shot_sample_idxs[::-1]:
            start = int(sample_starts[sample_idx])
            wtot_MJ[start : start + SEGMENT_LENGTH] = sample_wtot[sample_idx]
            time_s[start : start + SEGMENT_LENGTH] = sample_time[sample_idx]

        for sample_idx in shot_sample_idxs:
            start = int(sample_starts[sample_idx])
            steps_before_start = np.arange(start - history_len, start)
            # Steps before the shot hold its first step
            history_steps = np.maximum(steps_before_start, 0)
            history_expected = wtot_MJ[history_steps]
            np.testing.assert_allclose(histories_train[sample_idx], history_expected, rtol=1e-12)
            if start >= history_len:
                num_mid_shot_samples += 1
                # The measured past differs from the first step of the segment repeated
                assert np.ptp(histories_train[sample_idx]) > 0
                if start > plotted_start:
                    plotted_start = start
                    output_path = OUTPUT_DIR / "test_buffer_starts_as_measured_wtot_before_segment" / "buffer_seed.png"
                    _plot_buffer_seed(time_s, wtot_MJ, start, histories_train[sample_idx], output_path)
    assert num_mid_shot_samples > 0

    # A validation sample is a whole shot, its buffer is the first step of the shot repeated
    histories_val = _sample_histories(env, val_dl)
    first_steps = val_dl.ds["energy_mhd_MJ"].values[:, :1]
    first_steps_repeated = np.repeat(first_steps, history_len, axis=1)
    np.testing.assert_allclose(histories_val, first_steps_repeated, rtol=1e-12)
