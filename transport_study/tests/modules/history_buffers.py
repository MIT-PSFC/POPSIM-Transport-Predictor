"""Helpers of the tests that compare the history buffer of a transformer with the measured past of each training segment"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from transport_study.plot_style import (
    BACKGROUND_COLOR,
    LABEL_FONTSIZE,
    LEGEND_FONTSIZE,
    LEGEND_STYLE,
    TEXT_COLOR,
    style_axis,
)


def seeded_buffers(env, dl, buffer_names: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Seed the env state of every sample of a dataloader, and return the named state buffers on (sample, buffer rows, ...)"""
    env_input, _ = dl.dataset.get_inputs_and_targets()
    sample_buffers: dict[str, list] = {buffer_name: [] for buffer_name in buffer_names}
    for sample_idx in range(dl.ds.sizes["sample"]):
        observations = env_input.initial_state.isel(sample=sample_idx)
        inputs = env_input.inputs.isel(sample=sample_idx)
        state = env.create_state(observations, inputs)
        for buffer_name in buffer_names:
            buffer = getattr(state, buffer_name)
            sample_buffers[buffer_name].append(np.asarray(buffer))
    return {buffer_name: np.stack(buffers) for buffer_name, buffers in sample_buffers.items()}


def measured_shot_series(
    sample_values: np.ndarray, sample_starts: np.ndarray, shot_sample_idxs: np.ndarray, segment_length: int
) -> np.ndarray:
    """Rebuild the measured series of a shot on (step, ...) from its overlapping segments

    sample_values holds every sample of the dataloader on (sample, time, ...),
    sample_starts the step of the shot each sample starts at.
    A step keeps the value of the earliest segment that holds it.
    """
    last_start = sample_starts[shot_sample_idxs].max()
    num_steps = int(last_start) + segment_length
    series = np.full((num_steps, *sample_values.shape[2:]), np.nan)
    start_order = np.argsort(sample_starts[shot_sample_idxs])
    for sample_idx in shot_sample_idxs[start_order][::-1]:
        start = int(sample_starts[sample_idx])
        series[start : start + segment_length] = sample_values[sample_idx]
    return series


def steps_before(step: int, num_steps: int) -> np.ndarray:
    """Return the num_steps steps of a shot before step, most recent last, the steps before the shot replaced by its first step"""
    steps = np.arange(step - num_steps, step)
    return np.maximum(steps, 0)


def plot_buffer_seed(time_s: np.ndarray, start: int, segment_length: int, traces: list[tuple], title: str, output_path: Path) -> None:
    """Plot the measured traces of a shot around a segment start, with the buffer seed and the first step of the segment repeated

    traces: one (axis label, measured series on the steps of the shot, steps of the buffer rows, values of the buffer rows) per panel
    """
    time_ms = 1e3 * time_s
    segment_end = min(start + segment_length, time_s.size)
    segment_steps = np.arange(start, segment_end)
    fig, axes = plt.subplots(len(traces), 1, figsize=(9, 4.0 * len(traces)), facecolor=BACKGROUND_COLOR, sharex=True, squeeze=False)
    for ax, (label, series, buffer_steps, buffer_values) in zip(axes[:, 0], traces, strict=True):
        ax.plot(time_ms, series, color="0.7", linewidth=1.5, label="Measured over the shot")
        ax.plot(time_ms[segment_steps], series[segment_steps], color="tab:green", linewidth=3, label="Training segment")
        ax.plot(time_ms[buffer_steps], buffer_values, "o", color="tab:orange", markersize=5, label="Buffer seed: measured steps")
        first_step_repeated = np.full(buffer_steps.size, series[start])
        ax.plot(time_ms[buffer_steps], first_step_repeated, "x", color="tab:red", markersize=5, label="First step of the segment repeated")
        ax.axvline(time_ms[start], color=TEXT_COLOR, linestyle=":", linewidth=1)
        ax.set_ylabel(label, fontsize=LABEL_FONTSIZE, color=TEXT_COLOR)
        style_axis(ax)
    axes[0, 0].set_title(title, color=TEXT_COLOR)
    axes[0, 0].legend(fontsize=LEGEND_FONTSIZE, loc="upper left", **LEGEND_STYLE)
    axes[-1, 0].set_xlabel("Time [ms]", fontsize=LABEL_FONTSIZE, color=TEXT_COLOR)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
