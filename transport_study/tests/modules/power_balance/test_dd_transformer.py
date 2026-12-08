"""History buffer of the power balance transformer under the study dataloaders.

The buffer of a training segment starts as the measured Wtot of the steps before the segment,
and the buffer of a whole-shot validation sample as its first step repeated.
"""

from pathlib import Path

import numpy as np

from transport_study import EPISODE_DIM, TIME_COORD
from transport_study.modules.power_balance.trb import PowerBalanceTRB
from transport_study.power_balance_transfer.power_balance_study import PowerBalanceStudy
from transport_study.tests.datasets.synthetic_store import write_synthetic_store
from transport_study.tests.modules.history_buffers import (
    measured_shot_series,
    plot_buffer_seed,
    seeded_states,
    steps_before,
)

OUTPUT_DIR = Path(__file__).parents[2] / "test_outputs" / "modules" / "power_balance" / "test_dd_transformer"
SEGMENT_LENGTH = 10
SEGMENT_STRIDE = 5


def _seeded_histories(env, dl) -> np.ndarray:
    """History buffer the env seeds for every sample of a dataloader, on (sample, history_len)"""
    states = seeded_states(env, dl)
    histories = [np.asarray(state.history) for state in states]
    return np.stack(histories)


def test_buffer_starts_as_measured_wtot_before_segment(tmp_path, make_synthetic_study):
    # Stores whose Wtot grows in time, so the measured past of a segment differs from its first step repeated
    store_paths = {device: tmp_path / "stores" / f"{device}.zarr" for device in ("cmod", "mast")}
    for store_path in store_paths.values():
        write_synthetic_store(store_path, internal=False, time_growth=0.5)
    study = make_synthetic_study(
        PowerBalanceStudy,
        store_paths,
        "dd-transformer",
        "addition",
        segment_length=SEGMENT_LENGTH,
        segment_overlap=SEGMENT_LENGTH - SEGMENT_STRIDE,
        data_normalization_methods=("physics",),
    )
    case = next(case for case in study.cases if case.model_type == "dd-transformer" and not case.multiobjective)
    train_config = study.make_train_config(case)
    _, train_dl, val_dl, _ = PowerBalanceTRB.get_dataloaders(train_config.dataloader_config)
    env = PowerBalanceTRB.model_init(train_dl, train_config.model_init_config)
    history_len = env.module.history_len

    histories_train = _seeded_histories(env, train_dl)
    sample_shots = train_dl.ds[EPISODE_DIM].values
    sample_starts = train_dl.ds["input_batch"].values * SEGMENT_STRIDE
    sample_wtot = train_dl.ds["energy_mhd_MJ"].values
    sample_time = train_dl.ds[TIME_COORD].values

    num_mid_shot_samples = 0
    plotted_start = -1
    for shot in np.unique(sample_shots):
        (shot_sample_idxs,) = np.nonzero(sample_shots == shot)
        wtot_MJ = measured_shot_series(sample_wtot, sample_starts, shot_sample_idxs, SEGMENT_LENGTH)
        time_s = measured_shot_series(sample_time, sample_starts, shot_sample_idxs, SEGMENT_LENGTH)
        for sample_idx in shot_sample_idxs:
            start = int(sample_starts[sample_idx])
            # The buffer holds the steps before the current one
            history_steps = steps_before(start, history_len)
            np.testing.assert_allclose(histories_train[sample_idx], wtot_MJ[history_steps], rtol=1e-12)
            if start >= history_len:
                num_mid_shot_samples += 1
                # The measured past differs from the first step of the segment repeated
                assert np.ptp(histories_train[sample_idx]) > 0
                if start > plotted_start:
                    plotted_start = start
                    traces = [("Wtot [MJ]", wtot_MJ, history_steps, histories_train[sample_idx])]
                    title = "History buffer of the power balance transformer at a mid-shot segment start"
                    output_path = OUTPUT_DIR / "test_buffer_starts_as_measured_wtot_before_segment" / "buffer_seed.png"
                    plot_buffer_seed(time_s, start, SEGMENT_LENGTH, traces, title, output_path)
    assert num_mid_shot_samples > 0

    # A validation sample is a whole shot, its buffer is the first step of the shot repeated
    histories_val = _seeded_histories(env, val_dl)
    first_steps = val_dl.ds["energy_mhd_MJ"].values[:, :1]
    first_steps_repeated = np.repeat(first_steps, history_len, axis=1)
    np.testing.assert_allclose(histories_val, first_steps_repeated, rtol=1e-12)
