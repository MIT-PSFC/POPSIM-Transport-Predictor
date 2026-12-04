"""History buffer of the transport transformer under the study dataloaders.

The buffer of a training segment starts as the measured profiles of the steps before the segment, then its first step,
and the buffer of a whole-shot validation sample as its first step repeated.
"""

from pathlib import Path

import numpy as np

from transport_study import EPISODE_DIM, TIME_COORD
from transport_study.modules.transport_predictor.trb import TransportPredictorTRB
from transport_study.tests.datasets.synthetic_store import write_synthetic_store
from transport_study.tests.modules.history_buffers import (
    measured_shot_series,
    plot_buffer_seed,
    seeded_states,
    steps_before,
)
from transport_study.transport_transfer.transport_transfer_study import TransportStudy

OUTPUT_DIR = Path(__file__).parents[2] / "test_outputs" / "modules" / "transport_predictor" / "test_transformer_history"
SEGMENT_LENGTH = 10
SEGMENT_STRIDE = 5


def _seeded_buffers(env, dl) -> np.ndarray:
    """Profile buffer the env seeds for every sample of a dataloader, on (sample, history_len, 2 n_rho)"""
    states = seeded_states(env, dl)
    buffers = [np.asarray(state.profiles) for state in states]
    return np.stack(buffers)


def test_buffer_starts_as_measured_profiles_before_segment(tmp_path, make_synthetic_study):
    # Stores whose profiles grow in time, so the measured past of a segment differs from its first step repeated
    store_paths = {device: tmp_path / "stores" / f"{device}.zarr" for device in ("cmod", "mast")}
    for store_path in store_paths.values():
        write_synthetic_store(store_path, internal=False, time_growth=0.5)
    study = make_synthetic_study(
        TransportStudy,
        store_paths,
        "transformer",
        "addition",
        segment_length=SEGMENT_LENGTH,
        segment_overlap=SEGMENT_LENGTH - SEGMENT_STRIDE,
    )
    case = next(case for case in study.cases if case.model_type == "transformer" and not case.multiobjective)
    train_config = study.make_train_config(case)
    _, train_dl, val_dl, _ = TransportPredictorTRB.get_dataloaders(train_config.dataloader_config)
    env = TransportPredictorTRB.model_init(train_dl, train_config.model_init_config)
    history_len = env.module.history_len

    buffers_train = _seeded_buffers(env, train_dl)
    sample_shots = train_dl.ds[EPISODE_DIM].values
    sample_starts = train_dl.ds["input_batch"].values * SEGMENT_STRIDE
    # Profiles sit on (sample, time, rho)
    sample_ne = train_dl.ds["n_e_1e20"].values
    sample_te = train_dl.ds["t_e_keV"].values
    sample_profiles = np.concatenate([sample_ne, sample_te], axis=2)
    sample_time = train_dl.ds[TIME_COORD].values
    n_rho = sample_ne.shape[2]

    num_mid_shot_samples = 0
    plotted_start = -1
    for shot in np.unique(sample_shots):
        (shot_sample_idxs,) = np.nonzero(sample_shots == shot)
        profiles = measured_shot_series(sample_profiles, sample_starts, shot_sample_idxs, SEGMENT_LENGTH)
        time_s = measured_shot_series(sample_time, sample_starts, shot_sample_idxs, SEGMENT_LENGTH)
        for sample_idx in shot_sample_idxs:
            start = int(sample_starts[sample_idx])
            # The last buffer row is the current step, the first step of the segment
            buffer_steps = steps_before(start + 1, history_len)
            np.testing.assert_allclose(buffers_train[sample_idx], profiles[buffer_steps], rtol=1e-12)
            if start >= history_len:
                num_mid_shot_samples += 1
                # The measured past differs from the first step of the segment repeated
                ne_axis_buffer = buffers_train[sample_idx][:, 0]
                te_axis_buffer = buffers_train[sample_idx][:, n_rho]
                assert np.ptp(ne_axis_buffer) > 0
                assert np.ptp(te_axis_buffer) > 0
                if start > plotted_start:
                    plotted_start = start
                    traces = [
                        ("n_e on axis [1e20 m^-3]", profiles[:, 0], buffer_steps, ne_axis_buffer),
                        ("T_e on axis [keV]", profiles[:, n_rho], buffer_steps, te_axis_buffer),
                    ]
                    title = "History buffer of the transport transformer at a mid-shot segment start"
                    output_path = OUTPUT_DIR / "test_buffer_starts_as_measured_profiles_before_segment" / "buffer_seed.png"
                    plot_buffer_seed(time_s, start, SEGMENT_LENGTH, traces, title, output_path)
    assert num_mid_shot_samples > 0

    # A validation sample is a whole shot, its buffer is the first step of the shot repeated
    buffers_val = _seeded_buffers(env, val_dl)
    first_ne = val_dl.ds["n_e_1e20"].values[:, :1]
    first_te = val_dl.ds["t_e_keV"].values[:, :1]
    first_steps = np.concatenate([first_ne, first_te], axis=2)
    first_steps_repeated = np.repeat(first_steps, history_len, axis=1)
    np.testing.assert_allclose(buffers_val, first_steps_repeated, rtol=1e-12)
