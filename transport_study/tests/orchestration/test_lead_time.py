"""Windows of the lead-time metric, cut from a whole-shot dataloader popsim builds on hand-made shots, and their evaluation.

Every value of a shot encodes its shot and its timeslice, so a window is checked against the shot it was cut from.
The sums of the lead-time bins and the means of the stages are checked against hand counts,
and an untrained model that holds its state is rolled out over the windows of a transport study, where it scores what persistence scores.
"""

import functools
from itertools import product

import numpy as np
import pytest
import xarray as xr
from popsim.ml.dataloading import (
    HISTORY_VALID_VAR,
    DataLoader,
    XarrayPreppedDataset,
    make_dataloaders,
)

from transport_study import EPISODE_DIM, TIME_COORD, TIME_DIM
from transport_study.orchestration.lead_time import (
    LEAD_BIN_DIM,
    WINDOW_START_COORD,
    _cut_windows,
    _lead_bin_positions,
    _scored_timeslice_mask,
    _window_bin_sums,
    binned_lead_time_metrics,
    lead_time_window_sums,
    whole_shot_samples,
    window_starts,
)
from transport_study.orchestration.seed_results import SEED_DIM
from transport_study.tests.datasets.synthetic_store import write_synthetic_store
from transport_study.transport_transfer import study_metrics as transport_metrics
from transport_study.transport_transfer.transport_transfer_study import TransportStudy

RHO = np.linspace(0.0, 1.0, 4)
TIME_STEP_S = 1e-3
WINDOW_STEPS = 16
HISTORY_LENGTH = 6
FRESH_VAR = "fresh_profile"

# Shot number: steps, leading steps without a profile, and the fresh steps
# 101 is the longest shot, so a window near its end reaches past the time axis, and its last step is fresh
# 102 starts 3 steps late, and its last step is fresh, which the forward-filled tail of its sample repeats
# 103 ends on a stale step
# 104 has its fresh steps one window apart (the later one is the first step past the window), then one step less, then more
SHOT_LAYOUTS = {
    101: {"n_steps": 70, "n_lead": 0, "fresh_steps": [0, 4, 9, 11, 20, 27, 33, 41, 44, 52, 58, 63, 69]},
    102: {"n_steps": 45, "n_lead": 3, "fresh_steps": [3, 8, 14, 15, 23, 30, 36, 44]},
    103: {"n_steps": 30, "n_lead": 0, "fresh_steps": [2, 7, 13, 19, 26]},
    104: {"n_steps": 60, "n_lead": 0, "fresh_steps": [0, WINDOW_STEPS, 2 * WINDOW_STEPS - 1, 50]},
}


def _density(shot: int, steps: np.ndarray) -> np.ndarray:
    """Profile of a shot at given steps on (step, rho), every value naming its shot, step, and radius"""
    return 1000.0 * shot + steps[:, None] + 0.1 * RHO[None, :]


def _current(shot: int, steps: np.ndarray) -> np.ndarray:
    return -1000.0 * shot - steps


def _shots_loader(
    shot_layouts: dict[int, dict], segment_length: int | None = None, segment_overlap: int = 0, nan_handling: str = "drop_slice_any"
) -> DataLoader:
    """Dataloader popsim builds on hand-made shots.

    The defaults are those of the whole-shot validation and test loader get_time_dep_dataloaders builds.
    """
    shots = list(shot_layouts)
    n_times = max(layout["n_steps"] for layout in shot_layouts.values())
    shape = (len(shots), n_times)
    times = np.full(shape, np.nan)
    ip_MA = np.full(shape, np.nan)
    fresh = np.full(shape, np.nan)
    n_e = np.full((*shape, len(RHO)), np.nan)
    for shot_idx, (shot, layout) in enumerate(shot_layouts.items()):
        steps = np.arange(layout["n_steps"])
        times[shot_idx, steps] = TIME_STEP_S * steps
        ip_MA[shot_idx, steps] = _current(shot, steps)
        fresh[shot_idx, steps] = 0.0
        fresh[shot_idx, layout["fresh_steps"]] = 1.0
        profile_steps = steps[layout["n_lead"] :]
        n_e[shot_idx, profile_steps] = _density(shot, profile_steps)
    ds = xr.Dataset(
        {
            "ip_MA": ((EPISODE_DIM, TIME_DIM), ip_MA),
            FRESH_VAR: ((EPISODE_DIM, TIME_DIM), fresh),
            "n_e": ((EPISODE_DIM, TIME_DIM, "rho"), n_e),
        },
        coords={EPISODE_DIM: shots, TIME_DIM: np.arange(n_times), "rho": RHO, TIME_COORD: ((EPISODE_DIM, TIME_DIM), times)},
    )
    (test_dl,) = make_dataloaders(
        datasets=(ds,),
        time_coord=TIME_COORD,
        episode_coord=EPISODE_DIM,
        input_vars=["ip_MA"],
        target_vars=["n_e", FRESH_VAR],
        state_init_vars=["n_e"],
        convert_xr_to_jnp=False,
        batch_size=2,
        segment_length=segment_length,
        segment_overlap=segment_overlap,
        shuffle=False,
        nan_handling=nan_handling,
        drop_last=False,
        pad_last=True,
        history_vars=["n_e", "ip_MA"],
        history_length=HISTORY_LENGTH,
    )
    return test_dl


def _cut_all_windows(test_dl: DataLoader, min_start_spacing_steps: int) -> xr.Dataset:
    ds_shots = whole_shot_samples(test_dl)
    sample_positions, start_positions = window_starts(ds_shots, test_dl.metadata, FRESH_VAR, WINDOW_STEPS, min_start_spacing_steps)
    return _cut_windows(ds_shots, test_dl.metadata, sample_positions, start_positions, WINDOW_STEPS)


def _window_steps(ds_windows: xr.Dataset, time_dim: str) -> np.ndarray:
    """Step of its shot each timeslice of each window sits at, from its time, on (sample, time)"""
    window_times = ds_windows[TIME_COORD].transpose("sample", time_dim).values
    return np.rint(window_times / TIME_STEP_S).astype(int)


@pytest.fixture(scope="module")
def test_dl() -> DataLoader:
    return _shots_loader(SHOT_LAYOUTS)


@pytest.fixture(scope="module")
def ds_windows(test_dl) -> xr.Dataset:
    return _cut_all_windows(test_dl, min_start_spacing_steps=1)


def test_windows_score_exactly_fresh_pairs_within_window(test_dl, ds_windows):
    """Every window starts on a fresh step, and the scored timeslices are each pair of fresh steps of a shot inside one window, once"""
    time_dim = test_dl.metadata.time_dep_metadata.time_dim
    expected_pairs = []
    for shot, layout in SHOT_LAYOUTS.items():
        step_pairs = product(layout["fresh_steps"], repeat=2)
        expected_pairs += [
            (shot, start_step, target_step) for start_step, target_step in step_pairs if 0 < target_step - start_step < WINDOW_STEPS
        ]

    mask_scored = _scored_timeslice_mask(ds_windows, test_dl.metadata, FRESH_VAR).values
    window_steps = _window_steps(ds_windows, time_dim)
    window_shots = ds_windows[EPISODE_DIM].values
    window_idxs, time_idxs = np.nonzero(mask_scored)
    scored_shots = window_shots[window_idxs].tolist()
    scored_start_steps = window_steps[window_idxs, 0].tolist()
    scored_target_steps = window_steps[window_idxs, time_idxs].tolist()
    scored_pairs = list(zip(scored_shots, scored_start_steps, scored_target_steps, strict=True))
    assert sorted(scored_pairs) == sorted(expected_pairs)

    # A fresh step with no fresh step after it inside its window starts no window
    expected_starts = sorted({(shot, start_step) for shot, start_step, _ in expected_pairs})
    window_start_steps = window_steps[:, 0]
    window_starts_found = list(zip(window_shots.tolist(), window_start_steps.tolist(), strict=True))
    assert sorted(window_starts_found) == expected_starts
    assert (104, 0) not in window_starts_found
    assert (104, WINDOW_STEPS) in window_starts_found


def test_fresh_last_step_scored_once_in_padded_window(test_dl, ds_windows):
    """Padding of a window repeats the fresh last step of its shot, and only the step itself is scored"""
    time_dim = test_dl.metadata.time_dep_metadata.time_dim
    mask_scored = _scored_timeslice_mask(ds_windows, test_dl.metadata, FRESH_VAR).values
    window_fresh = ds_windows[FRESH_VAR].transpose("sample", time_dim).values
    window_shots = ds_windows[EPISODE_DIM].values
    window_start_steps = _window_steps(ds_windows, time_dim)[:, 0]
    # 102 ends inside the time axis (forward-filled tail), 101 at its end (repeated last timeslice)
    for shot in (102, 101):
        last_step = SHOT_LAYOUTS[shot]["n_steps"] - 1
        mask_reaches_end = (window_shots == shot) & (window_start_steps + WINDOW_STEPS > last_step + 1)
        assert mask_reaches_end.sum() >= 2
        for window_idx in np.flatnonzero(mask_reaches_end):
            last_step_idx = last_step - window_start_steps[window_idx]
            assert window_fresh[window_idx, last_step_idx:].sum() == WINDOW_STEPS - last_step_idx
            assert mask_scored[window_idx, last_step_idx:].sum() == 1
            assert mask_scored[window_idx, last_step_idx]


def test_window_restarts_from_measured_start_with_its_history(test_dl, ds_windows):
    """popsim seeds the state of a window from the measured profile of its start and gets the measured steps before it as the history"""
    time_dim = test_dl.metadata.time_dep_metadata.time_dim
    window_shots = ds_windows[EPISODE_DIM].values
    window_steps = _window_steps(ds_windows, time_dim)
    windows_dataset = XarrayPreppedDataset(ds_windows, test_dl.metadata)
    windows_dl = DataLoader(windows_dataset, batch_size=ds_windows.sizes["sample"], shuffle=False)
    (windows_batch,) = list(windows_dl)
    env_input, targets = windows_batch.get_inputs_and_targets()
    state_n_e = np.asarray(env_input.initial_state["n_e"].values)
    history_n_e = np.asarray(env_input.initial_state["n_e_history"].values)
    history_ip = np.asarray(env_input.initial_state["ip_MA_history"].values)
    history_valid = np.asarray(env_input.initial_state[HISTORY_VALID_VAR].values)
    target_n_e = np.asarray(targets["n_e"].transpose("sample", time_dim, "rho").values)
    input_ip = np.asarray(env_input.inputs["ip_MA"].transpose("sample", time_dim).values)

    history_offsets = np.arange(-HISTORY_LENGTH, 0)
    n_mid_shot_histories = 0
    for window_idx, shot in enumerate(window_shots):
        layout = SHOT_LAYOUTS[int(shot)]
        start_step = window_steps[window_idx, 0]
        assert ds_windows[WINDOW_START_COORD].values[window_idx] == start_step - layout["n_lead"]
        start_steps = np.array([start_step])
        start_density = _density(shot, start_steps)[0]
        np.testing.assert_array_equal(state_n_e[window_idx], start_density)

        # The steps of the shot the window holds, the rest is padding
        n_real = min(WINDOW_STEPS, layout["n_steps"] - start_step)
        real_steps = start_step + np.arange(n_real)
        np.testing.assert_array_equal(window_steps[window_idx, :n_real], real_steps)
        real_density = _density(shot, real_steps)
        real_current = _current(shot, real_steps)
        np.testing.assert_array_equal(target_n_e[window_idx, :n_real], real_density)
        np.testing.assert_array_equal(input_ip[window_idx, :n_real], real_current)
        # Padding holds the last step of the shot
        padding_steps = np.full(WINDOW_STEPS - n_real, layout["n_steps"] - 1)
        padding_density = _density(shot, padding_steps)
        np.testing.assert_array_equal(target_n_e[window_idx, n_real:], padding_density)

        # The history is the steps before the start, the first step with a profile repeated where the shot has none
        history_steps_unclipped = start_step + history_offsets
        mask_in_shot = history_steps_unclipped >= layout["n_lead"]
        history_steps = np.maximum(history_steps_unclipped, layout["n_lead"])
        history_density = _density(shot, history_steps)
        history_current = _current(shot, history_steps)
        np.testing.assert_array_equal(history_n_e[window_idx], history_density)
        np.testing.assert_array_equal(history_ip[window_idx], history_current)
        np.testing.assert_array_equal(history_valid[window_idx], mask_in_shot)
        n_mid_shot_histories += int(mask_in_shot.all())
    assert n_mid_shot_histories > 0


def test_window_equals_segment_popsim_cuts_at_same_start(test_dl):
    """A window holds what popsim gives the training segment of the same start and length.

    Every variable, the padded times, and the history are compared.
    """
    segment_stride = 6
    segments_dl = _shots_loader(SHOT_LAYOUTS, WINDOW_STEPS, WINDOW_STEPS - segment_stride, "drop_segment")
    ds_segments = whole_shot_samples(segments_dl)
    ds_shots = whole_shot_samples(test_dl)
    # Segment k of a shot starts k strides after the first step of the shot that holds a profile
    shot_sample_positions = {int(shot): position for position, shot in enumerate(ds_shots[EPISODE_DIM].values)}
    sample_positions = np.array([shot_sample_positions[int(shot)] for shot in ds_segments[EPISODE_DIM].values])
    start_positions = ds_segments["input_batch"].values * segment_stride
    ds_windows = _cut_windows(ds_shots, test_dl.metadata, sample_positions, start_positions, WINDOW_STEPS)

    n_segments = ds_segments.sizes["sample"]
    assert n_segments > 15
    # Segments that reach past the end of a shot inside the time axis, and past the end of the time axis
    segment_times = ds_segments[TIME_COORD].transpose("sample", ...).values
    segment_time_steps = np.diff(segment_times, axis=1)
    mask_padded_segment = (segment_time_steps < 0.5 * TIME_STEP_S).any(axis=1)
    assert mask_padded_segment.sum() >= 4
    window_times = ds_windows[TIME_COORD].transpose("sample", ...).values
    np.testing.assert_array_equal(window_times[:, 1:], segment_times[:, 1:])
    # popsim moves the first time of every sample one time epsilon later, the whole-shot samples included,
    # so the first time of a window is that of the segment, but at the first step of a shot, where it is moved twice
    mask_shot_start = start_positions == 0
    assert mask_shot_start.any() and not mask_shot_start.all()
    np.testing.assert_array_equal(window_times[~mask_shot_start, 0], segment_times[~mask_shot_start, 0])
    shot_start_time_shifts = window_times[mask_shot_start, 0] - segment_times[mask_shot_start, 0]
    time_epsilon = np.finfo(window_times.dtype).eps
    assert (shot_start_time_shifts > 0).all() and (shot_start_time_shifts <= 2 * time_epsilon).all()
    np.testing.assert_array_equal(ds_windows[EPISODE_DIM].values, ds_segments[EPISODE_DIM].values)
    assert set(ds_windows.data_vars) == set(ds_segments.data_vars)
    for name in ds_segments.data_vars:
        da_segments = ds_segments[name].transpose("sample", ...)
        segment_values = da_segments.values
        window_values = ds_windows[name].transpose(*da_segments.dims).values
        np.testing.assert_array_equal(window_values, segment_values, err_msg=name)


def test_starts_keep_minimum_spacing():
    """With every step fresh, a start is kept every min_start_spacing_steps and each window scores every later step it holds"""
    n_steps = 40
    spacing_steps = 5
    shot_layouts = {201: {"n_steps": n_steps, "n_lead": 0, "fresh_steps": list(range(n_steps))}}
    test_dl = _shots_loader(shot_layouts)
    ds_windows = _cut_all_windows(test_dl, min_start_spacing_steps=spacing_steps)
    time_dim = test_dl.metadata.time_dep_metadata.time_dim

    window_start_steps = _window_steps(ds_windows, time_dim)[:, 0]
    expected_start_steps = np.arange(0, n_steps - 1, spacing_steps)
    np.testing.assert_array_equal(window_start_steps, expected_start_steps)
    mask_scored = _scored_timeslice_mask(ds_windows, test_dl.metadata, FRESH_VAR).values
    scored_counts = mask_scored.sum(axis=1)
    expected_scored_counts = np.minimum(WINDOW_STEPS - 1, n_steps - 1 - window_start_steps)
    np.testing.assert_array_equal(scored_counts, expected_scored_counts)


def test_bin_holds_leads_from_low_edge_up_to_high_edge():
    """A timeslice k steps after the start, 1 [ms] each, is in the bin with low edge <= k < high edge, and in none outside the edges"""
    bin_positions = _lead_bin_positions(12, (2, 4, 8, 10))

    assert bin_positions.tolist() == [-1, -1, 0, 0, 1, 1, 1, 1, 2, 2, -1, -1]


def test_window_sums_count_finite_scored_values_of_each_bin():
    """Per window and bin: the sum and the count of the values that are scored and finite"""
    bin_positions = _lead_bin_positions(6, (1, 3, 6))
    assert bin_positions.tolist() == [-1, 0, 0, 1, 1, 1]
    values = np.array(
        [
            [100.0, 1.0, 2.0, 4.0, 8.0, 16.0],
            [100.0, 1.0, np.nan, 4.0, np.nan, 16.0],
        ]
    )
    # The start is never scored, and the second window has an unscored timeslice in each bin
    mask_scored = np.array(
        [
            [False, True, True, True, True, True],
            [False, False, True, True, True, False],
        ]
    )

    sums, counts = _window_bin_sums(values, mask_scored, bin_positions, 2)

    np.testing.assert_array_equal(sums, [[3.0, 28.0], [0.0, 4.0]])
    np.testing.assert_array_equal(counts, [[2.0, 3.0], [0.0, 1.0]])


def test_stage_means_pool_pairs_of_stage_windows_per_seed():
    """Mean of a stage and bin is over every pair of the windows of the stage, per seed, then reduced over the seeds.

    Three windows and two bins. Seed 1 scores twice what seed 0 scores and is the best seed.
    The second window has no pair in the second bin, and no window is in the stage "empty".
    """
    score_sum_seed_0 = np.array([[6.0, 4.0], [2.0, 0.0], [10.0, 8.0]])
    score_count = np.array([[3.0, 2.0], [1.0, 0.0], [2.0, 4.0]])
    seed_dims = ("window", LEAD_BIN_DIM, SEED_DIM)
    window_dims = ("window", LEAD_BIN_DIM)
    per_seed_counts = np.stack([score_count, score_count], axis=-1)
    ds_window_sums = xr.Dataset(
        {
            "score_sum": (seed_dims, np.stack([score_sum_seed_0, 2.0 * score_sum_seed_0], axis=-1)),
            "score_count": (seed_dims, per_seed_counts),
            # Seed 0 diverged on one pair of the first window in the first bin, which leaves it out of its scores
            "diverged_sum": (seed_dims, np.stack([np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]), np.zeros((3, 2))], axis=-1)),
            "diverged_count": (
                seed_dims,
                per_seed_counts + np.stack([np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]), np.zeros((3, 2))], axis=-1),
            ),
            "persistence_sum": (window_dims, 3.0 * score_sum_seed_0),
            "persistence_count": (window_dims, score_count),
            "pair_count": (window_dims, score_count),
            "lead_ms_sum": (window_dims, np.array([[6.0, 10.0], [2.0, 0.0], [3.0, 22.0]])),
        },
        coords={LEAD_BIN_DIM: [1, 3], "lead_bin_high_ms": (LEAD_BIN_DIM, [3, 6]), SEED_DIM: [0, 1]},
    )
    window_stage_masks = {
        "all": np.array([True, True, True]),
        "flattop": np.array([True, True, False]),
        "empty": np.array([False, False, False]),
    }

    metrics_ds = binned_lead_time_metrics(ds_window_sums, window_stage_masks, best_seed=1)

    assert metrics_ds["score_mean"].dims == ("stage", LEAD_BIN_DIM)
    # All: (6 + 2 + 10) / 6 and (4 + 8) / 6 for seed 0. Flattop: (6 + 2) / 4 and 4 / 2
    seed_0_means = np.array([[3.0, 2.0], [2.0, 2.0]])
    stages = ["all", "flattop"]
    np.testing.assert_allclose(metrics_ds["score_mean"].sel(stage=stages), 1.5 * seed_0_means)
    np.testing.assert_allclose(metrics_ds["score_mean_best"].sel(stage=stages), 2.0 * seed_0_means)
    np.testing.assert_allclose(metrics_ds["score_mean_seed_std"].sel(stage=stages), seed_0_means / np.sqrt(2.0))
    np.testing.assert_allclose(metrics_ds["persistence_mean"].sel(stage=stages), 3.0 * seed_0_means)
    np.testing.assert_array_equal(metrics_ds["pair_count"].sel(stage=stages), [[6.0, 6.0], [4.0, 2.0]])
    np.testing.assert_allclose(metrics_ds["lead_ms_mean"].sel(stage=stages), [[11.0 / 6.0, 32.0 / 6.0], [2.0, 5.0]])
    # Seed 0 diverged on 1 of the 7 pairs with a target of the first bin, 1 of 5 in the flattop, and seed 1 on none
    np.testing.assert_allclose(metrics_ds["diverged_mean"].sel(stage=stages, lead_bin=1), [0.5 / 7.0, 0.5 / 5.0])
    np.testing.assert_allclose(metrics_ds["diverged_mean_best"].sel(stage=stages), 0.0)
    # A stage without a window holds NaN means beside a pair count of 0
    assert metrics_ds["score_mean"].sel(stage="empty").isnull().all()
    assert metrics_ds["persistence_mean"].sel(stage="empty").isnull().all()
    np.testing.assert_array_equal(metrics_ds["pair_count"].sel(stage="empty"), 0.0)


@pytest.mark.slow
def test_untrained_model_holding_its_state_scores_persistence(tmp_path, make_synthetic_study):
    """An untrained dd-cnn holds the profiles it restarts from, so every window scores what persistence scores.

    The last layer of the model starts at zero, which makes the change of the profiles zero.
    The profiles of the stores grow in time, so the score of a held profile grows with the lead time.
    The windows are 16 steps and the batch 4 windows, so the last batch of the 3 shots is filled with repeats.
    """
    store_paths = {}
    for device in ("cmod", "mast"):
        store_paths[device] = tmp_path / f"{device}.zarr"
        write_synthetic_store(store_paths[device], internal=False, time_growth=0.5)
    study = make_synthetic_study(TransportStudy, store_paths, "dd-cnn", "none", 20, 10, debug=True)
    (case,) = study.cases
    study.seed_model_dir(case, 0).mkdir(parents=True)
    trainer, test_dl = study.restore_trainer(case, 0, restore_best_checkpoint=False)
    metadata = test_dl.metadata
    case_train_config = study.make_train_config(case)
    loss_config = case_train_config.test_eval_suite_config["loss_config"]
    score_predictions = functools.partial(transport_metrics.lead_time_scores, metadata=metadata, loss_config=loss_config)
    fresh_var = transport_metrics.LEAD_TIME_FRESH_VAR
    window_steps = 16
    lead_bin_edges_ms = (1, 4, 8, 16)

    ds_shots = whole_shot_samples(test_dl)
    sample_positions, start_positions = window_starts(ds_shots, metadata, fresh_var, window_steps, 6)
    ds_window_sums = lead_time_window_sums(
        {0: trainer.eval_model},
        ds_shots,
        metadata,
        sample_positions,
        start_positions,
        transport_metrics.LEAD_TIME_PREDICTION_VARS,
        score_predictions,
        fresh_var,
        window_steps,
        lead_bin_edges_ms,
        windows_per_batch=4,
    )

    n_windows = len(start_positions)
    assert n_windows % 4 != 0
    assert ds_window_sums.sizes == {"window": n_windows, LEAD_BIN_DIM: 3, SEED_DIM: 1}
    model_sums = ds_window_sums["score_sum"].sel({SEED_DIM: 0})
    persistence_sums = ds_window_sums["persistence_sum"]
    # Every window away from the end of its shot has 3, 4, and 8 pairs in the bins, each timeslice of the stores is fresh
    np.testing.assert_array_equal(ds_window_sums["pair_count"].isel(window=0), [3.0, 4.0, 8.0])
    np.testing.assert_array_equal(ds_window_sums["score_count"].sel({SEED_DIM: 0}), ds_window_sums["pair_count"])
    np.testing.assert_array_equal(ds_window_sums["diverged_sum"], 0.0)
    # The score of a held profile grows with the lead time
    first_window_means = persistence_sums.isel(window=0) / ds_window_sums["persistence_count"].isel(window=0)
    assert (np.diff(first_window_means.values) > 0).all()
    np.testing.assert_allclose(model_sums.values, persistence_sums.values, rtol=1e-6)
