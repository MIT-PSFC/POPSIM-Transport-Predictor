"""Starts of the training segments under the horizon methods, on a hand-made training part.

Two shots of one device, each stored energy a ramp, so a value names its shot and its time step.
The segments are 20 steps long at a stride of 10, and every sample carries the stored energy of the 200 steps before it.
A predicted stored energy is the measured one plus PREDICTION_OFFSET, so a mixed start shows the share of each.
"""

import equinox as eqx
import numpy as np
import pytest
import xarray as xr
from popsim.ml.dataloading import HISTORY_VALID_VAR

import transport_study.modules.segment_starts as segment_starts_module
from transport_study import EPISODE_DIM, TIME_COORD, TIME_DIM
from transport_study.modules.segment_starts import (
    RestartedBatch,
    SegmentStarts,
    ShotStepIndex,
    advancing_step_mask,
    sample_shot_steps,
    timebase_steps,
)
from transport_study.modules.trb_utils import (
    MAX_PADDING_FRACTION_TRAIN,
    CaseTrainDataLoader,
    prepared_for_dataloader,
    segmented_train_dataloader,
    time_dep_train_loader_kwargs,
)

STATE_VAR = "energy_mhd_MJ"
HISTORY_VAR = "energy_mhd_MJ_history"
DATALOADER_CONFIG = {
    "target_vars": [STATE_VAR],
    "state_vars": [STATE_VAR, "ds_source_idx"],
    "history_vars": [STATE_VAR],
    "batch_size": 4,
    "segment_length_train": 20,
    "segment_overlap_train": 10,
    "max_padding_fraction_train": MAX_PADDING_FRACTION_TRAIN,
}
INPUT_VARS = ["ip_MA", "ds_source_idx"]
SHOT_LENGTHS = (50, 35)
# First time [s] of each shot, the second starts before 0
SHOT_START_TIMES = (0.1, -0.02)
SHUFFLE_SEED = 3
PREDICTION_OFFSET = 10.0
# Output variable of the stand-in rollout
PREDICTION_VAR = "energy_pred"


def _train_dataloader():
    """Segmented training loader over the two ramp shots"""
    n_shots, n_times = len(SHOT_LENGTHS), max(SHOT_LENGTHS)
    times = np.full((n_shots, n_times), np.nan)
    energy = np.full((n_shots, n_times), np.nan)
    ip_MA = np.full((n_shots, n_times), np.nan)
    for shot_row, (length, start_time) in enumerate(zip(SHOT_LENGTHS, SHOT_START_TIMES, strict=True)):
        times[shot_row, :length] = start_time + 1e-3 * np.arange(length)
        # 1 [MJ] per shot row and 1 [kJ] per step
        energy[shot_row, :length] = 1.0 + shot_row + 1e-3 * np.arange(length)
        ip_MA[shot_row, :length] = 1.0
    part = xr.Dataset(
        {
            STATE_VAR: ((EPISODE_DIM, TIME_DIM), energy),
            "ip_MA": ((EPISODE_DIM, TIME_DIM), ip_MA),
            "ds_source_idx": (EPISODE_DIM, np.zeros(n_shots)),
        },
        coords={
            EPISODE_DIM: 100 + np.arange(n_shots),
            TIME_DIM: np.arange(n_times),
            TIME_COORD: ((EPISODE_DIM, TIME_DIM), times),
        },
    )
    part_prepared = prepared_for_dataloader(part)
    loader_kwargs = time_dep_train_loader_kwargs(DATALOADER_CONFIG, INPUT_VARS)
    return segmented_train_dataloader([part_prepared], loader_kwargs)


def _settings(method: str, **overrides) -> dict:
    settings = {
        "method": method,
        "state_var": STATE_VAR,
        "prediction_var": PREDICTION_VAR,
        "noise_width": 0.1,
        "alpha_final": 0.5,
        "start_mix": "blend",
        "alpha_coin": 0.0,
        "ramp_epochs": 4,
        "carry_keep_epochs": 2,
    }
    return {**settings, **overrides}


def _starts_with_offset_predictions(train_dl, **setting_overrides) -> SegmentStarts:
    """gtf-present starts that carry the measured stored energy plus PREDICTION_OFFSET at every step of the first shot alone"""
    # No rollout runs, the carried predictions are set by hand
    starts = SegmentStarts(_settings("gtf-present", **setting_overrides), SHUFFLE_SEED, train_dl, whole_shot_dls=[None])
    ds_segments = train_dl.ds
    sources, shots, steps = sample_shot_steps(ds_segments, starts._sample_dim, starts._time_dim, starts._time_coord)
    positions, mask_covered = starts._step_index.positions(sources, shots, steps)
    measured = np.asarray(ds_segments[STATE_VAR].transpose("sample", starts._time_dim).data)
    mask_first_shot = (shots == 100)[:, None] & mask_covered & advancing_step_mask(steps)
    starts._carried[positions[mask_first_shot]] = measured[mask_first_shot] + PREDICTION_OFFSET
    return starts


def _epoch_batches(train_dl, starts: SegmentStarts | None, epoch: int) -> list:
    case_dl = CaseTrainDataLoader(train_dl, SHUFFLE_SEED, segment_starts=starts)
    # Without a model, the starts of this file need no rollout
    case_dl.epoch = epoch
    if starts is not None:
        starts._epoch_started = epoch
    return list(case_dl)


def _initial_state_arrays(batch) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Start [sample], history and its validity [sample, history], and targets [sample, time] of a batch"""
    env_input, targets = batch.get_inputs_and_targets()
    initial_state = env_input.initial_state
    start = np.asarray(initial_state[STATE_VAR].data)
    history = np.asarray(initial_state[HISTORY_VAR].transpose("sample", ...).data)
    history_valid = np.asarray(initial_state[HISTORY_VALID_VAR].transpose("sample", ...).data).astype(bool)
    target = np.asarray(targets[STATE_VAR].transpose("sample", ...).data)
    return start, history, history_valid, target


class TestShotStepIndex:
    def test_shots_keyed_by_device_and_number_without_overlap(self):
        """Two devices share a shot number and overlapping times, each step keeps a position of its shot alone"""
        sources = np.array([0, 1])
        shots = np.array([7, 7])
        index = ShotStepIndex(sources, shots, first_steps=np.array([-5, 0]), last_steps=np.array([4, 2]))
        assert index.size == 13
        steps = np.array([[-5, 4, 5], [0, 2, -1]])
        positions, mask_covered = index.positions(sources, shots, steps)
        assert mask_covered.tolist() == [[True, True, False], [True, True, False]]
        assert positions[mask_covered].tolist() == [0, 9, 10, 12]
        # A shot the index does not hold covers nothing
        _, mask_unknown = index.positions(np.array([2]), np.array([7]), np.array([[0]]))
        assert not mask_unknown.any()

    def test_padded_tail_advances_no_step(self):
        """A padded tail stays masked once its float spacings add up to a later timebase step"""
        times = np.array([[0.010, 0.011, 0.012, 0.012 + 1e-12, 0.012 + 2e-12, 0.013, 0.014]])
        steps = timebase_steps(times)
        assert advancing_step_mask(steps).tolist() == [[True, True, True, False, False, False, False]]


class TestNoise:
    def test_one_lognormal_factor_per_segment_on_start_and_history(self):
        """Start and every history row of a segment share one factor, drawn from the seed, the epoch, and the batch.
        The targets stay the measurements, and the same epoch draws the same factors again.
        """
        train_dl = _train_dataloader()
        starts = SegmentStarts(_settings("noise"), SHUFFLE_SEED, train_dl)
        epoch = 2
        batches_measured = _epoch_batches(train_dl, None, epoch)
        batches_noised = _epoch_batches(train_dl, starts, epoch)
        assert len(batches_noised) == len(batches_measured) > 1
        for batch_idx, (batch_measured, batch_noised) in enumerate(zip(batches_measured, batches_noised, strict=True)):
            start_measured, history_measured, _, target_measured = _initial_state_arrays(batch_measured)
            start_noised, history_noised, _, target_noised = _initial_state_arrays(batch_noised)
            rng = np.random.default_rng((SHUFFLE_SEED, epoch, batch_idx))
            factors = np.exp(0.1 * rng.standard_normal(start_measured.size))
            np.testing.assert_allclose(start_noised, start_measured * factors)
            np.testing.assert_allclose(history_noised, history_measured * factors[:, None])
            np.testing.assert_array_equal(target_noised, target_measured)
        start_first = _initial_state_arrays(batches_noised[0])[0]
        start_first_again = _initial_state_arrays(_epoch_batches(train_dl, starts, epoch)[0])[0]
        start_first_next_epoch = _initial_state_arrays(_epoch_batches(train_dl, starts, epoch + 1)[0])[0]
        np.testing.assert_array_equal(start_first_again, start_first)
        assert not np.allclose(start_first_next_epoch, start_first)


class TestGtfMix:
    def test_blend_follows_ramp_and_keeps_measurement_without_prediction(self):
        """alpha is 1, 0.75, and 0.5 in epochs 0, 2, and 6 of a 4-epoch ramp to 0.5.
        A start and its valid history rows of the first shot hold (1 - alpha) of the prediction offset,
        the second shot and every invalid history row keep the measurement.
        """
        train_dl = _train_dataloader()
        starts = _starts_with_offset_predictions(train_dl)
        for epoch, alpha in ((0, 1.0), (2, 0.75), (6, 0.5)):
            assert starts.measured_share(epoch) == pytest.approx(alpha)
            batches_measured = _epoch_batches(train_dl, None, epoch)
            batches_mixed = _epoch_batches(train_dl, starts, epoch)
            n_valid_rows_mixed = 0
            for batch_measured, batch_mixed in zip(batches_measured, batches_mixed, strict=True):
                start_measured, history_measured, history_valid, target_measured = _initial_state_arrays(batch_measured)
                start_mixed, history_mixed, _, target_mixed = _initial_state_arrays(batch_mixed)
                mask_first_shot = batch_measured.ds[EPISODE_DIM].values == 100
                offset_expected = np.where(mask_first_shot, (1.0 - alpha) * PREDICTION_OFFSET, 0.0)
                np.testing.assert_allclose(start_mixed, start_measured + offset_expected)
                history_offset_expected = np.where(history_valid, offset_expected[:, None], 0.0)
                np.testing.assert_allclose(history_mixed, history_measured + history_offset_expected)
                np.testing.assert_array_equal(target_mixed, target_measured)
                n_valid_rows_mixed += int((history_valid & mask_first_shot[:, None]).sum())
            # Segments that start within the first shot carry valid rows, so the history mix is exercised
            assert n_valid_rows_mixed > 0

    def test_sample_takes_measured_or_predicted_start_whole(self):
        """Each segment of the first shot starts from the measurement or from the prediction, its valid history rows with it,
        by the draw keyed on the seed, the epoch, and the batch. At alpha 0 every one starts from the prediction.
        """
        train_dl = _train_dataloader()
        starts = _starts_with_offset_predictions(train_dl, start_mix="sample", alpha_final=0.0)
        for epoch, alpha in ((2, 0.5), (4, 0.0)):
            batches_measured = _epoch_batches(train_dl, None, epoch)
            batches_mixed = _epoch_batches(train_dl, starts, epoch)
            n_measured, n_predicted = 0, 0
            for batch_idx, (batch_measured, batch_mixed) in enumerate(zip(batches_measured, batches_mixed, strict=True)):
                start_measured, history_measured, history_valid, _ = _initial_state_arrays(batch_measured)
                start_mixed, history_mixed, _, _ = _initial_state_arrays(batch_mixed)
                mask_first_shot = batch_measured.ds[EPISODE_DIM].values == 100
                rng = np.random.default_rng((SHUFFLE_SEED, epoch, batch_idx))
                mask_predicted = (rng.random(start_measured.size) >= alpha) & mask_first_shot
                offset_expected = np.where(mask_predicted, PREDICTION_OFFSET, 0.0)
                np.testing.assert_allclose(start_mixed, start_measured + offset_expected)
                history_offset_expected = np.where(history_valid, offset_expected[:, None], 0.0)
                np.testing.assert_allclose(history_mixed, history_measured + history_offset_expected)
                n_predicted += int(mask_predicted.sum())
                n_measured += int((~mask_predicted & mask_first_shot).sum())
            if alpha == 0.0:
                assert n_measured == 0 and n_predicted > 0
            else:
                assert n_measured > 0 and n_predicted > 0

    def test_coin_leaves_segments_on_measurement_and_blends_others(self):
        """A coin of probability 0.5 picks the segments of the first shot that keep the measurement,
        their valid history rows with it.
        The others hold (1 - alpha) of the prediction offset.
        The draw is keyed on the seed, the epoch, and the batch,
        and its probability does not follow the ramp: both kinds are there in epoch 2 at alpha 0.75 and in epoch 6 at alpha 0.5.
        """
        train_dl = _train_dataloader()
        starts = _starts_with_offset_predictions(train_dl, alpha_coin=0.5)
        for epoch, alpha in ((2, 0.75), (6, 0.5)):
            batches_measured = _epoch_batches(train_dl, None, epoch)
            batches_mixed = _epoch_batches(train_dl, starts, epoch)
            n_measured, n_blended = 0, 0
            for batch_idx, (batch_measured, batch_mixed) in enumerate(zip(batches_measured, batches_mixed, strict=True)):
                start_measured, history_measured, history_valid, _ = _initial_state_arrays(batch_measured)
                start_mixed, history_mixed, _, _ = _initial_state_arrays(batch_mixed)
                mask_first_shot = batch_measured.ds[EPISODE_DIM].values == 100
                rng = np.random.default_rng((SHUFFLE_SEED, epoch, batch_idx))
                coin_draws = rng.random(start_measured.size)
                mask_blended = (coin_draws >= 0.5) & mask_first_shot
                mask_measured = ~mask_blended & mask_first_shot
                offset_expected = np.where(mask_blended, (1.0 - alpha) * PREDICTION_OFFSET, 0.0)
                np.testing.assert_allclose(start_mixed, start_measured + offset_expected)
                history_offset_expected = np.where(history_valid, offset_expected[:, None], 0.0)
                np.testing.assert_allclose(history_mixed, history_measured + history_offset_expected)
                n_blended += mask_blended.sum()
                n_measured += mask_measured.sum()
            assert n_measured > 0 and n_blended > 0

    def test_selected_rows_keep_their_rewritten_start(self):
        # popsim retries a step with non-finite samples on batch[row_idx], which must hold the starts of those rows
        train_dl = _train_dataloader()
        starts = _starts_with_offset_predictions(train_dl)
        batch_mixed = _epoch_batches(train_dl, starts, 6)[0]
        assert isinstance(batch_mixed, RestartedBatch)
        start_mixed, history_mixed, _, _ = _initial_state_arrays(batch_mixed)
        row_idx = np.array([2, 0, 0, 1])
        start_selected, history_selected, _, _ = _initial_state_arrays(batch_mixed[row_idx])
        np.testing.assert_array_equal(start_selected, start_mixed[row_idx])
        np.testing.assert_array_equal(history_selected, history_mixed[row_idx])


def _depth_coded_rollout(model, env_input):
    """Stand-in rollout: the stored energy start of each segment plus 100 per step into it"""
    start = np.asarray(env_input.initial_state[STATE_VAR].data)
    n_steps = np.asarray(env_input.time).shape[1]
    predicted = start[:, None] + 100.0 * np.arange(n_steps)[None, :]
    return {PREDICTION_VAR: predicted}


class TestGtfPrevious:
    def test_deepest_prediction_carried_and_resumed_from_file(self, tmp_path, monkeypatch):
        """After a pass every step holds the prediction made deepest into a segment, never a segment start.
        The next pass starts from them, and a resumed run reads the same from carry_dir or raises without the file.

        With 20-step segments at a stride of 10, a step s >= 10 of a shot is at most 10 + s % 10 steps into a segment
        whose start is the measured ramp at step s - 10 - s % 10, and a step below 10 is s steps into the first segment.
        """
        monkeypatch.setattr(segment_starts_module, "_segment_rollout", _depth_coded_rollout)
        train_dl = _train_dataloader()
        settings = _settings("gtf-previous", carry_dir=str(tmp_path))
        starts = SegmentStarts(settings, SHUFFLE_SEED, train_dl)
        case_dl = CaseTrainDataLoader(train_dl, SHUFFLE_SEED, segment_starts=starts)
        model = eqx.nn.Identity()
        case_dl.set_epoch(0, model)
        n_batches = len(list(case_dl))
        assert n_batches > 1

        sources = np.array([0])
        shots = np.array([100])
        shot_times = SHOT_START_TIMES[0] + 1e-3 * np.arange(SHOT_LENGTHS[0])
        shot_steps = timebase_steps(shot_times)
        positions, mask_covered = starts._step_index.positions(sources, shots, shot_steps[None, :])
        assert mask_covered.all()
        recorded = starts._recorded[positions[0]]
        step_idxs = np.arange(SHOT_LENGTHS[0])
        depths_expected = np.where(step_idxs < 10, step_idxs, 10 + step_idxs % 10)
        # The first pass starts every segment from the measured ramp, 1 [MJ] + 1 [kJ] per step
        segment_starts_expected = 1.0 + 1e-3 * (step_idxs - depths_expected)
        recorded_expected = segment_starts_expected + 100.0 * depths_expected
        assert np.isnan(recorded[0])
        np.testing.assert_allclose(recorded[1:], recorded_expected[1:])

        case_dl.set_epoch(1, model)
        np.testing.assert_allclose(starts._carried[positions[0]][1:], recorded_expected[1:])
        assert np.isnan(starts._recorded).all()

        # A run resumed after one epoch reads what that epoch recorded
        starts_resumed = SegmentStarts(settings, SHUFFLE_SEED, train_dl)
        starts_resumed.start_epoch(1, model)
        np.testing.assert_array_equal(starts_resumed._carried, starts._carried)

        # The second pass starts from mixed states, and a run resumed after it reads what it recorded
        carried_first = starts._carried.copy()
        list(case_dl)
        case_dl.set_epoch(2, model)
        assert not np.allclose(starts._carried, carried_first, equal_nan=True)
        starts_resumed = SegmentStarts(settings, SHUFFLE_SEED, train_dl)
        starts_resumed.start_epoch(2, model)
        np.testing.assert_array_equal(starts_resumed._carried, starts._carried)
        starts_unsaved = SegmentStarts(settings, SHUFFLE_SEED, train_dl)
        with pytest.raises(FileNotFoundError, match="resumed at epoch 3"):
            starts_unsaved.start_epoch(3, model)

    def test_step_outputs_recorded_as_second_rollout(self, monkeypatch):
        """gtf-previous-step, handed the outputs of every training step, records what gtf-previous records from its second rollout

        The stand-in rollout does not depend on the model, so both methods see the same outputs.
        Only the loader of gtf-previous-step holds a step_output_recorder.
        """
        monkeypatch.setattr(segment_starts_module, "_segment_rollout", _depth_coded_rollout)
        train_dl = _train_dataloader()
        model = eqx.nn.Identity()
        rollout_starts = SegmentStarts(_settings("gtf-previous"), SHUFFLE_SEED, train_dl)
        rollout_dl = CaseTrainDataLoader(train_dl, SHUFFLE_SEED, segment_starts=rollout_starts)
        assert rollout_dl.step_output_recorder is None
        rollout_dl.set_epoch(0, model)
        list(rollout_dl)

        step_starts = SegmentStarts(_settings("gtf-previous-step"), SHUFFLE_SEED, train_dl)
        step_dl = CaseTrainDataLoader(train_dl, SHUFFLE_SEED, segment_starts=step_starts)
        step_dl.set_epoch(0, model)
        # As popsim train_epoch does: the outputs of the step on a batch, before the next batch is drawn
        for batch in step_dl:
            env_input, _ = batch.get_inputs_and_targets()
            step_outputs = _depth_coded_rollout(model, env_input)
            step_dl.step_output_recorder(batch, step_outputs)

        assert np.isfinite(step_starts._recorded).sum() > 0
        np.testing.assert_array_equal(step_starts._recorded, rollout_starts._recorded)
        np.testing.assert_array_equal(step_starts._recorded_depths, rollout_starts._recorded_depths)
        # The next pass starts from them
        step_dl.set_epoch(1, model)
        np.testing.assert_array_equal(step_starts._carried, rollout_starts._recorded)

    def test_carry_files_pruned_to_newest_epochs(self, tmp_path, monkeypatch):
        monkeypatch.setattr(segment_starts_module, "_segment_rollout", _depth_coded_rollout)
        train_dl = _train_dataloader()
        starts = SegmentStarts(_settings("gtf-previous", carry_dir=str(tmp_path)), SHUFFLE_SEED, train_dl)
        case_dl = CaseTrainDataLoader(train_dl, SHUFFLE_SEED, segment_starts=starts)
        model = eqx.nn.Identity()
        for epoch in range(4):
            case_dl.set_epoch(epoch, model)
            list(case_dl)
        carry_names = [path.name for path in tmp_path.iterdir()]
        assert sorted(carry_names) == ["segment_start_carry_3.npy", "segment_start_carry_4.npy"]
