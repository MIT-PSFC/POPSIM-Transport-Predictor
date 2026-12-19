"""Starts of the training segments of a time-dependent case, the horizon methods.

A training segment starts from the measured state at its first step, so a model only trains on rollouts that start without an error.
A horizon method changes what a model trains on past that:
- data: the measured start
- long: the measured start of a longer segment, a setting of the dataloader config alone
- noise: the measured state variable times a lognormal factor, drawn per segment and epoch
- gtf-present: sparse generalized teacher forcing with the data as demonstrator.
  At the start of every epoch the live model rolls over every training shot from its first step,
  and a segment starts from a mix of the measurement and the state that rollout predicted for its first step
- gtf-previous: the same mix, the predicted state from the training rollouts of the epoch before.
  Every batch is rolled out a second time by the model of the epoch start, without a gradient,
  and each time step keeps the prediction made deepest into a segment
- gtf-previous-step: gtf-previous without the second rollout.
  The trainer hands over the outputs of every training step, the rollout of the model that step started from,
  so the predictions of an epoch come from the model as it trained through the epoch.
  That rollout runs in training mode, where the second rollout of gtf-previous runs in inference mode

The mix of a gtf method holds a share alpha of the measurement.
alpha is 1 in the first epoch and falls linearly to alpha_final over ramp_epochs epochs.
The blend mix starts every segment from alpha x measured + (1 - alpha) x predicted,
the sample mix from the measurement with probability alpha and from the prediction otherwise.
Under the blend mix a coin can also leave segments on the measurement:
with probability alpha_coin, the same in every epoch, a segment starts from the measurement alone, and the others are blended.
So every epoch past the ramp still trains on exact starts, the state a model is restarted from.
The history of the state variable a sample carries (popsim HISTORY_VAR_SUFFIX) takes the factor or the mix of its segment, row by row.
A start or a history row without a predicted state keeps its measurement.
The targets stay the measurements, and no validation or test loader is touched.
"""

import os
from collections.abc import Iterator
from pathlib import Path

import equinox as eqx
import numpy as np
import xarray as xr
from popsim.ml._types import TrainableModel
from popsim.ml.dataloading import (
    DEFAULT_SAMPLE_DIM,
    HISTORY_VALID_VAR,
    HISTORY_VAR_SUFFIX,
    DataLoader,
    XarrayPreppedDataset,
)
from popsim.ml.envs import ModuleEvalEnvInput
from popsim.ml.eval import eval_model_on_data
from popsim.xarray_utils import (
    DEFAULT_TIME_DIM_NAME,
    pytree_to_xarray,
    run_function_with_dim_removed,
)
from transport_validation_datasets.machine.generic import UNIFORM_TIMEBASE_DT

from transport_study import EPISODE_DIM

BASE_HORIZON_METHOD = "data"
LONG_HORIZON_METHOD = "long"
NOISE_HORIZON_METHOD = "noise"
GTF_PRESENT_HORIZON_METHOD = "gtf-present"
GTF_PREVIOUS_HORIZON_METHOD = "gtf-previous"
GTF_PREVIOUS_STEP_HORIZON_METHOD = "gtf-previous-step"
# The gtf methods that start a pass from the predictions recorded over the pass before
GTF_PREVIOUS_HORIZON_METHODS = (GTF_PREVIOUS_HORIZON_METHOD, GTF_PREVIOUS_STEP_HORIZON_METHOD)
GTF_HORIZON_METHODS = (GTF_PRESENT_HORIZON_METHOD, *GTF_PREVIOUS_HORIZON_METHODS)
# The methods that rewrite the start of a segment
START_HORIZON_METHODS = (NOISE_HORIZON_METHOD, *GTF_HORIZON_METHODS)
HORIZON_METHODS = (BASE_HORIZON_METHOD, LONG_HORIZON_METHOD, *START_HORIZON_METHODS)

# Width of the lognormal factor of the noise method in a study that does not vary it, the standard deviation of its log
BASE_START_NOISE_WIDTH = 0.1

BASE_GTF_START_MIX = "blend"
SAMPLE_GTF_START_MIX = "sample"
GTF_START_MIXES = (BASE_GTF_START_MIX, SAMPLE_GTF_START_MIX)

# Share of the measurement in a start no gtf method mixes
MEASURED_START_ALPHA = 1.0

# Probability that a blend start stays on the measurement alone, in a study that does not vary it
BASE_GTF_ALPHA_COIN = 0.0

# Device index of a sample, with its shot number the key of a shot
SOURCE_VAR = "ds_source_idx"


def timebase_steps(time_s: np.ndarray) -> np.ndarray:
    """Whole steps of the uniform timebase at times [s], robust to the rounding of stored times"""
    time_scaled = np.asarray(time_s, dtype=np.float64) / UNIFORM_TIMEBASE_DT
    if not np.all(np.isfinite(time_scaled)):
        raise ValueError("A sample holds a time that is not finite, the dataloaders pad times with finite values")
    time_rounded = np.rint(time_scaled)
    return time_rounded.astype(np.int64)


def advancing_step_mask(steps: np.ndarray) -> np.ndarray:
    """True where a time step of a sample [sample, time] is a step of its shot, False on the padded tail.

    The dataloaders forward-fill a sample past the end of its shot and advance each padded time by one float spacing,
    so the first padded step stays on the timebase step of the last step of the shot.
    Every step after it is padding too, whatever its time: the spacings of a long float32 tail add up to whole steps.
    """
    mask_advancing = np.ones(steps.shape, dtype=bool)
    mask_advancing[:, 1:] = np.diff(steps, axis=1) > 0
    # Once a sample is padded every later step is padding too
    return np.logical_and.accumulate(mask_advancing, axis=1)


def _sample_first_values(da: xr.DataArray, sample_dim: str) -> np.ndarray:
    """Values of da as a numpy array, the sample dim first"""
    da_sample_first = da.transpose(sample_dim, ...)
    return np.asarray(da_sample_first.data)


class ShotStepIndex:
    """Position of every timebase step of every training shot in one flat array, a shot keyed by its device index and shot number"""

    def __init__(self, sources: np.ndarray, shots: np.ndarray, first_steps: np.ndarray, last_steps: np.ndarray):
        source_list = sources.tolist()
        shot_list = shots.tolist()
        shot_keys = zip(source_list, shot_list, strict=True)
        self._shot_rows = {shot_key: row for row, shot_key in enumerate(shot_keys)}
        self._first_steps = first_steps
        self._step_counts = last_steps - first_steps + 1
        offsets_end = np.cumsum(self._step_counts)
        self._offsets = offsets_end - self._step_counts
        self.size = int(offsets_end[-1])

    def positions(self, sources: np.ndarray, shots: np.ndarray, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Flat positions of the timebase steps [sample, k] of the shot of each sample, and the mask of the steps the index covers.

        A step outside the covered range of its shot, or of a shot the index does not hold, gets position 0 and a False mask.
        """
        sample_source_list = sources.tolist()
        sample_shot_list = shots.tolist()
        sample_keys = zip(sample_source_list, sample_shot_list, strict=True)
        shot_row_list = [self._shot_rows.get(sample_key, -1) for sample_key in sample_keys]
        shot_rows = np.array(shot_row_list, dtype=np.int64)
        mask_shot_held = shot_rows >= 0
        shot_rows_held = np.where(mask_shot_held, shot_rows, 0)
        steps_into_shot = steps - self._first_steps[shot_rows_held][:, None]
        mask_in_range = (steps_into_shot >= 0) & (steps_into_shot < self._step_counts[shot_rows_held][:, None])
        mask_covered = mask_shot_held[:, None] & mask_in_range
        positions = self._offsets[shot_rows_held][:, None] + steps_into_shot
        positions_covered = np.where(mask_covered, positions, 0)
        return positions_covered, mask_covered


def sample_shot_steps(ds_samples: xr.Dataset, sample_dim: str, time_dim: str, time_coord: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Device index and shot number of every sample [sample], and the timebase steps of its times [sample, time]"""
    da_source = ds_samples[SOURCE_VAR].isel({time_dim: 0})
    source_values = np.asarray(da_source.data)
    sources = source_values.astype(np.int64)
    shot_values = np.asarray(ds_samples[EPISODE_DIM].data)
    shots = shot_values.astype(np.int64)
    time_2d = _sample_first_values(ds_samples[time_coord], sample_dim)
    steps = timebase_steps(time_2d)
    return sources, shots, steps


def shot_step_index(ds_samples: xr.Dataset, sample_dim: str, time_dim: str, time_coord: str) -> ShotStepIndex:
    """Build the index over the timebase steps the samples of every shot of ds_samples span"""
    sample_sources, sample_shots, steps = sample_shot_steps(ds_samples, sample_dim, time_dim, time_coord)
    # The steps of the shot alone, the times of a long padded tail drift past its last step
    mask_advancing = advancing_step_mask(steps)
    sample_first_steps = steps[:, 0]
    steps_of_shot = np.where(mask_advancing, steps, sample_first_steps[:, None])
    sample_last_steps = steps_of_shot.max(axis=1)
    sample_keys = np.stack([sample_sources, sample_shots], axis=1)
    shot_keys, sample_shot_rows = np.unique(sample_keys, axis=0, return_inverse=True)
    sample_shot_rows = sample_shot_rows.reshape(-1)
    first_steps = np.full(len(shot_keys), np.iinfo(np.int64).max)
    last_steps = np.full(len(shot_keys), np.iinfo(np.int64).min)
    np.minimum.at(first_steps, sample_shot_rows, sample_first_steps)
    np.maximum.at(last_steps, sample_shot_rows, sample_last_steps)
    return ShotStepIndex(shot_keys[:, 0], shot_keys[:, 1], first_steps, last_steps)


class RestartedBatch(XarrayPreppedDataset):
    """A training batch whose initial state holds other values of one state variable than its first timeslice.

    start_values [sample] replace the state variable of the initial state,
    history_values [sample, history] its history variable, None for a batch without one.
    The inputs and the targets are those of the batch.
    """

    def __init__(self, batch: XarrayPreppedDataset, state_var: str, start_values: np.ndarray, history_values: np.ndarray | None):
        super().__init__(batch.ds, batch.training_metadata, n_padded=batch.n_padded)
        self.state_var = state_var
        self.start_values = start_values
        self.history_values = history_values
        self._inputs_and_targets: tuple | None = None

    def select_samples(self, idx, n_padded: int = 0) -> "RestartedBatch":
        batch_selected = super().select_samples(idx, n_padded=n_padded)
        history_selected = None if self.history_values is None else self.history_values[idx]
        return RestartedBatch(batch_selected, self.state_var, self.start_values[idx], history_selected)

    def get_inputs_and_targets(self):
        if self._inputs_and_targets is not None:
            return self._inputs_and_targets
        env_input, targets = super().get_inputs_and_targets()
        initial_state = env_input.initial_state
        sample_dim = self.training_metadata.sample_dim
        da_start = initial_state[self.state_var]
        start_values = self.start_values.astype(da_start.dtype)
        restarted_vars = {self.state_var: da_start.copy(data=start_values)}
        if self.history_values is not None:
            history_var = f"{self.state_var}{HISTORY_VAR_SUFFIX}"
            da_history = initial_state[history_var]
            da_history_sample_first = da_history.transpose(sample_dim, ...)
            history_values = self.history_values.astype(da_history.dtype)
            da_history_restarted = da_history_sample_first.copy(data=history_values)
            restarted_vars[history_var] = da_history_restarted.transpose(*da_history.dims)
        restarted_state = initial_state.assign(restarted_vars)
        restarted_input = ModuleEvalEnvInput(initial_state=restarted_state, inputs=env_input.inputs, time=env_input.time)
        self._inputs_and_targets = (restarted_input, targets)
        return self._inputs_and_targets


def _carry_path(carry_dir: Path, epochs_recorded: int) -> Path:
    """File of the predictions gtf-previous recorded over the first epochs_recorded epochs of a run"""
    return carry_dir / f"segment_start_carry_{epochs_recorded}.npy"


@eqx.filter_jit
def _segment_rollout(model: TrainableModel, env_input: ModuleEvalEnvInput):
    solution = run_function_with_dim_removed(model, (env_input,), DEFAULT_SAMPLE_DIM, in_axes=(0,))
    return solution.ys


class SegmentStarts:
    """Rewrites the start of every training segment of a pass by one of START_HORIZON_METHODS, see the module docstring.

    settings holds:
    - method: one of START_HORIZON_METHODS
    - state_var: the state variable whose start is rewritten
    - prediction_var: the output variable of a rollout predicting it (gtf methods)
    - noise_width: standard deviation of the log of the noise factor (noise)
    - alpha_final, start_mix, ramp_epochs: the mix of a gtf method
    - alpha_coin: probability that a segment of the blend mix starts from the measurement alone
    - carry_dir: where a method of GTF_PREVIOUS_HORIZON_METHODS keeps the predictions a resumed run starts from, optional.
      Without it nothing is kept and a resumed run raises
    - carry_keep_epochs: the newest epochs whose predictions stay in carry_dir

    whole_shot_dls are loaders of the whole training shots, which gtf-present rolls the live model over.
    Every random draw is keyed by shuffle_seed, the epoch, and the batch, so a resumed run draws what an uninterrupted one would.
    """

    def __init__(self, settings: dict, shuffle_seed: int, train_dl: DataLoader, whole_shot_dls: list[DataLoader] | None = None):
        self.method = settings["method"]
        if self.method not in START_HORIZON_METHODS:
            raise ValueError(f"Horizon method {self.method} rewrites no segment start, must be among {START_HORIZON_METHODS}")
        metadata = train_dl.metadata
        if metadata.convert_xr_to_jnp:
            raise ValueError("A segment start is rewritten in the xarray initial state, the loader must keep convert_xr_to_jnp False")
        self._state_var = settings["state_var"]
        self._prediction_var = settings["prediction_var"]
        self._noise_width = settings["noise_width"]
        self._alpha_final = settings["alpha_final"]
        self._start_mix = settings["start_mix"]
        self._alpha_coin = settings["alpha_coin"]
        self._ramp_epochs = settings["ramp_epochs"]
        self._shuffle_seed = shuffle_seed
        self._sample_dim = metadata.sample_dim
        self._time_dim = metadata.time_dep_metadata.time_dim
        self._time_coord = metadata.time_dep_metadata.time_coord
        self._history_var = f"{self._state_var}{HISTORY_VAR_SUFFIX}"
        self._has_history = self._history_var in train_dl.ds
        if self.method not in GTF_HORIZON_METHODS:
            return
        if self.method == GTF_PRESENT_HORIZON_METHOD and not whole_shot_dls:
            raise ValueError(f"{GTF_PRESENT_HORIZON_METHOD} needs loaders of the whole training shots")
        self._whole_shot_dls: list[DataLoader] = [] if whole_shot_dls is None else whole_shot_dls
        carry_dir = settings.get("carry_dir")
        self._carry_dir = None if carry_dir is None else Path(carry_dir)
        self._carry_keep_epochs = settings["carry_keep_epochs"]
        self._step_index = shot_step_index(train_dl.ds, self._sample_dim, self._time_dim, self._time_coord)
        # Predicted state variable of every timebase step of every training shot, NaN where none is held
        self._carried = np.full(self._step_index.size, np.nan)
        # GTF_PREVIOUS_HORIZON_METHODS: the predictions of the running pass, and how many steps into its segment each was made
        self._recorded = np.full(self._step_index.size, np.nan)
        self._recorded_depths = np.full(self._step_index.size, -1, dtype=np.int64)
        # Completed epochs whose predictions _recorded holds, None before the first pass of this process ends
        self._epochs_recorded: int | None = None
        # The pass start_epoch prepared, and the model of its start
        self._epoch_started: int | None = None
        self._epoch_model: TrainableModel | None = None

    def measured_share(self, epoch: int) -> float:
        """Share alpha of the measurement in a gtf start in pass epoch (from 0): 1 in the first pass, alpha_final from ramp_epochs on"""
        ramp_progress = min(epoch / self._ramp_epochs, 1.0)
        return MEASURED_START_ALPHA - (MEASURED_START_ALPHA - self._alpha_final) * ramp_progress

    def start_epoch(self, epoch: int, model: TrainableModel | None) -> None:
        """Prepare the predicted states pass epoch (from 0) starts from, with the live model at its start (gtf methods)"""
        if self.method not in GTF_HORIZON_METHODS:
            return
        if model is None:
            raise ValueError(f"{self.method} needs the live model at the start of every pass")
        if self.method == GTF_PRESENT_HORIZON_METHOD:
            self._carried[:] = np.nan
            # A fully measured start reads no prediction
            if self.measured_share(epoch) < MEASURED_START_ALPHA:
                self._carry_whole_shot_predictions(model)
        else:
            self._carry_recorded_predictions(epoch)
        if self.method == GTF_PREVIOUS_HORIZON_METHOD:
            # The model the second rollout of every batch of the pass runs
            self._epoch_model = eqx.nn.inference_mode(model)
        self._epoch_started = epoch

    def restarted_batches(self, batches: Iterator[XarrayPreppedDataset], epoch: int) -> Iterator[RestartedBatch]:
        """Yield the batches of pass epoch (from 0) with their starts rewritten"""
        if self.method in GTF_HORIZON_METHODS and self._epoch_started != epoch:
            raise RuntimeError(f"{self.method} pass {epoch} was not prepared by start_epoch, the last prepared is {self._epoch_started}")
        for batch_idx, batch in enumerate(batches):
            rng = np.random.default_rng((self._shuffle_seed, epoch, batch_idx))
            if self.method == NOISE_HORIZON_METHOD:
                batch_restarted = self._noised_batch(batch, rng)
            else:
                batch_restarted = self._mixed_batch(batch, epoch, rng)
            if self.method == GTF_PREVIOUS_HORIZON_METHOD:
                env_input, _ = batch_restarted.get_inputs_and_targets()
                outputs = _segment_rollout(self._epoch_model, env_input)
                self.record_segment_outputs(batch_restarted, outputs)
            # gtf-previous-step: the trainer records the outputs of the step on this batch before it asks for the next
            yield batch_restarted
        if self.method in GTF_PREVIOUS_HORIZON_METHODS:
            self._epochs_recorded = epoch + 1
            self._save_recorded_predictions(self._epochs_recorded)

    def _measured_starts(self, batch: XarrayPreppedDataset) -> tuple[np.ndarray, np.ndarray | None]:
        """Measured state variable at the first step of every sample [sample], and its history [sample, history], None without one"""
        da_start = batch.ds[self._state_var].isel({self._time_dim: 0})
        start_values = np.asarray(da_start.data)
        measured_start = start_values.astype(np.float64)
        if not self._has_history:
            return measured_start, None
        history_values = _sample_first_values(batch.ds[self._history_var], self._sample_dim)
        measured_history = history_values.astype(np.float64)
        return measured_start, measured_history

    def _noised_batch(self, batch: XarrayPreppedDataset, rng: np.random.Generator) -> RestartedBatch:
        """batch with the start and the history of every sample times one lognormal factor"""
        measured_start, measured_history = self._measured_starts(batch)
        noise_draws = rng.standard_normal(measured_start.size)
        noise_factors = np.exp(self._noise_width * noise_draws)
        noised_start = measured_start * noise_factors
        noised_history = None if measured_history is None else measured_history * noise_factors[:, None]
        return RestartedBatch(batch, self._state_var, noised_start, noised_history)

    def _carried_values(self, sources: np.ndarray, shots: np.ndarray, steps: np.ndarray) -> np.ndarray:
        """Carried predictions at the timebase steps [sample, k] of the shot of each sample, NaN where none is held"""
        positions, mask_covered = self._step_index.positions(sources, shots, steps)
        carried_values = self._carried[positions]
        return np.where(mask_covered, carried_values, np.nan)

    def _mixed_batch(self, batch: XarrayPreppedDataset, epoch: int, rng: np.random.Generator) -> RestartedBatch:
        """batch with the start and the history of every sample mixed with the carried predictions (gtf methods)"""
        measured_start, measured_history = self._measured_starts(batch)
        alpha = self.measured_share(epoch)
        if self._start_mix == SAMPLE_GTF_START_MIX:
            # Drawn at every alpha, so the draws of a batch do not depend on the ramp
            uniform_draws = rng.random(measured_start.size)
            mask_measured = uniform_draws < alpha
            measured_shares = mask_measured.astype(np.float64)
        else:
            measured_shares = np.full(measured_start.size, alpha)
            if self._alpha_coin > BASE_GTF_ALPHA_COIN:
                # A coin leaves some segments on the measurement at every epoch, the others are blended
                coin_draws = rng.random(measured_start.size)
                mask_coin_measured = coin_draws < self._alpha_coin
                measured_shares = np.where(mask_coin_measured, MEASURED_START_ALPHA, measured_shares)
        sources, shots, steps = sample_shot_steps(batch.ds, self._sample_dim, self._time_dim, self._time_coord)
        start_steps = steps[:, 0]
        carried_start_2d = self._carried_values(sources, shots, start_steps[:, None])
        carried_start = carried_start_2d[:, 0]
        mask_start_carried = np.isfinite(carried_start)
        mixed_start = measured_shares * measured_start + (1.0 - measured_shares) * carried_start
        restarted_start = np.where(mask_start_carried, mixed_start, measured_start)
        if measured_history is None:
            return RestartedBatch(batch, self._state_var, restarted_start, None)

        n_history = measured_history.shape[1]
        # Most recent row last, the step before the first step of the sample
        history_offsets = np.arange(-n_history, 0)
        history_steps = start_steps[:, None] + history_offsets[None, :]
        carried_history = self._carried_values(sources, shots, history_steps)
        history_valid_values = _sample_first_values(batch.ds[HISTORY_VALID_VAR], self._sample_dim)
        history_valid = history_valid_values.astype(bool)
        # A segment without a predicted start keeps its whole measured history, so its past and its start are one rollout
        mask_history_finite = np.isfinite(carried_history)
        mask_history_carried = mask_history_finite & history_valid & mask_start_carried[:, None]
        mixed_history = measured_shares[:, None] * measured_history + (1.0 - measured_shares[:, None]) * carried_history
        restarted_history = np.where(mask_history_carried, mixed_history, measured_history)
        return RestartedBatch(batch, self._state_var, restarted_start, restarted_history)

    def _carry_whole_shot_predictions(self, model: TrainableModel) -> None:
        """Carry the state the model predicts for every step of every training shot, rolled out from the first step of the shot"""
        for whole_shot_dl in self._whole_shot_dls:
            eval_data = eval_model_on_data(model, whole_shot_dl)
            da_predicted = eval_data.output_ds[self._prediction_var].transpose(self._sample_dim, self._time_dim)
            predicted = np.asarray(da_predicted.data)
            sources, shots, steps = sample_shot_steps(whole_shot_dl.ds, self._sample_dim, self._time_dim, self._time_coord)
            positions, mask_covered = self._step_index.positions(sources, shots, steps)
            mask_advancing = advancing_step_mask(steps)
            mask_finite = np.isfinite(predicted)
            mask_carried = mask_covered & mask_advancing & mask_finite
            self._carried[positions[mask_carried]] = predicted[mask_carried]

    def record_segment_outputs(self, batch: XarrayPreppedDataset, outputs) -> None:
        """Record the state the rollout outputs [sample, time] predict over the segments of batch, where deeper than what the pass recorded

        outputs is what a rollout saved at every time step, the ys of its solution, which holds prediction_var.
        gtf-previous records the second rollout of every batch itself.
        For gtf-previous-step this is the step_output_recorder of the training loader (CaseTrainDataLoader),
        which popsim calls with the outputs of every training step.
        A prediction that is not finite is left out.
        """
        ds_outputs = pytree_to_xarray(outputs, [self._sample_dim, self._time_dim], {})
        if DEFAULT_TIME_DIM_NAME in ds_outputs.dims and self._time_dim != DEFAULT_TIME_DIM_NAME:
            ds_outputs = ds_outputs.rename({DEFAULT_TIME_DIM_NAME: self._time_dim})
        da_predicted = ds_outputs[self._prediction_var].transpose(self._sample_dim, self._time_dim)
        predicted = np.asarray(da_predicted.data)
        sources, shots, steps = sample_shot_steps(batch.ds, self._sample_dim, self._time_dim, self._time_coord)
        positions, mask_covered = self._step_index.positions(sources, shots, steps)
        sample_depths = np.arange(predicted.shape[1])
        depths = np.broadcast_to(sample_depths[None, :], predicted.shape)
        mask_advancing = advancing_step_mask(steps)
        mask_finite = np.isfinite(predicted)
        # The first step of a segment is its start, no prediction
        mask_predicted = mask_covered & mask_advancing & mask_finite & (depths > 0)
        positions_predicted = positions[mask_predicted]
        depths_predicted = depths[mask_predicted]
        values_predicted = predicted[mask_predicted]
        depths_recorded = self._recorded_depths[positions_predicted]
        mask_deeper = depths_predicted > depths_recorded
        positions_deeper = positions_predicted[mask_deeper]
        depths_deeper = depths_predicted[mask_deeper]
        values_deeper = values_predicted[mask_deeper]
        # Shallowest first, so of two segments of this batch over one step the deeper is assigned last and stays
        order_by_depth = np.argsort(depths_deeper, kind="stable")
        positions_recorded = positions_deeper[order_by_depth]
        self._recorded[positions_recorded] = values_deeper[order_by_depth]
        self._recorded_depths[positions_recorded] = depths_deeper[order_by_depth]

    def _carry_recorded_predictions(self, epoch: int) -> None:
        """Carry the predictions the pass before pass epoch recorded, read from carry_dir in a run resumed at epoch"""
        if epoch == 0:
            self._carried[:] = np.nan
        elif self._epochs_recorded == epoch:
            self._carried[:] = self._recorded
        else:
            self._carried[:] = self._saved_predictions(epoch)
        self._recorded[:] = np.nan
        self._recorded_depths[:] = -1

    def _saved_predictions(self, epoch: int) -> np.ndarray:
        """Predictions recorded over the first epoch completed epochs, as a run resumed after them reads them"""
        if self._carry_dir is None:
            raise FileNotFoundError(
                f"{self.method} resumed at epoch {epoch} without a carry_dir holding the predictions of the epoch before"
            )
        carry_path = _carry_path(self._carry_dir, epoch)
        if not carry_path.exists():
            raise FileNotFoundError(
                f"{self.method} resumed at epoch {epoch}, but its predictions of the epoch before are not at {carry_path}"
            )
        saved_predictions = np.load(carry_path)
        if saved_predictions.shape != self._carried.shape:
            raise ValueError(f"{carry_path} holds {saved_predictions.shape} predictions, the training shots span {self._carried.shape}")
        return saved_predictions

    def _save_recorded_predictions(self, epochs_recorded: int) -> None:
        """Write the predictions recorded over epochs_recorded epochs into carry_dir, and delete those older than carry_keep_epochs epochs"""
        if self._carry_dir is None:
            return
        self._carry_dir.mkdir(parents=True, exist_ok=True)
        carry_path = _carry_path(self._carry_dir, epochs_recorded)
        carry_path_partial = carry_path.with_name(f"{carry_path.name}.partial")
        with open(carry_path_partial, "wb") as stream:
            np.save(stream, self._recorded)
        os.replace(carry_path_partial, carry_path)
        epochs_outdated = epochs_recorded - self._carry_keep_epochs
        if epochs_outdated > 0:
            carry_path_outdated = _carry_path(self._carry_dir, epochs_outdated)
            carry_path_outdated.unlink(missing_ok=True)
