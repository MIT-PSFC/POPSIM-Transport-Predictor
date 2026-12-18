"""Horizon methods of the power balance study trained end to end on the synthetic stores.

A case per method that rewrites the start of its training segments trains its seeds through the serial path,
so the trainer hands the live model to the loader, the whole training shots are rolled out, and the training rollouts are recorded.
The dd-transformer carries a history of its state, the sciml-taue-nn none and trains its p_oh and p_rad prereqs first.
The predicted states are then checked against the measured shots and drawn beside the starts each method gives a segment.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import optax
import pytest
import xarray as xr
from popsim.ml.checkpointing import TrainState
from popsim.ml.launch import build_train_run
from popsim.ml.trainer import train_epoch

from transport_study.config import config
from transport_study.modules.segment_starts import (
    SegmentStarts,
    advancing_step_mask,
    sample_shot_steps,
)
from transport_study.modules.trb_utils import CaseTrainDataLoader
from transport_study.orchestration.seed_results import SEED_HISTORY_FILE
from transport_study.plot_style import (
    BACKGROUND_COLOR,
    LABEL_FONTSIZE,
    LEGEND_FONTSIZE,
    LEGEND_STYLE,
    TEXT_COLOR,
    style_axis,
)
from transport_study.power_balance_transfer.power_balance_study import (
    HORIZON_STATE_VAR,
    PowerBalanceStudy,
)
from transport_study.tests.serial_runs import run_case_seeds

OUTPUT_DIR = Path(__file__).parents[1] / "test_outputs" / "power_balance_transfer" / "test_horizon_methods"
SEGMENT_LENGTH = 20
SEGMENT_OVERLAP = 10
RAMP_EPOCHS = 4


def _horizon_study(
    make_synthetic_study, synthetic_device_stores, model_type: str, horizon_method: str, gtf_alpha_final: float, gtf_start_mix: str
):
    return make_synthetic_study(
        PowerBalanceStudy,
        synthetic_device_stores,
        model_type,
        "none",
        SEGMENT_LENGTH,
        SEGMENT_OVERLAP,
        debug=True,
        data_normalization_methods=("normalized-fgw",),
        horizon_methods=(horizon_method,),
        gtf_alpha_finals=(gtf_alpha_final,),
        gtf_start_mixes=(gtf_start_mix,),
        gtf_ramp_epochs=RAMP_EPOCHS,
    )


def _horizon_case(study: PowerBalanceStudy, model_type: str, horizon_method: str):
    return next(case for case in study.cases if case.model_type == model_type and case.horizon_method == horizon_method)


def _seed_train_run(study: PowerBalanceStudy, case, seed: int):
    """Trainer of one trained seed with its best checkpoint restored, and its training loader"""
    case_train_config = study.make_train_config(case)
    seeded_train_config = study._seeded_train_config(case_train_config, case, seed)
    train_config = seeded_train_config.model_copy(update={"resume": False})
    trainer, train_dl, _, _ = build_train_run(train_config)
    trainer.restore_best_checkpoint()
    return trainer, train_dl


def _shot_series(starts: SegmentStarts, ds_samples: xr.Dataset, values: np.ndarray, flat_size: int) -> np.ndarray:
    """values [sample, time] of the samples of ds_samples on the flat step positions of starts, NaN where no sample holds a step"""
    sources, shots, steps = sample_shot_steps(ds_samples, starts._sample_dim, starts._time_dim, starts._time_coord)
    positions, mask_covered = starts._step_index.positions(sources, shots, steps)
    mask_steps = mask_covered & advancing_step_mask(steps)
    series = np.full(flat_size, np.nan)
    series[positions[mask_steps]] = values[mask_steps]
    return series


@pytest.mark.slow
@pytest.mark.parametrize(
    ("model_type", "horizon_method", "gtf_alpha_final", "gtf_start_mix"),
    [
        ("dd-transformer", "noise", 1.0, "blend"),
        ("dd-transformer", "gtf-previous", 0.125, "blend"),
        ("dd-transformer", "gtf-previous", 0.0, "sample"),
        ("dd-transformer", "gtf-previous-step", 0.125, "blend"),
        ("sciml-taue-nn", "noise", 1.0, "blend"),
        ("sciml-taue-nn", "gtf-present", 0.125, "blend"),
        ("sciml-taue-nn", "gtf-previous-step", 0.0, "sample"),
    ],
    ids=[
        "transformer-noise",
        "transformer-gtf-previous-blend",
        "transformer-gtf-previous-sample",
        "transformer-gtf-previous-step-blend",
        "taue-nn-noise",
        "taue-nn-gtf-present-blend",
        "taue-nn-gtf-previous-step-sample",
    ],
)
def test_horizon_case_trains_and_merges(
    make_synthetic_study, synthetic_device_stores, model_type, horizon_method, gtf_alpha_final, gtf_start_mix
):
    """Every seed of the case trains to a finite test error, and its seed dirs keep the best checkpoint and the history file alone"""
    # A noise case pins the gtf axes itself, its config takes any valid values
    config_alpha = gtf_alpha_final if horizon_method != "noise" else 0.0
    study = _horizon_study(make_synthetic_study, synthetic_device_stores, model_type, horizon_method, config_alpha, gtf_start_mix)
    case = _horizon_case(study, model_type, horizon_method)
    assert (case.gtf_alpha_final, case.gtf_start_mix) == (gtf_alpha_final, gtf_start_mix)
    run_case_seeds(study, case)
    result_ds = xr.load_dataset(study.result_path(case))
    assert np.isfinite(result_ds["error_abs_shot"].values).any()
    for seed in range(config.num_seeds):
        seed_files = sorted(path.name for path in study.seed_model_dir(case, seed).iterdir())
        # The predictions a resumed run of the gtf-previous methods reads are deleted with the resume checkpoints
        assert len(seed_files) == 2 and seed_files[0].endswith(".npz") and seed_files[1] == SEED_HISTORY_FILE


@pytest.mark.slow
def test_predicted_states_cover_training_shots_and_starts_plot(make_synthetic_study, synthetic_device_stores):
    """The predicted stored energy of both gtf methods sits on the time steps of the shots it was predicted for

    gtf-present, with the trained model:
    1. the rollout of the whole training shots carries a prediction for every step a training segment holds
    2. the prediction at the first step of each shot is the measurement there, the start of the rollout
    3. a blended start is the measured share of the measurement plus the rest of the prediction at the same step

    gtf-previous, one pass of training rollouts with the trained model:
    4. every step but the first of each shot holds a recorded prediction

    gtf-previous-step, one popsim training epoch from the trained model at a learning rate of 0:
    5. the training steps record what the second rollouts of gtf-previous recorded, since no step changes the model
    """
    study = _horizon_study(make_synthetic_study, synthetic_device_stores, "dd-transformer", "gtf-present", 0.5, "blend")
    case = _horizon_case(study, "dd-transformer", "gtf-present")
    run_case_seeds(study, case)
    trainer, train_dl = _seed_train_run(study, case, seed=0)
    model = trainer.train_state.model
    starts = train_dl.segment_starts
    ds_segments = train_dl.ds
    flat_size = starts._step_index.size
    measured_2d = np.asarray(ds_segments[HORIZON_STATE_VAR].transpose("sample", starts._time_dim).data)
    measured = _shot_series(starts, ds_segments, measured_2d, flat_size)
    assert np.isfinite(measured).all()

    # Past the ramp, where alpha is the final share
    epoch = RAMP_EPOCHS + 1
    train_dl.set_epoch(epoch, model)
    carried = starts._carried.copy()
    # 1.
    assert np.isfinite(carried).all()
    # 2.
    sources, shots, steps = sample_shot_steps(ds_segments, starts._sample_dim, starts._time_dim, starts._time_coord)
    shot_first_steps = {}
    for source, shot, sample_steps in zip(sources.tolist(), shots.tolist(), steps, strict=True):
        shot_key = (source, shot)
        shot_first_steps[shot_key] = min(shot_first_steps.get(shot_key, sample_steps[0]), sample_steps[0])
    first_sources = np.array([shot_key[0] for shot_key in shot_first_steps])
    first_shots = np.array([shot_key[1] for shot_key in shot_first_steps])
    first_steps = np.array(list(shot_first_steps.values()))
    first_positions, _ = starts._step_index.positions(first_sources, first_shots, first_steps[:, None])
    np.testing.assert_allclose(carried[first_positions[:, 0]], measured[first_positions[:, 0]], rtol=1e-5)
    # 3.
    blend_positions, blend_starts = [], []
    for batch in train_dl:
        env_input, _ = batch.get_inputs_and_targets()
        batch_sources, batch_shots, batch_steps = sample_shot_steps(batch.ds, starts._sample_dim, starts._time_dim, starts._time_coord)
        batch_positions, _ = starts._step_index.positions(batch_sources, batch_shots, batch_steps[:, :1])
        blend_positions.append(batch_positions[:, 0])
        blend_starts.append(np.asarray(env_input.initial_state[HORIZON_STATE_VAR].data))
    blend_positions = np.concatenate(blend_positions)
    blend_starts = np.concatenate(blend_starts)
    np.testing.assert_allclose(blend_starts, 0.5 * measured[blend_positions] + 0.5 * carried[blend_positions], rtol=1e-5)

    # 4.
    dataloader_config = study.base_dataloader_config(case)
    previous_settings = {**dataloader_config["segment_starts"], "method": "gtf-previous"}
    previous_starts = SegmentStarts(previous_settings, 0, train_dl)
    previous_dl = CaseTrainDataLoader(train_dl, 0, segment_starts=previous_starts)
    previous_dl.set_epoch(0, model)
    for _ in previous_dl:
        pass
    recorded = previous_starts._recorded.copy()
    mask_first_step = np.zeros(flat_size, dtype=bool)
    mask_first_step[first_positions[:, 0]] = True
    assert np.isnan(recorded[mask_first_step]).all()
    assert np.isfinite(recorded[~mask_first_step]).all()

    # 5.
    step_settings = {**dataloader_config["segment_starts"], "method": "gtf-previous-step"}
    step_starts = SegmentStarts(step_settings, 0, train_dl)
    step_dl = CaseTrainDataLoader(train_dl, 0, segment_starts=step_starts)
    step_dl.set_epoch(0, model)
    optimizer_still = optax.sgd(0.0)
    train_state_still = TrainState.create_new(model, trainer.partition_fn, optimizer_still)
    train_epoch(train_state_still, trainer.partition_fn, trainer.loss_fn, optimizer_still, step_dl)
    recorded_by_steps = step_starts._recorded.copy()
    assert np.isnan(recorded_by_steps[mask_first_step]).all()
    np.testing.assert_allclose(recorded_by_steps[~mask_first_step], recorded[~mask_first_step], rtol=1e-5)

    _plot_segment_starts(starts, train_dl, measured, carried, recorded, shot_first_steps, blend_positions, blend_starts)


def _plot_segment_starts(starts, train_dl, measured, carried, recorded, shot_first_steps, blend_positions, blend_starts):
    """Measured and predicted stored energy of every training shot, with the blended starts of its segments"""
    shot_keys = list(shot_first_steps)
    fig, axes = plt.subplots(len(shot_keys), 1, figsize=(9, 3.2 * len(shot_keys)), squeeze=False)
    fig.patch.set_facecolor(BACKGROUND_COLOR)
    ds_segments = train_dl.ds
    sources, shots, steps = sample_shot_steps(ds_segments, starts._sample_dim, starts._time_dim, starts._time_coord)
    for ax, shot_key in zip(axes[:, 0], shot_keys, strict=True):
        mask_shot = (sources == shot_key[0]) & (shots == shot_key[1])
        shot_steps = np.unique(steps[mask_shot])
        shot_sources = np.array([shot_key[0]])
        shot_numbers = np.array([shot_key[1]])
        positions, mask_covered = starts._step_index.positions(shot_sources, shot_numbers, shot_steps[None, :])
        shot_positions = positions[0][mask_covered[0]]
        shot_times_ms = shot_steps[mask_covered[0]]
        ax.plot(shot_times_ms, measured[shot_positions], color=TEXT_COLOR, label="Measured")
        ax.plot(shot_times_ms, carried[shot_positions], color="#ffc21a", label="gtf-present: whole-shot rollout")
        ax.plot(shot_times_ms, recorded[shot_positions], color="#ff5a1f", linestyle="--", label="gtf-previous: deepest segment prediction")
        mask_blend_shot = np.isin(blend_positions, shot_positions)
        blend_times_ms = shot_times_ms[np.searchsorted(shot_positions, blend_positions[mask_blend_shot])]
        ax.scatter(blend_times_ms, blend_starts[mask_blend_shot], color="#52b0ff", zorder=3, label="Blended start, alpha 0.5")
        ax.set_ylabel("Stored energy [MJ]", color=TEXT_COLOR, fontsize=LABEL_FONTSIZE)
        ax.set_title(f"Device {shot_key[0]}, shot {shot_key[1]}", color=TEXT_COLOR, fontsize=LABEL_FONTSIZE)
        style_axis(ax)
    axes[-1, 0].set_xlabel("Time [ms]", color=TEXT_COLOR, fontsize=LABEL_FONTSIZE)
    axes[0, 0].legend(fontsize=LEGEND_FONTSIZE, **LEGEND_STYLE)
    fig.tight_layout()
    output_dir = OUTPUT_DIR / "test_predicted_states_cover_training_shots_and_starts_plot"
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "segment_starts.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
