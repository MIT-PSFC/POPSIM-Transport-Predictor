"""Horizon methods of the time-dependent studies trained end to end on the synthetic stores.

A case per method that rewrites the start of its training segments trains its seeds through the serial path,
so the trainer hands the live model to the loader and the whole training shots are rolled out.
The state of a power balance model and of the transport sciml-taue-shape is the stored energy, that of every other transport model two profiles.
The dd-transformer models carry a history of their state, and the sciml-taue-* ones train their prereqs first.
The predicted states are then checked against the measured shots and drawn beside the starts the gtf method gives a segment.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from popsim.ml import DataLoader
from popsim.ml.launch import build_train_run

from transport_study import TIME_COORD
from transport_study.config import config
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
    PowerBalanceStudy,
)
from transport_study.tests.datasets.synthetic_store import write_synthetic_store
from transport_study.tests.serial_runs import run_case_seeds
from transport_study.transport_transfer.transport_transfer_study import TransportStudy

OUTPUT_DIR = Path(__file__).parents[1] / "test_outputs" / "orchestration" / "test_time_dependent_study"
SEGMENT_LENGTH = 20
SEGMENT_OVERLAP = 10
RAMP_EPOCHS = 4


def _horizon_study(
    make_synthetic_study,
    study_cls,
    synthetic_device_stores,
    model_type: str,
    horizon_method: str,
    gtf_alpha_blend: float,
    gtf_alpha_coin: float,
):
    return make_synthetic_study(
        study_cls,
        synthetic_device_stores,
        model_type,
        "none",
        SEGMENT_LENGTH,
        SEGMENT_OVERLAP,
        debug=True,
        data_normalization_methods=("dimensionless-fgw",),
        horizon_methods=(horizon_method,),
        gtf_alpha_blends=(gtf_alpha_blend,),
        gtf_alpha_coins=(gtf_alpha_coin,),
        gtf_ramp_epochs=RAMP_EPOCHS,
    )


def _horizon_case(study, model_type: str, horizon_method: str, gtf_alpha_blend: float, gtf_alpha_coin: float):
    """Case of the grid with these horizon axes, a gtf grid also holds the hyperparam case at its shares"""
    horizon_axes = (model_type, horizon_method, gtf_alpha_blend, gtf_alpha_coin)
    return next(
        case for case in study.cases if (case.model_type, case.horizon_method, case.gtf_alpha_blend, case.gtf_alpha_coin) == horizon_axes
    )


def _seed_train_run(study, case, seed: int):
    """Trainer of one trained seed with its best checkpoint restored, and its training loader"""
    case_train_config = study.make_train_config(case)
    seeded_train_config = study._seeded_train_config(case_train_config, case, seed)
    train_config = seeded_train_config.model_copy(update={"resume": False})
    trainer, train_dl, _, _ = build_train_run(train_config)
    trainer.restore_best_checkpoint()
    return trainer, train_dl


@pytest.mark.slow
@pytest.mark.parametrize(
    ("study_cls", "model_type", "horizon_method", "gtf_alpha_blend", "gtf_alpha_coin"),
    [
        (PowerBalanceStudy, "dd-transformer", "noise", 1.0, 0.0),
        (PowerBalanceStudy, "dd-transformer", "gtf", 0.0, 0.5),
        (PowerBalanceStudy, "sciml-taue-nn", "gtf", 0.25, 0.25),
        (TransportStudy, "dd-transformer", "noise", 1.0, 0.0),
        (TransportStudy, "dd-reservoir", "gtf", 0.25, 0.25),
        (TransportStudy, "sciml-taue-shape", "gtf", 0.25, 0.25),
    ],
    ids=[
        "power-balance-transformer-noise",
        "power-balance-transformer-gtf-coin",
        "power-balance-taue-nn-gtf",
        "transport-transformer-noise",
        "transport-reservoir-gtf",
        "transport-taue-shape-gtf",
    ],
)
def test_horizon_case_trains_and_merges(
    make_synthetic_study, synthetic_device_stores, study_cls, model_type, horizon_method, gtf_alpha_blend, gtf_alpha_coin
):
    """Every seed of the case trains to a finite test error, and its seed dirs keep the best checkpoint and the history file alone"""
    # A noise case pins the gtf axes itself, its config takes any valid values
    config_alpha_blend = gtf_alpha_blend if horizon_method != "noise" else 0.0
    study = _horizon_study(
        make_synthetic_study, study_cls, synthetic_device_stores, model_type, horizon_method, config_alpha_blend, gtf_alpha_coin
    )
    case = _horizon_case(study, model_type, horizon_method, gtf_alpha_blend, gtf_alpha_coin)
    run_case_seeds(study, case)
    result_ds = xr.load_dataset(study.result_path(case))
    assert np.isfinite(result_ds["error_abs_shot"].values).any()
    for seed in range(config.num_seeds):
        seed_files = sorted(path.name for path in study.seed_model_dir(case, seed).iterdir())
        assert len(seed_files) == 2 and seed_files[0].endswith(".npz") and seed_files[1] == SEED_HISTORY_FILE


def _all_close(starts: np.ndarray, expected_starts: np.ndarray, rtol: float) -> np.ndarray:
    """True for each segment [segment, ...] whose start is the expected one at every radial point"""
    mask_close = np.isclose(starts, expected_starts, rtol=rtol)
    return mask_close.reshape(mask_close.shape[0], -1).all(axis=1)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("study_cls", "model_type", "state_var", "start_rtol", "points_compared"),
    [
        (PowerBalanceStudy, "dd-transformer", "energy_mhd_MJ", 1e-5, slice(None)),
        (TransportStudy, "dd-transformer", "t_e_keV", 1e-5, slice(None)),
        # A TORAX state starts from the profile interpolated onto the cells of the solver,
        # with the edge point at the boundary condition its network predicts, which the point beside it feels
        (TransportStudy, "sciml-torax-constant", "t_e_keV", 0.02, slice(None, -2)),
    ],
    ids=["power-balance-transformer", "transport-transformer", "transport-torax-constant"],
)
def test_predicted_states_cover_training_shots_and_starts_plot(
    make_synthetic_study, tmp_path, request, study_cls, model_type, state_var, start_rtol, points_compared
):
    """Whole-shot rollouts of the trained model sit on the time steps of the shots they predict, and the starts mix them in

    The stored energy of the stores grows in time, so a rollout of the briefly trained model leaves the measurement.
    1. every training segment is matched to a whole shot, and the rollout predicts every step of every whole shot
    2. the prediction at the first step of each shot is the measurement there, the start of the rollout
    3. in every pass a start is the measurement alone (the coin) or the blended share of the measurement plus the rest of the prediction at its step,
       and over the passes some starts past the first segment of a shot are each
    """
    alpha_blend, alpha_coin = 0.25, 0.25
    store_paths = {}
    for device in ("cmod", "mast"):
        store_paths[device] = tmp_path / f"{device}_growing.zarr"
        write_synthetic_store(store_paths[device], internal=False, time_growth=0.5)
    study = _horizon_study(make_synthetic_study, study_cls, store_paths, model_type, "gtf", alpha_blend, alpha_coin)
    case = _horizon_case(study, model_type, "gtf", alpha_blend, alpha_coin)
    run_case_seeds(study, case)
    trainer, train_dl = _seed_train_run(study, case, seed=0)
    model = trainer.train_state.model
    teacher_forcing = train_dl.sample_starts
    # In the order of the dataset, so a start is beside the whole shot and the step its segment was matched to
    ordered_dl = DataLoader(train_dl.dataset, batch_size=train_dl.batch_size, shuffle=False, sample_starts=teacher_forcing)

    # Past the ramp, where the shares are the final ones
    first_epoch = RAMP_EPOCHS + 1
    ordered_dl.set_epoch(first_epoch, model)
    loader_idxs = teacher_forcing._sample_loader_idxs
    shot_rows = teacher_forcing._sample_episode_rows
    start_positions = teacher_forcing._sample_start_positions
    # 1.
    assert (loader_idxs >= 0).all()
    shots = []
    for loader_idx, whole_shot_dl in enumerate(teacher_forcing.whole_episode_dls):
        time_dim = whole_shot_dl.metadata.time_dep_metadata.time_dim
        da_measured = whole_shot_dl.ds[state_var].transpose("sample", time_dim, ...)
        da_time = whole_shot_dl.ds[TIME_COORD].transpose("sample", time_dim)
        measured = da_measured.values
        times_ms = 1e3 * da_time.values
        predicted = teacher_forcing._pass_predictions[loader_idx][state_var]
        step_counts = teacher_forcing._episode_step_counts[loader_idx]
        for shot_row, step_count in enumerate(step_counts.tolist()):
            assert np.isfinite(predicted[shot_row, :step_count]).all()
            assert np.isnan(predicted[shot_row, step_count:]).all()
            # 2.
            predicted_first = np.atleast_1d(predicted[shot_row, 0])
            measured_first = np.atleast_1d(measured[shot_row, 0])
            np.testing.assert_allclose(predicted_first[points_compared], measured_first[points_compared], rtol=start_rtol)
            shots.append(
                {
                    "key": (loader_idx, shot_row),
                    "times_ms": times_ms[shot_row, :step_count],
                    "measured": measured[shot_row, :step_count],
                    "predicted": predicted[shot_row, :step_count],
                }
            )

    # 3.
    shots_by_key = {shot["key"]: shot for shot in shots}
    loader_idx_list = loader_idxs.tolist()
    shot_row_list = shot_rows.tolist()
    segment_key_pairs = zip(loader_idx_list, shot_row_list, strict=True)
    segment_keys = list(segment_key_pairs)
    measured_start_list = []
    predicted_start_list = []
    for segment_key, start_position in zip(segment_keys, start_positions, strict=True):
        measured_start_list.append(shots_by_key[segment_key]["measured"][start_position])
        predicted_start_list.append(shots_by_key[segment_key]["predicted"][start_position])
    measured_starts = np.array(measured_start_list)
    predicted_starts = np.array(predicted_start_list)
    blended_starts = alpha_blend * measured_starts + (1.0 - alpha_blend) * predicted_starts
    # The first segment of a shot starts where the prediction is the measurement, so it counts as neither
    mask_start_differs = ~_all_close(blended_starts, measured_starts, rtol=1e-4)
    assert mask_start_differs.any()
    some_start_blended = False
    some_start_left_measured = False
    # The model is held, so every pass rolls out the same predictions and draws other coins
    for epoch in range(first_epoch, first_epoch + 6):
        ordered_dl.set_epoch(epoch, model)
        start_batches = []
        for batch in ordered_dl:
            env_input, _ = batch.get_inputs_and_targets()
            batch_starts = np.asarray(env_input.initial_state[state_var].data)
            start_batches.append(batch_starts)
        starts = np.concatenate(start_batches)
        mask_measured = _all_close(starts, measured_starts, rtol=1e-6)
        mask_blended = _all_close(starts, blended_starts, rtol=1e-6)
        assert (mask_measured | mask_blended).all()
        some_start_blended = some_start_blended or (mask_blended & mask_start_differs).any()
        some_start_left_measured = some_start_left_measured or (mask_measured & mask_start_differs).any()
    assert some_start_blended
    assert some_start_left_measured

    # A profile is drawn at its innermost radial point
    if starts.ndim > 1:
        starts = starts[:, 0]
        for shot in shots:
            shot["measured"] = shot["measured"][:, 0]
            shot["predicted"] = shot["predicted"][:, 0]
    output_path = OUTPUT_DIR / "test_predicted_states_cover_training_shots_and_starts_plot" / f"{request.node.callspec.id}.png"
    _plot_segment_starts(shots, segment_keys, start_positions, starts, mask_measured, alpha_blend, alpha_coin, state_var, output_path)


def _plot_segment_starts(
    shots, segment_keys, start_positions, starts, mask_measured, alpha_blend, alpha_coin, state_var: str, output_path: Path
):
    """Measured and predicted state variable of every training shot, with the starts of its segments"""
    fig, axes = plt.subplots(len(shots), 1, figsize=(9, 3.2 * len(shots)), squeeze=False)
    fig.patch.set_facecolor(BACKGROUND_COLOR)
    for ax, shot in zip(axes[:, 0], shots, strict=True):
        mask_shot = np.array([key == shot["key"] for key in segment_keys])
        ax.plot(shot["times_ms"], shot["measured"], color=TEXT_COLOR, label="Measured")
        ax.plot(shot["times_ms"], shot["predicted"], color="#ffc21a", label="Whole-shot rollout of the live model")
        mask_shot_blended = mask_shot & ~mask_measured
        mask_shot_measured = mask_shot & mask_measured
        blended_times_ms = shot["times_ms"][start_positions[mask_shot_blended]]
        measured_times_ms = shot["times_ms"][start_positions[mask_shot_measured]]
        ax.scatter(
            blended_times_ms, starts[mask_shot_blended], color="#52b0ff", zorder=3, label=f"Blended start, alpha_blend {alpha_blend}"
        )
        ax.scatter(
            measured_times_ms,
            starts[mask_shot_measured],
            color="#30d2ac",
            marker="s",
            zorder=3,
            label=f"Start left on the measurement, alpha_coin {alpha_coin}",
        )
        ax.set_ylabel(state_var, color=TEXT_COLOR, fontsize=LABEL_FONTSIZE)
        ax.set_title(f"Whole-shot loader {shot['key'][0]}, shot row {shot['key'][1]}", color=TEXT_COLOR, fontsize=LABEL_FONTSIZE)
        style_axis(ax)
    axes[-1, 0].set_xlabel("Time [ms]", color=TEXT_COLOR, fontsize=LABEL_FONTSIZE)
    axes[0, 0].legend(fontsize=LEGEND_FONTSIZE, **LEGEND_STYLE)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
