"""Tests for orchestration/seed_results.py and the seed runs of Study.launch_train and Study.merge_seed_results.

Aggregation is driven with small hand-built xr.Datasets shaped like the
study_results outputs (data vars error_abs_ts / error_rel_shot / energy_mhd_MJ_pred /
energy_mhd_MJ_targ over dims shot, time_idx), no training needed.
The merge tests save real checkpoints in the study's CHECKPOINT_FORMAT on tmp_path.
"""

import json
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from popsim.ml import TrainConfig
from popsim.ml.checkpointing import (
    TrainState,
    checkpoint_step_path,
    create_default_checkpoint_manager,
    save_train_state,
)

import transport_study.orchestration.study as study_module
from transport_study.modules.trb_utils import CHECKPOINT_FORMAT, restore_from_checkpoint
from transport_study.orchestration import seed_results
from transport_study.orchestration.seed_results import (
    BEST_SEED_ATTR,
    EPOCH_DIM,
    SEED_BEST_EPOCH_VAR,
    SEED_DIM,
    SEED_TEST_CODE_VAR,
    SEED_TRAINING_CODE_VAR,
    SEED_VAL_LOSS_VAR,
    SeedHistoryLogger,
    _seed_history,
    aggregate_seed_results,
    seed_result,
    seed_statistics,
)
from transport_study.orchestration.slurm_utils import RELAUNCH_GRACE_S
from transport_study.orchestration.study import write_netcdf_atomic
from transport_study.orchestration.wandb_utils import SWEEP_STAMP_KEY
from transport_study.tests.stubs import StubCase, with_seed_attrs


class _TinyModel(eqx.Module):
    w: jnp.ndarray


def _result_ds(error_offset: float, pred_value: float) -> xr.Dataset:
    """A study_results-shaped dataset whose error variables sit at a known offset."""
    err_ts = np.arange(6, dtype=float).reshape(2, 3) + error_offset
    return xr.Dataset(
        data_vars={
            "error_abs_ts": (("shot", "time_idx"), err_ts),
            "error_rel_shot": ("shot", np.array([1.0, 2.0]) + error_offset),
            "energy_mhd_MJ_pred": (("shot", "time_idx"), np.full((2, 3), pred_value)),
            "energy_mhd_MJ_targ": (("shot", "time_idx"), np.ones((2, 3))),
        },
        coords={"shot": ["a", "b"], "time_idx": np.arange(3)},
    )


def test_aggregate_stacks_error_vars_over_seeds(tmp_path: Path):
    """Every error variable keeps each seed's values on SEED_DIM in seed order, as float32.

    The best seed is the one with the lowest validation loss.
    The predictions and targets stay the best seed's (a mean trajectory would be smoother than any model),
    and the seed coord, each seed's best epoch and loss and the best seed survive a netcdf round trip.
    """
    per_seed = {
        0: with_seed_attrs(_result_ds(0.0, 10.0), val_loss=0.5, best_epoch=12),
        1: with_seed_attrs(_result_ds(1.0, 40.0), val_loss=0.9, best_epoch=30),
        2: with_seed_attrs(_result_ds(2.0, 25.0), val_loss=0.2, best_epoch=7),
    }
    out = aggregate_seed_results(per_seed)
    assert out[SEED_DIM].values.tolist() == [0, 1, 2]
    assert out.attrs[BEST_SEED_ATTR] == 2
    assert out["error_abs_ts"].dtype == np.float32
    np.testing.assert_allclose(out["error_abs_ts"].sel({SEED_DIM: 1}).values, np.arange(6).reshape(2, 3) + 1.0)
    np.testing.assert_allclose(out["error_rel_shot"].sel({SEED_DIM: 2}).values, [3.0, 4.0])
    assert SEED_DIM not in out["energy_mhd_MJ_pred"].dims
    assert (out["energy_mhd_MJ_pred"].values == 25.0).all()
    assert out[SEED_BEST_EPOCH_VAR].values.tolist() == [12, 30, 7]

    nc_path = tmp_path / "result.nc"
    out.to_netcdf(nc_path)
    back = xr.load_dataset(nc_path)
    assert back[SEED_DIM].values.tolist() == [0, 1, 2]
    assert int(back.attrs[BEST_SEED_ATTR]) == 2
    np.testing.assert_allclose(back[SEED_VAL_LOSS_VAR].values, [0.5, 0.9, 0.2])


def test_seed_statistics_are_best_mean_and_std_of_the_case_scores():
    """One case score per seed gives the seed mean, the best seed's score and the sample std over seeds (ddof 1).
    A seed whose score is NaN (nothing finite to score) is skipped by the mean and std."""
    per_seed = xr.Dataset({"score": (SEED_DIM, [1.0, 2.0, 4.0, np.nan])}, coords={SEED_DIM: [0, 1, 2, 3]})
    out = seed_statistics(per_seed, best_seed=1)
    assert np.isclose(out["score"], 7.0 / 3.0)
    assert np.isclose(out["score_best"], 2.0)
    assert np.isclose(out["score_seed_std"], np.std([1.0, 2.0, 4.0], ddof=1))


def _log_validated_epoch(history_logger: SeedHistoryLogger, epoch: int, val_loss: float) -> None:
    """Log one epoch as popsim Trainer.train does: its training metrics, then its validation"""
    history_logger.log({"train/epoch": epoch, "train/epoch_time": 2.0, "train/loss": 10.0 * val_loss})
    history_logger.log({"val/epoch": epoch, "val/loss": {"mean": val_loss}})


def test_resumed_run_replaces_history_rows_from_its_first_epoch(tmp_path):
    """A run validates epochs 1 to 4, then a run resumed from the checkpoint of epoch 2 validates epochs 3 to 5

    The history of the seed then holds epochs 1 and 2 of the first run and epochs 3 to 5 of the second.
    """
    first_logger = SeedHistoryLogger(tmp_path)
    for epoch, val_loss in {1: 0.9, 2: 0.8, 3: 0.7, 4: 0.6}.items():
        _log_validated_epoch(first_logger, epoch, val_loss)
    resumed_logger = SeedHistoryLogger(tmp_path)
    for epoch, val_loss in {3: 0.5, 4: 0.4, 5: 0.3}.items():
        _log_validated_epoch(resumed_logger, epoch, val_loss)

    ds_history = _seed_history(tmp_path)

    assert ds_history[EPOCH_DIM].values.tolist() == [1, 2, 3, 4, 5]
    np.testing.assert_allclose(ds_history["val_loss_history"].values, [0.9, 0.8, 0.5, 0.4, 0.3])
    np.testing.assert_allclose(ds_history["train_loss_history"].values, [9.0, 8.0, 5.0, 4.0, 3.0])


def test_aggregate_pads_history_of_seed_stopped_early(tmp_path):
    """Seed 0 validates 3 epochs and seed 1 stops after 2: the case result holds 3 epochs, the third NaN for seed 1"""
    seed_val_losses = {0: [0.9, 0.5, 0.7], 1: [0.8, 0.6]}
    per_seed = {}
    for seed, val_losses in seed_val_losses.items():
        seed_dir = tmp_path / f"seed_{seed}"
        history_logger = SeedHistoryLogger(seed_dir)
        for epoch, val_loss in enumerate(val_losses, start=1):
            _log_validated_epoch(history_logger, epoch, val_loss)
        result_ds = _result_ds(float(seed), float(seed))
        best_val_loss = min(val_losses)
        seed_ds = with_seed_attrs(result_ds, val_loss=best_val_loss)
        ds_history = _seed_history(seed_dir)
        per_seed[seed] = seed_ds.merge(ds_history)

    out = aggregate_seed_results(per_seed)

    val_loss_history = out["val_loss_history"].transpose(SEED_DIM, EPOCH_DIM)
    np.testing.assert_allclose(val_loss_history.values, [[0.9, 0.5, 0.7], [0.8, 0.6, np.nan]])
    assert out[EPOCH_DIM].values.tolist() == [1, 2, 3]
    assert out["error_abs_ts"].sizes[SEED_DIM] == 2


def test_seed_result_reads_the_best_checkpoint(tmp_path):
    """Seed result holds the test result of the best checkpoint, its epoch and validation loss, and the history of the seed"""
    best_ds = _result_ds(0.0, 7.0)
    step_losses = {7: 0.1, 9: 0.5}
    history_logger = SeedHistoryLogger(tmp_path)
    for epoch, val_loss in step_losses.items():
        _log_validated_epoch(history_logger, epoch, val_loss)
    manager = SimpleNamespace(metrics=lambda step: {"loss": step_losses[step]}, best_step=lambda: 7, directory=tmp_path)
    trainer = SimpleNamespace(checkpoint_manager=manager)

    out = seed_result(trainer, {"test/study_results": best_ds})

    aggregated = aggregate_seed_results({4: out})
    assert aggregated.attrs[BEST_SEED_ATTR] == 4
    assert aggregated[SEED_BEST_EPOCH_VAR].values.tolist() == [7]
    np.testing.assert_allclose(aggregated[SEED_VAL_LOSS_VAR].values, [0.1])
    np.testing.assert_allclose(aggregated["val_loss_history"].sel({SEED_DIM: 4}).values, [0.1, 0.5])
    np.testing.assert_allclose(aggregated["error_abs_ts"].sel({SEED_DIM: 4}).values, best_ds["error_abs_ts"].values)


def test_case_result_names_code_of_every_seed(tmp_path, monkeypatch):
    """Seed 0 trains 2 epochs on commit a, resumes for epoch 3 on commit b, and is tested again on commit c, seed 1 only knows commit a"""
    code = {name: {"transport_study": name} for name in ("a", "b", "c")}
    seed_epochs = {0: (("a", (1, 2)), ("b", (3,))), 1: (("a", (1,)),)}
    seed_test_code = {0: "c", 1: "a"}
    per_seed = {}
    for seed, runs in seed_epochs.items():
        seed_dir = tmp_path / f"seed_{seed}"
        for run_code, epochs in runs:
            monkeypatch.setattr(seed_results, "code_commits", lambda run_code=run_code: code[run_code])
            history_logger = SeedHistoryLogger(seed_dir)
            # The checkout changes while the run goes on
            monkeypatch.setattr(seed_results, "code_commits", lambda: {"transport_study": "later"})
            for epoch in epochs:
                _log_validated_epoch(history_logger, epoch, 0.5)
        monkeypatch.setattr(seed_results, "code_commits", lambda seed=seed: code[seed_test_code[seed]])
        manager = SimpleNamespace(metrics=lambda step: {"loss": 0.5}, best_step=lambda: 1, directory=seed_dir)
        trainer = SimpleNamespace(checkpoint_manager=manager)
        per_seed[seed] = seed_result(trainer, {"test/study_results": _result_ds(0.0, 7.0)})

    result_path = tmp_path / "result.nc"
    case_ds = aggregate_seed_results(per_seed)
    write_netcdf_atomic(case_ds, result_path)
    case_ds_read = xr.load_dataset(result_path)

    training_code = [json.loads(text) for text in case_ds_read[SEED_TRAINING_CODE_VAR].values]
    test_code = [json.loads(text) for text in case_ds_read[SEED_TEST_CODE_VAR].values]
    assert training_code == [[code["a"], code["b"]], [code["a"]]]
    assert test_code == [code["c"], code["a"]]


def test_result_file_compressed_without_loss(tmp_path):
    """Every value, type, and attr of a result comes back from the file, NaN and text included, and the file is smaller than its arrays"""
    errors = np.random.default_rng(0).normal(size=(200, 300)).astype(np.float32)
    errors[50:] = np.nan
    ds = xr.Dataset(
        {
            "error_abs_ts": (("shot", "time_idx"), errors),
            "error_diverged_ts": (("shot", "time_idx"), np.isnan(errors)),
            "ds_source": ("shot", ["cmod"] * 200),
            "n_shots": 200,
        },
        coords={"shot": np.arange(200)},
        attrs={BEST_SEED_ATTR: 1},
    )
    result_path = tmp_path / "result.nc"

    write_netcdf_atomic(ds, result_path)
    ds_read = xr.load_dataset(result_path)

    xr.testing.assert_identical(ds_read, ds)
    assert {name: da.dtype for name, da in ds_read.items()} == {name: da.dtype for name, da in ds.items()}
    file_stat = result_path.stat()
    assert file_stat.st_size < 0.5 * errors.nbytes


def _stub_train_config(**updates) -> TrainConfig:
    """A TrainConfig carrying only what launch_train reads, with updates on top."""
    config_fields = {
        "project": "stub_project",
        "train_run_builder": "stub.module.StubTRB",
        "max_epochs": 3,
        "epochs_per_val": 1,
        "dataloader_config": {"shuffle_seed": 0},
        "model_init_config": {"prng_seed": 42},
        "loss_config": {},
        "optimizer_config": {},
    }
    return TrainConfig(**{**config_fields, **updates})


def _capture_launch_train(monkeypatch) -> dict[str, TrainConfig]:
    """Swap the serial launch_train for one recording its train config under "train"."""
    captured: dict[str, TrainConfig] = {}

    def fake_launch_train(train_config, logger):
        captured["train"] = train_config
        return None, None, None, None, None

    monkeypatch.setattr(study_module, "launch_train", fake_launch_train)
    return captured


def test_launch_train_seeds_its_init_shuffle_and_checkpoint_dir(make_stub_study, monkeypatch):
    """Each seed trains its own initialization and shuffle into its own checkpoint dir, keeping one checkpoint,
    and sweep trials keep one checkpoint too.
    A new sweep carries the stamp of the config lock, without which no pass would find it again."""
    case = StubCase("case.stub")
    study = make_stub_study([case], num_seeds=4)
    base_config = _stub_train_config()
    monkeypatch.setattr(study, "make_train_config", lambda _case: base_config)
    captured = _capture_launch_train(monkeypatch)
    study.launch_train(case, 3, enable_parallelism=False)
    seeded_config = captured["train"]
    assert seeded_config.model_init_config["prng_seed"] == 3
    assert seeded_config.dataloader_config["shuffle_seed"] == 3
    assert seeded_config.checkpoint_dir == str(study.seed_model_dir(case, 3))
    assert seeded_config.checkpoint_max_to_keep == 1

    def fake_launch_agent(train_config, sweep_id, kwargs_agent=None):
        captured["sweep"] = train_config

    def fake_create_sweep(sweep_config, entity, project):
        captured["sweep_config"] = sweep_config
        return "stub-sweep-id"

    monkeypatch.setattr(study_module, "get_sweep_id", lambda _project, _stamp: None)
    monkeypatch.setattr(study, "sweep_config", lambda _model_type: {"method": "bayes"})
    monkeypatch.setattr(study_module.wandb, "sweep", fake_create_sweep)
    monkeypatch.setattr(study_module, "launch_agent", fake_launch_agent)
    study.launch_sweep(case, enable_parallelism=False)
    assert captured["sweep"].checkpoint_max_to_keep == 1
    assert captured["sweep_config"] == {"method": "bayes", SWEEP_STAMP_KEY: study.lock.stamp}


def _train_seed(study, case, seed: int, epoch_losses: dict[int, float]) -> int:
    """Save one seed's checkpoints as training would, then write its seed result. Returns its best epoch."""
    manager = create_default_checkpoint_manager(study.seed_model_dir(case, seed), max_to_keep=1, checkpoint_format=CHECKPOINT_FORMAT)
    for epoch, loss in epoch_losses.items():
        # Each checkpoint's weights tag the seed and the epoch
        weights = jnp.full((2,), 10.0 * seed + epoch)
        state = TrainState(step=epoch, epoch=epoch, model=_TinyModel(w=weights), opt_state={"dummy": jnp.zeros(1)})
        save_train_state(state, manager, loss=loss)
    best_epoch = min(epoch_losses, key=epoch_losses.__getitem__)
    seed_ds = with_seed_attrs(_result_ds(float(seed), float(seed)), val_loss=epoch_losses[best_epoch], best_epoch=best_epoch)
    write_netcdf_atomic(seed_ds, study.seed_result_path(case, seed))
    return best_epoch


def _path_names(directory: Path) -> list[str]:
    """Sorted names of the entries of a dir"""
    return sorted(path.name for path in directory.iterdir())


def test_merge_keeps_best_checkpoint_of_each_seed(make_stub_study):
    """Merge of a case with 2 trained seeds

    Before the merge:
    - each seed dir holds its best checkpoint (epoch 2) and its resume checkpoint (epoch 3)
    - seed 1 has the lower validation loss, so it is the best seed

    The merge then:
    1. copies the epoch 2 checkpoint of seed 1 up into the case dir, where unseeded restores read
    2. deletes epoch 3 from each seed dir, so each keeps its best checkpoint alone
    3. writes the case result and deletes the seed results

    After it the case dir holds checkpoint 2, seed_0/ and seed_1/ each holding their checkpoint 2,
    and a restore of the case dir reads its checkpoint 2 and skips the seed dirs.
    """
    case = StubCase("case.merge")
    study = make_stub_study([case], num_seeds=2)
    seed_best_epochs = {
        0: _train_seed(study, case, 0, {1: 0.9, 2: 0.4, 3: 0.6}),
        1: _train_seed(study, case, 1, {1: 0.8, 2: 0.3, 3: 0.5}),
    }

    study.merge_seed_results(case)

    # 1. The best checkpoint of the best seed sits in the case dir beside the seed dirs
    model_dir = study.trained_model_dir(case)
    best_checkpoint_path = checkpoint_step_path(model_dir, seed_best_epochs[1], CHECKPOINT_FORMAT)
    assert _path_names(model_dir) == [best_checkpoint_path.name, "seed_0", "seed_1"]
    # 2. Each seed dir keeps its best checkpoint alone
    for seed, best_epoch in seed_best_epochs.items():
        seed_model_dir = study.seed_model_dir(case, seed)
        seed_best_checkpoint_path = checkpoint_step_path(seed_model_dir, best_epoch, CHECKPOINT_FORMAT)
        assert _path_names(seed_model_dir) == [seed_best_checkpoint_path.name]
    # 3. The case result names the best seed and the seed results are gone
    result_ds = xr.load_dataset(study.result_path(case))
    assert result_ds.attrs[BEST_SEED_ATTR] == 1
    assert not study.seed_result_path(case, 0).exists()
    assert not study.seed_result_path(case, 1).exists()
    # The restore reads the copied-up checkpoint, the weights of seed 1
    restored = restore_from_checkpoint(_TinyModel(w=jnp.zeros(2)), model_dir)
    assert float(restored.w[0]) == 10.0 * 1 + seed_best_epochs[1]


def test_interrupted_merge_reruns_cleanly(make_stub_study):
    """A merge cut short after copying the best checkpoint up and pruning one seed dir finishes on the next pass"""
    case = StubCase("case.rerun")
    study = make_stub_study([case], num_seeds=2)
    seed_best_epochs = {
        0: _train_seed(study, case, 0, {1: 0.2, 2: 0.7}),
        1: _train_seed(study, case, 1, {1: 0.9, 2: 0.8, 3: 0.95}),
    }
    model_dir = study.trained_model_dir(case)
    best_seed_model_dir = study.seed_model_dir(case, 0)
    seed_checkpoint_path = checkpoint_step_path(best_seed_model_dir, seed_best_epochs[0], CHECKPOINT_FORMAT)
    best_checkpoint_path = checkpoint_step_path(model_dir, seed_best_epochs[0], CHECKPOINT_FORMAT)
    shutil.copy2(seed_checkpoint_path, best_checkpoint_path)
    resume_checkpoint_path = checkpoint_step_path(best_seed_model_dir, 2, CHECKPOINT_FORMAT)
    resume_checkpoint_path.unlink()

    study.merge_seed_results(case)

    assert study.result_path(case).exists()
    assert _path_names(model_dir) == [best_checkpoint_path.name, "seed_0", "seed_1"]
    for seed, best_epoch in seed_best_epochs.items():
        seed_model_dir = study.seed_model_dir(case, seed)
        seed_best_checkpoint_path = checkpoint_step_path(seed_model_dir, best_epoch, CHECKPOINT_FORMAT)
        assert _path_names(seed_model_dir) == [seed_best_checkpoint_path.name]


@pytest.mark.parametrize("unseen_seed", [1, 0])
def test_merge_waits_for_unseen_seed_checkpoint_until_grace_passes(make_stub_study, tmp_path, unseen_seed):
    """A seed result whose checkpoint this node does not see yet holds the merge, which changes nothing until the file appears.

    Seed 1 is the best seed, whose checkpoint the merge copies up.
    The checkpoint of seed 0 is the one seed 0 of a case restoring this one reads.
    Once the seed result is older than RELAUNCH_GRACE_S the checkpoint is lost and the merge raises.
    """
    case = StubCase("case.unseen")
    study = make_stub_study([case], num_seeds=2)
    seed_best_epochs = {
        0: _train_seed(study, case, 0, {1: 0.9, 2: 0.4, 3: 0.6}),
        1: _train_seed(study, case, 1, {1: 0.8, 2: 0.3, 3: 0.5}),
    }
    unseen_seed_model_dir = study.seed_model_dir(case, unseen_seed)
    unseen_checkpoint_path = checkpoint_step_path(unseen_seed_model_dir, seed_best_epochs[unseen_seed], CHECKPOINT_FORMAT)
    hidden_checkpoint_path = tmp_path / "hidden_checkpoint"
    os.rename(unseen_checkpoint_path, hidden_checkpoint_path)
    model_dir = study.trained_model_dir(case)
    model_paths_before = set(model_dir.rglob("*"))

    study.merge_seed_results(case)

    model_paths_held = set(model_dir.rglob("*"))
    assert not study.result_path(case).exists()
    assert model_paths_held == model_paths_before
    assert study.pending_seeds(case) == []

    unseen_seed_result_path = study.seed_result_path(case, unseen_seed)
    time_now = time.time()
    time_written = time_now - 2 * RELAUNCH_GRACE_S
    os.utime(unseen_seed_result_path, (time_written, time_written))
    with pytest.raises(FileNotFoundError, match=unseen_checkpoint_path.name):
        study.merge_seed_results(case)
    model_paths_raised = set(model_dir.rglob("*"))
    assert model_paths_raised == model_paths_before

    os.rename(hidden_checkpoint_path, unseen_checkpoint_path)
    study.merge_seed_results(case)

    result_path = study.result_path(case)
    result_ds = xr.load_dataset(result_path)
    assert result_ds.attrs[BEST_SEED_ATTR] == 1
    best_checkpoint_path = checkpoint_step_path(model_dir, seed_best_epochs[1], CHECKPOINT_FORMAT)
    assert best_checkpoint_path.exists()
    assert unseen_checkpoint_path.exists()


def test_merged_case_without_result_tests_each_seed_and_trains_nothing(make_stub_study, monkeypatch):
    """Launch of the seeds of a case whose result file was deleted after its merge, as clean_results does

    Before the launch:
    - 2 seeds are trained and merged, so the case dir holds the copy of the best checkpoint of seed 1
    - the result file is deleted

    The launch of each seed then tests the kept best checkpoint of its seed dir, and the training launcher is never called.
    After the second merge the case has its result again and no file of the model dir was written.
    """
    case = StubCase("case.retest")
    study = make_stub_study([case], num_seeds=2)
    _train_seed(study, case, 0, {1: 0.9, 2: 0.4, 3: 0.6})
    _train_seed(study, case, 1, {1: 0.8, 2: 0.3, 3: 0.5})
    study.merge_seed_results(case)
    result_path = study.result_path(case)
    result_path.unlink()
    model_dir = study.trained_model_dir(case)
    model_mtimes_before = {path: path.stat().st_mtime_ns for path in model_dir.rglob("*") if path.is_file()}
    base_config = _stub_train_config()
    monkeypatch.setattr(study, "make_train_config", lambda _case: base_config)

    def refuse_training(train_config):
        raise AssertionError("a seed of a merged case was trained")

    def fake_tested_seed_result(train_config):
        # The seed result of the best checkpoint the seed dir holds, as tested_seed_result reads it
        manager = create_default_checkpoint_manager(train_config.checkpoint_dir, max_to_keep=1, checkpoint_format=CHECKPOINT_FORMAT)
        best_epoch = manager.best_step()
        best_metrics = manager.metrics(best_epoch)
        seed = float(train_config.model_init_config["prng_seed"])
        test_ds = _result_ds(seed, seed)
        return with_seed_attrs(test_ds, val_loss=best_metrics["loss"], best_epoch=best_epoch)

    monkeypatch.setattr(study_module, "launch_train", refuse_training)
    monkeypatch.setattr(study_module, "tested_seed_result", fake_tested_seed_result)

    for seed in range(2):
        study.launch_train(case, seed, enable_parallelism=False)
    study.merge_seed_results(case)

    result_ds = xr.load_dataset(result_path)
    assert result_ds.attrs[BEST_SEED_ATTR] == 1
    assert result_ds[SEED_BEST_EPOCH_VAR].values.tolist() == [2, 2]
    model_mtimes_after = {path: path.stat().st_mtime_ns for path in model_dir.rglob("*") if path.is_file()}
    assert model_mtimes_after == model_mtimes_before


def test_seed_restores_same_seed_of_twin_and_submodules(make_stub_study, monkeypatch):
    """Seed s of a case restores seed s of its transfer_pretrain twin and of each submodule prereq, not their best seed.

    Before the launch:
    - the twin and the submodule each train 2 seeds, with weights 10 x seed + epoch
    - seed 0's best checkpoint is epoch 2 (weights 2), seed 1's is epoch 1 (weights 11)
    - seed 1 has the lower validation loss, so each merge copies seed 1's checkpoint up into the case dir
    - so each case dir holds 1/ (weights 11), seed_0/2/ (weights 2) and seed_1/1/ (weights 11)
    - the consumer's train config points transfer_checkpoint and the submodule checkpoint_dir at the two case dirs,
      as make_train_config builds them

    The launch of the consumer's seed 0 then:
    1. repoints transfer_checkpoint at the twin's seed_0/
    2. repoints the submodule checkpoint_dir at the submodule's seed_0/

    Restoring from both repointed dirs gives weights 2, seed 0's, never 11, the merged best.
    """
    twin = StubCase("case.twin")
    submodule = StubCase("case.submodule")
    case = StubCase("case.finetune")
    study = make_stub_study([twin, submodule, case], num_seeds=2)
    for prereq in (twin, submodule):
        seed_0_best_epoch = _train_seed(study, prereq, 0, {1: 0.9, 2: 0.4})
        _train_seed(study, prereq, 1, {1: 0.3, 2: 0.5})
        study.merge_seed_results(prereq)
    submodule_config = _stub_train_config(checkpoint_dir=str(study.trained_model_dir(submodule)))
    model_init_config = {
        "prng_seed": 42,
        "transfer_checkpoint": str(study.trained_model_dir(twin)),
        "submodules": {"p_oh_predictor": submodule_config},
    }
    base_config = _stub_train_config(model_init_config=model_init_config)
    monkeypatch.setattr(study, "make_train_config", lambda _case: base_config)
    captured = _capture_launch_train(monkeypatch)

    study.launch_train(case, 0, enable_parallelism=False)

    seeded_init_config = captured["train"].model_init_config
    template = _TinyModel(w=jnp.zeros(2))
    # 1. The twin restore reads seed 0's checkpoint
    restored_twin = restore_from_checkpoint(template, seeded_init_config["transfer_checkpoint"])
    # 2. The submodule restore reads seed 0's checkpoint
    seeded_submodule_dir = seeded_init_config["submodules"]["p_oh_predictor"].checkpoint_dir
    restored_submodule = restore_from_checkpoint(template, seeded_submodule_dir)
    assert float(restored_twin.w[0]) == seed_0_best_epoch
    assert float(restored_submodule.w[0]) == seed_0_best_epoch
