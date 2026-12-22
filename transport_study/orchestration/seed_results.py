"""Case results over independently seeded training runs.

Every production case trains config.num_seeds times.
Seed s sets the model initialization and the training shuffle (Study.launch_train),
restores seed s of every case it restores from (its transfer_pretrain twin, its submodule prereqs),
keeps its best-by-val-loss checkpoint beside the one it resumes from, and writes the test results of the best (seed_result).
It also writes its validation history to one file beside its checkpoints (SeedHistoryLogger), which its seed result carries on an epoch dim.
Once every seed has finished, Study.merge_seed_results combines them into the case result (aggregate_seed_results),
which keeps every test error variable and the validation history of each seed on a seed dim.
The merge keeps the best checkpoint of every seed, which seed s of every case restoring the case reads, and its history file.
Every case score then comes in three values (seed_statistics):
the best seed's (lowest validation loss), the mean over the seeds and the std over them,
the run-to-run spread a difference between cases has to beat.
"""

import json
from pathlib import Path

import numpy as np
import xarray as xr
from popsim.ml import TrainConfig, Trainer
from popsim.ml.checkpointing import CheckpointFormat, saved_checkpoint_steps
from popsim.ml.launch import build_train_run, get_train_run_builder_class
from popsim.ml.loggers import LoggerBase

from transport_study.orchestration.config_lock import code_commits

# The seeds of a case result, its coordinate holds the seed numbers
SEED_DIM = "seed"
# Attrs of one seed's result, the epoch of its best checkpoint and that checkpoint's validation loss
SEED_BEST_EPOCH_ATTR = "seed_best_epoch"
SEED_VAL_LOSS_ATTR = "seed_val_loss"
# Attrs of one seed's result, the code it is the work of as JSON (config_lock.code_commits):
# a list of every code state its epochs were trained on, more than one when a resumed run found other code, and the code that tested it
SEED_TRAINING_CODE_ATTR = "seed_training_code"
SEED_TEST_CODE_ATTR = "seed_test_code"
# Attr of a case result, the seed with the lowest validation loss
BEST_SEED_ATTR = "result_best_seed"
# Variables of a case result on SEED_DIM, each seed's best epoch, validation loss, and code
SEED_BEST_EPOCH_VAR = "seed_best_epoch"
SEED_VAL_LOSS_VAR = "seed_val_loss"
SEED_TRAINING_CODE_VAR = "seed_training_code"
SEED_TEST_CODE_VAR = "seed_test_code"
# File of the validation history of a seed, beside its checkpoints, one JSON row per validation
SEED_HISTORY_FILE = "history.jsonl"
# Dim of the validation history, its coordinate the completed epochs of each validation
EPOCH_DIM = "epoch"
# Variables of the validation history by the key of a history row:
# the validation loss of the averaged model,
# and the training loss of the last step and the wall time [s] of the epoch that ended with the validation
SEED_HISTORY_VARS = {"val_loss": "val_loss_history", "train_loss": "train_loss_history", "epoch_time_s": "epoch_time_history"}
# Key of a history row for the code_commits of the run that trained the epoch
CODE_ROW_KEY = "code_commits"


def _history_rows(history_path: Path) -> list[dict]:
    """Rows of a history file, in the order of their epochs"""
    history_text = history_path.read_text()
    return [json.loads(line) for line in history_text.splitlines()]


class SeedHistoryLogger(LoggerBase):
    """Write the validation history of a training run to the history file of its seed.

    A row holds the completed epochs of a validation, its loss,
    the training loss of the last step and the wall time of the epoch that ended with it,
    and the code of the run that trained it.
    The file is written whole at every validation, through a temporary file, so it never holds a partial row.
    A run that resumes or starts again continues the rows of the file,
    and a row it logs replaces every row at the same or a later epoch.
    """

    # The training metrics of an epoch are logged only when it validates, so every row holds both
    log_at_val_cadence = True

    def __init__(self, seed_model_dir: Path | str):
        self._history_path = Path(seed_model_dir) / SEED_HISTORY_FILE
        self._rows: list[dict] = []
        if self._history_path.exists():
            self._rows = _history_rows(self._history_path)
        self._epoch_train_values: dict[str, float] = {}
        # Read before the training, since the checkout may change while the run goes on with the code it imported
        self._code_commits = code_commits()

    def log(self, dictionary):
        if "train/epoch" in dictionary:
            train_loss = dictionary.get("train/loss", np.nan)
            epoch_time = dictionary["train/epoch_time"]
            self._epoch_train_values = {"train_loss": float(train_loss), "epoch_time_s": float(epoch_time)}
        if "val/epoch" not in dictionary:
            return
        epoch = int(dictionary["val/epoch"])
        val_loss = dictionary["val/loss"]["mean"]
        row = {"epoch": epoch, "val_loss": float(val_loss), **self._epoch_train_values, CODE_ROW_KEY: self._code_commits}
        rows_before = [row_before for row_before in self._rows if row_before["epoch"] < epoch]
        self._rows = [*rows_before, row]
        row_lines = [json.dumps(history_row) for history_row in self._rows]
        history_text = "\n".join(row_lines) + "\n"
        tmp_name = self._history_path.name + ".tmp"
        tmp_path = self._history_path.with_name(tmp_name)
        self._history_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_text(history_text)
        tmp_path.replace(self._history_path)


def _seed_history(seed_model_dir: Path | str) -> xr.Dataset:
    """Validation history of a seed on EPOCH_DIM (SEED_HISTORY_VARS), read from the history file beside its checkpoints

    Raises FileNotFoundError when the seed dir holds no history file.
    """
    history_path = Path(seed_model_dir) / SEED_HISTORY_FILE
    rows = _history_rows(history_path)
    row_epochs = [row["epoch"] for row in rows]
    epochs = np.array(row_epochs, dtype=int)
    history_vars = {}
    for row_key, var_name in SEED_HISTORY_VARS.items():
        row_values = [row[row_key] for row in rows]
        history_vars[var_name] = (EPOCH_DIM, np.array(row_values, dtype=float))
    return xr.Dataset(history_vars, coords={EPOCH_DIM: epochs})


def _training_code(seed_model_dir: Path | str) -> list[dict[str, str]]:
    """Return every code state the epochs of a seed were trained on, in the order of the epochs, from the history file beside its checkpoints"""
    history_path = Path(seed_model_dir) / SEED_HISTORY_FILE
    code_states = []
    for row in _history_rows(history_path):
        if row[CODE_ROW_KEY] not in code_states:
            code_states.append(row[CODE_ROW_KEY])
    return code_states


def seed_result(trainer: Trainer, result_dict: dict) -> xr.Dataset:
    """Test results of the best checkpoint of one seed, with its epoch, its validation loss, and its code as attrs.

    result_dict holds the test results of that checkpoint under "test/study_results", as Trainer.train returns them.
    The validation history of the seed is read from the history file beside its checkpoints.
    """
    manager = trainer.checkpoint_manager
    best_epoch = manager.best_step()
    best_metrics = manager.metrics(best_epoch)
    seed_ds = result_dict["test/study_results"].copy()
    seed_ds.attrs[SEED_BEST_EPOCH_ATTR] = int(best_epoch)
    seed_ds.attrs[SEED_VAL_LOSS_ATTR] = float(best_metrics["loss"])
    training_code = _training_code(manager.directory)
    seed_ds.attrs[SEED_TRAINING_CODE_ATTR] = json.dumps(training_code)
    # Read once per process, so of a process that trained the seed too it is the code before the training
    test_code = code_commits()
    seed_ds.attrs[SEED_TEST_CODE_ATTR] = json.dumps(test_code)
    ds_history = _seed_history(manager.directory)
    return seed_ds.merge(ds_history)


def seeds_merged(case_model_dir: Path | str, checkpoint_format: CheckpointFormat) -> bool:
    """Whether the seeds of a case are trained and merged, read from the model dir of the case alone

    Study.merge_seed_results copies the best checkpoint of the best seed up into that dir, and nothing else writes a checkpoint there.
    A seed of such a case is never trained again:
    without a result file its job tests the kept best checkpoint of the seed (tested_seed_result).
    """
    merged_epochs = saved_checkpoint_steps(case_model_dir, checkpoint_format)
    return len(merged_epochs) > 0


def tested_seed_result(train_config: TrainConfig) -> xr.Dataset:
    """Test the best checkpoint of a trained seed again and return its seed result, without training

    Builds the run of the seed, restores the best checkpoint of its checkpoint dir, and runs the test suite on the test set,
    the steps Trainer.train takes after its last epoch.
    The job may run on another device than the one the seed trained on, so the result matches the first within float tolerance.
    Raises FileNotFoundError when the checkpoint dir holds no validated checkpoint or no history file.
    """
    # Read before the test for seed_result, which finds it cached
    code_commits()
    trainer, _, _, test_dl = build_train_run(train_config)
    trainer.restore_best_checkpoint()
    train_run_builder = get_train_run_builder_class(train_config.train_run_builder)
    test_eval_suite = train_run_builder.get_test_eval_suite(train_config.test_eval_suite_config)
    test_results = trainer.run_evals(test_dl, eval_suite=test_eval_suite)
    result_dict = {f"test/{name}": value for name, value in test_results.items()}
    return seed_result(trainer, result_dict)


def lowest_val_loss_seed(per_seed: dict[int, xr.Dataset]) -> int:
    """The seed whose best checkpoint has the lowest validation loss.

    Every loss is finite: popsim ranks a checkpoint only by a finite validation loss,
    and a seed without a ranked checkpoint raises before it writes a result.
    """
    val_losses = {seed: float(seed_ds.attrs[SEED_VAL_LOSS_ATTR]) for seed, seed_ds in per_seed.items()}
    return min(val_losses, key=val_losses.__getitem__)


def aggregate_seed_results(per_seed: dict[int, xr.Dataset]) -> xr.Dataset:
    """Combine the seed results of one case into its case result.

    Every data variable whose name contains "error" is stacked over the seeds on SEED_DIM, in seed order,
    stored as float32 to bound the file size.
    Prediction and target variables stay the best seed's:
    a mean over seeds of predicted trajectories would be smoother than any actual model
    and mislead the case report plots, which rank by the best seed's errors to match.
    The best epoch, validation loss, and code of each seed are placed on SEED_DIM too, the best seed in the BEST_SEED_ATTR attr.
    The validation history of every seed is stacked on SEED_DIM as well, NaN at the epochs a seed did not validate.
    """
    best_seed = lowest_val_loss_seed(per_seed)
    seeds = sorted(per_seed)
    out = per_seed[best_seed].copy()
    for name in [str(var) for var in out.data_vars]:
        if "error" not in name:
            continue
        stacked = xr.concat([per_seed[seed][name] for seed in seeds], dim=SEED_DIM)
        out[name] = stacked.astype(np.float32)
    history_names = [str(name) for name, da in out.data_vars.items() if EPOCH_DIM in da.dims]
    if len(history_names) > 0:
        # The seeds stop at different epochs, so the epochs of the case are those of every seed
        seed_histories = [per_seed[seed][history_names] for seed in seeds]
        ds_history = xr.concat(seed_histories, dim=SEED_DIM, join="outer")
        out_without_history = out.drop_dims(EPOCH_DIM)
        out = out_without_history.merge(ds_history)
    best_epochs = [per_seed[seed].attrs[SEED_BEST_EPOCH_ATTR] for seed in seeds]
    val_losses = [per_seed[seed].attrs[SEED_VAL_LOSS_ATTR] for seed in seeds]
    out[SEED_BEST_EPOCH_VAR] = (SEED_DIM, np.array(best_epochs, dtype=int))
    out[SEED_VAL_LOSS_VAR] = (SEED_DIM, np.array(val_losses, dtype=float))
    out[SEED_TRAINING_CODE_VAR] = (SEED_DIM, [per_seed[seed].attrs[SEED_TRAINING_CODE_ATTR] for seed in seeds])
    out[SEED_TEST_CODE_VAR] = (SEED_DIM, [per_seed[seed].attrs[SEED_TEST_CODE_ATTR] for seed in seeds])
    out = out.assign_coords({SEED_DIM: seeds})
    seed_attrs = (SEED_BEST_EPOCH_ATTR, SEED_VAL_LOSS_ATTR, SEED_TRAINING_CODE_ATTR, SEED_TEST_CODE_ATTR)
    out.attrs = {key: value for key, value in out.attrs.items() if key not in seed_attrs}
    out.attrs[BEST_SEED_ATTR] = int(best_seed)
    return out


def seed_statistics(per_seed: xr.Dataset, best_seed: int) -> xr.Dataset:
    """The three values of every variable of per_seed on SEED_DIM, one case score per seed.

    <name> is the mean over the seeds, <name>_best the best seed's value
    and <name>_seed_std the sample std over the seeds (ddof 1, the seeds are independent runs).
    The mean and std skip a seed whose score is NaN.
    """
    out = {}
    for name, per_seed_values in per_seed.data_vars.items():
        out[name] = per_seed_values.mean(SEED_DIM)
        out[f"{name}_best"] = per_seed_values.sel({SEED_DIM: best_seed}, drop=True)
        out[f"{name}_seed_std"] = per_seed_values.std(SEED_DIM, ddof=1)
    return xr.Dataset(out)
