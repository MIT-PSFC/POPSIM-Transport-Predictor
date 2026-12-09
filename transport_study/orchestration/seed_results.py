"""Case results over independently seeded training runs.

Every production case trains config.num_seeds times.
Seed s sets the model initialization and the training shuffle (Study.launch_train),
restores seed s of every case it restores from (its transfer_pretrain twin, its submodule prereqs),
keeps its best-by-val-loss checkpoint beside the one it resumes from, and writes the test results of the best (seed_result).
Once every seed has finished, Study.merge_seed_results combines them into the case result (aggregate_seed_results),
which keeps every test error variable of each seed on a seed dim.
The merge keeps the best checkpoint of every seed, which seed s of every case restoring the case reads.
Every case score then comes in three values (seed_statistics):
the best seed's (lowest validation loss), the mean over the seeds and the std over them,
the run-to-run spread a difference between cases has to beat.
"""

from pathlib import Path

import numpy as np
import xarray as xr
from popsim.ml import TrainConfig, Trainer
from popsim.ml.checkpointing import CheckpointFormat, saved_checkpoint_steps
from popsim.ml.launch import build_train_run, get_train_run_builder_class

# The seeds of a case result, its coordinate holds the seed numbers
SEED_DIM = "seed"
# Attrs of one seed's result, the epoch of its best checkpoint and that checkpoint's validation loss
SEED_BEST_EPOCH_ATTR = "seed_best_epoch"
SEED_VAL_LOSS_ATTR = "seed_val_loss"
# Attr of a case result, the seed with the lowest validation loss
BEST_SEED_ATTR = "result_best_seed"
# Variables of a case result on SEED_DIM, each seed's best epoch and validation loss
SEED_BEST_EPOCH_VAR = "seed_best_epoch"
SEED_VAL_LOSS_VAR = "seed_val_loss"


def seed_result(trainer: Trainer, result_dict: dict) -> xr.Dataset:
    """The test results of one seed's best checkpoint, with its epoch and validation loss as attrs.

    result_dict holds the test results of that checkpoint under "test/study_results", as Trainer.train returns them.
    """
    manager = trainer.checkpoint_manager
    best_epoch = manager.best_step()
    best_metrics = manager.metrics(best_epoch)
    seed_ds = result_dict["test/study_results"].copy()
    seed_ds.attrs[SEED_BEST_EPOCH_ATTR] = int(best_epoch)
    seed_ds.attrs[SEED_VAL_LOSS_ATTR] = float(best_metrics["loss"])
    return seed_ds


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
    Raises FileNotFoundError when the checkpoint dir holds no validated checkpoint.
    """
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
    Each seed's best epoch and validation loss land on SEED_DIM too, the best seed in the BEST_SEED_ATTR attr.
    """
    best_seed = lowest_val_loss_seed(per_seed)
    seeds = sorted(per_seed)
    out = per_seed[best_seed].copy()
    for name in [str(var) for var in out.data_vars]:
        if "error" not in name:
            continue
        stacked = xr.concat([per_seed[seed][name] for seed in seeds], dim=SEED_DIM)
        out[name] = stacked.astype(np.float32)
    best_epochs = [per_seed[seed].attrs[SEED_BEST_EPOCH_ATTR] for seed in seeds]
    val_losses = [per_seed[seed].attrs[SEED_VAL_LOSS_ATTR] for seed in seeds]
    out[SEED_BEST_EPOCH_VAR] = (SEED_DIM, np.array(best_epochs, dtype=int))
    out[SEED_VAL_LOSS_VAR] = (SEED_DIM, np.array(val_losses, dtype=float))
    out = out.assign_coords({SEED_DIM: seeds})
    out.attrs = {key: value for key, value in out.attrs.items() if key not in (SEED_BEST_EPOCH_ATTR, SEED_VAL_LOSS_ATTR)}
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
