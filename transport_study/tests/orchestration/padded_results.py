"""Result files with a padded rollout tail, shared by the tests of the analysis that must skip it."""

import jax.numpy as jnp
import numpy as np
import xarray as xr
from popsim.ml.utils import pad_time_with_epsilon

from transport_study import EPISODE_DIM, TIME_COORD, TIME_DIM
from transport_study.orchestration.seed_results import aggregate_seed_results
from transport_study.tests.stubs import with_seed_attrs

N_PAD_REPEATS = 20


def popsim_padded_time(time_real: np.ndarray, n_pad_repeats: int) -> np.ndarray:
    """time_real followed by n_pad_repeats padded times, as the popsim loaders pad the end of a sample"""
    time_tail = np.full(n_pad_repeats, time_real[-1])
    time_repeated = np.concatenate([time_real, time_tail])
    time_padded = pad_time_with_epsilon(jnp.asarray(time_repeated))
    return np.asarray(time_padded)


def padded_result(errors_real: np.ndarray, time_real: np.ndarray, shot: int) -> xr.Dataset:
    """One-shot, one-seed result file whose final timeslice repeats N_PAD_REPEATS times, as the rollout batches pad"""
    errors_tail = np.full(N_PAD_REPEATS, errors_real[-1])
    errors = np.concatenate([errors_real, errors_tail])
    time = popsim_padded_time(time_real, N_PAD_REPEATS)
    dims = (EPISODE_DIM, TIME_DIM)
    step_ds = xr.Dataset(
        {
            "error_abs_ts": (dims, errors[None, :]),
            "error_rel_ts": (dims, 0.1 * errors[None, :]),
            "error_diverged_ts": (dims, np.zeros((1, errors.size))),
            "error_abs_shot": ((EPISODE_DIM,), [1.0]),
            "error_rel_shot": ((EPISODE_DIM,), [0.1]),
            TIME_COORD: (dims, time[None, :]),
        },
        coords={EPISODE_DIM: [shot]},
    ).assign_coords(ds_source=(EPISODE_DIM, ["mast"]))
    seed_ds = with_seed_attrs(step_ds, val_loss=0.1)
    return aggregate_seed_results({0: seed_ds})
