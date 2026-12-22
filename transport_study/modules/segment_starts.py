"""Starts of the training segments of a time-dependent case, the horizon methods.

A training segment starts from the measured state at its first step, so a model only trains on rollouts that start without an error.
A horizon method changes what a model trains on past that:
- data: the measured start
- long: the measured start of a longer segment, a setting of the dataloader config alone
- noise: the measured state variable times a lognormal factor, drawn per segment and epoch (popsim StartNoise)
- gtf: sparse generalized teacher forcing with the data as demonstrator (popsim GeneralizedTeacherForcing).
  At the start of every epoch the live model rolls over every training shot from its first step,
  and a segment starts from a mix of the measurement and the state that rollout predicted for its first step

popsim rewrites the starts (popsim.ml.sample_starts).
This module names the methods and builds the popsim object of a case from the settings of its dataloader config.
"""

from popsim.ml.dataloading import DataLoader, XarrayPreppedDataset
from popsim.ml.sample_starts import MEASURED_SHARE, GeneralizedTeacherForcing, SampleStarts, StartNoise

from transport_study import EPISODE_DIM

BASE_HORIZON_METHOD = "data"
LONG_HORIZON_METHOD = "long"
NOISE_HORIZON_METHOD = "noise"
GTF_HORIZON_METHOD = "gtf"
# The methods that rewrite the start of a segment
START_HORIZON_METHODS = (NOISE_HORIZON_METHOD, GTF_HORIZON_METHOD)
HORIZON_METHODS = (BASE_HORIZON_METHOD, LONG_HORIZON_METHOD, *START_HORIZON_METHODS)

# Width of the lognormal factor of the noise method in a study that does not vary it, the standard deviation of its log
BASE_START_NOISE_WIDTH = 0.1

# Share of the measurement in a blended start of a case the gtf method does not train, a measured start
BASE_GTF_ALPHA_BLEND = MEASURED_SHARE
# Probability that a gtf start stays on the measurement alone, of a case the gtf method does not train
BASE_GTF_ALPHA_COIN = 0.0

# Device index of a sample, with its shot number the key of a shot
SOURCE_VAR = "ds_source_idx"


def case_sample_starts(
    settings: dict, shuffle_seed: int, train_dataset: XarrayPreppedDataset, whole_shot_dls: list[DataLoader] | None = None
) -> SampleStarts:
    """Build the popsim sample starts of a case that trains one of START_HORIZON_METHODS.

    settings holds:
    - method: one of START_HORIZON_METHODS
    - state_prediction_vars: every state variable whose start is rewritten, mapped to the output variable of a rollout predicting it
    - noise_width: standard deviation of the log of the noise factor (noise)
    - alpha_blend, alpha_coin, ramp_epochs: the shares of the measurement and the ramp of the gtf method

    train_dataset holds the training segments, whole_shot_dls are loaders of the whole training shots, which gtf rolls the live model over.
    Every random draw is keyed by shuffle_seed and the epoch.
    """
    method = settings["method"]
    state_prediction_vars = settings["state_prediction_vars"]
    if method == NOISE_HORIZON_METHOD:
        state_vars = list(state_prediction_vars)
        return StartNoise(train_dataset, state_vars, settings["noise_width"], shuffle_seed)
    if method == GTF_HORIZON_METHOD:
        return GeneralizedTeacherForcing(
            train_dataset,
            whole_shot_dls,
            state_prediction_vars,
            episode_key_vars=[SOURCE_VAR, EPISODE_DIM],
            alpha_blend=settings["alpha_blend"],
            alpha_coin=settings["alpha_coin"],
            ramp_epochs=settings["ramp_epochs"],
            seed=shuffle_seed,
        )
    raise ValueError(f"Horizon method {method} rewrites no segment start, must be among {START_HORIZON_METHODS}")
