from pathlib import Path

from transport_validation_datasets import EPISODE_DIM, RADIAL_DIM, TIME_COORD, TIME_DIM

PACKAGE_ROOT = Path(__file__).parent

# Training window length of the time-dependent studies in 1 ms steps (also the minimum usable shot length).
# 200-step windows cover at least a full transport timescale on DIII-D.
SEGMENT_LENGTH_TRAIN = 200

# The store dimension names come from transport-validation-datasets, which builds every device's store
__all__ = ["EPISODE_DIM", "PACKAGE_ROOT", "RADIAL_DIM", "SEGMENT_LENGTH_TRAIN", "TIME_COORD", "TIME_DIM"]
