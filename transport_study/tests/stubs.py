"""Stub Study / Case for the orchestration tests.

The loop pickup, watchdog, and parallel-analysis machinery under test is
entirely generic over the case grid, so a real ProfileStudy / PowerBalanceStudy
grid would only add irrelevant failure modes (dataset loading, prereq chains,
model-type validation). These stubs give the driver exactly the interface it
reads and nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Annotated

import xarray as xr

from transport_study.config import CaseAxis, StudyConfig
from transport_study.orchestration.seed_results import (
    SEED_BEST_EPOCH_ATTR,
    SEED_TEST_CODE_ATTR,
    SEED_TRAINING_CODE_ATTR,
    SEED_VAL_LOSS_ATTR,
)
from transport_study.orchestration.study import (
    BASE_MODEL_SIZE,
    STAGE_ITEM,
    CaseGridConfig,
    Study,
    write_netcdf_atomic,
)
from transport_study.orchestration.target_shots import BASE_TARGET_SHOT_ORDER


class StubConfig(CaseGridConfig):
    """Minimal case-grid config: the base Study only reads grid-wide fields.

    The case grid is injected, so the axes carry inert defaults.
    """

    target_pivot_shot: int = 1
    training_datasets: Annotated[tuple[str, ...], CaseAxis("training_data")] = ()


@dataclass
class StubCase:
    """A case identified purely by name, carrying the attributes Study reads.

    Deliberately not a Study.Case subclass: the base dataclass validates
    model_type against VALID_MODEL_TYPES and builds a prereq chain, neither of
    which these tests want. check_data_requirements reads training_data and
    domain_adaptation and case_coords reads the case-axis fields, so they carry inert defaults.
    """

    name: str
    prereqs: list[StubCase] | None = None
    model_type: str = "stub"
    training_data: SimpleNamespace = field(default_factory=lambda: SimpleNamespace(sources=[], exnihilo=False))
    data_normalization: str = "dimensionless-fgw"
    stat_normalization: str = "none"
    domain_adaptation: str | None = None
    num_target_shots: int = 0
    target_shot_order: str = BASE_TARGET_SHOT_ORDER
    model_size: str = BASE_MODEL_SIZE
    # A hyperparam case also owns sweep agent jobs
    hyperparam: bool = False
    # The prereqs this case restores a checkpoint from, every other one only hands it its tuned config
    restored: list[StubCase] = field(default_factory=list)

    def is_hyperparam_case(self) -> bool:
        return self.hyperparam

    def restored_prereqs(self) -> list[StubCase]:
        return list(self.restored)

    def get_hyperparam_prereq(self) -> StubCase:
        """A stub case has no hyperparam axes, so it is its own hyperparam case."""
        return self

    def is_impossible(self) -> bool:
        return False

    def __str__(self):
        return self.name

    def __hash__(self):
        return hash(self.name)


class StubStudy(Study):
    """Study whose case list is injected rather than built from a case grid."""

    Config = StubConfig
    STUDY_TYPE = "stub"

    def __init__(self, cfg: CaseGridConfig, cases: list[StubCase]):
        self.injected_cases = list(cases)
        super().__init__(cfg)

    def make_cases(self, cfg: StudyConfig) -> list[StubCase]:
        return self.injected_cases


def open_launch_slots(partition: str) -> type:
    """A slurm_utils.LaunchSlots stand-in class, every job going to partition and never out of room."""

    class OpenLaunchSlots:
        def pick(self, devices, mem: str) -> str:
            return partition

        def available(self, partition_name: str, devices, mem: str) -> int:
            return 1000

        def take(self, partition_name: str, mem: str) -> None:
            pass

        def close(self, partition_name: str) -> None:
            pass

    return OpenLaunchSlots


def with_seed_attrs(seed_ds: xr.Dataset, val_loss: float, best_epoch: int = 1) -> xr.Dataset:
    """seed_ds as seed_results.seed_result writes it, with its best epoch, that epoch's validation loss, and no recorded code."""
    seed_ds = seed_ds.copy()
    seed_ds.attrs[SEED_BEST_EPOCH_ATTR] = best_epoch
    seed_ds.attrs[SEED_VAL_LOSS_ATTR] = val_loss
    seed_ds.attrs[SEED_TRAINING_CODE_ATTR] = "[]"
    seed_ds.attrs[SEED_TEST_CODE_ATTR] = "{}"
    return seed_ds


def mark_analysis_done(study: Study, case) -> None:
    """Stand in for a finished analysis job, with the empty 'no valid timeslices' cache of the stage item"""
    write_netcdf_atomic(xr.Dataset(), study.metric_item_path(case, STAGE_ITEM))
