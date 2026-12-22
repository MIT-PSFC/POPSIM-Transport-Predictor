"""Study-level wiring of the transport transfer study.

Module behavior lives in tests/modules/transport_predictor/, the losses in test_loss_fn.py.
"""

from collections import Counter

import pytest

from transport_study.config import config
from transport_study.modules.transport_predictor.models import (
    MODEL_TYPES_WITH_GEOMETRY,
)
from transport_study.tests.datasets.synthetic_store import ONE_TEST_SHOT_SPLIT
from transport_study.transport_transfer.transport_transfer_study import TransportStudy


@pytest.fixture
def grid_study(synthetic_device_stores, tmp_path, monkeypatch) -> TransportStudy:
    """Every case-grid axis with two values, on the synthetic stores (cmod the source, mast the target)."""
    study = TransportStudy(
        TransportStudy.Config(
            study_name="test-transport-transfer-grid",
            working_dir_base=tmp_path,
            dataset_paths=synthetic_device_stores,
            target_device="mast",
            **ONE_TEST_SHOT_SPLIT,
            training_datasets=("cmod",),
            model_types=("sciml-taue-shape", "dd-transformer", "sciml-torax-gyrobohm"),
            freeze_submodules_options=(True, False),
            geometry_builders=("circular", "miller"),
            data_normalization_methods=("dimensionless-fgw",),
            domain_adaptation_methods=("none", "weighted"),
            num_target_shots_options=(1,),
        )
    )
    # The synthetic shots are shorter than the study's training segments, which make_train_config builds to measure its steps per epoch
    base_dataloader_config = study.base_dataloader_config
    monkeypatch.setattr(
        study,
        "base_dataloader_config",
        lambda case: {**base_dataloader_config(case), "segment_length_train": 20, "segment_overlap_train": 10},
    )
    # No hyperparam case has trained here, so no tuned config holds the anchor deltas
    monkeypatch.setattr(study, "anchor_huber_deltas", lambda case, train_run_builder, target_vars: {})
    return study


def test_case_grid_axes_apply_only_to_their_model_types(grid_study):
    """freeze_submodules varies only for sciml-taue-shape, geometry_builder only for sciml-torax-*,
    and every sciml-taue-shape variant shares one case of each submodule per domain adaptation."""
    cases_by_type = Counter(case.model_type for case in grid_study.cases)
    torax_axes = {
        (case.geometry_builder, case.domain_adaptation) for case in grid_study.cases if case.model_type in MODEL_TYPES_WITH_GEOMETRY
    }

    for case in grid_study.cases:
        if case.model_type not in MODEL_TYPES_WITH_GEOMETRY:
            assert case.geometry_builder == "circular", case
        if case.model_type != "sciml-taue-shape":
            assert case.freeze_submodules == config.hyperparam_freeze_submodules, case
    assert len(torax_axes) == 2 * 2
    # The hyperparam case pins freeze_submodules, the weighted cases take both values
    assert cases_by_type["sciml-taue-shape"] == 3
    for submodule_type in ("power_balance", "profile", "p_oh", "p_rad"):
        assert cases_by_type[submodule_type] == 2, submodule_type


def test_sciml_submodule_configs_nest_two_deep(grid_study):
    """A sciml-taue-shape case restores its power_balance and profile prereqs, and the power_balance config restores its p_oh / p_rad"""
    case = next(case for case in grid_study.cases if case.model_type == "sciml-taue-shape" and case.domain_adaptation is None)
    prereqs = {prereq.model_type: prereq for prereq in case.prereqs}
    power_balance_prereqs = {prereq.model_type: prereq for prereq in prereqs["power_balance"].prereqs}

    submodule_configs = grid_study.make_train_config(case).model_init_config["submodules"]
    power_balance_submodule_configs = submodule_configs["power_balance"].model_init_config["submodules"]

    assert submodule_configs["power_balance"].checkpoint_dir == str(grid_study.trained_model_dir(prereqs["power_balance"]))
    assert submodule_configs["profile_predictor"].checkpoint_dir == str(grid_study.trained_model_dir(prereqs["profile"]))
    for name, model_type in (("p_oh_predictor", "p_oh"), ("p_rad_predictor", "p_rad")):
        expected_dir = str(grid_study.trained_model_dir(power_balance_prereqs[model_type]))
        assert power_balance_submodule_configs[name].checkpoint_dir == expected_dir
