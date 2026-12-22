"""Fixtures shared across the whole test suite."""

from pathlib import Path

import pytest

from transport_study.config import reset_config
from transport_study.tests.datasets.synthetic_store import ONE_TEST_SHOT_SPLIT, write_synthetic_store
from transport_study.tests.stubs import StubCase, StubConfig, StubStudy
from transport_study.tests.tuned_configs import write_hyperparam_tuned_configs


@pytest.fixture(autouse=True)
def fresh_global_config():
    """Clear the one-shot global config around every test.

    The global config can normally only be loaded once per process, which made
    test outcomes depend on execution order (whichever test loaded it first
    won, later load_config calls raised). With this fixture every test starts
    uninitialized and must load the config it wants, as if it were the first
    test in the process.
    """
    reset_config()
    yield
    reset_config()


@pytest.fixture
def make_stub_study(tmp_path):
    """Factory building a StubStudy rooted at tmp_path from a list of StubCases.

    Every case trains one seed unless a test asks for more, so each case is one job.
    """

    def _make(cases: list[StubCase], study_name: str = "stub_study", **config_overrides) -> StubStudy:
        cfg = StubConfig(
            study_name=study_name,
            working_dir_base=Path(tmp_path),
            dataset_paths={},
            target_device="cmod",
            **{"num_seeds": 1, **config_overrides},
        )
        study = StubStudy(cfg, cases)
        # No hold of the launches after the first queue snapshot, unless a test sets one
        study.start_hold_s = 0.0
        return study

    return _make


@pytest.fixture(scope="session")
def synthetic_device_stores(tmp_path_factory) -> dict[str, Path]:
    """Two synthetic stores in the TVD schema, cmod and mast, written once per session.

    Both hold the same three shots, so a study config takes either as the target.
    """
    store_dir = tmp_path_factory.mktemp("synthetic_device_stores")
    store_paths = {}
    for device in ("cmod", "mast"):
        store_paths[device] = store_dir / f"{device}.zarr"
        write_synthetic_store(store_paths[device], internal=False)
    return store_paths


@pytest.fixture
def make_synthetic_study(tmp_path, monkeypatch):
    """Return a factory of one-model-type studies over synthetic stores

    cmod is the source and mast the target, with no target shot in training.
    The synthetic shots are shorter than the training segments of the study,
    so the factory shortens them through the base_dataloader_config hook.
    The tuned configs of the hyperparam cases are written, so every case builds its train config.
    """

    def make_study(
        study_cls, dataset_paths, model_type: str, domain_adaptation: str, segment_length: int, segment_overlap: int, **config_fields
    ):
        # One feature set unless a test asks for others, the default grid holds every one
        config_fields = {"data_normalization_methods": ("dimensionless-fgw",), **config_fields}
        study_config = study_cls.Config(
            study_name=f"test-synthetic-{model_type}",
            working_dir_base=tmp_path,
            dataset_paths=dataset_paths,
            target_device="mast",
            **ONE_TEST_SHOT_SPLIT,
            training_datasets=("cmod",),
            model_types=(model_type,),
            domain_adaptation_methods=(domain_adaptation,),
            num_target_shots_options=(0,),
            **config_fields,
        )
        study = study_cls(study_config)
        base_dataloader_config = study.base_dataloader_config
        segment_config = {"segment_length_train": segment_length, "segment_overlap_train": segment_overlap}
        monkeypatch.setattr(study, "base_dataloader_config", lambda case: {**base_dataloader_config(case), **segment_config})
        write_hyperparam_tuned_configs(study)
        return study

    return make_study
