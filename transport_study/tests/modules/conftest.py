"""Fixtures shared by the module tests"""

import pytest

from transport_study.power_balance_transfer.power_balance_study import PowerBalanceStudy
from transport_study.tests.tuned_configs import write_hyperparam_tuned_configs


@pytest.fixture
def make_synthetic_power_balance_study(tmp_path, monkeypatch):
    """Return a factory of one-model-type power balance studies over synthetic stores

    cmod is the source and mast the target, with no target shot in training.
    The synthetic shots are shorter than the training segments of the study,
    so the factory shortens them through the base_dataloader_config hook.
    The tuned configs of the hyperparam cases are written, so every case builds its train config.
    """

    def make_study(dataset_paths, model_type: str, domain_adaptation: str, segment_length: int, segment_overlap: int):
        # Two target test shots, popsim rejects a single-shot whole-episode test set
        study_config = PowerBalanceStudy.Config(
            study_name=f"test-synthetic-{model_type}",
            working_dir_base=tmp_path,
            dataset_paths=dataset_paths,
            target_device="mast",
            target_test_set_size=2,
            training_datasets=("cmod",),
            model_types=(model_type,),
            data_normalization_methods=("physics",),
            domain_adaptation_methods=(domain_adaptation,),
            num_target_shots_options=(0,),
        )
        study = PowerBalanceStudy(study_config)
        base_dataloader_config = study.base_dataloader_config
        segment_config = {"segment_length_train": segment_length, "segment_overlap_train": segment_overlap}
        monkeypatch.setattr(study, "base_dataloader_config", lambda case: {**base_dataloader_config(case), **segment_config})
        write_hyperparam_tuned_configs(study)
        return study

    return make_study
