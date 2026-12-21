"""Scaling-law tau_E model trained end to end on the synthetic stores under a feature set of each kind"""

import numpy as np
import pytest
import xarray as xr

from transport_study.modules.power_balance.sciml_taue_scalinglaw import (
    SCALING_LAW_FIELDS,
    WALL_EXPONENT,
    TaueScalingLaw,
)
from transport_study.power_balance_transfer.power_balance_study import PowerBalanceStudy
from transport_study.tests.serial_runs import run_case_seeds

MODEL_TYPE = "sciml-taue-scalinglaw"


@pytest.mark.slow
@pytest.mark.parametrize("feature_set", ["engineering", "normalized-fgw", "dimensionless", "normalized-fgw-metal"])
def test_scaling_law_trains_from_published_start(make_synthetic_study, synthetic_device_stores, feature_set):
    """Training on C-Mod gives finite test errors and moves the coefficients, the wall exponents of a -metal set included"""
    study = make_synthetic_study(
        PowerBalanceStudy,
        synthetic_device_stores,
        MODEL_TYPE,
        "none",
        20,
        10,
        debug=True,
        data_normalization_methods=(feature_set,),
        hyperparam_data_normalization=feature_set,
    )
    case = next(case for case in study.cases if case.model_type == MODEL_TYPE and case.data_normalization == feature_set)
    run_case_seeds(study, case)

    result_ds = xr.load_dataset(study.result_path(case))
    mask_finite_error = np.isfinite(result_ds["error_abs_shot"].values)
    assert mask_finite_error.any()
    trainer, _ = study.restore_trainer(case, seed=0)
    trained = trainer.eval_model.module.taue_predictor
    start = TaueScalingLaw(feature_set, nn_width=8, nn_depth=2, prng_seed=0)
    for law_field in SCALING_LAW_FIELDS:
        trained_scaling = getattr(trained, law_field)
        start_scaling = getattr(start, law_field)
        assert trained_scaling.keys() == start_scaling.keys()
        changes = {name: float(trained_scaling[name] - start_scaling[name]) for name in start_scaling}
        change_values = np.array(list(changes.values()))
        mask_finite_change = np.isfinite(change_values)
        assert mask_finite_change.all()
        assert changes["log_coeff"] != 0.0
        assert changes.get(WALL_EXPONENT, 1.0) != 0.0
    blend_bias_trained = trained.blend_nn.layers[-1].bias
    assert float(blend_bias_trained[0]) != 0.0
