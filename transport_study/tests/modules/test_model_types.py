"""Tests of the model type declarations of the module classes"""

import pytest

from transport_study.modules.normalization import make_normalizer
from transport_study.modules.power_balance.dd_mlp import PowerBalanceMLP


def test_instance_refuses_model_type_its_class_does_not_declare():
    model_init_config = {"nn_width": 4, "nn_depth": 1, "prng_seed": 0}
    normalizer = make_normalizer("raw", None, 1, target_idx=0, with_energy=True)
    module = PowerBalanceMLP.init("mlp", model_init_config, normalizer, None)
    assert module.model_type == "mlp"
    with pytest.raises(ValueError, match="not model type 'transformer'"):
        PowerBalanceMLP.init("transformer", model_init_config, normalizer, None)
