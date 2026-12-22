"""Tests of the model type declarations of the module classes and of the width search of the model sizes"""

import pytest

from transport_study.modules.attention_block import (
    D_MODEL_MULTIPLE,
    TRANSFORMER_WIDTH_FLOOR,
)
from transport_study.modules.model_types import (
    WIDTH_FIT_KEY,
    config_with_fitted_widths,
    sized_width_updates,
)
from transport_study.modules.normalization import make_normalizer
from transport_study.modules.power_balance.dd_mlp import PowerBalanceMLP
from transport_study.modules.power_balance.dd_transformer import (
    PowerBalanceTransformer,
)
from transport_study.modules.transport_predictor.dd_cnn import (
    CNN_WIDTH_FLOOR,
    TransportPredictorCNN,
)
from transport_study.modules.transport_predictor.dd_transformer import (
    TransportPredictorTransformer,
)


def test_instance_refuses_model_type_its_class_does_not_declare():
    model_init_config = {"nn_width": 4, "nn_depth": 1, "prng_seed": 0}
    normalizer = make_normalizer("power_balance", "engineering", "none", None, ("cmod",), target_idx=0, prng_seed=0)
    module = PowerBalanceMLP.init("dd-mlp", model_init_config, normalizer, None)
    assert module.model_type == "dd-mlp"
    with pytest.raises(ValueError, match="not model type 'dd-transformer'"):
        PowerBalanceMLP.init("dd-transformer", model_init_config, normalizer, None)


# The count of the CNN below steps from 57,581 to 60,802: the first target is closest to the step below it, the second to the step above
@pytest.mark.parametrize(("parameter_count_target", "closest_step_above"), [(58_000, False), (60_000, True)])
def test_sized_widths_keep_proportions_at_scale_closest_to_target(parameter_count_target, closest_step_above):
    """Scale the three widths of the CNN together: each keeps its proportion to the others, and no other scale comes closer to the target"""
    base_widths = {"nn_width": 8, "bottleneck_size": 16, "conv_channels": 4}
    model_init_config = {**TransportPredictorCNN.model_init_defaults("dd-cnn"), "data_normalization": "dimensionless-fgw", **base_widths}
    widths = sized_width_updates(TransportPredictorCNN, "dd-cnn", model_init_config, parameter_count_target)
    assert widths["conv_channels"] > CNN_WIDTH_FLOOR
    # Each width is rounded down to a whole unit
    assert 0 <= widths["nn_width"] - 2 * widths["conv_channels"] <= 1
    assert 0 <= widths["bottleneck_size"] - 4 * widths["conv_channels"] <= 3

    def count_of(sized_widths: dict) -> int:
        return TransportPredictorCNN.trainable_parameter_count("dd-cnn", {**model_init_config, **sized_widths})

    # Every value of the widest entry is one scale of the three widths
    misses_of_scales = []
    for bottleneck_size in range(16, 400):
        width_scale = bottleneck_size / 16
        widths_at_scale = {name: int(width_scale * base_width) for name, base_width in base_widths.items()}
        count_at_scale = count_of(widths_at_scale)
        misses_of_scales.append(abs(count_at_scale - parameter_count_target))
    parameter_count = count_of(widths)
    assert abs(parameter_count - parameter_count_target) == min(misses_of_scales)
    assert (parameter_count > parameter_count_target) == closest_step_above


def test_sized_transformer_ignores_multiobjective_heads_and_keeps_d_model_on_multiple():
    """Size a multiobjective transformer as the plain one, its d_model on the multiple every swept num_heads divides and never below its floor"""
    plain_config = {
        **PowerBalanceTransformer.model_init_defaults("dd-transformer"),
        "multiobjective": False,
        "data_normalization": "dimensionless-fgw",
    }
    multiobjective_config = {**plain_config, "multiobjective": True}
    # The first target is below the count at the width floors
    for parameter_count_target in (30, 2000, 4650, 23_250):
        widths_plain = sized_width_updates(PowerBalanceTransformer, "dd-transformer", plain_config, parameter_count_target)
        widths_multiobjective = sized_width_updates(
            PowerBalanceTransformer, "dd-transformer", multiobjective_config, parameter_count_target
        )
        assert widths_plain == widths_multiobjective
        assert widths_plain["d_model"] % D_MODEL_MULTIPLE == 0
        assert widths_plain["d_model"] >= TRANSFORMER_WIDTH_FLOOR


def test_narrow_head_on_wide_d_model_fitted_without_raising():
    """A head far narrower than d_model stays on its floor over many scales: the fit widens it from there"""
    model_init_config = {
        **TransportPredictorTransformer.model_init_defaults("dd-transformer"),
        "multiobjective": False,
        "data_normalization": "dimensionless-fgw",
        "nn_width": 4,
        "d_model": 128,
    }
    parameter_count_target = 6_000
    widths = sized_width_updates(TransportPredictorTransformer, "dd-transformer", model_init_config, parameter_count_target)
    parameter_count = TransportPredictorTransformer.trainable_parameter_count("dd-transformer", {**model_init_config, **widths})
    assert widths["d_model"] < 128
    # A head left on its floor would train 8 percent fewer parameters than the target
    assert abs(parameter_count - parameter_count_target) < 0.05 * parameter_count_target


def test_head_width_closes_gap_left_by_d_model_step():
    """Target between two d_model steps of the power balance transformer: d_model holds the step below it, and the head alone is widened to it"""
    model_init_config = {
        **PowerBalanceTransformer.model_init_defaults("dd-transformer"),
        "multiobjective": False,
        "data_normalization": "dimensionless-fgw",
    }
    parameter_count_target = 16_000

    def count_of(sized_widths: dict) -> int:
        return PowerBalanceTransformer.trainable_parameter_count("dd-transformer", {**model_init_config, **sized_widths})

    widths_fitted = sized_width_updates(PowerBalanceTransformer, "dd-transformer", model_init_config, parameter_count_target)
    d_model_fitted = widths_fitted["d_model"]
    # The class defaults hold a head as wide as d_model, and the next d_model step at that proportion is past the target
    count_at_step_below = count_of({"nn_width": d_model_fitted, "d_model": d_model_fitted})
    count_at_step_above = count_of({"nn_width": d_model_fitted + D_MODEL_MULTIPLE, "d_model": d_model_fitted + D_MODEL_MULTIPLE})
    assert count_at_step_below < 0.95 * parameter_count_target
    assert count_at_step_above > 1.05 * parameter_count_target
    assert widths_fitted["nn_width"] > d_model_fitted
    misses_of_head_widths = []
    for nn_width in range(1, 200):
        count_at_head_width = count_of({"nn_width": nn_width, "d_model": d_model_fitted})
        misses_of_head_widths.append(abs(count_at_head_width - parameter_count_target))
    count_fitted = count_of(widths_fitted)
    miss_fitted = abs(count_fitted - parameter_count_target)
    assert miss_fitted == min(misses_of_head_widths)
    assert miss_fitted < 0.01 * parameter_count_target


def test_fitted_head_width_not_below_its_share_of_d_model_at_any_target():
    """Fit of the power balance transformer over targets that cross many d_model steps: the head width never drops below its share of d_model

    A d_model step is more than the head width alone can make up from above, so the fit holds the step below the target and widens the head.
    """
    model_init_config = {
        **PowerBalanceTransformer.model_init_defaults("dd-transformer"),
        "multiobjective": False,
        "data_normalization": "dimensionless-fgw",
    }
    head_width_per_d_model = model_init_config["nn_width"] / model_init_config["d_model"]
    for parameter_count_target in range(1_500, 40_000, 37):
        widths_fitted = sized_width_updates(PowerBalanceTransformer, "dd-transformer", model_init_config, parameter_count_target)
        head_width_share = int(head_width_per_d_model * widths_fitted["d_model"])
        assert widths_fitted["nn_width"] >= head_width_share, parameter_count_target
        parameter_count = PowerBalanceTransformer.trainable_parameter_count("dd-transformer", {**model_init_config, **widths_fitted})
        assert abs(parameter_count - parameter_count_target) < 0.05 * parameter_count_target, parameter_count_target


def test_count_that_ignores_its_width_raises():
    """An MLP without a hidden layer has one count at every width, which no size can be searched on"""
    model_init_config = {"nn_width": 16, "nn_depth": 0, "prng_seed": 0, "data_normalization": "dimensionless-fgw"}
    with pytest.raises(ValueError, match="does not grow with its widths"):
        sized_width_updates(PowerBalanceMLP, "dd-mlp", model_init_config, 4650)


def test_width_beside_width_fit_entry_raises():
    """A sweep that varies a width hands model_init both, and the trial would train off its parameter budget"""
    model_init_config = {
        "model_type": "dd-cnn",
        **TransportPredictorCNN.model_init_defaults("dd-cnn"),
        "multiobjective": False,
        "data_normalization": "dimensionless-fgw",
    }
    reference_widths = {name: model_init_config[name] for name in TransportPredictorCNN.WIDTH_HYPERPARAMETERS}
    width_fit = {"parameter_count_target": 20_000.0, "reference_widths": reference_widths}
    config_swept_width = {**model_init_config, WIDTH_FIT_KEY: width_fit}
    with pytest.raises(ValueError, match="beside its width_fit entry"):
        config_with_fitted_widths(TransportPredictorCNN, config_swept_width)
