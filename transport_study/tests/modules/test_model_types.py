"""Tests of the model type declarations of the module classes and of the width search of the model sizes"""

import itertools

import pytest

from transport_study.modules.attention_block import D_MODEL_MULTIPLE
from transport_study.modules.model_types import sized_width_updates
from transport_study.modules.normalization import make_normalizer
from transport_study.modules.power_balance.dd_mlp import PowerBalanceMLP
from transport_study.modules.power_balance.dd_transformer import (
    PowerBalanceTransformer,
)
from transport_study.modules.transport_predictor.dd_cnn import TransportPredictorCNN
from transport_study.modules.transport_predictor.dd_transformer import (
    TransportPredictorTransformer,
)


def test_instance_refuses_model_type_its_class_does_not_declare():
    model_init_config = {"nn_width": 4, "nn_depth": 1, "prng_seed": 0}
    normalizer = make_normalizer("raw", None, 1, target_idx=0, with_energy=True)
    module = PowerBalanceMLP.init("dd-mlp", model_init_config, normalizer, None)
    assert module.model_type == "dd-mlp"
    with pytest.raises(ValueError, match="not model type 'dd-transformer'"):
        PowerBalanceMLP.init("dd-transformer", model_init_config, normalizer, None)


# The count of the CNN below steps from 57,581 to 60,802: the first target is closest to the step below it, the second to the step above
@pytest.mark.parametrize(("parameter_count_target", "closest_step_above"), [(58_000, False), (60_000, True)])
def test_sized_widths_keep_proportions_at_scale_closest_to_target(parameter_count_target, closest_step_above):
    """Scale the three widths of the CNN together: each keeps its proportion to the others, and no other scale comes closer to the target"""
    base_widths = {"nn_width": 8, "bottleneck_size": 16, "conv_channels": 4}
    model_init_config = {**TransportPredictorCNN.model_init_defaults("dd-cnn"), **base_widths}
    widths = sized_width_updates(TransportPredictorCNN, "dd-cnn", model_init_config, parameter_count_target, fit_finest_widths=False)
    assert widths["conv_channels"] > 4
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
    """Size a multiobjective transformer as the plain one, its d_model on the multiple every swept num_heads divides"""
    plain_config = {**PowerBalanceTransformer.model_init_defaults("dd-transformer"), "multiobjective": False}
    multiobjective_config = {**plain_config, "multiobjective": True}
    for parameter_count_target in (30, 500, 4650, 23_250):
        widths_plain = sized_width_updates(
            PowerBalanceTransformer, "dd-transformer", plain_config, parameter_count_target, fit_finest_widths=False
        )
        widths_multiobjective = sized_width_updates(
            PowerBalanceTransformer, "dd-transformer", multiobjective_config, parameter_count_target, fit_finest_widths=False
        )
        assert widths_plain == widths_multiobjective
        assert widths_plain["d_model"] % D_MODEL_MULTIPLE == 0
        assert widths_plain["d_model"] >= D_MODEL_MULTIPLE


def test_larger_target_never_gives_smaller_width_or_count():
    """A narrow head on a wide d_model, as a sweep may tune them: a rising target scales d_model with the head, and no width or count ever falls"""
    model_init_config = {
        **TransportPredictorTransformer.model_init_defaults("dd-transformer"),
        "multiobjective": False,
        "nn_width": 4,
        "d_model": 128,
    }
    parameter_count_targets = [1_500 * 2**doubling for doubling in range(8)]
    sized_widths = []
    parameter_counts = []
    for parameter_count_target in parameter_count_targets:
        widths = sized_width_updates(
            TransportPredictorTransformer, "dd-transformer", model_init_config, parameter_count_target, fit_finest_widths=False
        )
        sized_widths.append(widths)
        parameter_counts.append(TransportPredictorTransformer.trainable_parameter_count("dd-transformer", {**model_init_config, **widths}))
    for widths_smaller, widths_larger in itertools.pairwise(sized_widths):
        assert widths_larger["nn_width"] >= widths_smaller["nn_width"]
        assert widths_larger["d_model"] >= widths_smaller["d_model"]
    assert parameter_counts == sorted(set(parameter_counts))
    assert sized_widths[-1]["nn_width"] > sized_widths[0]["nn_width"]
    assert sized_widths[-1]["d_model"] > sized_widths[0]["d_model"]


def test_finest_widths_close_gap_left_by_d_model_step():
    """Target between two d_model steps of the power balance transformer: the head width alone is scaled to it, d_model held at its closest step"""
    model_init_config = {**PowerBalanceTransformer.model_init_defaults("dd-transformer"), "multiobjective": False}
    parameter_count_target = 16_000

    def count_of(sized_widths: dict) -> int:
        return PowerBalanceTransformer.trainable_parameter_count("dd-transformer", {**model_init_config, **sized_widths})

    widths_scaled = sized_width_updates(
        PowerBalanceTransformer, "dd-transformer", model_init_config, parameter_count_target, fit_finest_widths=False
    )
    widths_fitted = sized_width_updates(
        PowerBalanceTransformer, "dd-transformer", model_init_config, parameter_count_target, fit_finest_widths=True
    )
    count_scaled = count_of(widths_scaled)
    count_fitted = count_of(widths_fitted)
    miss_scaled = abs(count_scaled - parameter_count_target)
    miss_fitted = abs(count_fitted - parameter_count_target)
    # One scale for both widths leaves the target between two steps, more than a twentieth from either
    assert miss_scaled > 0.05 * parameter_count_target
    assert widths_fitted["d_model"] == widths_scaled["d_model"]
    assert widths_fitted["nn_width"] != widths_scaled["nn_width"]
    misses_of_head_widths = []
    for nn_width in range(1, 200):
        count_at_head_width = count_of({"nn_width": nn_width, "d_model": widths_fitted["d_model"]})
        misses_of_head_widths.append(abs(count_at_head_width - parameter_count_target))
    assert miss_fitted == min(misses_of_head_widths)
    assert miss_fitted < 0.01 * parameter_count_target


def test_fitted_head_width_not_below_its_share_of_d_model_at_any_target():
    """Fit of the power balance transformer over targets that cross many d_model steps: the head width never drops below its share of d_model

    A d_model step is more than the head width alone can make up from above, so the fit holds the step below the target and widens the head.
    """
    model_init_config = {**PowerBalanceTransformer.model_init_defaults("dd-transformer"), "multiobjective": False}
    head_width_per_d_model = model_init_config["nn_width"] / model_init_config["d_model"]
    for parameter_count_target in range(1_500, 40_000, 37):
        widths_fitted = sized_width_updates(
            PowerBalanceTransformer, "dd-transformer", model_init_config, parameter_count_target, fit_finest_widths=True
        )
        head_width_share = int(head_width_per_d_model * widths_fitted["d_model"])
        assert widths_fitted["nn_width"] >= head_width_share, parameter_count_target
        parameter_count = PowerBalanceTransformer.trainable_parameter_count("dd-transformer", {**model_init_config, **widths_fitted})
        assert abs(parameter_count - parameter_count_target) < 0.05 * parameter_count_target, parameter_count_target


def test_count_that_ignores_its_width_raises():
    """An MLP without a hidden layer has one count at every width, which no size can be searched on"""
    model_init_config = {"nn_width": 16, "nn_depth": 0, "prng_seed": 0}
    with pytest.raises(ValueError, match="does not grow with its widths"):
        sized_width_updates(PowerBalanceMLP, "dd-mlp", model_init_config, 4650, fit_finest_widths=False)
