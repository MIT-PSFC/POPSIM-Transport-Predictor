"""Every model type of every family has a label and a color of its paradigm"""

import colorsys

import pytest
from matplotlib.colors import to_rgb

from transport_study.modules.power_balance import models as power_balance_models
from transport_study.modules.profile_predictor import models as profile_models
from transport_study.modules.transport_predictor import models as transport_models
from transport_study.orchestration.comparison_figures import (
    MODEL_COLORS,
    PARADIGM_HUE_RANGES,
)

FAMILY_MODEL_CLASSES = {
    "power_balance": power_balance_models.MODEL_CLASSES,
    "profile": profile_models.MODEL_CLASSES,
    "transport": transport_models.MODEL_CLASSES,
}
DECLARED_MODEL_TYPES = [
    (family, model_class, model_type)
    for family, model_classes in FAMILY_MODEL_CLASSES.items()
    for model_class in model_classes
    for model_type in model_class.MODEL_TYPES
]


@pytest.mark.parametrize(
    ("model_class", "model_type"),
    [(model_class, model_type) for _, model_class, model_type in DECLARED_MODEL_TYPES],
    ids=[f"{family}-{model_type}" for family, _, model_type in DECLARED_MODEL_TYPES],
)
def test_model_type_has_label_and_color_of_its_paradigm(model_class, model_type):
    assert model_class.MODEL_TYPES[model_type].strip()

    # Warm hues for a data-driven model type, cool hues for a SciML one, in each figure theme
    hue_min_deg, hue_max_deg = PARADIGM_HUE_RANGES[model_class.PARADIGM]
    for color in MODEL_COLORS[model_type]:
        color_rgb = to_rgb(color)
        hue_deg = 360.0 * colorsys.rgb_to_hsv(*color_rgb)[0]
        assert hue_min_deg <= hue_deg < hue_max_deg, f"{model_type}: hue {hue_deg:.0f} outside the {model_class.PARADIGM} range"


def test_no_color_for_undeclared_model_type():
    declared_model_types = {model_type for _, _, model_type in DECLARED_MODEL_TYPES}
    assert set(MODEL_COLORS) == declared_model_types
