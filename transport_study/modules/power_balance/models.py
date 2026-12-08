"""Model classes of the power balance family, each listed once

A new model type is one module file, one line in MODEL_CLASSES, one color in comparison_figures.MODEL_COLORS, and one sweep yaml.
Everything a study or the TrainRunBuilder asks about a model type is read from its class.
"""

from transport_study.modules.model_types import classes_by_model_type, model_types_with
from transport_study.modules.power_balance.dd_mlp import PowerBalanceMLP
from transport_study.modules.power_balance.dd_transformer import PowerBalanceTransformer
from transport_study.modules.power_balance.module import PowerBalance
from transport_study.modules.power_balance.p_oh.module import OhmicPower
from transport_study.modules.power_balance.p_rad.module import RadiatedPower
from transport_study.modules.power_balance.sciml_taue_nn import PowerBalanceSciMLTaueNN
from transport_study.modules.power_balance.sciml_taue_scalinglaw import (
    PowerBalanceSciMLTaueScalingLaw,
)

MODEL_CLASSES: tuple[type[PowerBalance], ...] = (
    PowerBalanceSciMLTaueScalingLaw,
    PowerBalanceSciMLTaueNN,
    PowerBalanceMLP,
    PowerBalanceTransformer,
)
# Prereq components of the classes that take submodules, each trained as a case of its model type
COMPONENT_CLASSES = (OhmicPower, RadiatedPower)

MODEL_CLASS_BY_TYPE: dict[str, type[PowerBalance]] = classes_by_model_type(MODEL_CLASSES)
MODEL_TYPES = tuple(MODEL_CLASS_BY_TYPE)
COMPONENT_CLASS_BY_TYPE = classes_by_model_type(COMPONENT_CLASSES)
COMPONENT_MODEL_TYPES = tuple(COMPONENT_CLASS_BY_TYPE)
MODEL_TYPES_WITH_SUBMODULES = model_types_with(MODEL_CLASSES, "TAKES_SUBMODULES")
# Model types the multiobjective case axis applies to
MULTIOBJECTIVE_MODEL_TYPES = model_types_with(MODEL_CLASSES, "MULTIOBJECTIVE_SIGNALS")
