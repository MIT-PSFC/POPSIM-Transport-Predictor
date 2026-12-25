"""Model classes of the transport family, each listed once

A new model type is one module file, one line in MODEL_CLASSES, one color in comparison_figures.MODEL_COLORS, and one sweep yaml.
Everything a study or the TrainRunBuilder asks about a model type is read from its class.
"""

from transport_study.modules.model_types import classes_by_model_type, model_types_with
from transport_study.modules.power_balance.models import COMPONENT_MODEL_TYPES
from transport_study.modules.transport_predictor.dd_cnn import TransportPredictorCNN
from transport_study.modules.transport_predictor.dd_reservoir import (
    TransportPredictorReservoir,
)
from transport_study.modules.transport_predictor.dd_transformer import (
    TransportPredictorTransformer,
)
from transport_study.modules.transport_predictor.module import TransportPredictor
from transport_study.modules.transport_predictor.sciml_taue_shape import (
    TransportPredictorSciMLTaueShape,
)
from transport_study.modules.transport_predictor.sciml_torax import (
    TransportPredictorSciMLTorax,
)
from transport_study.modules.transport_predictor.sciml_torax_gyrobohm import (
    TransportPredictorSciMLToraxGyroBohm,
)

MODEL_CLASSES: tuple[type[TransportPredictor], ...] = (
    TransportPredictorTransformer,
    TransportPredictorReservoir,
    TransportPredictorCNN,
    TransportPredictorSciMLTaueShape,
    TransportPredictorSciMLTorax,
    TransportPredictorSciMLToraxGyroBohm,
)

MODEL_CLASS_BY_TYPE: dict[str, type[TransportPredictor]] = classes_by_model_type(MODEL_CLASSES)
MODEL_TYPES = tuple(MODEL_CLASS_BY_TYPE)
# Model types composed of a trained power balance and a trained profile predictor
MODEL_TYPES_WITH_SUBMODULES = model_types_with(MODEL_CLASSES, "TAKES_SUBMODULES")
# Model types the geometry_builder case axis applies to
MODEL_TYPES_WITH_GEOMETRY = model_types_with(MODEL_CLASSES, "BUILDS_GEOMETRY")
# Model types the multiobjective case axis applies to
MULTIOBJECTIVE_MODEL_TYPES = model_types_with(MODEL_CLASSES, "MULTIOBJECTIVE_SIGNALS")

# Pseudo model types of the prereq cases a model with submodules restores, no class of this family serves them:
# power_balance and profile are trained with the power balance and profile variants the study config picks,
# and the power balance restores its components in turn
SUBMODULE_MODEL_TYPES = ("power_balance", "profile", *COMPONENT_MODEL_TYPES)
