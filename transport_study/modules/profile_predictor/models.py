"""Model classes of the profile family, each listed once

A new model type is one module file, one line in MODEL_CLASSES, one color in comparison_figures.MODEL_COLORS, and one sweep yaml.
Everything a study or the TrainRunBuilder asks about a model type is read from its class.
"""

from transport_study.modules.model_types import classes_by_model_type, model_types_with
from transport_study.modules.profile_predictor.dd_mlp import ProfilePredictorMLP
from transport_study.modules.profile_predictor.dd_randomfeature import (
    ProfilePredictorRandomFeature,
)
from transport_study.modules.profile_predictor.module import ProfilePredictor
from transport_study.modules.profile_predictor.sciml_shape import (
    ProfilePredictorSciMLShape,
)
from transport_study.modules.profile_predictor.sciml_torax import (
    ProfilePredictorSciMLTorax,
)

MODEL_CLASSES: tuple[type[ProfilePredictor], ...] = (
    ProfilePredictorSciMLShape,
    ProfilePredictorMLP,
    ProfilePredictorRandomFeature,
    ProfilePredictorSciMLTorax,
)

MODEL_CLASS_BY_TYPE: dict[str, type[ProfilePredictor]] = classes_by_model_type(MODEL_CLASSES)
MODEL_TYPES = tuple(MODEL_CLASS_BY_TYPE)
# Model types with shape bases, the only ones the freeze_shapes case axis applies to
MODEL_TYPES_WITH_SHAPES = model_types_with(MODEL_CLASSES, "HAS_SHAPES")
# Model types the geometry_builder case axis applies to
MODEL_TYPES_WITH_GEOMETRY = model_types_with(MODEL_CLASSES, "BUILDS_GEOMETRY")
