"""Model types as the module classes declare them

Every module class names the model types it serves, with their labels, and each instance holds the one it was built as.
A family lists its classes once (the models.py of the family) and everything else is derived from that tuple with the helpers here:
the valid model types of a study, the labels of its figures, and the model types sharing a capability.
"""

from typing import ClassVar

import equinox as eqx

# The untuned network size and init seed the model init defaults of a class start from.
# The tuned merge replaces the swept sizes and launch_train the seed, a sweep trial and a skip_tuning config keep them
NN_INIT_DEFAULTS = {"nn_depth": 2, "nn_width": 16, "prng_seed": 42}


class DeclaresModelTypes(eqx.Module):
    """Base of every module class that is a model type of a study

    A static field is no pytree leaf, so model_type is in no checkpoint.
    """

    # "dd" (data-driven) or "sciml", None for a prereq component that no study compares
    PARADIGM: ClassVar[str | None]
    # Each model type the class serves, mapped to its label
    MODEL_TYPES: ClassVar[dict[str, str]]

    model_type: str = eqx.field(static=True)

    def __check_init__(self):
        if self.model_type not in self.MODEL_TYPES:
            raise ValueError(f"{type(self).__name__} serves {sorted(self.MODEL_TYPES)}, not model type '{self.model_type}'")


def classes_by_model_type[ModelClass: DeclaresModelTypes](model_classes: tuple[type[ModelClass], ...]) -> dict[str, type[ModelClass]]:
    """Class of every model type of a family, in the order of the family tuple"""
    classes: dict[str, type[ModelClass]] = {}
    for model_class in model_classes:
        for model_type in model_class.MODEL_TYPES:
            if model_type in classes:
                raise ValueError(f"Model type '{model_type}' is declared by {classes[model_type].__name__} and {model_class.__name__}")
            classes[model_type] = model_class
    return classes


def model_labels(model_classes: tuple[type[DeclaresModelTypes], ...]) -> dict[str, str]:
    """Label of every model type of a family, in the order of the family tuple"""
    labels: dict[str, str] = {}
    for model_class in model_classes:
        labels |= model_class.MODEL_TYPES
    return labels


def model_types_with(model_classes: tuple[type[DeclaresModelTypes], ...], capability: str) -> tuple[str, ...]:
    """Model types of the classes whose ClassVar named capability is set (True, or a tuple that is not empty)"""
    model_types: list[str] = []
    for model_class in model_classes:
        if getattr(model_class, capability):
            model_types.extend(model_class.MODEL_TYPES)
    return tuple(model_types)
