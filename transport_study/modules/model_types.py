"""Model types as the module classes declare them

Every module class names the model types it serves, with their labels, and each instance holds the one it was built as.
A family lists its classes once (the models.py of the family) and everything else is derived from that tuple with the helpers here:
the valid model types of a study, the labels of its figures, and the model types sharing a capability.
"""

from typing import ClassVar

import equinox as eqx

# The network size and init seed the model init defaults of a class start from.
# A model size replaces the widths (Study._apply_model_size) and keeps the depth, launch_train replaces the seed
NN_INIT_DEFAULTS = {"nn_depth": 2, "nn_width": 16, "prng_seed": 42}
# Model init entries that set the size of a network: the depth and every width a class may declare in WIDTH_HYPERPARAMETERS.
# A study that does not sweep the model size takes them out of every sweep
SIZE_HYPERPARAMETERS = ("nn_depth", "nn_width", "d_model", "reservoir_size", "bottleneck_size", "conv_channels")


def linear_parameter_count(in_size: int, out_size: int) -> int:
    """Weights and biases of one linear layer"""
    return (in_size + 1) * out_size


def mlp_parameter_count(in_size: int, out_size: int, width: int, depth: int) -> int:
    """Weights and biases of an MLP with depth hidden layers of one width, a single linear layer at depth 0"""
    if depth == 0:
        return linear_parameter_count(in_size, out_size)
    first_layer = linear_parameter_count(in_size, width)
    hidden_layers = (depth - 1) * linear_parameter_count(width, width)
    last_layer = linear_parameter_count(width, out_size)
    return first_layer + hidden_layers + last_layer


class DeclaresModelTypes(eqx.Module):
    """Base of every module class that is a model type of a study

    A static field is no pytree leaf, so model_type is in no checkpoint.
    """

    # "dd" (data-driven) or "sciml", None for a prereq component that no study compares
    PARADIGM: ClassVar[str | None]
    # Each model type the class serves, mapped to its label
    MODEL_TYPES: ClassVar[dict[str, str]]
    # Model init entries which are adjusted to get close to the allocated parameter budget
    # Mapped to the multiples of the widths they must stay on
    # Empty for a class that builds no network from its config
    WIDTH_HYPERPARAMETERS: ClassVar[dict[str, int]] = {}
    # Values of the case axes a model is sized at, so every case of a model type trains one architecture per size
    SIZING_CASE_AXES: ClassVar[dict] = {}

    model_type: str = eqx.field(static=True)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        unknown_widths = set(cls.WIDTH_HYPERPARAMETERS) - set(SIZE_HYPERPARAMETERS)
        if unknown_widths:
            raise TypeError(f"{cls.__name__} declares the widths {sorted(unknown_widths)}, which SIZE_HYPERPARAMETERS does not list")

    def __check_init__(self):
        if self.model_type not in self.MODEL_TYPES:
            raise ValueError(f"{type(self).__name__} serves {sorted(self.MODEL_TYPES)}, not model type '{self.model_type}'")

    @classmethod
    def trainable_parameter_count(cls, model_type: str, model_init_config: dict) -> int:
        """Count the parameters the class builds from model_init_config and trains in a case that is no transfer finetune

        Without the submodules a model restores from other cases, each of which is sized as its case.
        """
        raise NotImplementedError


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


# Bisections of the scale a model size multiplies the widths by, which resolve it far below one unit of any width
WIDTH_SCALE_BISECTIONS = 50


def sized_width_updates(
    model_class: type[DeclaresModelTypes],
    model_type: str,
    model_init_config: dict,
    parameter_count_target: float,
    fit_finest_widths: bool,
) -> dict[str, int]:
    """Width entries of model_init_config scaled so the trainable parameter count comes closest to the target

    Every width hyperparameter of the class is multiplied by one scale and rounded down onto its multiple, at least one multiple.
    The count rises in steps with the scale, and the widths are those of the step closest to the target.
    So a larger target never gives a smaller value of any width.
    A step of a width on a large multiple is coarse (a d_model step of a small transformer moves the count by a fifth).
    With fit_finest_widths the coarser widths take the last such step at or below the target instead,
    and the widths on the smallest multiple of the class are scaled up alone to the step closest to the target.
    The count is then closer, no width is below its share of the coarser ones,
    and a larger target may give a smaller value of a width on the smallest multiple.
    Every other entry keeps its value, and the count is taken at the SIZING_CASE_AXES of the class.
    A class without a width hyperparameter returns an empty dict.
    A count below the target that does not grow with the scaled widths raises, as that of an MLP without a hidden layer.
    """
    width_multiples = model_class.WIDTH_HYPERPARAMETERS
    if not width_multiples:
        return {}
    sizing_config = {**model_init_config, **model_class.SIZING_CASE_AXES}
    finest_multiple = min(width_multiples.values())
    finest_width_names = [name for name, multiple in width_multiples.items() if multiple == finest_multiple]

    def _widths_at_scale(width_scale: float, scale_coarse_held: float | None) -> dict[str, int]:
        """Widths at width_scale, those off the smallest multiple at scale_coarse_held where one is given"""
        widths_scaled = {}
        for name, multiple in width_multiples.items():
            scale_of_width = width_scale if scale_coarse_held is None or name in finest_width_names else scale_coarse_held
            width_scaled = scale_of_width * model_init_config[name]
            width_rounded = int(width_scaled // multiple) * multiple
            widths_scaled[name] = max(width_rounded, multiple)
        return widths_scaled

    def _count_at_scale(width_scale: float, scale_coarse_held: float | None) -> int:
        widths_at_scale = _widths_at_scale(width_scale, scale_coarse_held)
        return model_class.trainable_parameter_count(model_type, {**sizing_config, **widths_at_scale})

    def _step_scales_around_target(
        scale_coarse_held: float | None, scale_start_below: float, scale_start_above: float
    ) -> tuple[float, float]:
        """Scales of the last step of the count below the target and of its first step at or above the target

        The search starts between the two start scales, and the count at scale_start_below is taken to be at or below the target.
        """
        scale_below = scale_start_below
        scale_above = scale_start_above
        count_above = _count_at_scale(scale_above, scale_coarse_held)
        while count_above < parameter_count_target:
            count_doubled = _count_at_scale(2.0 * scale_above, scale_coarse_held)
            if count_doubled <= count_above:
                scaled_width_names = list(width_multiples) if scale_coarse_held is None else finest_width_names
                raise ValueError(
                    f"The parameter count of {model_class.__name__} does not grow with its widths {scaled_width_names}: {model_init_config}"
                )
            scale_below = scale_above
            scale_above = 2.0 * scale_above
            count_above = count_doubled
        # The two scales close in on the step of the count that crosses the target
        for _ in range(WIDTH_SCALE_BISECTIONS):
            scale_middle = 0.5 * (scale_below + scale_above)
            count_middle = _count_at_scale(scale_middle, scale_coarse_held)
            if count_middle < parameter_count_target:
                scale_below = scale_middle
            else:
                scale_above = scale_middle
        return scale_below, scale_above

    def _closest_step_widths(scale_below: float, scale_above: float, scale_coarse_held: float | None) -> dict[str, int]:
        count_below = _count_at_scale(scale_below, scale_coarse_held)
        count_above = _count_at_scale(scale_above, scale_coarse_held)
        miss_below = abs(parameter_count_target - count_below)
        miss_above = abs(count_above - parameter_count_target)
        scale_closest = scale_below if miss_below <= miss_above else scale_above
        return _widths_at_scale(scale_closest, scale_coarse_held)

    scale_common_below, scale_common_above = _step_scales_around_target(None, 0.0, 1.0)
    if not fit_finest_widths:
        return _closest_step_widths(scale_common_below, scale_common_above, None)
    count_common_above = _count_at_scale(scale_common_above, None)
    scale_coarse_held = scale_common_above if count_common_above <= parameter_count_target else scale_common_below
    scale_finest_below, scale_finest_above = _step_scales_around_target(scale_coarse_held, scale_coarse_held, scale_coarse_held)
    return _closest_step_widths(scale_finest_below, scale_finest_above, scale_coarse_held)
