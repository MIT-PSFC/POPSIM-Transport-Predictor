"""Model types as the module classes declare them

Every module class names the model types it serves, with their labels, and each instance holds the one it was built as.
A family lists its classes once (the models.py of the family) and everything else is derived from that tuple with the helpers here:
the valid model types of a study, the labels of its figures, and the model types sharing a capability.
Also the pieces the classes of every family build with: parameter counts, zero last layer, and the width search of the model sizes.
"""

from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
from loguru import logger

# The network size and init seed the model init defaults of a class start from.
# A sweep tunes the depth,
# a model size fits the widths to its parameter budget (Study._apply_model_size),
# and launch_train replaces the seed
NN_INIT_DEFAULTS = {"nn_depth": 2, "nn_width": 16, "prng_seed": 42}
# Every width a class may declare in WIDTH_HYPERPARAMETERS.
# Width-like hyperparams are not swept, they are fitted to the parameter budget of the model size
WIDTH_HYPERPARAMETER_NAMES = (
    "nn_width",  # Hidden layer width of every MLP: an MLP model, the head of a transformer or CNN, the TORAX coefficient networks
    "d_model",  # Token width of a transformer, kept through its attention block, whose feed-forward is 2 d_model wide
    "reservoir_size",  # Units of the fixed random reservoir of dd-randomfeature and dd-reservoir
    "bottleneck_size",  # Width of the linear layer between the CNN encoding and its head
    "conv_channels",  # Channels of the first CNN conv block, the second has twice as many
)


def zeroed_linear(linear: eqx.nn.Linear) -> eqx.nn.Linear:
    """Return the layer with a zero weight and a zero bias

    As the last layer of a network that predicts a rate of change, an untrained model holds its state, so training starts from persistence.
    """
    zero_weight = jnp.zeros_like(linear.weight)
    zero_bias = jnp.zeros_like(linear.bias)
    return eqx.tree_at(lambda layer: (layer.weight, layer.bias), linear, (zero_weight, zero_bias))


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
    # Smallest value a model size gives each width, one multiple for a width without an entry.
    # A size whose parameter budget is below the count at the floors trains at the floors
    WIDTH_FLOORS: ClassVar[dict[str, int]] = {}
    # Values of the case axes a model is sized at, so every case of a model type trains one architecture per size
    SIZING_CASE_AXES: ClassVar[dict] = {}
    # Optimizer config entries the class trains with in place of those of its study (Study.base_optimizer_config).
    # An entry the sweep of a model type varies is overwritten by the sweep
    OPTIMIZER_DEFAULTS: ClassVar[dict] = {}

    model_type: str = eqx.field(static=True)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        unknown_widths = set(cls.WIDTH_HYPERPARAMETERS) - set(WIDTH_HYPERPARAMETER_NAMES)
        if unknown_widths:
            raise TypeError(f"{cls.__name__} declares the widths {sorted(unknown_widths)}, which WIDTH_HYPERPARAMETER_NAMES does not list")
        for name, floor in cls.WIDTH_FLOORS.items():
            if name not in cls.WIDTH_HYPERPARAMETERS:
                raise TypeError(f"{cls.__name__} declares a floor of {name}, which is no width in its WIDTH_HYPERPARAMETERS")
            multiple = cls.WIDTH_HYPERPARAMETERS[name]
            if floor < multiple or floor % multiple:
                raise TypeError(f"{cls.__name__} declares the floor {floor} of {name}, which is no positive multiple of {multiple}")

    def __check_init__(self):
        if self.model_type not in self.MODEL_TYPES:
            raise ValueError(f"{type(self).__name__} serves {sorted(self.MODEL_TYPES)}, not model type '{self.model_type}'")

    @classmethod
    def trainable_parameter_count(cls, model_type: str, model_init_config: dict) -> int:
        """Count the parameters the class builds from model_init_config and trains in a case that is no transfer finetune

        Without the submodules a model restores from other cases, each of which is sized as its case,
        and without the device embedding of its normalizer,
        so a model reads every feature set of one length with networks of one size.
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
) -> dict[str, int]:
    """Width entries of model_init_config scaled so the trainable parameter count comes closest to the target

    Every width hyperparameter of the class is multiplied by one scale and rounded down onto its multiple,
    never below its floor (WIDTH_FLOORS of the class, one multiple for a width without one).
    A target below the count at the floors gives the floors.
    The count rises in steps with the scale, and a step of a width on a large multiple is coarse
    (a d_model step of a small transformer moves the count by a fifth).
    So the widths take the last such step at or below the target,
    and the widths on the smallest multiple of the class are then scaled up alone to the step closest to the target.
    No width is below its share of the coarser ones, unless a floor holds a coarser one above its scaled value,
    and a larger target may give a smaller value of a width on the smallest multiple.
    A class whose widths share one multiple takes the step of the one scale closest to the target.
    Every other entry keeps its value, and the count is taken at the SIZING_CASE_AXES of the class.
    A class without a width hyperparameter returns an empty dict.
    A count below the target that does not grow with the scaled widths raises, as that of an MLP without a hidden layer.
    """
    width_multiples = model_class.WIDTH_HYPERPARAMETERS
    if not width_multiples:
        return {}
    widths_not_positive = {name: model_init_config[name] for name in width_multiples if model_init_config[name] <= 0}
    if widths_not_positive:
        raise ValueError(f"No scale widens the widths {widths_not_positive} of {model_class.__name__}: {model_init_config}")
    sizing_config = {**model_init_config, **model_class.SIZING_CASE_AXES}
    width_floors = {name: model_class.WIDTH_FLOORS.get(name, multiple) for name, multiple in width_multiples.items()}
    finest_multiple = min(width_multiples.values())
    finest_width_names = [name for name, multiple in width_multiples.items() if multiple == finest_multiple]

    def _widths_at_scale(width_scale: float, scale_coarse_held: float | None) -> dict[str, int]:
        """Widths at width_scale, those off the smallest multiple at scale_coarse_held where one is given"""
        widths_scaled = {}
        for name, multiple in width_multiples.items():
            scale_of_width = width_scale if scale_coarse_held is None or name in finest_width_names else scale_coarse_held
            width_scaled = scale_of_width * model_init_config[name]
            width_rounded = int(width_scaled // multiple) * multiple
            widths_scaled[name] = max(width_rounded, width_floors[name])
        return widths_scaled

    def _count_at_scale(width_scale: float, scale_coarse_held: float | None) -> int:
        widths_at_scale = _widths_at_scale(width_scale, scale_coarse_held)
        return model_class.trainable_parameter_count(model_type, {**sizing_config, **widths_at_scale})

    def _step_scales_around_target(scale_coarse_held: float | None, scale_start: float) -> tuple[float, float]:
        """Scales of the last step of the count below the target and of its first step at or above the target

        The search doubles scale_start, a positive scale, until the count reaches the target, then closes in on the step that crosses it.
        A count at or above the target at scale_start is searched below it, down to scale 0, unless scale_coarse_held is given:
        the widths scaled alone are then never below their values at scale_start.
        """
        scale_below = 0.0 if scale_coarse_held is None else scale_start
        scale_above = scale_start
        count_above = _count_at_scale(scale_above, scale_coarse_held)
        while count_above < parameter_count_target:
            scale_doubled = 2.0 * scale_above
            count_doubled = _count_at_scale(scale_doubled, scale_coarse_held)
            widths_above = _widths_at_scale(scale_above, scale_coarse_held)
            widths_doubled = _widths_at_scale(scale_doubled, scale_coarse_held)
            # Widths held on their floors at both scales leave the count where it is, only a count that ignores wider widths cannot be searched
            if count_doubled <= count_above and widths_doubled != widths_above:
                scaled_width_names = list(width_multiples) if scale_coarse_held is None else finest_width_names
                raise ValueError(
                    f"The parameter count of {model_class.__name__} does not grow with its widths {scaled_width_names}: {model_init_config}"
                )
            scale_below = scale_above
            scale_above = scale_doubled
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

    scale_common_below, scale_common_above = _step_scales_around_target(None, 1.0)
    count_common_above = _count_at_scale(scale_common_above, None)
    scale_coarse_held = scale_common_above if count_common_above <= parameter_count_target else scale_common_below
    if scale_coarse_held == 0.0:
        # The target is below the count at the floor of every width
        return _widths_at_scale(0.0, None)
    scale_finest_below, scale_finest_above = _step_scales_around_target(scale_coarse_held, scale_coarse_held)
    count_finest_below = _count_at_scale(scale_finest_below, scale_coarse_held)
    count_finest_above = _count_at_scale(scale_finest_above, scale_coarse_held)
    miss_below = abs(parameter_count_target - count_finest_below)
    miss_above = abs(count_finest_above - parameter_count_target)
    scale_finest = scale_finest_below if miss_below <= miss_above else scale_finest_above
    return _widths_at_scale(scale_finest, scale_coarse_held)


# Entry a model init config holds in place of its widths while the entries its sweep varies are not chosen yet (Study._apply_model_size):
# parameter_count_target, the trainable parameters to fit, and reference_widths, the widths sized_width_updates scales
WIDTH_FIT_KEY = "width_fit"


def config_with_width_fit(model_class: type[DeclaresModelTypes], model_init_config: dict, parameter_count_target: float) -> dict:
    """Model init config with a WIDTH_FIT_KEY entry in place of the widths of the class, which become its reference widths

    config_with_fitted_widths turns the entry back into widths, fitted at the entries the config holds then.
    """
    width_names = model_class.WIDTH_HYPERPARAMETERS
    reference_widths = {name: model_init_config[name] for name in width_names}
    width_fit = {"parameter_count_target": parameter_count_target, "reference_widths": reference_widths}
    config_without_widths = {name: value for name, value in model_init_config.items() if name not in width_names}
    return {**config_without_widths, WIDTH_FIT_KEY: width_fit}


def config_with_fitted_widths(model_class: type[DeclaresModelTypes], model_init_config: dict) -> dict:
    """Model init config with the widths its WIDTH_FIT_KEY entry asks for, a config without the entry unchanged

    A sweep trial is handed its depth and its other swept entries by wandb inside its job,
    so its config holds the entry in place of the widths, and model_init fits them here at the entries of the trial.
    The fit is sized_width_updates on the reference widths, as for the default model size,
    so a case trained from the tuned config of the best trial builds the architecture that trial trained.
    A config that holds the entry beside a width raises, as when a sweep varies a width.
    """
    if WIDTH_FIT_KEY not in model_init_config:
        return model_init_config
    width_fit = model_init_config[WIDTH_FIT_KEY]
    widths_beside_fit = {name: model_init_config[name] for name in model_class.WIDTH_HYPERPARAMETERS if name in model_init_config}
    if widths_beside_fit:
        raise ValueError(
            f"The model init config of {model_class.__name__} holds the widths {widths_beside_fit} beside its {WIDTH_FIT_KEY} entry, "
            "the widths are fitted to the parameter budget and no sweep may vary one"
        )
    config_without_fit = {name: value for name, value in model_init_config.items() if name != WIDTH_FIT_KEY}
    reference_config = {**config_without_fit, **width_fit["reference_widths"]}
    model_type = model_init_config["model_type"]
    fitted_widths = sized_width_updates(model_class, model_type, reference_config, width_fit["parameter_count_target"])
    logger.info(f"Widths of {model_type} fitted to {width_fit['parameter_count_target']:,.0f} parameters: {fitted_widths}")
    return {**config_without_fit, **fitted_widths}
