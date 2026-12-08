"""Train spec of every model type of the three studies, for the tests of the model sizes and of the sweep grids"""

from transport_study.modules.power_balance.models import (
    COMPONENT_MODEL_TYPES,
    MODEL_CLASS_BY_TYPE,
)
from transport_study.modules.power_balance.models import (
    MODEL_TYPES as POWER_BALANCE_MODEL_TYPES,
)
from transport_study.modules.profile_predictor.models import (
    MODEL_TYPES as PROFILE_MODEL_TYPES,
)
from transport_study.modules.transport_predictor.models import (
    MODEL_CLASS_BY_TYPE as TRANSPORT_CLASS_BY_TYPE,
)
from transport_study.orchestration.study import ModelTrainSpec
from transport_study.power_balance_transfer.power_balance_study import (
    PowerBalanceStudy,
    power_balance_train_spec,
    scalar_submodule_train_spec,
)
from transport_study.profile_transfer.profile_study import (
    ProfileStudy,
    profile_train_spec,
)
from transport_study.transport_transfer.transport_transfer_study import (
    TRANSPORT_TARGET_VALUES,
    TransportStudy,
)


def _model_train_specs() -> dict[str, ModelTrainSpec]:
    """Spec of every model type, each at the plain value of every case axis, keyed by the study type and the model type"""
    specs = {}
    for model_type in POWER_BALANCE_MODEL_TYPES:
        # The count of a model with submodules reads which submodules it holds, never their configs
        submodule_configs = (
            dict.fromkeys(("p_oh_predictor", "p_rad_predictor")) if MODEL_CLASS_BY_TYPE[model_type].TAKES_SUBMODULES else None
        )
        spec = power_balance_train_spec(model_type, {}, "physics", None, False, False, submodule_configs)
        specs[f"{PowerBalanceStudy.STUDY_TYPE}-{model_type}"] = spec
    for model_type in COMPONENT_MODEL_TYPES:
        specs[f"{PowerBalanceStudy.STUDY_TYPE}-{model_type}"] = scalar_submodule_train_spec(model_type, {}, "physics", None)
    for model_type in PROFILE_MODEL_TYPES:
        specs[f"{ProfileStudy.STUDY_TYPE}-{model_type}"] = profile_train_spec(model_type, {}, "physics", None, False, "circular")
    for model_type, model_class in TRANSPORT_CLASS_BY_TYPE.items():
        # The transport study builds its specs on a study instance, a class reads only these entries to count its parameters
        model_init_config = {"model_type": model_type, **model_class.model_init_defaults(model_type), "multiobjective": False}
        specs[f"{TransportStudy.STUDY_TYPE}-{model_type}"] = ModelTrainSpec("", {}, model_init_config, model_class, TRANSPORT_TARGET_VALUES)
    return specs


MODEL_TRAIN_SPECS = _model_train_specs()
