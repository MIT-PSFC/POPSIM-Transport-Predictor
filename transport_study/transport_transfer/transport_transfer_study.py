from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, ClassVar

import fire
import netCDF4  # noqa: F401
from pydantic import Field

from transport_study import PACKAGE_ROOT
from transport_study.config import CaseAxis, config
from transport_study.modules.normalization import (
    FEATURE_NORMALIZATIONS,
    FEATURE_SETS,
    FEATURE_STAT_STAGES,
    METAL_SUFFIX,
    STAT_STAGES,
)
from transport_study.modules.power_balance import models as power_balance_models
from transport_study.modules.profile_predictor import models as profile_models
from transport_study.modules.torax_common import VALID_GEOMETRY_BUILDERS
from transport_study.modules.transport_predictor.models import (
    MODEL_CLASS_BY_TYPE,
    MODEL_TYPES,
    MODEL_TYPES_WITH_GEOMETRY,
    MODEL_TYPES_WITH_SUBMODULES,
    MULTIOBJECTIVE_MODEL_TYPES,
    SUBMODULE_MODEL_TYPES,
)
from transport_study.modules.transport_predictor.module import TRANSPORT_INPUT_VARS
from transport_study.modules.trb_utils import (
    MAX_PADDING_FRACTION_TRAIN,
    SEGMENT_LENGTH_TRAIN,
    SEGMENT_OVERLAP_TRAIN,
)
from transport_study.orchestration.case_analysis import run_summary_analysis
from transport_study.orchestration.organize_data import PROFILE_TARGET_VARS
from transport_study.orchestration.study import (
    BASE_MODEL_SIZE,
    LEAD_TIME_ITEM,
    CaseGridConfig,
    ModelTrainSpec,
    Study,
    model_type_field_choices,
)
from transport_study.orchestration.target_shots import BASE_TARGET_SHOT_ORDER
from transport_study.power_balance_transfer.power_balance_study import (
    POWER_BALANCE_BATCH_SIZE,
    POWER_BALANCE_LOSS_DEFAULTS,
    POWER_BALANCE_TARGET_VALUES_PER_SAMPLE,
    SCALAR_SUBMODULE_SETTINGS,
    PowerBalanceStudy,
    power_balance_train_spec,
    scalar_submodule_train_spec,
)
from transport_study.profile_transfer.profile_study import (
    PROFILE_BATCH_SIZE,
    PROFILE_TARGET_VALUES_PER_SAMPLE,
    ProfileStudy,
    profile_train_spec,
)
from transport_study.transport_transfer.data_visualization import DataVisualization
from transport_study.transport_transfer.plotting import (
    COMPARISON_FAMILIES,
    LAYOUT,
    SUBSET_LAYOUT,
)
from transport_study.transport_transfer.tables import SPEC as TABLE_SPEC

# Predicted profile channels (the loss and test eval compare against these)
TRANSPORT_PROFILE_TARGETS = ["n_e_1e20", "t_e_keV"]
TRANSPORT_TRB = "transport_study.modules.transport_predictor.trb.TransportPredictorTRB"

# Everything the transport loss reads from the target side:
# the profiles, their GP-fit gradients and every error bar (the chi validation loss divides by them),
# the freshness flag masking both losses to timeslices with a fresh profile measurement,
# the one masking the stored-energy and ohmic power anchors to fresh reconstructions (trb_utils.freshness_weight),
# and the device label for per-device weighting
TRANSPORT_TARGET_VARS = [*PROFILE_TARGET_VARS, "fresh_profile", "fresh_equilibrium", "ds_source_idx"]

# The measured powers every top-level case loads (the stored energy is a state var of every case),
# so the training segments are the same whatever a case anchors (a NaN in any loaded variable drops a segment)
MEASURED_POWER_VARS = ["power_ohm_MW", "power_radiated_MW"]

# Independent samples of the most data a transport case trains on, one per confinement time (see study.TARGET_VALUES_PER_PARAMETER)
TRANSPORT_INDEPENDENT_SAMPLES = 105_144
# Independent target values the sizes of the top-level model types are set from (study.model_size_updates):
# a sample carries the two profiles of the profile study and the stored energy and powers of the power balance study.
# The power_balance, p_oh, p_rad, and profile pseudo-types keep the counts of their studies,
# so the prereqs of sciml-taue-shape together hold about as many parameters as a top-level model type
TRANSPORT_TARGET_VALUES = (PROFILE_TARGET_VALUES_PER_SAMPLE + POWER_BALANCE_TARGET_VALUES_PER_SAMPLE) * TRANSPORT_INDEPENDENT_SAMPLES

# Segment batch of the top-level cases, 22 batches per epoch on the hyperparam case.
# No transport model's critical batch size was measured,
# 1024 sits below the gradient noise scale of the power balance dd-transformer, 2,017 / 4,121 plain / Adam at its best epoch.
# The epoch times and the largest batches here were measured on 100-step windows at stride 50.
# On an A100-80GB, sciml-torax-gyrobohm takes 268 s and sciml-torax-qlknn 347 s per epoch at 1024, against 155 and 221 s at 2048.
# For reference, the largest batches at about 195,000 parameters in the 90 percent XLA pool of slurm_utils.GPU_JOB_ENV, a larger model is unmeasured:
# dd-transformer 2048 (72 GB, 3072 runs out of memory), sciml-torax-gyrobohm 10240 (73.6 GB),
# sciml-torax-qlknn 8192 (66.2 GB), sciml-taue-shape 32768 (43.6 GB), dd-reservoir and dd-cnn unmeasured.
TRANSPORT_BATCH_SIZE = 1024

# Everything the env may need to seed a state at the segment start: the
# measured profiles (last transformer buffer row / torax initial condition), the stored
# energy (sciml-taue-shape power balance state), and every scalar input plus the device
# index (the torax sim-state variant builds a full TORAX initial state, which
# needs the t0 inputs, see TransportPredictorSciMLTorax.initial_state)
TRANSPORT_STATE_VARS = ["energy_mhd_MJ", *TRANSPORT_PROFILE_TARGETS, *TRANSPORT_INPUT_VARS, "ds_source_idx"]

# Every model type a case of this study can have: the model types of the case grid (MODEL_TYPES), then the prereq pseudo types
STUDY_MODEL_TYPES = (*MODEL_TYPES, *SUBMODULE_MODEL_TYPES)
# The submodule cases that train with power_balance_data_normalization instead of the study-wide data_normalization
POWER_BALANCE_SUBMODULE_TYPES = ("power_balance", "p_oh", "p_rad")
# Feature sets of the power balance prereq cases.
# The wall flag sets are left to the power balance study,
# whose case grid drops them under a per-device z-score, which sets the flag to 0 on every device
POWER_BALANCE_FEATURE_SETS = tuple(feature_set for feature_set in FEATURE_SETS if not feature_set.endswith(METAL_SUFFIX))

# Power balance variants allowed as the sciml-taue-shape stored-energy submodule (the
# structured ones, so profile-loss gradients flow into physical parameters)
VALID_POWER_BALANCE_MODEL_TYPES = power_balance_models.MODEL_TYPES_WITH_SUBMODULES
# Profile predictor variants allowed as the sciml-taue-shape profile submodule, the shape variants alone
VALID_PROFILE_MODEL_TYPES = profile_models.MODEL_TYPES_WITH_SHAPES
# The shapes of a sciml-shape profile submodule are an initial-guess basis, not physics the sciml-taue-shape fine-tunes, so they stay frozen
PROFILE_SUBMODULE_FREEZE_SHAPES = True


class TransportStudy(Study):
    SWEEP_CONFIG_DIR = Path(PACKAGE_ROOT) / "transport_transfer" / "sweep_configs"
    STUDY_TYPE = "transport_transfer"
    DATA_VISUALIZATION = DataVisualization
    # Scored with the validation chi, plus the power balance error metrics
    ANALYSIS_METRICS_MODULE = "transport_study.transport_transfer.study_metrics"
    METRIC_ITEMS = (*Study.METRIC_ITEMS, LEAD_TIME_ITEM)
    ANALYSIS_REPORTS_MODULE = "transport_study.transport_transfer.case_reports"
    CHI_VALIDATION_LOSS = True
    RESIDUAL_SCALE_LOSS = True
    ANCHOR_DELTA_MODEL_TYPES: ClassVar[dict[str, str]] = {
        "energy_mhd_MJ": "power_balance",
        "power_ohm_MW": "p_oh",
        "power_radiated_MW": "p_rad",
    }
    # huber_delta_grad belongs to the profile chi-huber losses, a power balance pseudo-type's config has none
    TUNED_LOSS_KEYS = ("huber_delta", "huber_delta_grad")

    ##################
    # INITIALIZATION #
    ##################
    class Config(CaseGridConfig):
        # The different cases being compared in this study
        model_types: Annotated[tuple[str, ...], CaseAxis("model_type")] = Field(default_factory=lambda: MODEL_TYPES)
        freeze_submodules_options: Annotated[tuple[bool, ...], CaseAxis("freeze_submodules")] = Field(default_factory=lambda: (False,))
        # Per-sample geometry builders to compare for sciml-torax-* model types,
        # ignored by every other model type (see VALID_GEOMETRY_BUILDERS)
        geometry_builders: Annotated[tuple[str, ...], CaseAxis("geometry_builder")] = Field(default_factory=lambda: ("circular",))
        # Whether the MULTIOBJECTIVE_MODEL_TYPES also anchor their stored energy and ohmic power, ignored by every other model type
        multiobjective_options: Annotated[tuple[bool, ...], CaseAxis("multiobjective")] = Field(default_factory=lambda: (False,))
        num_target_shots_options: Annotated[tuple[int, ...], CaseAxis("num_target_shots")] = Field(
            default_factory=lambda: (0, 1, 3, 10, 32)
        )
        # Input normalization applied to the 11 dimensionless transport
        # features, one setting for the whole study run (not a case axis, so
        # it never appears in case names):
        # - physics: use the dimensionless features as-is
        # - physics-coral: per-device CORAL alignment fitted on them
        # - physics-zscore: per-device z-score fitted on them (mean/std only,
        #   no covariance alignment)
        data_normalization: str = "physics"
        # Hyperparameter tuning case configuration
        # (hyperparam_domain_adaptation and hyperparam_num_target_shots live on CaseGridConfig)
        hyperparam_freeze_submodules: bool = False
        hyperparam_multiobjective: bool = False
        # Which variants back the sciml-taue-shape prereq submodules.
        # Study-wide settings rather than case axes.
        # They change model semantics under unchanged case names, so they are locked.
        power_balance_model_type: str = "sciml-taue-nn"
        # Feature set and stat stage of the power balance prereq and its p_oh / p_rad
        power_balance_data_normalization: str = "normalized-fgw"
        power_balance_stat_normalization: str = "none"
        # Whether the power balance prereq case freezes ITS p_oh/p_rad
        # submodules during training (the power balance study default)
        power_balance_freeze_submodules: bool = False
        profile_model_type: str = "sciml-shape-pca"

        FIELD_CHOICES: ClassVar[dict[str, tuple]] = {
            **model_type_field_choices(STUDY_MODEL_TYPES),
            "geometry_builders": VALID_GEOMETRY_BUILDERS,
            "data_normalization": FEATURE_NORMALIZATIONS,
            "power_balance_data_normalization": POWER_BALANCE_FEATURE_SETS,
            "power_balance_stat_normalization": STAT_STAGES,
            "power_balance_model_type": VALID_POWER_BALANCE_MODEL_TYPES,
            "profile_model_type": VALID_PROFILE_MODEL_TYPES,
        }

    @dataclass
    class Case(Study.Case):
        """The transport case, see Study.Case for the shared axes. Normalization is study-wide, never an axis.

        model_type:
        - dd-transformer: one attention block over the profiles and input features of the recent steps
        - dd-reservoir: a leaky echo state network carried along the rollout, with a trained linear readout
        - dd-cnn: a memoryless convolutional step model over the current profiles
        - sciml-taue-shape: a time-dependent power balance evolves the stored energy,
          a time-independent profile predictor maps the state-implied beta_tor_norm to profiles
        - sciml-torax-constant / sciml-torax-gyrobohm / sciml-torax-qlknn: one differentiable TORAX step per call
          with NN-predicted transport, source shape and edge parameters
        - power_balance / profile / p_oh / p_rad: the submodule predictors, prereq cases of sciml-taue-shape alone
          (power_balance itself chains p_oh and p_rad)

        freeze_submodules: whether the sciml-taue-shape keeps the p_oh / p_rad predictors of its power balance fixed,
        as the power balance study's freeze does.
        Its tau_E network and the profile predictor always train.
        Pinned to the hyperparam value for every other model type

        geometry_builder: the per-sample TORAX geometry of the sciml-torax-* types, pinned to circular for the rest
        - circular: TORAX's large-aspect-ratio analytic geometry
        - miller: the shaped Miller geometry driven by the triangularities

        multiobjective: whether the training loss also anchors the stored energy and the ohmic power
        to the measured signals (MULTIOBJECTIVE_MODEL_TYPES alone, sciml-taue-shape always anchors its submodules).
        The transformer predicts them with two more head outputs, TORAX infers them from its own state.
        Shares the plain case's sweep, named mo_True
        """

        freeze_submodules: bool
        geometry_builder: str
        multiobjective: bool

        VALID_MODEL_TYPES = STUDY_MODEL_TYPES
        # Unfrozen submodules and the geometry_builder default are suppressed from the case name,
        # so the default grid keeps clean case names and new axes never rename pre-existing cases
        STR_TOKEN_FIELDS = (
            ("freeze_", "freeze_submodules", False),
            ("geom_", "geometry_builder", "circular"),
            ("mo_", "multiobjective", False),
        )
        # geometry_builder is deliberately NOT a hyperparam field (like model_type):
        # miller cases get their own hyperparameter sweep and tuned config instead of inheriting the circular one.
        # multiobjective is one, a multiobjective case takes the plain case's tuned config
        HYPERPARAM_FIELDS = ("domain_adaptation", "freeze_submodules", "multiobjective", "num_target_shots")

        # The dataclass decorator would null an inherited __hash__
        __hash__ = Study.Case.__hash__

        def __init__(
            self,
            model_type: str,
            training_data,
            domain_adaptation: str | None,
            freeze_submodules: bool,
            num_target_shots: int,
            geometry_builder: str = "circular",
            target_shot_order: str = BASE_TARGET_SHOT_ORDER,
            multiobjective: bool = False,
            model_size: str = BASE_MODEL_SIZE,
        ):
            self.freeze_submodules = freeze_submodules
            self.geometry_builder = geometry_builder
            self.multiobjective = multiobjective
            self.init_common(model_type, training_data, domain_adaptation, num_target_shots, target_shot_order, model_size)

        def stat_stage(self) -> str:
            # Study-wide settings, not case axes
            if self.model_type in POWER_BALANCE_SUBMODULE_TYPES:
                return config.power_balance_stat_normalization
            return FEATURE_STAT_STAGES[config.data_normalization]

        def validate(self):
            super().validate()
            if self.geometry_builder not in VALID_GEOMETRY_BUILDERS:
                raise ValueError(f"Unknown geometry builder: {self.geometry_builder}")

        @classmethod
        def pin_inapplicable_axes(cls, fields: dict) -> dict:
            pinned = super().pin_inapplicable_axes(fields)
            # Only the model types with submodules have any to freeze
            if fields["model_type"] not in MODEL_TYPES_WITH_SUBMODULES:
                pinned["freeze_submodules"] = config.hyperparam_freeze_submodules
            # The geometry only enters the model types that build one
            if fields["model_type"] not in MODEL_TYPES_WITH_GEOMETRY:
                pinned["geometry_builder"] = "circular"
            if fields["model_type"] not in MULTIOBJECTIVE_MODEL_TYPES:
                pinned["multiobjective"] = config.hyperparam_multiobjective
            return pinned

        def model_type_prereqs(self) -> list[Study.Case]:
            submodules = self.submodule_prereqs()
            if submodules:
                return submodules
            if self.model_type in MULTIOBJECTIVE_MODEL_TYPES and self.multiobjective:
                # The Wtot and P_oh anchors take the huber deltas the hyperparam power_balance and p_oh cases were tuned with.
                # The model type guard matters when the hyperparam value is True, which pins the prereqs' own flag True
                return [self.hyperparam_case_of(model_type) for model_type in ("power_balance", "p_oh")]
            return []

        def submodule_prereqs(self) -> list[Study.Case]:
            # sciml-taue-shape restores a pre-trained power balance and profile predictor.
            # The power balance itself restores pre-trained p_oh/p_rad.
            # Every prereq is built at the case's own model size, so a sized case sizes the whole model.
            if self.model_type in MODEL_TYPES_WITH_SUBMODULES:
                submodule_types = ("power_balance", "profile")
            elif self.model_type == "power_balance":
                submodule_types = ("p_oh", "p_rad")
            else:
                return []
            return [self.replace_pinned(model_type=submodule_type) for submodule_type in submodule_types]

    #############
    # EXECUTION #
    #############

    @classmethod
    def sweep_config(cls, model_type: str) -> dict:
        """A pseudo-type sweeps with the owning study's yaml of its configured variant, so it tunes as that study's case would.

        p_oh, p_rad and power_balance (as config.power_balance_model_type) take the power balance study's,
        profile (as config.profile_model_type) the profile study's, every top-level type this study's own.
        """
        if model_type in POWER_BALANCE_SUBMODULE_TYPES:
            variant = config.power_balance_model_type if model_type == "power_balance" else model_type
            return PowerBalanceStudy.sweep_config(variant)
        if model_type == "profile":
            return ProfileStudy.sweep_config(config.profile_model_type)
        return super().sweep_config(model_type)

    def base_dataloader_config(self, case: Case) -> dict:
        return {
            **self.target_split_config(case),
            # Fixed loader settings, no sweep changes them (test_sweep_configs)
            "segment_length_train": SEGMENT_LENGTH_TRAIN,
            "segment_overlap_train": SEGMENT_OVERLAP_TRAIN,
            "max_padding_fraction_train": MAX_PADDING_FRACTION_TRAIN,
            "batch_size": TRANSPORT_BATCH_SIZE,
            # Validation scores whole episodes
            "segment_length_val": None,
            "segment_overlap_val": 0,
        }

    def base_loss_config(self, case: Case) -> dict:
        # The power balance pseudo-types train with the power balance study's losses and fallbacks
        if case.model_type in POWER_BALANCE_SUBMODULE_TYPES:
            return dict(POWER_BALANCE_LOSS_DEFAULTS)
        return {
            # The training loss is the huber of chi (trb_utils.huber_profile_loss), so both deltas are in GP-fit error bars,
            # with the profile study's fallbacks for cases run without a tuned config.
            # The chi validation loss reads no delta
            "huber_delta": 1.0,
            "gradient_weight": 0.1,
            "huber_delta_grad": 3.0,
            # Charged per diverged (non-finite) fresh timeslice in validation, sized to swamp ordinary loss differences
            # so a diverged trial cannot win the sweep.
            # The validation chi is ~1 per fresh timeslice, so one diverged timeslice in a thousand adds ~10 to it.
            # Training has no penalty, popsim masks a diverged sample out of its step
            "divergence_penalty_val": 1e4,
            # Anchor terms keeping the sciml-taue-shape submodule predictions close to
            # the measured signals while the whole module trains on the
            # profiles: the power balance's Wtot plus its own p_oh/p_rad
            # submodules. A multiobjective case anchors its own Wtot and P_oh with the same weights.
            # Each residual is relative to the device's typical value (trb_utils.residual_scales), an untuned prior of 0.1 each.
            # Training loss only, and a no-op for cases whose target_vars lack the measured signals.
            # The power balance pseudo-types take the power balance study's own weights (POWER_BALANCE_LOSS_DEFAULTS)
            "anchor_weight_energy_mhd": 0.1,
            "anchor_weight_power_ohm": 0.1,
            "anchor_weight_power_radiated": 0.1,
        }

    def base_optimizer_config(self) -> dict:
        return {
            **super().base_optimizer_config(),
            # During joint sciml-taue-shape training the restored power balance submodule
            # (including its own p_oh/p_rad submodules underneath) trains at a
            # reduced rate so profile-loss gradients do not pull the
            # stored-energy dynamics far from their pretrained behavior. The
            # profile predictor is the part being adapted, it keeps the full
            # schedule. Labeling is by pytree path, so this also applies to
            # the transfer-mode last-layer partition and is a no-op for model
            # types without a power_balance attribute. The power_balance
            # prereq case reuses this config through PowerBalanceTRB, where
            # only its p_oh_predictor/p_rad_predictor paths match
            "submodule_lr_factors": {
                "power_balance": 0.1,
                "p_oh_predictor": 0.1,
                "p_rad_predictor": 0.1,
            },
        }

    def model_train_spec(self, case: Case, dataloader_config_base: dict) -> ModelTrainSpec:
        # The pseudo-types are built by the owning studies' builders, so they train exactly as those studies' cases do
        if case.model_type in SCALAR_SUBMODULE_SETTINGS:
            return scalar_submodule_train_spec(
                case.model_type,
                dataloader_config_base,
                config.power_balance_data_normalization,
                config.power_balance_stat_normalization,
                case.domain_adaptation,
            )
        if case.model_type == "power_balance":
            submodule_configs = {
                "p_oh_predictor": self.make_submodule_config(case, "p_oh"),
                "p_rad_predictor": self.make_submodule_config(case, "p_rad"),
            }
            return power_balance_train_spec(
                config.power_balance_model_type,
                {**dataloader_config_base, "batch_size": POWER_BALANCE_BATCH_SIZE},
                config.power_balance_data_normalization,
                config.power_balance_stat_normalization,
                case.domain_adaptation,
                config.power_balance_freeze_submodules,
                multiobjective=False,
                submodule_configs=submodule_configs,
            )
        if case.model_type == "profile":
            return profile_train_spec(
                config.profile_model_type,
                {**dataloader_config_base, "batch_size": PROFILE_BATCH_SIZE},
                config.data_normalization,
                case.domain_adaptation,
                freeze_shapes=PROFILE_SUBMODULE_FREEZE_SHAPES,
                geometry_builder="circular",
            )

        # A top-level model type, read from the declarations of its class
        model_class = MODEL_CLASS_BY_TYPE[case.model_type]
        anchored_signals = list(model_class.ANCHORED_SIGNALS)
        if case.multiobjective:
            anchored_signals.extend(model_class.MULTIOBJECTIVE_SIGNALS)
        # The anchored signals are targets, so the training loss anchors the predictions of the model to them
        target_vars = [*TRANSPORT_TARGET_VARS, *anchored_signals]
        dataloader_config = {
            "input_vars": list(TRANSPORT_INPUT_VARS),
            "target_vars": target_vars,
            "state_vars": TRANSPORT_STATE_VARS,
            # The measured powers a case does not anchor are loaded too, only to keep the segments of every case identical
            "extra_vars": [power_var for power_var in MEASURED_POWER_VARS if power_var not in target_vars],
        }
        if model_class.HISTORY_VARS:
            dataloader_config["history_vars"] = list(model_class.HISTORY_VARS)
        model_init_config = {
            "model_type": case.model_type,
            "data_normalization": config.data_normalization,
            "domain_adaptation": case.domain_adaptation,
            **model_class.model_init_defaults(case.model_type),
        }
        if model_class.TAKES_SUBMODULES:
            model_init_config["freeze_submodules"] = case.freeze_submodules
            model_init_config["submodules"] = {
                "power_balance": self.make_submodule_config(case, "power_balance"),
                "profile_predictor": self.make_submodule_config(case, "profile"),
            }
        if model_class.BUILDS_GEOMETRY:
            model_init_config["geometry_builder"] = case.geometry_builder
        if model_class.MULTIOBJECTIVE_SIGNALS:
            model_init_config["multiobjective"] = case.multiobjective
        return ModelTrainSpec(
            train_run_builder=TRANSPORT_TRB,
            dataloader_config={**dataloader_config, **dataloader_config_base},
            model_init_config=model_init_config,
            model_class=model_class,
            target_value_count=TRANSPORT_TARGET_VALUES,
        )

    ############
    # ANALYSIS #
    ############

    def run_analysis(self, enable_parallelism: bool, item_names: tuple[str, ...], cases: list[Study.Case], recompute: bool) -> None:
        # The figures are the stage grid of the collected metrics, the headline being the chi it was selected on
        run_summary_analysis(
            self,
            enable_parallelism,
            item_names,
            cases,
            recompute,
            LAYOUT,
            SUBSET_LAYOUT,
            COMPARISON_FAMILIES,
            TABLE_SPEC,
            figures_from_metrics=True,
        )


if __name__ == "__main__":
    fire.Fire(
        {
            "run_study": TransportStudy.run_study,
            "reset_study": TransportStudy.reset_study,
            "run_metrics": TransportStudy.run_metrics,
        }
    )
