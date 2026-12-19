from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, ClassVar

if TYPE_CHECKING:
    from popsim.ml import TrainConfig

import fire
import netCDF4  # noqa: F401
from pydantic import Field, field_validator

from transport_study import PACKAGE_ROOT
from transport_study.config import CaseAxis, config
from transport_study.modules.model_types import NN_INIT_DEFAULTS
from transport_study.modules.normalization import (
    FEATURE_SETS,
    METAL_SUFFIX,
    NORM_INPUT_VARS,
    STAT_STAGES,
)
from transport_study.modules.power_balance.models import (
    COMPONENT_CLASS_BY_TYPE,
    COMPONENT_MODEL_TYPES,
    MODEL_CLASS_BY_TYPE,
    MODEL_TYPES,
    MODEL_TYPES_WITH_SUBMODULES,
    MULTIOBJECTIVE_MODEL_TYPES,
)
from transport_study.modules.segment_starts import (
    BASE_GTF_ALPHA_COIN,
    BASE_GTF_START_MIX,
    BASE_HORIZON_METHOD,
    BASE_START_NOISE_WIDTH,
    GTF_HORIZON_METHODS,
    GTF_PREVIOUS_HORIZON_METHODS,
    GTF_START_MIXES,
    HORIZON_METHODS,
    LONG_HORIZON_METHOD,
    MEASURED_START_ALPHA,
    NOISE_HORIZON_METHOD,
    START_HORIZON_METHODS,
)
from transport_study.modules.trb_utils import (
    MAX_PADDING_FRACTION_TRAIN,
    SEGMENT_LENGTH_TRAIN,
    SEGMENT_OVERLAP_TRAIN,
)
from transport_study.orchestration.case_analysis import run_summary_analysis
from transport_study.orchestration.study import (
    BASE_MODEL_SIZE,
    LEAD_TIME_ITEM,
    CaseGridConfig,
    ModelTrainSpec,
    Study,
    model_type_field_choices,
)
from transport_study.orchestration.target_shots import BASE_TARGET_SHOT_ORDER
from transport_study.power_balance_transfer.data_visualization import DataVisualization
from transport_study.power_balance_transfer.plotting import (
    COMPARISON_FAMILIES,
    LAYOUT,
    SUBSET_LAYOUT,
)
from transport_study.power_balance_transfer.tables import SPEC as TABLE_SPEC

# The 7 physical inputs every power-balance model consumes. Normalization is
# done inside the modules (transport_study.modules.normalization), so the
# dataloader always pulls exactly these (the TRB adds ds_source_idx itself)
POWER_BALANCE_INPUT_VARS = list(NORM_INPUT_VARS)
# A p_oh or p_rad case trained alone also reads the measured stored energy, the state of the model that holds it as a submodule
SCALAR_SUBMODULE_INPUT_VARS = [*POWER_BALANCE_INPUT_VARS, "energy_mhd_MJ"]

# Every model type a case of this study can have, the prereq components included
STUDY_MODEL_TYPES = (*MODEL_TYPES, *COMPONENT_MODEL_TYPES)
# The measured powers every case loads, targets of the anchor terms in the training loss of the models that predict them
POWER_TARGET_VARS = ["power_ohm_MW", "power_radiated_MW"]


# Per-submodule train settings shared with the transport study, which trains
# the same p_oh/p_rad prereq cases for its power balance submodule.
# fresh_var keeps the training and validation samples to the timeslices where it is 1 (see trb_utils.get_time_dep_dataloaders):
# P_oh comes from the reconstruction, which the stores hold between reconstructions, P_rad from bolometry
SCALAR_SUBMODULE_SETTINGS = {
    "p_oh": {
        "train_run_builder": "transport_study.modules.power_balance.p_oh.trb.OhmicPowerTRB",
        "target_vars": ["power_ohm_MW", "ds_source_idx"],
        "fresh_var": "fresh_equilibrium",
    },
    "p_rad": {
        "train_run_builder": "transport_study.modules.power_balance.p_rad.trb.RadiatedPowerTRB",
        "target_vars": ["power_radiated_MW", "ds_source_idx"],
        "fresh_var": None,
    },
}

# Training batches, shared with the transport study's power balance pseudo-types.
# Each sits at or below its family's critical batch size (McCandlish et al. 2018),
# past which a larger batch reaches a given loss in about the same steps and wastes the extra samples.
# Gradient noise scale at the best-validation epoch, plain / Adam: dd-mlp 341 / 534, sciml-taue-nn 284 / 304, dd-transformer 2,017 / 4,121.
# The fitted critical batch of dd-mlp grows from about 330 to 930 as the loss falls,
# and every batch from 4096 to the full set needed about the same steps to reach the same loss.
# 512 gives 43 batches per epoch on the hyperparam case.
# The noise scales and the largest batches here were measured on 100-step windows at stride 50.
# For reference, the largest batches on an A100-80GB at about 19,000 parameters, a larger model is unmeasured:
# dd-transformer 8192 (72.6 GB of the 77 GB XLA pool, 12288 runs out of memory),
# dd-mlp / sciml-taue-nn / sciml-taue-scalinglaw 65536 at 4-13 GB, the largest tried, their time per sample flat past 32768.
POWER_BALANCE_BATCH_SIZE = 512
# p_oh / p_rad train on CPU only, on about 2.1 and 2.3M timeslices, so 2048 is about 1,100 steps per epoch.
# p_rad's noise scale at its best epoch is 2,070 / 2,619 (plain / Adam), p_oh's is unusable, its gradient vanishing at convergence.
# For reference, on GPU their time per sample stops falling near 393216 (1.3 GB),
# and a CPU epoch took 24 s at 4096, nearly flat to 16384
SCALAR_SUBMODULE_BATCH_SIZE = 2048

# Independent samples of the most data a power balance case trains on, one per confinement time (see study.TARGET_VALUES_PER_PARAMETER)
POWER_BALANCE_INDEPENDENT_SAMPLES = 106_524
# A sample carries the stored energy, the ohmic power, and the radiated power
POWER_BALANCE_TARGET_VALUES_PER_SAMPLE = 3
# Independent target values the model sizes are set from (study.model_size_updates),
# shared with the power balance pseudo-types of the transport study.
# They size a whole model: a model type without submodules takes all of them,
# each p_oh or p_rad submodule a quarter, and the network of a model that holds submodules what they leave
POWER_BALANCE_TARGET_VALUES = POWER_BALANCE_TARGET_VALUES_PER_SAMPLE * POWER_BALANCE_INDEPENDENT_SAMPLES
SCALAR_SUBMODULE_TARGET_VALUES = POWER_BALANCE_TARGET_VALUES // 4

POWER_BALANCE_TRB = "transport_study.modules.power_balance.trb.PowerBalanceTRB"

# State variable a horizon method rewrites at the start of a training segment, and the output variable predicting it
HORIZON_STATE_VAR = "energy_mhd_MJ"
HORIZON_PREDICTION_VAR = "output.energy_mhd_MJ_pred"

# Fallback loss hyperparameters of every power balance case run without a tuned config,
# also those of the transport study's power balance pseudo-types (p_oh, p_rad, power_balance)
POWER_BALANCE_LOSS_DEFAULTS = {
    # The training residuals are divided by the device's typical value (trb_utils.residual_scales),
    # so the delta is a fraction of it, swept over 1 to 100 percent
    "huber_delta": 0.1,
    # Anchor terms keeping the predicted P_oh / P_rad (the sciml submodules, a multiobjective transformer's heads)
    # close to the measured signals while the whole module trains on Wtot.
    # Training loss only, and a no-op for model types whose target_vars carry no power_ohm_MW / power_radiated_MW.
    # A relative P_oh or P_rad miss weighs a tenth of the same relative Wtot miss, an untuned prior
    "anchor_weight_power_ohm": 0.1,
    "anchor_weight_power_radiated": 0.1,
    # Charged per diverged timeslice in validation (trb_utils.replace_diverged_values), in the unit of the validation loss:
    # [MJ] for Wtot and [MW] for the p_oh / p_rad cases, above any error a kept prediction can score (DIVERGED_SCALAR_LIMIT),
    # so a diverged trial cannot win the sweep.
    # Training has no penalty, popsim masks a sample with a non-finite loss out of its step
    "divergence_penalty_val": 1e4,
}


def scalar_submodule_train_spec(
    submodule_type: str, dataloader_config_base: dict, data_normalization: str, stat_normalization: str, domain_adaptation: str | None
) -> ModelTrainSpec:
    """The spec of a p_oh or p_rad prereq case, the power balance study's and the transport study's pseudo-type's alike."""
    settings = SCALAR_SUBMODULE_SETTINGS[submodule_type]
    return ModelTrainSpec(
        train_run_builder=settings["train_run_builder"],
        dataloader_config={
            "target_vars": settings["target_vars"],
            "fresh_var": settings["fresh_var"],
            "input_vars": SCALAR_SUBMODULE_INPUT_VARS,
            # The submodules load the power balance view
            "data_train_run_builder": POWER_BALANCE_TRB,
            **dataloader_config_base,
            "batch_size": SCALAR_SUBMODULE_BATCH_SIZE,
        },
        model_init_config={
            "model_type": submodule_type,
            **NN_INIT_DEFAULTS,
            "data_normalization": data_normalization,
            "stat_normalization": stat_normalization,
            "domain_adaptation": domain_adaptation,
        },
        model_class=COMPONENT_CLASS_BY_TYPE[submodule_type],
        target_value_count=SCALAR_SUBMODULE_TARGET_VALUES,
    )


def power_balance_train_spec(
    model_type: str,
    dataloader_config_base: dict,
    data_normalization: str,
    stat_normalization: str,
    domain_adaptation: str | None,
    freeze_submodules: bool,
    multiobjective: bool,
    submodule_configs: dict[str, TrainConfig] | None,
) -> ModelTrainSpec:
    """Spec of a power balance model type, read from the declarations of its class, for both studies

    submodule_configs: the train configs of the p_oh / p_rad submodules a model type that takes submodules restores,
    without a p_rad_predictor in a case without a dedicated P_rad, None for every other model type
    """
    model_class = MODEL_CLASS_BY_TYPE[model_type]
    anchored_signals = list(model_class.ANCHORED_SIGNALS)
    if submodule_configs is not None and "p_rad_predictor" not in submodule_configs:
        # Nothing predicts the radiated power without a dedicated P_rad, so nothing is anchored to it
        anchored_signals.remove("power_radiated_MW")
    if multiobjective:
        anchored_signals.extend(model_class.MULTIOBJECTIVE_SIGNALS)
    dataloader_config = {
        "input_vars": POWER_BALANCE_INPUT_VARS,
        # The stored energy and its freshness flag the Wtot loss reads, the anchored signals, and the device label
        "target_vars": ["energy_mhd_MJ", "fresh_equilibrium", *anchored_signals, "ds_source_idx"],
        "state_vars": ["energy_mhd_MJ"],
    }
    # The dataloader drops the NaN slices of every loaded variable,
    # so the measured powers a model does not anchor are loaded too and every model trains on the same segments
    unanchored_power_vars = [power_var for power_var in POWER_TARGET_VARS if power_var not in anchored_signals]
    if unanchored_power_vars:
        dataloader_config["extra_vars"] = unanchored_power_vars
    if model_class.HISTORY_VARS:
        dataloader_config["history_vars"] = list(model_class.HISTORY_VARS)
        # The inputs of the steps before a sample are normalized at the state seed, which needs the device of the sample
        dataloader_config["state_vars"].append("ds_source_idx")
    model_init_config = {
        "model_type": model_type,
        "data_normalization": data_normalization,
        "stat_normalization": stat_normalization,
        "domain_adaptation": domain_adaptation,
        **model_class.model_init_defaults(model_type),
    }
    if model_class.TAKES_SUBMODULES:
        model_init_config |= {"freeze_submodules": freeze_submodules, "submodules": submodule_configs}
    if model_class.MULTIOBJECTIVE_SIGNALS:
        model_init_config["multiobjective"] = multiobjective
    # The submodules of a model are sized in their cases, and its network on the target values they leave:
    # half with p_oh and p_rad, three quarters with p_oh alone
    submodule_count = 0 if submodule_configs is None else len(submodule_configs)
    return ModelTrainSpec(
        train_run_builder=POWER_BALANCE_TRB,
        dataloader_config={**dataloader_config, **dataloader_config_base},
        model_init_config=model_init_config,
        model_class=model_class,
        target_value_count=POWER_BALANCE_TARGET_VALUES - submodule_count * SCALAR_SUBMODULE_TARGET_VALUES,
    )


class PowerBalanceStudy(Study):
    SWEEP_CONFIG_DIR = Path(PACKAGE_ROOT) / "power_balance_transfer" / "sweep_configs"
    STUDY_TYPE = "power_balance_transfer"
    RESIDUAL_SCALE_LOSS = True
    ANCHOR_DELTA_MODEL_TYPES: ClassVar[dict[str, str]] = {"power_ohm_MW": "p_oh", "power_radiated_MW": "p_rad"}
    DATA_VISUALIZATION = DataVisualization
    ANALYSIS_METRICS_MODULE = "transport_study.power_balance_transfer.study_metrics"
    METRIC_ITEMS = (*Study.METRIC_ITEMS, LEAD_TIME_ITEM)
    ANALYSIS_REPORTS_MODULE = "transport_study.power_balance_transfer.case_reports"
    TUNED_LOSS_KEYS = ("huber_delta",)

    ##################
    # INITIALIZATION #
    ##################
    class Config(CaseGridConfig):
        # The different cases being compared in this study
        model_types: Annotated[tuple[str, ...], CaseAxis("model_type")] = Field(default_factory=lambda: MODEL_TYPES)
        # Feature sets of the network inputs (normalization.FEATURE_SETS)
        data_normalization_methods: Annotated[tuple[str, ...], CaseAxis("data_normalization")] = Field(default_factory=lambda: FEATURE_SETS)
        # Stat stages applied to the feature vector (normalization.STAT_STAGES)
        stat_normalization_methods: Annotated[tuple[str, ...], CaseAxis("stat_normalization")] = Field(default_factory=lambda: ("none",))
        freeze_submodules_options: Annotated[tuple[bool, ...], CaseAxis("freeze_submodules")] = Field(default_factory=lambda: (False,))
        multiobjective_options: Annotated[tuple[bool, ...], CaseAxis("multiobjective")] = Field(default_factory=lambda: (False,))
        dedicated_p_rad_options: Annotated[tuple[bool, ...], CaseAxis("dedicated_p_rad")] = Field(default_factory=lambda: (True,))
        num_target_shots_options: Annotated[tuple[int, ...], CaseAxis("num_target_shots")] = Field(
            default_factory=lambda: (0, 1, 3, 10, 32)
        )
        # How a training segment starts (segment_starts.HORIZON_METHODS)
        horizon_methods: Annotated[tuple[str, ...], CaseAxis("horizon_method")] = Field(default_factory=lambda: (BASE_HORIZON_METHOD,))
        # Width of the lognormal factor of the noise horizon method, the standard deviation of its log
        start_noise_widths: Annotated[tuple[float, ...], CaseAxis("start_noise_width")] = Field(
            default_factory=lambda: (BASE_START_NOISE_WIDTH,)
        )
        # Share of the measurement in the start of a segment once the ramp of a gtf method ends, at least 0 and below 1
        gtf_alpha_finals: Annotated[tuple[float, ...], CaseAxis("gtf_alpha_final")] = Field(default_factory=lambda: (0.0,))
        # How a gtf method mixes the measured and the predicted start (segment_starts.GTF_START_MIXES)
        gtf_start_mixes: Annotated[tuple[str, ...], CaseAxis("gtf_start_mix")] = Field(default_factory=lambda: (BASE_GTF_START_MIX,))
        # Probability that a segment of the blend mix of a gtf method starts from the measurement alone, at least 0 and below 1
        gtf_alpha_coins: Annotated[tuple[float, ...], CaseAxis("gtf_alpha_coin")] = Field(default_factory=lambda: (BASE_GTF_ALPHA_COIN,))
        # Segment length of the long horizon method, in steps of the 1 ms timebase
        long_segment_length_train: int = Field(default=1000, gt=SEGMENT_LENGTH_TRAIN)
        # Epochs over which the measured share of a gtf start falls from 1 to gtf_alpha_final
        gtf_ramp_epochs: int = Field(default=20, ge=1)
        # Hyperparameter tuning case configuration
        # (hyperparam_domain_adaptation and hyperparam_num_target_shots live on CaseGridConfig)
        hyperparam_data_normalization: str = "normalized-fgw"
        hyperparam_stat_normalization: str = "none"
        hyperparam_freeze_submodules: bool = False
        hyperparam_multiobjective: bool = False
        hyperparam_dedicated_p_rad: bool = True

        FIELD_CHOICES: ClassVar[dict[str, tuple]] = {
            **model_type_field_choices(STUDY_MODEL_TYPES),
            "data_normalization_methods": FEATURE_SETS,
            "hyperparam_data_normalization": FEATURE_SETS,
            "stat_normalization_methods": STAT_STAGES,
            "hyperparam_stat_normalization": STAT_STAGES,
            "horizon_methods": HORIZON_METHODS,
            "gtf_start_mixes": GTF_START_MIXES,
        }

        @field_validator("gtf_alpha_finals")
        @classmethod
        def _validate_gtf_alpha_finals(cls, v: tuple[float, ...]) -> tuple[float, ...]:
            invalid = [alpha for alpha in v if not 0 <= alpha < MEASURED_START_ALPHA]
            if invalid:
                raise ValueError(f"Invalid gtf_alpha_finals: {invalid}. Each must be at least 0 and below {MEASURED_START_ALPHA}.")
            return v

        @field_validator("gtf_alpha_coins")
        @classmethod
        def _validate_gtf_alpha_coins(cls, v: tuple[float, ...]) -> tuple[float, ...]:
            invalid = [alpha_coin for alpha_coin in v if not 0 <= alpha_coin < 1]
            if invalid:
                raise ValueError(f"Invalid gtf_alpha_coins: {invalid}. Each must be at least 0 and below 1.")
            return v

        @field_validator("start_noise_widths")
        @classmethod
        def _validate_start_noise_widths(cls, v: tuple[float, ...]) -> tuple[float, ...]:
            invalid = [width for width in v if not width > 0]
            if invalid:
                raise ValueError(f"Invalid start_noise_widths: {invalid}. Each must be above 0.")
            return v

    @dataclass
    class Case(Study.Case):
        """The power balance case, see Study.Case for the shared axes.

        model_type:
        - sciml-taue-scalinglaw: H89, H98 and P_LH scaling laws predict tau_e
        - sciml-taue-nn: a neural network predicts tau_e, the power balance does the rest
        - dd-mlp: an MLP predicts the stored-energy evolution from the inputs and its own predicted stored energy
        - dd-transformer: one attention block over the input features of the recent steps
        - p_oh / p_rad: the submodule predictors, prereq cases of the sciml-taue-* types alone

        data_normalization: the feature set the networks of the model read (normalization.FEATURE_SETS),
        which also sets the unit of what they predict
        - engineering: Ip, the stored energy, and the rest in their working units, predictions in physical units
        - dimensionless: q_star, epsilon, the elongation, rho*, nu*, beta_t, and the heating rate per Bohm time,
          predictions in units of the Bohm time
        - normalized-fgw / normalized-debye / normalized-atomic: the dimensionless slots and one dimensional slot,
          the Greenwald fraction, lambda_D / a, or T / E_R
        - <set>-metal: the set and a wall flag, 1 on a metal-wall device

        stat_normalization: the stage applied to the feature vector (normalization.STAT_STAGES),
        fitted on the training data only.
        Named stat_<stage> unless none
        - none: the features as they are
        - zscore-local: per-device zero mean and unit variance
        - coral: per-device covariance alignment to the target device (https://arxiv.org/abs/1612.01939)

        freeze_submodules: whether the sciml-taue-* types keep their p_oh / p_rad submodules fixed in joint training,
        the alternative letting them drift from the measured powers toward a better Wtot

        multiobjective: whether the transformer's head also predicts P_oh and P_rad,
        anchored to the measured powers like the sciml submodules (MULTIOBJECTIVE_MODEL_TYPES alone).
        Shares the plain case's sweep, named mo_True

        dedicated_p_rad: whether the sciml-taue-* types hold a P_rad submodule and subtract its power in the step,
        dW/dt = P_aux + P_oh - P_rad - Wtot / tau_e.
        Without it the step is dW/dt = P_aux + P_oh - Wtot / tau_e, where tau_e counts radiation as a loss,
        and the case has no p_rad prereq and no P_rad anchor.
        Shares the sweep of the case with a dedicated P_rad, named prad_False

        horizon_method: how a training segment starts (segment_starts.HORIZON_METHODS),
        pinned to data for p_oh / p_rad, which carry no state.
        Every method shares the sweep of the data case, named hz_<method> unless data
        - data: the measured state at the first step of the segment
        - long: the measured state, on segments of long_segment_length_train steps
        - noise: the measured stored energy times a lognormal factor of width start_noise_width
        - gtf-present: sparse generalized teacher forcing, the stored energy the live model predicts for the first step
          in a rollout of the whole shot at the start of the epoch
        - gtf-previous: the stored energy predicted for the first step by the training rollouts of the epoch before,
          each batch rolled out a second time by the model of the epoch start
        - gtf-previous-step: the same from the rollouts of the training steps themselves, without a second rollout

        start_noise_width: width of the lognormal factor of the noise method, the standard deviation of its log.
        Pinned to BASE_START_NOISE_WIDTH outside the noise method, named nw_<width> at any other width

        gtf_alpha_final: share of the measurement in a gtf start once its ramp ends.
        The share is 1 in the first epoch and falls linearly over gtf_ramp_epochs.
        Pinned to 1 outside the gtf methods, named alpha_<share> unless 1

        gtf_start_mix: how a gtf method mixes the measured and the predicted start (segment_starts.GTF_START_MIXES),
        pinned to blend outside the gtf methods, named mix_<mix> unless blend
        - blend: share x measured + (1 - share) x predicted
        - sample: the measured start with probability share, else the predicted start, drawn per segment and epoch

        gtf_alpha_coin: probability that a segment of the blend mix starts from the measurement alone, drawn per segment and epoch.
        The other segments are blended at the share of their epoch, and the probability is the same in every epoch.
        Pinned to 0 outside the blend mix of the gtf methods, named coin_<probability> unless 0
        """

        data_normalization: str
        stat_normalization: str
        freeze_submodules: bool
        multiobjective: bool
        dedicated_p_rad: bool
        horizon_method: str
        start_noise_width: float
        gtf_alpha_final: float
        gtf_start_mix: str
        gtf_alpha_coin: float

        VALID_MODEL_TYPES = STUDY_MODEL_TYPES
        # No stat stage, unfrozen submodules, single-objective training, a dedicated P_rad, a measured start,
        # the base noise width, and no coin are the defaults,
        # so only the others show in the name
        STR_TOKEN_FIELDS = (
            ("norm_", "data_normalization"),
            ("stat_", "stat_normalization", "none"),
            ("freeze_", "freeze_submodules", False),
            ("mo_", "multiobjective", False),
            ("prad_", "dedicated_p_rad", True),
            ("hz_", "horizon_method", BASE_HORIZON_METHOD),
            ("nw_", "start_noise_width", BASE_START_NOISE_WIDTH),
            ("alpha_", "gtf_alpha_final", MEASURED_START_ALPHA),
            ("mix_", "gtf_start_mix", BASE_GTF_START_MIX),
            ("coin_", "gtf_alpha_coin", BASE_GTF_ALPHA_COIN),
        )
        HYPERPARAM_FIELDS = (
            "data_normalization",
            "stat_normalization",
            "domain_adaptation",
            "freeze_submodules",
            "multiobjective",
            "dedicated_p_rad",
            "num_target_shots",
        )

        # The dataclass decorator would null an inherited __hash__
        __hash__ = Study.Case.__hash__

        def __init__(
            self,
            model_type: str,
            training_data,
            data_normalization: str,
            domain_adaptation: str | None,
            freeze_submodules: bool,
            num_target_shots: int,
            target_shot_order: str = BASE_TARGET_SHOT_ORDER,
            multiobjective: bool = False,
            model_size: str = BASE_MODEL_SIZE,
            dedicated_p_rad: bool = True,
            stat_normalization: str = "none",
            horizon_method: str = BASE_HORIZON_METHOD,
            gtf_alpha_final: float = MEASURED_START_ALPHA,
            gtf_start_mix: str = BASE_GTF_START_MIX,
            start_noise_width: float = BASE_START_NOISE_WIDTH,
            gtf_alpha_coin: float = BASE_GTF_ALPHA_COIN,
        ):
            self.horizon_method = horizon_method
            self.start_noise_width = float(start_noise_width)
            self.gtf_alpha_final = float(gtf_alpha_final)
            self.gtf_start_mix = gtf_start_mix
            self.gtf_alpha_coin = float(gtf_alpha_coin)
            self.data_normalization = data_normalization
            self.stat_normalization = stat_normalization
            self.freeze_submodules = freeze_submodules
            self.multiobjective = multiobjective
            self.dedicated_p_rad = dedicated_p_rad
            self.init_common(model_type, training_data, domain_adaptation, num_target_shots, target_shot_order, model_size)

        def stat_stage(self) -> str:
            return self.stat_normalization

        def validate(self):
            super().validate()
            if self.data_normalization not in FEATURE_SETS:
                raise ValueError(f"Unknown feature set: {self.data_normalization}")
            if self.stat_normalization not in STAT_STAGES:
                raise ValueError(f"Unknown stat stage: {self.stat_normalization}")
            if self.horizon_method not in HORIZON_METHODS:
                raise ValueError(f"Unknown horizon method: {self.horizon_method}")
            if self.gtf_start_mix not in GTF_START_MIXES:
                raise ValueError(f"Unknown gtf start mix: {self.gtf_start_mix}")
            if not self.start_noise_width > 0:
                raise ValueError(f"start_noise_width must be above 0, got {self.start_noise_width}")
            # A gtf start at a final share of 1 never leaves the measurement, the data method
            if self.horizon_method in GTF_HORIZON_METHODS and not 0 <= self.gtf_alpha_final < MEASURED_START_ALPHA:
                raise ValueError(f"gtf_alpha_final must be at least 0 and below {MEASURED_START_ALPHA}, got {self.gtf_alpha_final}")
            if not 0 <= self.gtf_alpha_coin < 1:
                raise ValueError(f"gtf_alpha_coin must be at least 0 and below 1, got {self.gtf_alpha_coin}")

        @classmethod
        def _hyperparam_field_values(cls) -> dict:
            # Every horizon method shares the hyperparam case and sweep of the data method
            return {
                **super()._hyperparam_field_values(),
                "horizon_method": BASE_HORIZON_METHOD,
                "start_noise_width": BASE_START_NOISE_WIDTH,
                "gtf_alpha_final": MEASURED_START_ALPHA,
                "gtf_start_mix": BASE_GTF_START_MIX,
                "gtf_alpha_coin": BASE_GTF_ALPHA_COIN,
            }

        def is_impossible(self) -> bool:
            # The wall flag is constant inside a device, so a per-device z-score sets it to 0 on every device,
            # a duplicate of the set without the flag.
            # CORAL passes the flag through unaligned, so its cases stay
            duplicates_plain_set = self.data_normalization.endswith(METAL_SUFFIX) and self.stat_normalization == "zscore-local"
            # CORAL is the identity without target shots to align to,
            # so a case trained on the sources alone is a duplicate of the one without a stat stage
            source_only = self.domain_adaptation is None and not self.training_data.exnihilo
            duplicates_no_stat_stage = source_only and self.stat_normalization == "coral"
            # The hyperparam case stays, every other case is built on it
            if (duplicates_plain_set or duplicates_no_stat_stage) and not self.is_hyperparam_case():
                return True
            return super().is_impossible()

        @classmethod
        def pin_inapplicable_axes(cls, fields: dict) -> dict:
            pinned = super().pin_inapplicable_axes(fields)
            # Only the structured models have submodules to freeze, and a P_rad submodule to go without
            if fields["model_type"] not in MODEL_TYPES_WITH_SUBMODULES:
                pinned |= {
                    "freeze_submodules": config.hyperparam_freeze_submodules,
                    "dedicated_p_rad": config.hyperparam_dedicated_p_rad,
                }
            if fields["model_type"] not in MULTIOBJECTIVE_MODEL_TYPES:
                pinned |= {"multiobjective": config.hyperparam_multiobjective}
            # p_oh and p_rad carry no state, their samples are single timeslices
            if fields["model_type"] in COMPONENT_MODEL_TYPES:
                pinned["horizon_method"] = BASE_HORIZON_METHOD
            # Only the noise method draws a factor
            if pinned["horizon_method"] != NOISE_HORIZON_METHOD:
                pinned["start_noise_width"] = BASE_START_NOISE_WIDTH
            # Only a gtf method mixes a predicted start in
            if pinned["horizon_method"] not in GTF_HORIZON_METHODS:
                pinned |= {"gtf_alpha_final": MEASURED_START_ALPHA, "gtf_start_mix": BASE_GTF_START_MIX}
            # The coin leaves segments of the blend mix of a gtf method on the measurement, the sample mix draws its own
            if pinned["horizon_method"] not in GTF_HORIZON_METHODS or pinned["gtf_start_mix"] != BASE_GTF_START_MIX:
                pinned["gtf_alpha_coin"] = BASE_GTF_ALPHA_COIN
            return pinned

        def model_type_prereqs(self) -> list[Study.Case]:
            submodules = self.submodule_prereqs()
            if submodules:
                return submodules
            # A multiobjective case's anchors take the huber deltas the hyperparam p_oh / p_rad cases were tuned with.
            # The model type guard matters when the hyperparam value is True, which pins the submodules' own flag True
            if self.model_type in MULTIOBJECTIVE_MODEL_TYPES and self.multiobjective:
                return [self.hyperparam_case_of(submodule_type) for submodule_type in COMPONENT_MODEL_TYPES]
            return []

        def submodule_prereqs(self) -> list[Study.Case]:
            # The structured models restore pre-trained p_oh/p_rad submodules at the case's own model size,
            # so a sized case sizes the whole model
            # A case without a dedicated P_rad restores no p_rad submodule
            if self.model_type not in MODEL_TYPES_WITH_SUBMODULES:
                return []
            submodule_types = [
                submodule_type for submodule_type in COMPONENT_MODEL_TYPES if submodule_type != "p_rad" or self.dedicated_p_rad
            ]
            return [self.replace_pinned(model_type=submodule_type) for submodule_type in submodule_types]

    #############
    # EXECUTION #
    #############

    def training_segment_steps(self, case_fields: dict) -> int:
        if case_fields["horizon_method"] == LONG_HORIZON_METHOD:
            return config.long_segment_length_train
        return SEGMENT_LENGTH_TRAIN

    def base_dataloader_config(self, case: Case) -> dict:
        segment_length_train = self.training_segment_steps({"horizon_method": case.horizon_method})
        # A long segment shares the same fraction of its steps with the next,
        # and a batch holds the time steps of a base batch, so its memory and the batches per epoch stay
        segment_overlap_train = segment_length_train * SEGMENT_OVERLAP_TRAIN // SEGMENT_LENGTH_TRAIN
        batch_size = POWER_BALANCE_BATCH_SIZE * SEGMENT_LENGTH_TRAIN // segment_length_train
        dataloader_config = {
            **self.target_split_config(case),
            # Fixed loader settings, no sweep changes them (test_sweep_configs)
            "segment_length_train": segment_length_train,
            "segment_overlap_train": segment_overlap_train,
            "max_padding_fraction_train": MAX_PADDING_FRACTION_TRAIN,
            # Memory scales linearly with batch and segment_length_train, see POWER_BALANCE_BATCH_SIZE
            "batch_size": batch_size,
            # Validation scores whole episodes
            "segment_length_val": None,
            "segment_overlap_val": 0,
        }
        if case.horizon_method in START_HORIZON_METHODS:
            # Read by trb_utils.get_time_dep_dataloaders, see segment_starts.SegmentStarts
            dataloader_config["segment_starts"] = {
                "method": case.horizon_method,
                "state_var": HORIZON_STATE_VAR,
                "prediction_var": HORIZON_PREDICTION_VAR,
                "noise_width": case.start_noise_width,
                "alpha_final": case.gtf_alpha_final,
                "start_mix": case.gtf_start_mix,
                "alpha_coin": case.gtf_alpha_coin,
                "ramp_epochs": config.gtf_ramp_epochs,
                # A resumed run of GTF_PREVIOUS_HORIZON_METHODS reads the predictions of the epoch of its checkpoint,
                # at most epochs_per_val epochs before the newest
                "carry_keep_epochs": config.epochs_per_val + 1,
            }
        return dataloader_config

    def _seeded_train_config(self, train_config: TrainConfig, case: Case, seed: int) -> TrainConfig:
        seeded_train_config = super()._seeded_train_config(train_config, case, seed)
        if case.horizon_method not in GTF_PREVIOUS_HORIZON_METHODS:
            return seeded_train_config
        # The predictions a resumed run starts from are kept beside the checkpoints of the seed
        segment_start_settings = {
            **seeded_train_config.dataloader_config["segment_starts"],
            "carry_dir": seeded_train_config.checkpoint_dir,
        }
        dataloader_config = {**seeded_train_config.dataloader_config, "segment_starts": segment_start_settings}
        return seeded_train_config.model_copy(update={"dataloader_config": dataloader_config})

    def base_optimizer_config(self) -> dict:
        return {
            **super().base_optimizer_config(),
            # The p_oh/p_rad submodules train at a reduced rate relative to
            # the taue network so joint training does not pull them far from
            # their pretrained behavior. In transfer finetunes this stacks
            # with the target-only lr0 scale on purpose: the submodules
            # already ran their own pretrain + finetune prereq chain, so the
            # joint finetune lets their last layers drift only at 0.1x the
            # transfer LR.
            # No-op for model types without submodules (no matching pytree paths)
            "submodule_lr_factors": {"p_oh_predictor": 0.1, "p_rad_predictor": 0.1},
        }

    def base_loss_config(self, case: Case) -> dict:
        return dict(POWER_BALANCE_LOSS_DEFAULTS)

    def model_train_spec(self, case: Case, dataloader_config_base: dict) -> ModelTrainSpec:
        if case.model_type in COMPONENT_MODEL_TYPES:
            return scalar_submodule_train_spec(
                case.model_type, dataloader_config_base, case.data_normalization, case.stat_normalization, case.domain_adaptation
            )
        submodule_configs = None
        if case.model_type in MODEL_TYPES_WITH_SUBMODULES:
            submodule_configs = {"p_oh_predictor": self.make_submodule_config(case, "p_oh")}
            if case.dedicated_p_rad:
                submodule_configs["p_rad_predictor"] = self.make_submodule_config(case, "p_rad")
        return power_balance_train_spec(
            case.model_type,
            dataloader_config_base,
            case.data_normalization,
            case.stat_normalization,
            case.domain_adaptation,
            case.freeze_submodules,
            case.multiobjective,
            submodule_configs,
        )

    ############
    # ANALYSIS #
    ############

    def run_analysis(self, enable_parallelism: bool, item_names: tuple[str, ...], cases: list[Study.Case], recompute: bool) -> None:
        run_summary_analysis(self, enable_parallelism, item_names, cases, recompute, LAYOUT, SUBSET_LAYOUT, COMPARISON_FAMILIES, TABLE_SPEC)


if __name__ == "__main__":
    fire.Fire(
        {
            "run_study": PowerBalanceStudy.run_study,
            "reset_study": PowerBalanceStudy.reset_study,
            "run_metrics": PowerBalanceStudy.run_metrics,
        }
    )
