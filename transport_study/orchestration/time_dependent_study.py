"""Base of the studies whose cases train on segments of a shot and carry a state, power balance and transport.

It holds what those studies share beyond Study:
the horizon axes, which set what the state of a training segment starts from (modules/segment_starts.py),
the segment settings of the dataloader config, and the lead-time metric item.
The profile study trains on single timeslices, so it derives from Study alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, ClassVar

from pydantic import Field

from transport_study.config import CaseAxis, config
from transport_study.modules.segment_starts import (
    BASE_GTF_ALPHA_BLEND,
    BASE_GTF_ALPHA_COIN,
    BASE_HORIZON_METHOD,
    BASE_START_NOISE_WIDTH,
    GTF_HORIZON_METHOD,
    HORIZON_METHODS,
    LONG_HORIZON_METHOD,
    NOISE_HORIZON_METHOD,
    START_HORIZON_METHODS,
)
from transport_study.modules.trb_utils import (
    MAX_PADDING_FRACTION_TRAIN,
    SEGMENT_LENGTH_TRAIN,
    SEGMENT_OVERLAP_TRAIN,
)
from transport_study.orchestration.study import LEAD_TIME_ITEM, CaseGridConfig, Study

# Width of a noise factor, the standard deviation of its log
NoiseWidth = Annotated[float, Field(gt=0)]
# Share of the measurement in a gtf start, or the probability of a measured one.
# At 1 every start is the measurement, which is the data method
MeasuredShare = Annotated[float, Field(ge=0, lt=1)]


class TimeDependentStudy(Study):
    """Study of time-dependent models, trained on segments and scored on whole shots

    A subclass nests a Config and a Case derived from the ones here,
    and implements segment_batch_size and state_prediction_vars beside the hooks of Study.
    """

    METRIC_ITEMS = (*Study.METRIC_ITEMS, LEAD_TIME_ITEM)

    class Config(CaseGridConfig):
        # How a training segment starts (segment_starts.HORIZON_METHODS)
        horizon_methods: Annotated[tuple[str, ...], CaseAxis("horizon_method")] = ("gtf",)
        # Width of the lognormal factor of the noise method
        start_noise_widths: Annotated[tuple[NoiseWidth, ...], CaseAxis("start_noise_width")] = (0.1,)
        # Share of the measurement in a blended start of the gtf method once its ramp ends
        gtf_alpha_blends: Annotated[tuple[MeasuredShare, ...], CaseAxis("gtf_alpha_blend")] = (0.25,)
        # Probability that a segment of the gtf method starts from the measurement alone
        gtf_alpha_coins: Annotated[tuple[MeasuredShare, ...], CaseAxis("gtf_alpha_coin")] = (0.25,)
        # Segment length of the long method, in steps of the 1 ms timebase
        long_segment_length_train: int = Field(default=1000, gt=SEGMENT_LENGTH_TRAIN)
        # Epochs over which the predicted part of a gtf start rises from 0 to its share
        gtf_ramp_epochs: int = Field(default=20, ge=1)
        # Horizon axes of the hyperparam cases, whose tuned config every horizon method of the study trains with.
        # The axes the method ignores are pinned (Case.pin_inapplicable_axes)
        hyperparam_horizon_method: str = "gtf"
        hyperparam_start_noise_width: NoiseWidth = 0.1
        hyperparam_gtf_alpha_blend: MeasuredShare = 0.25
        hyperparam_gtf_alpha_coin: MeasuredShare = 0.25

        FIELD_CHOICES: ClassVar[dict[str, tuple]] = {
            "horizon_methods": HORIZON_METHODS,
            "hyperparam_horizon_method": HORIZON_METHODS,
        }

    @dataclass
    class Case(Study.Case):
        """A case with the horizon axes, see Study.Case for the axes every study shares.

        A subclass sets the axes with set_horizon_axes before init_common,
        and extends STR_TOKEN_FIELDS and HYPERPARAM_FIELDS with the ones here.

        horizon_method: how a training segment starts (segment_starts.HORIZON_METHODS),
        pinned to data for the STATELESS_MODEL_TYPES.
        Every method shares the sweep of the hyperparam method, named hz_<method> unless data
        - data: the measured state at the first step of the segment
        - long: the measured state, on segments of long_segment_length_train steps
        - noise: the measured state times a lognormal factor of width start_noise_width
        - gtf: sparse generalized teacher forcing, a mix of the measured state and the one the live model predicts for the first step,
          from a rollout of the whole shot at the start of the epoch

        start_noise_width: width of the lognormal factor of the noise method, the standard deviation of its log.
        Pinned to BASE_START_NOISE_WIDTH outside the noise method, named nw_<width> at any other width

        gtf_alpha_blend: share of the measurement in a blended gtf start once its ramp ends,
        share x measured + (1 - share) x predicted.
        At 0 a start that is not left on the measurement is then the prediction alone.
        The predicted part is 0 in the first epoch and rises linearly over gtf_ramp_epochs.
        Pinned to 1 outside the gtf method, named blend_<share> unless 1

        gtf_alpha_coin: probability that a segment of the gtf method starts from the measurement alone, drawn per segment and epoch.
        The other segments are blended, and the probability is the same in every epoch.
        Pinned to 0 outside the gtf method, named coin_<probability> unless 0
        """

        horizon_method: str
        start_noise_width: float
        gtf_alpha_blend: float
        gtf_alpha_coin: float

        # Model types that train on single timeslices and carry no state, the submodule prereqs of the others
        STATELESS_MODEL_TYPES: ClassVar[tuple[str, ...]] = ()
        # A measured start, the base noise width, and no coin leave no token
        STR_TOKEN_FIELDS: ClassVar[tuple[tuple[str, str, object], ...]] = (
            ("hz_", "horizon_method", BASE_HORIZON_METHOD),
            ("nw_", "start_noise_width", BASE_START_NOISE_WIDTH),
            ("blend_", "gtf_alpha_blend", BASE_GTF_ALPHA_BLEND),
            ("coin_", "gtf_alpha_coin", BASE_GTF_ALPHA_COIN),
        )
        HYPERPARAM_FIELDS: ClassVar[tuple[str, ...]] = ("horizon_method", "start_noise_width", "gtf_alpha_blend", "gtf_alpha_coin")

        # The dataclass decorator would null an inherited __hash__
        __hash__ = Study.Case.__hash__

        def set_horizon_axes(self, horizon_method: str, start_noise_width: float, gtf_alpha_blend: float, gtf_alpha_coin: float) -> None:
            """Set the horizon axes, the numbers as floats so a case has one name however its TOML writes them"""
            self.horizon_method = horizon_method
            self.start_noise_width = float(start_noise_width)
            self.gtf_alpha_blend = float(gtf_alpha_blend)
            self.gtf_alpha_coin = float(gtf_alpha_coin)

        def validate(self):
            super().validate()
            if self.horizon_method not in HORIZON_METHODS:
                raise ValueError(f"Unknown horizon method: {self.horizon_method}")
            if not self.start_noise_width > 0:
                raise ValueError(f"start_noise_width must be above 0, got {self.start_noise_width}")
            # A gtf start at a blended share of 1 never leaves the measurement, the data method
            if self.horizon_method == GTF_HORIZON_METHOD and not 0 <= self.gtf_alpha_blend < BASE_GTF_ALPHA_BLEND:
                raise ValueError(f"gtf_alpha_blend must be at least 0 and below {BASE_GTF_ALPHA_BLEND}, got {self.gtf_alpha_blend}")
            if not 0 <= self.gtf_alpha_coin < 1:
                raise ValueError(f"gtf_alpha_coin must be at least 0 and below 1, got {self.gtf_alpha_coin}")

        @classmethod
        def pin_inapplicable_axes(cls, fields: dict) -> dict:
            pinned = super().pin_inapplicable_axes(fields)
            if fields["model_type"] in cls.STATELESS_MODEL_TYPES:
                pinned["horizon_method"] = BASE_HORIZON_METHOD
            # Only the noise method draws a factor
            if pinned["horizon_method"] != NOISE_HORIZON_METHOD:
                pinned["start_noise_width"] = BASE_START_NOISE_WIDTH
            # Only the gtf method mixes a predicted start in
            if pinned["horizon_method"] != GTF_HORIZON_METHOD:
                pinned |= {"gtf_alpha_blend": BASE_GTF_ALPHA_BLEND, "gtf_alpha_coin": BASE_GTF_ALPHA_COIN}
            return pinned

    def segment_batch_size(self, case: Case) -> int:
        """Training batch of the case at the base segment length SEGMENT_LENGTH_TRAIN"""
        raise NotImplementedError

    def state_prediction_vars(self, case: Case) -> dict[str, str]:
        """STATE_PREDICTION_VARS of the class of the model type, read only for a case whose segment starts are rewritten"""
        raise NotImplementedError

    def training_segment_steps(self, case_fields: dict) -> int:
        if case_fields["horizon_method"] == LONG_HORIZON_METHOD:
            return config.long_segment_length_train
        return SEGMENT_LENGTH_TRAIN

    def base_dataloader_config(self, case: Case) -> dict:
        segment_length_train = self.training_segment_steps({"horizon_method": case.horizon_method})
        # A long segment shares the same fraction of its steps with the next,
        # and a batch holds the time steps of a base batch, so its memory and the batches per epoch stay
        segment_overlap_train = segment_length_train * SEGMENT_OVERLAP_TRAIN // SEGMENT_LENGTH_TRAIN
        batch_size = self.segment_batch_size(case) * SEGMENT_LENGTH_TRAIN // segment_length_train
        dataloader_config = {
            **self.target_split_config(case),
            # Fixed loader settings, no sweep changes them (test_sweep_configs)
            "segment_length_train": segment_length_train,
            "segment_overlap_train": segment_overlap_train,
            "max_padding_fraction_train": MAX_PADDING_FRACTION_TRAIN,
            # Memory scales linearly with batch and segment_length_train
            "batch_size": batch_size,
            # Validation scores whole episodes
            "segment_length_val": None,
            "segment_overlap_val": 0,
        }
        if case.horizon_method in START_HORIZON_METHODS:
            state_prediction_vars = self.state_prediction_vars(case)
            # Read by trb_utils.get_time_dep_dataloaders, see segment_starts.case_sample_starts
            dataloader_config["segment_starts"] = {
                "method": case.horizon_method,
                "state_prediction_vars": dict(state_prediction_vars),
                "noise_width": case.start_noise_width,
                "alpha_blend": case.gtf_alpha_blend,
                "alpha_coin": case.gtf_alpha_coin,
                "ramp_epochs": config.gtf_ramp_epochs,
            }
        return dataloader_config
