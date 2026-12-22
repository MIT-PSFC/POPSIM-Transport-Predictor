from typing import ClassVar

from transport_study.orchestration.data_visualization import (
    DataVisualizationBase,
    stage_var_groups,
)

# The slots every dimensionless feature set shares
_SHARED_PAIRS = [("q_star", "epsilon"), ("rho_star_percent", "log_nu_star"), ("beta_t_percent", "bohm_heating_rate")]
_ENGINEERING_PAIRS = [
    ("ip_MA", "log_energy_mhd_MJ"),
    ("geometric_axis_r", "minor_radius"),
    ("n_e_line_average_1e20", "b_geo"),
    ("power_MW", "elongation_volumetric"),
]


class DataVisualization(DataVisualizationBase):
    STUDY_TYPE: ClassVar[str] = "power_balance_transfer"

    # Variable pairs to plot per feature set and stat stage (organize_data.normalize_domain).
    # Power-balance datasets always carry power_additional_MW (signals.convert_to_working_units sums the heating powers),
    # so the power slots are safe to plot.
    # The dimensionless-zero and dimensionless-embedding sets hold no measured slot the other sets lack, so they have no figure.
    # zscore-global shifts and scales every device alike, so its figures would differ from those without a stage in the axes alone,
    # and so would those of impute-global.
    # The pairs of a fitted stage are slots of one feature set, whose joint vector the stage is fitted on
    VAR_GROUPS: ClassVar[dict[tuple[str, str], list[list[str]]]] = {
        ("raw", "none"): [
            ["ip_MA", "energy_mhd_MJ"],
            ["geometric_axis_r", "minor_radius"],
            ["n_e_line_average_1e20", "b_geo"],
            ["power_additional_MW", "elongation_volumetric"],
        ],
        **stage_var_groups("engineering", _ENGINEERING_PAIRS, ("zscore-local", "impute-local", "coral")),
        **stage_var_groups(
            "dimensionless-fgw",
            [*_SHARED_PAIRS, ("greenwald_fraction", "elongation_volumetric")],
            ("none", "zscore-local", "impute-local", "coral"),
        ),
        **stage_var_groups(
            "dimensionless-debye", [*_SHARED_PAIRS, ("log_debye_length_over_minor_radius", "elongation_volumetric")], ("none",)
        ),
        **stage_var_groups("dimensionless-atomic", [*_SHARED_PAIRS, ("log_temperature_over_rydberg", "elongation_volumetric")], ("none",)),
    }
