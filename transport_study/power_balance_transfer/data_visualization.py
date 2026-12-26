from typing import ClassVar

from transport_study.orchestration.data_visualization import (
    DataVisualizationBase,
    stage_var_groups,
)

# The slots every dimensionless feature set shares
_SHARED_PAIRS = [("log_q_star", "log_epsilon"), ("log_rho_star_percent", "log_nu_star"), ("log_beta_t_percent", "log_bohm_heating_rate")]
_ENGINEERING_PAIRS = [
    ("log_ip_MA", "log_energy_mhd_MJ"),
    ("log_geometric_axis_r", "log_minor_radius"),
    ("log_n_e_line_average_1e20", "log_b_geo"),
    ("log_power_MW", "log_elongation_volumetric"),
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
        **stage_var_groups("engineering", _ENGINEERING_PAIRS, ("none", "zscore-local", "impute-local", "coral")),
        **stage_var_groups(
            "dimensionless-fgw",
            [*_SHARED_PAIRS, ("log_greenwald_fraction", "log_elongation_volumetric")],
            ("none", "zscore-local", "impute-local", "coral"),
        ),
        **stage_var_groups(
            "dimensionless-debye", [*_SHARED_PAIRS, ("log_debye_length_over_minor_radius", "log_elongation_volumetric")], ("none",)
        ),
        **stage_var_groups(
            "dimensionless-atomic", [*_SHARED_PAIRS, ("log_temperature_over_rydberg", "log_elongation_volumetric")], ("none",)
        ),
    }
