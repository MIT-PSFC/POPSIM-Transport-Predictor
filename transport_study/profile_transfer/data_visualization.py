from typing import ClassVar

from transport_study.orchestration.data_visualization import (
    DataVisualizationBase,
    stage_var_groups,
)

# The slots every dimensionless feature set shares
_SHARED_PAIRS = [
    ("log_q_star", "log_epsilon"),
    ("log_rho_star_percent", "log_nu_star"),
    ("triangularity_upper", "log_elongation_volumetric"),
]
_ENGINEERING_PAIRS = [
    ("log_ip_MA", "log_beta_n"),
    ("log_geometric_axis_r", "log_minor_radius"),
    ("log_n_e_line_average_1e20", "log_b_geo"),
    ("triangularity_upper", "log_elongation_volumetric"),
]


class DataVisualization(DataVisualizationBase):
    STUDY_TYPE: ClassVar[str] = "profile_transfer"
    # The profile models read no power, beta_n in place of the stored energy, and the triangularities
    FEATURE_SPACE: ClassVar[str] = "profile"

    # Variable pairs to plot per feature set and stat stage (organize_data.normalize_domain),
    # for the same sets and stages as in the power balance study
    VAR_GROUPS: ClassVar[dict[tuple[str, str], list[list[str]]]] = {
        **stage_var_groups("engineering", _ENGINEERING_PAIRS, ("none", "zscore-local", "impute-local", "coral")),
        **stage_var_groups(
            "dimensionless-fgw",
            [*_SHARED_PAIRS, ("log_beta_t_percent", "log_greenwald_fraction")],
            ("none", "zscore-local", "impute-local", "coral"),
        ),
        **stage_var_groups(
            "dimensionless-debye", [*_SHARED_PAIRS, ("log_beta_t_percent", "log_debye_length_over_minor_radius")], ("none",)
        ),
        **stage_var_groups("dimensionless-atomic", [*_SHARED_PAIRS, ("log_beta_t_percent", "log_temperature_over_rydberg")], ("none",)),
    }
