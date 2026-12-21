from typing import ClassVar

from transport_study.orchestration.data_visualization import DataVisualizationBase


class DataVisualization(DataVisualizationBase):
    STUDY_TYPE: ClassVar[str] = "transport_transfer"
    # The transport models normalize the transport features, not the power balance inputs,
    # so the physics plots show that feature space
    FEATURE_SPACE: ClassVar[str] = "transport"

    # Variable pairs to plot per (feature set, stat stage) of organize_data.normalize_domain:
    # the raw inputs and the physics features without a stat stage, z-scored, and CORAL aligned.
    # The physics pairs are transport_nn_inputs slots, exactly the features the stat stage reads
    # (a variable outside that set would change the transform of every other in a CORAL fit).
    # The beta-derived slots come from the measured Wtot here, the modules use the state-implied one.
    VAR_GROUPS: ClassVar[dict[tuple[str, str], list[list[str]]]] = {
        ("raw", "none"): [
            ["ip_MA", "energy_mhd_MJ"],
            ["geometric_axis_r", "minor_radius"],
            ["n_e_line_average_1e20", "b_geo"],
            ["power_additional_MW", "elongation_volumetric"],
        ],
        ("physics", "none"): [
            ["beta_t_percent", "beta_n"],
            ["q_star", "epsilon"],
            ["f_G", "log_nu_star"],
            ["paux_norm", "elongation_volumetric"],
        ],
        ("physics", "coral"): [
            ["beta_t_percent_coral", "beta_n_coral"],
            ["q_star_coral", "epsilon_coral"],
            ["f_G_coral", "log_nu_star_coral"],
            ["paux_norm_coral", "elongation_volumetric_coral"],
        ],
        ("physics", "zscore-local"): [
            ["beta_t_percent_z", "beta_n_z"],
            ["q_star_z", "epsilon_z"],
            ["f_G_z", "log_nu_star_z"],
            ["paux_norm_z", "elongation_volumetric_z"],
        ],
    }
