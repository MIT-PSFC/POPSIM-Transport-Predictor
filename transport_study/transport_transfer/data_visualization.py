from typing import ClassVar

from transport_study.orchestration.data_visualization import DataVisualizationBase


class DataVisualization(DataVisualizationBase):
    STUDY_TYPE: ClassVar[str] = "transport_transfer"
    # The transport models normalize 11 transport features, not the power balance inputs,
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
            ["power_additional_MW", "elongation"],
        ],
        ("physics", "none"): [
            ["beta", "beta_tor_norm"],
            ["q_star", "epsilon"],
            ["f_G", "aB0"],
            ["paux_norm", "elongation"],
        ],
        ("physics", "coral"): [
            ["beta_coral", "beta_tor_norm_coral"],
            ["q_star_coral", "epsilon_coral"],
            ["f_G_coral", "aB0_coral"],
            ["paux_norm_coral", "elongation_coral"],
        ],
        ("physics", "zscore-local"): [
            ["beta_z", "beta_tor_norm_z"],
            ["q_star_z", "epsilon_z"],
            ["f_G_z", "aB0_z"],
            ["paux_norm_z", "elongation_z"],
        ],
    }
