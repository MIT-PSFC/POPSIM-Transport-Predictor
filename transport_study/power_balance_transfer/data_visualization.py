from typing import ClassVar

from transport_study.orchestration.data_visualization import DataVisualizationBase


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
        ("engineering", "zscore-local"): [
            ["ip_MA_z", "log_energy_mhd_MJ_z"],
            ["geometric_axis_r_z", "minor_radius_z"],
            ["n_e_line_average_1e20_z", "b_geo_z"],
            ["power_MW_z", "elongation_volumetric_z"],
        ],
        ("engineering", "impute-local"): [
            ["ip_MA_impute", "log_energy_mhd_MJ_impute"],
            ["geometric_axis_r_impute", "minor_radius_impute"],
            ["n_e_line_average_1e20_impute", "b_geo_impute"],
            ["power_MW_impute", "elongation_volumetric_impute"],
        ],
        ("engineering", "coral"): [
            ["ip_MA_coral", "log_energy_mhd_MJ_coral"],
            ["geometric_axis_r_coral", "minor_radius_coral"],
            ["n_e_line_average_1e20_coral", "b_geo_coral"],
            ["power_MW_coral", "elongation_volumetric_coral"],
        ],
        ("dimensionless-fgw", "none"): [
            ["q_star", "epsilon"],
            ["rho_star_percent", "log_nu_star"],
            ["beta_t_percent", "bohm_heating_rate"],
            ["greenwald_fraction", "elongation_volumetric"],
        ],
        ("dimensionless-fgw", "zscore-local"): [
            ["q_star_z", "epsilon_z"],
            ["rho_star_percent_z", "log_nu_star_z"],
            ["beta_t_percent_z", "bohm_heating_rate_z"],
            ["greenwald_fraction_z", "elongation_volumetric_z"],
        ],
        ("dimensionless-fgw", "impute-local"): [
            ["q_star_impute", "epsilon_impute"],
            ["rho_star_percent_impute", "log_nu_star_impute"],
            ["beta_t_percent_impute", "bohm_heating_rate_impute"],
            ["greenwald_fraction_impute", "elongation_volumetric_impute"],
        ],
        ("dimensionless-fgw", "coral"): [
            ["q_star_coral", "epsilon_coral"],
            ["rho_star_percent_coral", "log_nu_star_coral"],
            ["beta_t_percent_coral", "bohm_heating_rate_coral"],
            ["greenwald_fraction_coral", "elongation_volumetric_coral"],
        ],
        ("dimensionless-debye", "none"): [
            ["q_star", "epsilon"],
            ["rho_star_percent", "log_nu_star"],
            ["beta_t_percent", "bohm_heating_rate"],
            ["log_debye_length_over_minor_radius", "elongation_volumetric"],
        ],
        ("dimensionless-atomic", "none"): [
            ["q_star", "epsilon"],
            ["rho_star_percent", "log_nu_star"],
            ["beta_t_percent", "bohm_heating_rate"],
            ["log_temperature_over_rydberg", "elongation_volumetric"],
        ],
    }
