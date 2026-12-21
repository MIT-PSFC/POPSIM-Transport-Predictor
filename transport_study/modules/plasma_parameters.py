"""Plasma parameters derived from the study signals, shared by every model family

Free functions over the working units of the study (MA, T, m, 1e20 m^-3, MJ, MW, keV),
so every Inputs class and normalizer computes a feature one way and the feature order of each is unchanged.
Every betan <-> stored energy conversion goes through transport-validation-datasets'
normalized_beta / energy_mhd_from_normalized_beta, the formula the stores were built with.
The stores used the reconstruction's plasma volume there, the study only has volume_approx,
so a round trip through these functions carries the volume_approx / reconstruction volume ratio
(a few percent on C-Mod, about ten percent on MAST).

The second half holds the global parameters of Verdoolaege et al. 2021 (Nucl. Fusion 61 076006), eqs. 1a to 1d,
the Bohm time, and the power scales, all from one temperature T = W / (3 n V) at T_e = T_i and n_e = n_i.
Note that W is the stored energy from equilibrium reconstruction which includes fast ion contributions, and n the line-averaged density,
so T, rho*, nu*, beta_t, and the Bohm time are not the thermal volume-averaged ones of the ITPA database.

Three elongations are in use, and every parameter is named for the one its formula takes:
- elongation_lcfs: (Z_max - Z_min) / (R_max - R_min) of the LCFS, the IMAS boundary elongation the stores hold
- elongation_areal: S / (pi a^2), with S the area of the poloidal cross-section, the elongation of the popcon formulas
- elongation_volumetric: V / (2 pi^2 R_geo a^2), with V the plasma volume, the kappa_a of Verdoolaege et al. 2021
"""

import jax.numpy as jnp
from popsim.cfspopcon_jax.current_drive import (
    calc_f_shaping,
    calc_loop_voltage,
    calc_ohmic_power,
    calc_q_star,
    calc_Spitzer_loop_resistivity,
)
from popsim.cfspopcon_jax.figures_of_merit import calc_coulomb_logarithm
from popsim.cfspopcon_jax.geometry import (
    calc_plasma_surface_area,
    calc_plasma_volume,
)
from popsim.cfspopcon_jax.radiated_power.inherent import calc_bremsstrahlung_radiation
from scipy.constants import epsilon_0, eV, m_p, mu_0, physical_constants
from transport_validation_datasets.machine import generic

# Rydberg energy [eV], the atomic energy the temperature is counted in
RYDBERG_ENERGY_EV = physical_constants["Rydberg constant times hc in eV"][0]


def inverse_aspect_ratio(minor_radius, geometric_axis_r):
    """epsilon = a / R_geo."""
    return minor_radius / geometric_axis_r


def q_star(ip_MA, b_geo, geometric_axis_r, minor_radius, elongation_areal, triangularity_upper, triangularity_lower):
    """Cylindrical safety factor with the popcon shaping factor, b_geo the vacuum field at the geometric axis

    The shaping factor is eq. A-11 of the ITER Physics Basis chapter 1, written for the elongation and triangularity at psi95.
    popcon evaluates it at the areal elongation, which is within a few percent of the elongation at psi95.
    """
    epsilon = inverse_aspect_ratio(minor_radius, geometric_axis_r)
    delta = (triangularity_upper + triangularity_lower) / 2
    f_shaping = calc_f_shaping(epsilon, elongation_areal, delta)
    return calc_q_star(b_geo, geometric_axis_r, epsilon, ip_MA, f_shaping)


def greenwald_fraction(n_e_line_average_1e20, ip_MA, minor_radius):
    """f_GW = n_e_line_average / (Ip / (pi a^2)), transport-validation-datasets' greenwald_fraction, the one the filters use."""
    ip_A = ip_MA * 1e6
    n_e_line_average_m3 = n_e_line_average_1e20 * 1e20
    return generic.greenwald_fraction(ip_A, minor_radius, n_e_line_average_m3)


def a_b0(minor_radius, b_geo):
    """The dimensional size-field product a B_geo [m T].
    TODO: Remove this
    """
    return minor_radius * b_geo


def volume_approx(geometric_axis_r, minor_radius, elongation_areal):
    """Plasma volume [m^3] of the popcon elongated-torus approximation.
    TODO: Remove this
    """
    epsilon = inverse_aspect_ratio(minor_radius, geometric_axis_r)
    return calc_plasma_volume(
        major_radius=geometric_axis_r,
        inverse_aspect_ratio=epsilon,
        areal_elongation=elongation_areal,
    )


def beta_poloidal(energy_mhd_MJ, volume_m3, ip_MA, minor_radius, elongation_lcfs):
    """Poloidal beta 2 mu0 <p> / B_pa^2 of a stored energy.

    <p> = 2 W / (3 V) and B_pa = mu0 Ip / L,
    with L the perimeter of an ellipse of the LCFS minor radius and elongation, 2 pi a sqrt((1 + kappa^2) / 2).
    """
    perimeter = 2.0 * jnp.pi * minor_radius * jnp.sqrt(0.5 * (1.0 + elongation_lcfs**2))
    pressure_Pa = 2.0 * energy_mhd_MJ * 1e6 / (3.0 * volume_m3)
    b_pol = mu_0 * abs(ip_MA) * 1e6 / perimeter
    return 2.0 * mu_0 * pressure_Pa / b_pol**2


def beta_tor_from_beta_tor_norm(beta_tor_norm, ip_MA, minor_radius, b0):
    """Toroidal beta as a fraction from the IMAS percent beta_tor_norm = 100 beta_tor a |b0| / |Ip|[MA]."""
    return beta_tor_norm * abs(ip_MA) / (100.0 * minor_radius * abs(b0))


def beta_tor_norm_from_energy_mhd_MJ(energy_mhd_MJ, volume_m3, minor_radius, b0, ip_MA):
    """IMAS beta_tor_norm of a stored energy, the store's own formula in J and A."""
    return generic.normalized_beta(energy_mhd_MJ * 1e6, volume_m3, minor_radius, b0, ip_MA * 1e6)


def energy_mhd_MJ_from_beta_tor_norm(beta_tor_norm, volume_m3, minor_radius, b0, ip_MA):
    """Stored energy [MJ] of an IMAS beta_tor_norm, the store's own inverse in J and A."""
    energy_mhd_J = generic.energy_mhd_from_normalized_beta(beta_tor_norm, volume_m3, minor_radius, b0, ip_MA * 1e6)
    return energy_mhd_J / 1e6


def pressure_Pa_from_beta_tor(beta_tor, b0):
    """Volume-averaged pressure <p> = beta_tor b0^2 / (2 mu0), b0 at r0 as IMAS normalizes beta_tor."""
    return beta_tor * b0**2 / (2 * mu_0)


def te_approx_keV(beta_tor, b0, n_e_line_average_1e20):
    """Single-fluid temperature estimate T_e = <p> / n_e [keV]."""
    pressure_Pa = pressure_Pa_from_beta_tor(beta_tor, b0)
    pressure_keV20 = pressure_Pa / eV / 1e3 / 1e20
    return pressure_keV20 / n_e_line_average_1e20


def volume_elliptic_torus(geometric_axis_r, minor_radius, elongation_volumetric):
    """Plasma volume [m^3] of a torus with an elliptic cross-section, V = 2 pi^2 R_geo a^2 kappa_V

    This assumes the volumetric elongation kappa_V = V / (2 pi^2 R_geo a^2)
    """
    return 2.0 * jnp.pi**2 * geometric_axis_r * minor_radius**2 * elongation_volumetric


def volumetric_elongation(volume_m3, geometric_axis_r, minor_radius):
    """kappa_V = V / (2 pi^2 R_geo a^2), the kappa_a of Verdoolaege et al. 2021 section 2.2.1"""
    return volume_m3 / (2.0 * jnp.pi**2 * geometric_axis_r * minor_radius**2)


def volume_from_beta_tor_norm(beta_tor_norm, energy_mhd_MJ, minor_radius, b0, ip_MA):
    """Plasma volume [m^3] a store built beta_tor_norm with, V = 4 mu0 W / (3 beta_tor b0^2)

    The stored energy of a beta_tor_norm is linear in the volume, so V is W over the energy of a unit volume.
    """
    energy_per_volume_MJ_m3 = energy_mhd_MJ_from_beta_tor_norm(beta_tor_norm, 1.0, minor_radius, b0, ip_MA)
    return energy_mhd_MJ / energy_per_volume_MJ_m3


def stored_energy_temperature_keV(energy_mhd_MJ, n_e_line_average_1e20, volume_m3):
    """Temperature T = W / (3 n V) [keV] of a stored energy at T_e = T_i and n_i = n_e

    Half of te_approx_keV, which counts the whole pressure as electron pressure.
    """
    # 1e6 [J] / (3 x 1e20 [m^-3] x 1e3 [eV])
    keV_coeff = 1e6 / (3.0 * 1e20 * 1e3 * eV)
    return keV_coeff * energy_mhd_MJ / (n_e_line_average_1e20 * volume_m3)


def beta_toroidal_percent(energy_mhd_MJ, volume_m3, b_geo):
    """Toroidal beta [percent] of a stored energy, Verdoolaege et al. 2021 eq. 1b

    beta_t = 4 mu0 n T / B_t^2 = 4 mu0 W / (3 B_t^2 V), with B_t the vacuum field at the geometric axis.
    The stored beta_tor_norm takes b0 at r0 and the reconstruction volume instead.
    """
    # 100 [percent] x 4 mu0 x 1e6 [J] / 3
    percent_coeff = 100.0 * 4.0 * mu_0 * 1e6 / 3.0
    return percent_coeff * energy_mhd_MJ / (b_geo**2 * volume_m3)


def rho_star_percent(temperature_keV, b_geo, minor_radius, mass_number):
    """Ion gyroradius over the minor radius [1e-2], Verdoolaege et al. 2021 eq. 1a

    rho* = (2 m_p / e)^(1/2) (M T[eV])^(1/2) / (B_t a), the unit of table 5 of the paper.
    """
    # 100 x (2 m_p x 1e3 [eV] / e)^(1/2)
    percent_coeff = 100.0 * (2.0 * m_p * 1e3 / eV) ** 0.5
    thermal_term = jnp.sqrt(mass_number * temperature_keV)
    return percent_coeff * thermal_term / (b_geo * minor_radius)


def q_cylindrical(ip_MA, b_geo, geometric_axis_r, minor_radius, elongation_volumetric):
    """Safety factor in the cylindrical approximation, Verdoolaege et al. 2021 eq. 1d

    q_cyl = 2 pi a^2 kappa_V B_t / (mu0 R_geo Ip).
    q_star takes the popcon shaping factor in place of kappa_V:
    (1 + kappa^2) / 2 of the areal elongation with triangularity and aspect ratio terms.
    """
    # 2 pi / mu0 = 5e6 [A / (T m)], 5 with the current in [MA]
    current_coeff = 2.0 * jnp.pi / (mu_0 * 1e6)
    return current_coeff * b_geo * minor_radius**2 * elongation_volumetric / (geometric_axis_r * ip_MA)


def coulomb_logarithm(temperature_keV, n_e_line_average_1e20):
    """ln Lambda = 30.9 - ln(n^(1/2) / T[eV]), n in [m^-3], the one inside nu* of Verdoolaege et al. 2021 eq. 1c"""
    n_e_m3 = n_e_line_average_1e20 * 1e20
    temperature_eV = temperature_keV * 1e3
    return calc_coulomb_logarithm(n_e_m3, temperature_eV)


def nu_star(temperature_keV, n_e_line_average_1e20, safety_factor, geometric_axis_r, minor_radius):
    """Ion collision frequency over the bounce frequency of trapped particles, Verdoolaege et al. 2021 eq. 1c

    nu* = e^2 / (2 pi 3^(3/2) eps0^2) ln Lambda n q R_geo^(5/2) / (T[eV]^2 a^(3/2)),
    with ln Lambda the coulomb_logarithm.
    T is the temperature at T_e = T_i, half of the pressure over the density.
    The paper takes q_cyl as the safety factor q.

    The constants and the 1e20 of the density fold into one python-float coefficient before touching the arrays:
    a float32 n[m^-3] / eps0^2 ~ 1e42 would overflow.
    """
    temperature_eV = temperature_keV * 1e3
    ln_lambda = coulomb_logarithm(temperature_keV, n_e_line_average_1e20)
    epsilon = inverse_aspect_ratio(minor_radius, geometric_axis_r)
    # e^2 x 1e20 [m^-3] / (2 pi 3^(3/2) eps0^2), the temperature in [eV]
    collision_coeff = eV**2 * 1e20 / (2 * jnp.pi * 3.0**1.5 * epsilon_0**2)
    collision_term = collision_coeff * n_e_line_average_1e20 / temperature_eV**2
    geometry_term = safety_factor * geometric_axis_r / epsilon**1.5
    return collision_term * geometry_term * ln_lambda


def bohm_time_s(temperature_keV, b_geo, minor_radius):
    """Bohm time tau_B = a^2 / chi_B [s], with the Bohm diffusivity chi_B = T / (16 e B_t)"""
    # The 16 of chi_B over the 1e3 [eV] of a [keV]
    return 16.0e-3 * minor_radius**2 * b_geo / temperature_keV


def normalized_power(power_MW, n_e_line_average_1e20, b_geo, minor_radius, volume_m3):
    """Power in Bohm units, P_hat = tau_0 times the rate d beta_t / dt of the power alone, beta_t in percent

    tau_0 = beta_t tau_B = 64 mu0 e n a^2 / B_t holds no stored energy,
    and a power P alone raises beta_t at the rate 4 mu0 P / (3 B_t^2 V).
    With every power normalized this way the energy balance dW/dt = P_net - W / tau_E reads
    tau_B d beta_t / dt = P_hat_net / beta_t - beta_t tau_B / tau_E.
    """
    # 100 [percent] x 64 mu0 e x 1e20 [m^-3]
    bohm_beta_time_coeff = 100.0 * 64.0 * mu_0 * eV * 1e20
    bohm_beta_time_percent_s = bohm_beta_time_coeff * n_e_line_average_1e20 * minor_radius**2 / b_geo
    # beta_t is linear in the stored energy, so the beta_t of a power is the rate it raises beta_t at
    beta_rate_percent_per_s = beta_toroidal_percent(power_MW, volume_m3, b_geo)
    return bohm_beta_time_percent_s * beta_rate_percent_per_s


def debye_length_over_minor_radius(temperature_keV, n_e_line_average_1e20, minor_radius):
    """lambda_D / a, with the Debye length lambda_D = (eps0 T / (n e^2))^(1/2)"""
    # (eps0 x 1e3 [eV] / (1e20 [m^-3] e^2))^(1/2) [m]
    length_coeff = (epsilon_0 * 1e3 / (1e20 * eV)) ** 0.5
    thermal_term = jnp.sqrt(temperature_keV / n_e_line_average_1e20)
    debye_length_m = length_coeff * thermal_term
    return debye_length_m / minor_radius


def temperature_over_rydberg(temperature_keV):
    """T / E_R, the temperature in units of the Rydberg energy 13.6 [eV]"""
    return temperature_keV * 1e3 / RYDBERG_ENERGY_EV


def outboard_field_T(ip_MA, b_geo, geometric_axis_r, minor_radius):
    """Total field [T] at the outboard midplane of the LCFS, Howlett et al. 2023 (Nucl. Fusion 63 052001) eq. 4

    The poloidal field of the plasma current counts beside the toroidal one, on a spherical tokamak the larger of the two.
    """
    epsilon = inverse_aspect_ratio(minor_radius, geometric_axis_r)
    b_toroidal = b_geo / (1.0 + epsilon)
    # mu0 Ip / (2 pi a), the current in [MA]
    b_poloidal = mu_0 * 1e6 * ip_MA / (2.0 * jnp.pi * minor_radius) * (1.0 + epsilon)
    return jnp.sqrt(b_toroidal**2 + b_poloidal**2)


def lh_threshold_power_MW(ip_MA, b_geo, geometric_axis_r, minor_radius, elongation_areal, n_e_line_average_1e20):
    """L-H threshold power [MW] of Takizuka et al. 2004 (Plasma Phys. Control. Fusion 46 A227), as in Howlett et al. 2023 eq. 3

    P_LH = 0.072 |B|_out^0.7 n20^0.7 S^0.9 (Z_eff / 2)^0.7 F(A), F(A) = 0.1 A / (1 - (2 / (1 + A))^0.5),
    at Z_eff = 2, with S the area of the LCFS, A the aspect ratio, and F(A) about 1 at A = 3.
    The total field and F(A) extend the threshold laws of conventional tokamaks to a low aspect ratio.
    The threshold Howlett et al. measured on MAST is still several times higher,
    and divertor, configuration, and the branch below 2.5e19 m^-3 are in no law.
    """
    epsilon = inverse_aspect_ratio(minor_radius, geometric_axis_r)
    aspect_ratio = 1.0 / epsilon
    b_outboard = outboard_field_T(ip_MA, b_geo, geometric_axis_r, minor_radius)
    surface_m2 = calc_plasma_surface_area(geometric_axis_r, epsilon, elongation_areal)
    aspect_ratio_factor = 0.1 * aspect_ratio / (1.0 - (2.0 / (1.0 + aspect_ratio)) ** 0.5)
    return 0.072 * b_outboard**0.7 * n_e_line_average_1e20**0.7 * surface_m2**0.9 * aspect_ratio_factor


def spitzer_ohmic_power_MW(ip_MA, temperature_keV, geometric_axis_r, minor_radius, elongation_areal):
    """Ohmic power [MW] of the plasma current at the Spitzer resistivity of T, Z_eff = 1

    P = eta(T) Ip^2 2 R_geo / (a^2 kappa), a uniform current density over the cross-section pi a^2 kappa.
    No trapped particle, impurity, or profile correction, so it is a scale for the measured power, not an estimate of it.
    """
    resistivity_ohm_m = calc_Spitzer_loop_resistivity(temperature_keV)
    ip_A = ip_MA * 1e6
    loop_voltage_V = calc_loop_voltage(geometric_axis_r, minor_radius, ip_A, elongation_areal, resistivity_ohm_m)
    return calc_ohmic_power(ip_MA, loop_voltage_V)


def bremsstrahlung_power_MW(n_e_line_average_1e20, temperature_keV, volume_m3):
    """Bremsstrahlung power [MW] of a uniform hydrogenic plasma, Z_eff = 1

    popcon's formula on flat profiles: 5.35e-3 n20^2 T[keV]^(1/2) V with its relativistic correction.
    A scale for the measured radiated power, which line radiation dominates.
    """

    def _uniform_volume_integral(power_density):
        return power_density * volume_m3

    n_e_1e19 = n_e_line_average_1e20 * 10.0
    return calc_bremsstrahlung_radiation(n_e_1e19, temperature_keV, 1.0, _uniform_volume_integral)
