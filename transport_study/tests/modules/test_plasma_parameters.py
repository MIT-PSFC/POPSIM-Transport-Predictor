"""Plasma parameters against the formula of the stores, published values, and the device stores

The stores write beta_tor_norm with transport-validation-datasets' normalized_beta,
the modules invert it with volume_approx as the volume.
With the same volume the round trip must close, and it must close to the reconstruction volume
exactly by the volume_approx / volume ratio.

The Verdoolaege et al. 2021 parameters and the Bohm units are checked against the ITER point of the paper,
against values computed by hand in SI, and against the identities that link them.
The slow tests compare every conversion with what each PTPS_DATASET_PATHS store holds, one figure per device.
The stores hold the LCFS elongation of the LCFS, and the volumetric elongation is recovered from the stored beta_tor_norm.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from popsim.cfspopcon_jax.geometry import calc_plasma_surface_area
from scipy.constants import eV, m_p, mu_0, speed_of_light
from transport_validation_datasets.machine.generic import (
    energy_mhd_from_normalized_beta,
    normalized_beta,
)

from transport_study import RADIAL_DIM
from transport_study.modules import plasma_parameters
from transport_study.tests.device_stores import (
    DEVICE_PATHS,
    load_device_store,
    ratio_histogram,
    save_device_figure,
)

IP_MA = np.array([0.8, 1.2, -0.6])
B0 = np.array([5.4, 2.5, -0.5])
MINOR_RADIUS = np.array([0.22, 0.25, 0.6])
GEOMETRIC_AXIS_R = np.array([0.68, 0.88, 0.9])
ELONGATION = np.array([1.6, 1.4, 2.0])
ENERGY_MHD_MJ = np.array([0.06, 0.3, 0.02])


def test_beta_round_trip_closes_with_the_same_volume():
    volume_m3 = plasma_parameters.volume_approx(GEOMETRIC_AXIS_R, MINOR_RADIUS, ELONGATION)

    beta_tor_norm = plasma_parameters.beta_tor_norm_from_energy_mhd_MJ(ENERGY_MHD_MJ, volume_m3, MINOR_RADIUS, B0, IP_MA)
    energy_back_MJ = plasma_parameters.energy_mhd_MJ_from_beta_tor_norm(beta_tor_norm, volume_m3, MINOR_RADIUS, B0, IP_MA)

    np.testing.assert_allclose(energy_back_MJ, ENERGY_MHD_MJ, rtol=1e-10)


def test_beta_tor_norm_matches_the_store_formula_in_si():
    volume_m3 = plasma_parameters.volume_approx(GEOMETRIC_AXIS_R, MINOR_RADIUS, ELONGATION)

    beta_tor_norm = plasma_parameters.beta_tor_norm_from_energy_mhd_MJ(ENERGY_MHD_MJ, volume_m3, MINOR_RADIUS, B0, IP_MA)
    beta_tor_norm_store = normalized_beta(ENERGY_MHD_MJ * 1e6, volume_m3, MINOR_RADIUS, B0, IP_MA * 1e6)

    np.testing.assert_allclose(beta_tor_norm, beta_tor_norm_store, rtol=1e-12)
    assert np.all(beta_tor_norm > 0), "magnitudes of ip and b0, whatever the source sign"


def test_fraction_beta_is_the_imas_percent_unrolled():
    volume_m3 = plasma_parameters.volume_approx(GEOMETRIC_AXIS_R, MINOR_RADIUS, ELONGATION)
    beta_tor_norm = plasma_parameters.beta_tor_norm_from_energy_mhd_MJ(ENERGY_MHD_MJ, volume_m3, MINOR_RADIUS, B0, IP_MA)

    beta_tor = plasma_parameters.beta_tor_from_beta_tor_norm(beta_tor_norm, IP_MA, MINOR_RADIUS, B0)
    pressure_Pa = 2.0 * ENERGY_MHD_MJ * 1e6 / (3.0 * volume_m3)
    beta_tor_direct = 2.0 * mu_0 * pressure_Pa / B0**2

    np.testing.assert_allclose(beta_tor, beta_tor_direct, rtol=1e-12)


def test_store_volume_mismatch_scales_the_recovered_energy():
    """A store built with the reconstruction volume V gives back W volume_approx / V."""
    volume_approx_m3 = plasma_parameters.volume_approx(GEOMETRIC_AXIS_R, MINOR_RADIUS, ELONGATION)
    volume_reconstruction_m3 = 1.1 * volume_approx_m3
    beta_tor_norm_store = normalized_beta(ENERGY_MHD_MJ * 1e6, volume_reconstruction_m3, MINOR_RADIUS, B0, IP_MA * 1e6)

    energy_back_MJ = plasma_parameters.energy_mhd_MJ_from_beta_tor_norm(beta_tor_norm_store, volume_approx_m3, MINOR_RADIUS, B0, IP_MA)
    energy_back_store_J = energy_mhd_from_normalized_beta(beta_tor_norm_store, volume_approx_m3, MINOR_RADIUS, B0, IP_MA * 1e6)

    np.testing.assert_allclose(energy_back_MJ, ENERGY_MHD_MJ / 1.1, rtol=1e-10)
    np.testing.assert_allclose(energy_back_MJ * 1e6, energy_back_store_J, rtol=1e-12)


def test_reconstruction_volume_recovered_from_stored_beta():
    """A beta_tor_norm written with a volume gives that volume back, and beta_t at b0 is its toroidal beta in percent"""
    volume_reconstruction_m3 = np.array([0.9, 1.4, 9.0])
    beta_tor_norm_store = normalized_beta(ENERGY_MHD_MJ * 1e6, volume_reconstruction_m3, MINOR_RADIUS, B0, IP_MA * 1e6)

    volume_back_m3 = plasma_parameters.volume_from_beta_tor_norm(beta_tor_norm_store, ENERGY_MHD_MJ, MINOR_RADIUS, B0, IP_MA)
    beta_tor_store = plasma_parameters.beta_tor_from_beta_tor_norm(beta_tor_norm_store, IP_MA, MINOR_RADIUS, B0)
    beta_t_percent = plasma_parameters.beta_toroidal_percent(ENERGY_MHD_MJ, volume_reconstruction_m3, B0)

    np.testing.assert_allclose(volume_back_m3, volume_reconstruction_m3, rtol=1e-10)
    np.testing.assert_allclose(beta_t_percent, 100.0 * beta_tor_store, rtol=1e-12)


DEUTERIUM_MASS_NUMBER = 2.0
# Drift speed of the Greenwald density [m/s]: n_GW = Ip / (pi a^2 e v_0) with the empirical 1e14 [1 / (A m)]
GREENWALD_DRIFT_SPEED = 1.0 / (1e14 * eV)


def _random_plasmas(n_plasmas: int) -> dict[str, np.ndarray]:
    """Draw plasmas over the range of the four devices, in working units"""
    rng = np.random.default_rng(0)
    geometric_axis_r = rng.uniform(0.6, 1.8, n_plasmas)
    epsilon = rng.uniform(0.25, 0.7, n_plasmas)
    return {
        "ip_MA": rng.uniform(0.1, 2.0, n_plasmas),
        "b_geo": rng.uniform(0.4, 6.0, n_plasmas),
        "geometric_axis_r": geometric_axis_r,
        "minor_radius": epsilon * geometric_axis_r,
        "elongation_volumetric": rng.uniform(1.0, 2.2, n_plasmas),
        "n_e_line_average_1e20": rng.uniform(0.1, 3.0, n_plasmas),
        "energy_mhd_MJ": rng.uniform(0.005, 2.0, n_plasmas),
    }


def _derived_parameters(plasma: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Compute the volume, the temperature, and the parameters built on them for a dict of plasmas, as numpy arrays"""
    geometric_axis_r, minor_radius = plasma["geometric_axis_r"], plasma["minor_radius"]
    b_geo, density = plasma["b_geo"], plasma["n_e_line_average_1e20"]
    volume_m3 = plasma_parameters.volume_elliptic_torus(geometric_axis_r, minor_radius, plasma["elongation_volumetric"])
    temperature_keV = plasma_parameters.stored_energy_temperature_keV(plasma["energy_mhd_MJ"], density, volume_m3)
    beta_t_percent = plasma_parameters.beta_toroidal_percent(plasma["energy_mhd_MJ"], volume_m3, b_geo)
    rho_star_percent = plasma_parameters.rho_star_percent(temperature_keV, b_geo, minor_radius, DEUTERIUM_MASS_NUMBER)
    q_cyl = plasma_parameters.q_cylindrical(plasma["ip_MA"], b_geo, geometric_axis_r, minor_radius, plasma["elongation_volumetric"])
    bohm_time_s = plasma_parameters.bohm_time_s(temperature_keV, b_geo, minor_radius)
    f_gw = plasma_parameters.greenwald_fraction(density, plasma["ip_MA"], minor_radius)
    debye_over_a = plasma_parameters.debye_length_over_minor_radius(temperature_keV, density, minor_radius)
    derived = {
        "volume_m3": volume_m3,
        "temperature_keV": temperature_keV,
        "beta_t_percent": beta_t_percent,
        "rho_star_percent": rho_star_percent,
        "q_cyl": q_cyl,
        "bohm_time_s": bohm_time_s,
        "f_gw": f_gw,
        "debye_over_a": debye_over_a,
    }
    return {name: np.asarray(values) for name, values in derived.items()}


def test_verdoolaege_parameters_at_iter_baseline():
    """ITER Q = 10 point of Verdoolaege et al. 2021 section 3.2: rho* 0.0020, beta_t 2.24 percent, nu* 0.014, q_cyl 1.94

    n = 9.06e19 [m^-3] and T = 8.6 [keV] at Ip 15 [MA], B_t 5.3 [T], R_geo 6.2 [m], kappa_a 1.7, M_eff 2.5.
    The paper quotes epsilon 0.32, and its q_cyl is that of the ITER minor radius 2.0 [m] (epsilon 0.3226).
    The paper rounds to two or three digits, so each tolerance is a little above the rounding.
    """
    ip_MA, b_t, geometric_axis_r, minor_radius, elongation_volumetric, mass_number = 15.0, 5.3, 6.2, 2.0, 1.7, 2.5
    n_e_1e20, temperature_keV = 0.906, 8.6
    volume_m3 = plasma_parameters.volume_elliptic_torus(geometric_axis_r, minor_radius, elongation_volumetric)
    energy_mhd_MJ = 3.0 * n_e_1e20 * 1e20 * temperature_keV * 1e3 * eV * volume_m3 / 1e6

    temperature_back_keV = plasma_parameters.stored_energy_temperature_keV(energy_mhd_MJ, n_e_1e20, volume_m3)
    q_cyl = plasma_parameters.q_cylindrical(ip_MA, b_t, geometric_axis_r, minor_radius, elongation_volumetric)
    rho_star_percent = plasma_parameters.rho_star_percent(temperature_keV, b_t, minor_radius, mass_number)
    beta_t_percent = plasma_parameters.beta_toroidal_percent(energy_mhd_MJ, volume_m3, b_t)
    nu_star = plasma_parameters.nu_star(temperature_keV, n_e_1e20, q_cyl, geometric_axis_r, minor_radius)

    np.testing.assert_allclose(temperature_back_keV, temperature_keV, rtol=1e-6)
    np.testing.assert_allclose(q_cyl, 1.94, rtol=0.005)
    np.testing.assert_allclose(rho_star_percent, 0.20, rtol=0.03)
    np.testing.assert_allclose(beta_t_percent, 2.24, rtol=0.005)
    np.testing.assert_allclose(nu_star, 0.014, rtol=0.04)


def test_lh_threshold_near_martin_law_at_iter_and_above_it_on_mast():
    """Threshold law for any aspect ratio against the law of Martin et al. 2008, 0.0488 n20^0.717 B_t^0.803 S^0.941 [MW]

    At A = 3 they agree within 20 percent.
    At the MAST plasma of Howlett et al. 2023 section 2 the poloidal field and the aspect ratio raise the threshold to 2.5 times that law,
    still below the 11.35 n20^1.19 [MW] measured there (eq. 5).
    """
    # Current, toroidal field, major radius, minor radius, elongation, and density, in the units of the function
    iter_plasma = (15.0, 5.3, 6.2, 2.0, 1.7, 0.5)
    mast_plasma = (0.74, 0.55, 0.85, 0.65, 1.78, 0.3)
    threshold_ratios = {}
    for name, plasma in (("iter", iter_plasma), ("mast", mast_plasma)):
        _, b_t, geometric_axis_r, minor_radius, elongation, n_e_1e20 = plasma
        epsilon = minor_radius / geometric_axis_r
        surface_m2 = calc_plasma_surface_area(geometric_axis_r, epsilon, elongation)
        martin_MW = 0.0488 * n_e_1e20**0.717 * b_t**0.803 * surface_m2**0.941
        threshold_MW = plasma_parameters.lh_threshold_power_MW(*plasma)
        threshold_ratios[name] = threshold_MW / martin_MW
    measured_mast_MW = 11.35 * 0.3**1.19

    np.testing.assert_allclose(threshold_ratios["iter"], 1.0, atol=0.2)
    np.testing.assert_allclose(threshold_ratios["mast"], 2.5, rtol=0.05)
    assert threshold_MW < measured_mast_MW


def test_bohm_units_and_scales_match_hand_values_in_si():
    """A DIII-D-like plasma against values computed by hand from the SI formulas

    n 0.5e20 [m^-3], a 0.6 [m], B_t 2 [T], R_geo 1.67 [m], W 0.8 [MJ], P 5 [MW], Ip 1.2 [MA],
    and 1.8 for both the volumetric and the areal elongation:
    V = 21.36 [m^3] and T = W / (3 n V) = 1.558 [keV], then every value below.
    """
    ip_MA, b_geo, geometric_axis_r, minor_radius = 1.2, 2.0, 1.67, 0.6
    elongation_volumetric, elongation_areal = 1.8, 1.8
    n_e_1e20, energy_mhd_MJ, power_MW = 0.5, 0.8, 5.0

    volume_m3 = plasma_parameters.volume_elliptic_torus(geometric_axis_r, minor_radius, elongation_volumetric)
    temperature_keV = plasma_parameters.stored_energy_temperature_keV(energy_mhd_MJ, n_e_1e20, volume_m3)
    beta_t_percent = plasma_parameters.beta_toroidal_percent(energy_mhd_MJ, volume_m3, b_geo)
    bohm_time_s = plasma_parameters.bohm_time_s(temperature_keV, b_geo, minor_radius)
    power_hat = plasma_parameters.normalized_power(power_MW, n_e_1e20, b_geo, minor_radius, volume_m3)
    debye_over_a = plasma_parameters.debye_length_over_minor_radius(temperature_keV, n_e_1e20, minor_radius)
    temperature_over_rydberg = plasma_parameters.temperature_over_rydberg(temperature_keV)
    spitzer_power_MW = plasma_parameters.spitzer_ohmic_power_MW(ip_MA, temperature_keV, geometric_axis_r, minor_radius, elongation_areal)
    bremsstrahlung_MW = plasma_parameters.bremsstrahlung_power_MW(n_e_1e20, temperature_keV, volume_m3)

    np.testing.assert_allclose(volume_m3, 21.361, rtol=1e-4)
    np.testing.assert_allclose(temperature_keV, 1.5584, rtol=1e-4)
    np.testing.assert_allclose(beta_t_percent, 1.5688, rtol=1e-4)
    np.testing.assert_allclose(bohm_time_s, 7.3924e-3, rtol=1e-4)
    # tau_0 = 0.11597 [ms] and 4 mu0 P / (3 B_t^2 V) = 0.098047 [1/s], times 1e4 for beta_t in percent on both
    np.testing.assert_allclose(power_hat, 0.11371, rtol=1e-4)
    np.testing.assert_allclose(debye_over_a, 6.9170e-5, rtol=1e-4)
    np.testing.assert_allclose(temperature_over_rydberg, 114.54, rtol=1e-4)
    # eta = 2.8e-8 T[keV]^-1.5 [Ohm m] over the length 2 pi R_geo and the area pi a^2 kappa
    np.testing.assert_allclose(spitzer_power_MW, 0.10683, rtol=1e-4)
    # 5.35e-3 n20^2 T[keV]^0.5 V times the relativistic factor 1.0122
    np.testing.assert_allclose(bremsstrahlung_MW, 0.036101, rtol=1e-4)


def test_eighth_parameter_labels_differ_by_dimensionless_parameters_alone():
    """f_gw, lambda_D / a, and T / E_R are one degree of freedom beside q_cyl, epsilon, kappa, rho*, and beta_t

    With v_0 the drift speed of the Greenwald density and T_0 = m_i v_0^2:
    f_gw = q_cyl beta_t / (8 kappa epsilon rho*) (2 (T_0 / E_R) / (T / E_R))^(1/2),
    f_gw = q_cyl beta_t^(1/2) / (4 kappa epsilon) (v_0 / c) a / lambda_D,
    and lambda_D / a = rho* / beta_t^(1/2) (2 (T / E_R) E_R / (m_i c^2))^(1/2).
    """
    plasma = _random_plasmas(50)
    derived = _derived_parameters(plasma)
    epsilon = plasma_parameters.inverse_aspect_ratio(plasma["minor_radius"], plasma["geometric_axis_r"])
    beta_t = derived["beta_t_percent"] / 100.0
    rho_star = derived["rho_star_percent"] / 100.0
    temperature_over_rydberg = plasma_parameters.temperature_over_rydberg(derived["temperature_keV"])
    temperature_over_rydberg = np.asarray(temperature_over_rydberg)
    rydberg_J = plasma_parameters.RYDBERG_ENERGY_EV * eV
    ion_mass_kg = DEUTERIUM_MASS_NUMBER * m_p
    shape_term = derived["q_cyl"] / (plasma["elongation_volumetric"] * epsilon)

    greenwald_temperature_over_rydberg = ion_mass_kg * GREENWALD_DRIFT_SPEED**2 / rydberg_J
    temperature_term = np.sqrt(2.0 * greenwald_temperature_over_rydberg / temperature_over_rydberg)
    f_gw_from_temperature = shape_term * beta_t / (8.0 * rho_star) * temperature_term
    beta_root = np.sqrt(beta_t)
    drift_speed_over_light = GREENWALD_DRIFT_SPEED / speed_of_light
    f_gw_from_debye = shape_term * beta_root / 4.0 * drift_speed_over_light / derived["debye_over_a"]
    rest_energy_term = np.sqrt(2.0 * temperature_over_rydberg * rydberg_J / (ion_mass_kg * speed_of_light**2))
    debye_from_rho_star = rho_star / beta_root * rest_energy_term

    np.testing.assert_allclose(f_gw_from_temperature, derived["f_gw"], rtol=1e-6)
    np.testing.assert_allclose(f_gw_from_debye, derived["f_gw"], rtol=1e-6)
    np.testing.assert_allclose(debye_from_rho_star, derived["debye_over_a"], rtol=1e-6)


def test_normalized_balance_equals_energy_balance():
    """tau_B d beta_t / dt = P_hat_net / beta_t - beta_t tau_B / tau_E is dW/dt = P_net - W / tau_E"""
    plasma = _random_plasmas(50)
    derived = _derived_parameters(plasma)
    rng = np.random.default_rng(1)
    power_net_MW = rng.uniform(-2.0, 20.0, 50)
    tau_e_s = rng.uniform(0.005, 0.3, 50)
    energy_mhd_MJ = plasma["energy_mhd_MJ"]
    beta_t_percent, bohm_time_s = derived["beta_t_percent"], derived["bohm_time_s"]

    energy_rate_MW = power_net_MW - energy_mhd_MJ / tau_e_s
    # At fixed field and volume beta_t follows the stored energy: d beta_t / dt = beta_t (dW/dt) / W
    beta_rate_bohm = bohm_time_s * beta_t_percent * energy_rate_MW / energy_mhd_MJ

    power_hat_net = plasma_parameters.normalized_power(
        power_net_MW, plasma["n_e_line_average_1e20"], plasma["b_geo"], plasma["minor_radius"], derived["volume_m3"]
    )
    beta_rate_normalized = power_hat_net / beta_t_percent - beta_t_percent * bohm_time_s / tau_e_s

    np.testing.assert_allclose(beta_rate_normalized, beta_rate_bohm, rtol=1e-6, atol=1e-9)


OUTPUT_DIR = Path(__file__).parents[1] / "test_outputs" / "modules" / "test_plasma_parameters"
# What the stored beta_tor_norm was built from, from which the reconstruction volume is read back,
# beside the stored LCFS elongation and the density
RECONSTRUCTION_SIGNALS = (
    "geometric_axis_r",
    "minor_radius",
    "elongation",
    "n_e_line_average_1e20",
    "energy_mhd_MJ",
    "ip_MA",
    "b0",
    "beta_tor_norm",
)
POWER_SIGNALS = ("power_ohm_MW", "power_radiated_MW")
PROFILE_SIGNALS = ("t_e_keV", "n_e_1e20")
FRESH_SIGNALS = ("fresh_equilibrium", "fresh_profile")


def _rows(ds: xr.Dataset, fresh_var: str, signals: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Return the timeslices where fresh_var is 1 and every given signal is usable, one row each

    A signal on (shot, time_idx) is usable where it is finite and positive, so a zero power is left out,
    and a profile where it is finite at every radius.
    """
    mask_rows = ds[fresh_var].values == 1
    for name in signals:
        values = ds[name].values
        mask_finite = np.isfinite(values)
        if values.ndim == 3:
            mask_rows &= mask_finite.all(axis=-1)
        else:
            mask_rows &= mask_finite & (values > 0)
    return {name: ds[name].values[mask_rows].astype(np.float64) for name in signals}


def _reconstruction_volume_and_temperature(rows: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return the reconstruction volume [m^3] and the stored energy temperature [keV] at it, for every row"""
    volume_m3 = plasma_parameters.volume_from_beta_tor_norm(
        rows["beta_tor_norm"], rows["energy_mhd_MJ"], rows["minor_radius"], rows["b0"], rows["ip_MA"]
    )
    temperature_keV = plasma_parameters.stored_energy_temperature_keV(rows["energy_mhd_MJ"], rows["n_e_line_average_1e20"], volume_m3)
    return np.asarray(volume_m3), np.asarray(temperature_keV)


@pytest.fixture(scope="module", params=sorted(DEVICE_PATHS))
def device_store(request) -> tuple[str, xr.Dataset]:
    """Load the compared signals of one device store in working units"""
    device = request.param
    if not DEVICE_PATHS[device].exists():
        pytest.skip(f"No {device} store at {DEVICE_PATHS[device]}")
    # b_geo is loaded with b0: the conversion derives it whenever b0 is there, and needs r0 for it
    study_signals = [*RECONSTRUCTION_SIGNALS, "b_geo", *POWER_SIGNALS, *PROFILE_SIGNALS, *FRESH_SIGNALS]
    ds_working = load_device_store(device, study_signals)
    return device, ds_working


@pytest.mark.slow
class TestStoreComparisons:
    """Compare the conversions with the stored or reconstructed values of each device, one figure per device

    Each bound is on the median ratio of a device.
    The volume bounds catch a factor of 2.
    The temperature and power scale bounds span what the devices differ by, a factor of 2 to 5,
    so they catch a unit and the hand values of the fast tests catch a factor.
    The figure carries the spread.
    """

    def test_volumes_of_lcfs_elongation_against_reconstruction_volume(self, device_store, request):
        """Both closed-form volumes with the stored LCFS elongation in place of the elongation each expects"""
        device, ds = device_store
        rows = _rows(ds, "fresh_equilibrium", RECONSTRUCTION_SIGNALS)
        volume_store_m3, _ = _reconstruction_volume_and_temperature(rows)
        geometry_lcfs = (rows["geometric_axis_r"], rows["minor_radius"], rows["elongation"])
        volume_elliptic_m3 = plasma_parameters.volume_elliptic_torus(*geometry_lcfs)
        volume_popcon_m3 = plasma_parameters.volume_approx(*geometry_lcfs)
        # Also the LCFS elongation over the volumetric elongation
        ratio_elliptic = np.asarray(volume_elliptic_m3 / volume_store_m3)
        ratio_popcon = np.asarray(volume_popcon_m3 / volume_store_m3)

        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        ratios = {"elliptic torus, wants kappa_V": ratio_elliptic, "popcon volume_approx, wants areal": ratio_popcon}
        ratio_histogram(ax, ratios, "volume of the LCFS elongation / reconstruction volume", log_ratio=False)
        save_device_figure(fig, OUTPUT_DIR, request, device, "closed-form volumes with the LCFS elongation")

        # A shaped LCFS holds less area than the ellipse of its height and width, so the elliptic volume is the larger
        assert 1.0 < np.median(ratio_elliptic) < 1.35
        # The popcon volume takes some of that off through its aspect ratio term
        assert 0.9 < np.median(ratio_popcon) < 1.2

    def test_stored_energy_temperature_against_profile_average(self, device_store, request):
        device, ds = device_store
        ds_core = ds.sel({RADIAL_DIM: slice(0.0, 1.0)})
        rows = _rows(ds_core, "fresh_profile", (*RECONSTRUCTION_SIGNALS, *PROFILE_SIGNALS))
        rho = ds_core[RADIAL_DIM].values.astype(np.float64)
        # rho_tor_norm^2 is the normalized toroidal flux, close to the volume fraction inside a surface
        volume_weights = 2.0 * rho
        t_e_volume_average_keV = np.trapezoid(rows["t_e_keV"] * volume_weights, rho, axis=-1)
        n_e_volume_average_1e20 = np.trapezoid(rows["n_e_1e20"] * volume_weights, rho, axis=-1)
        _, temperature_keV = _reconstruction_volume_and_temperature(rows)
        ratio_temperature = temperature_keV / t_e_volume_average_keV
        # Drawn for the record, no function of the module is behind it
        ratio_density = n_e_volume_average_1e20 / rows["n_e_line_average_1e20"]

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        ratio_histogram(
            axes[0], {"W / (3 n V) / <T_e>": ratio_temperature}, "stored energy temperature / volume-averaged T_e", log_ratio=False
        )
        ratio_histogram(axes[1], {"<n_e> / line average": ratio_density}, "volume-averaged n_e / line-averaged n_e", log_ratio=False)
        save_device_figure(fig, OUTPUT_DIR, request, device, "temperature and density against the profiles")

        # T_i above T_e and fast ions put the stored energy temperature above <T_e>, most on MAST
        assert 0.5 < np.median(ratio_temperature) < 3.5

    def test_power_scales_against_measured_powers(self, device_store, request):
        device, ds = device_store
        # Rows with a positive ohmic power alone: the stored P_oh of DIII-D is 0 on about 4 of 10 fresh equilibria
        rows_ohmic = _rows(ds, "fresh_equilibrium", (*RECONSTRUCTION_SIGNALS, "power_ohm_MW"))
        volume_ohmic_m3, temperature_ohmic_keV = _reconstruction_volume_and_temperature(rows_ohmic)
        geometry_ohmic = (rows_ohmic["geometric_axis_r"], rows_ohmic["minor_radius"])
        # The volumetric elongation stands in for the areal one, apart by the centroid radius of the cross-section over R_geo
        elongation_volumetric = plasma_parameters.volumetric_elongation(volume_ohmic_m3, *geometry_ohmic)
        spitzer_power_MW = plasma_parameters.spitzer_ohmic_power_MW(
            rows_ohmic["ip_MA"], temperature_ohmic_keV, *geometry_ohmic, elongation_volumetric
        )
        ratio_ohmic = np.asarray(rows_ohmic["power_ohm_MW"] / spitzer_power_MW)

        rows_radiated = _rows(ds, "fresh_equilibrium", (*RECONSTRUCTION_SIGNALS, "power_radiated_MW"))
        volume_radiated_m3, temperature_radiated_keV = _reconstruction_volume_and_temperature(rows_radiated)
        bremsstrahlung_MW = plasma_parameters.bremsstrahlung_power_MW(
            rows_radiated["n_e_line_average_1e20"], temperature_radiated_keV, volume_radiated_m3
        )
        ratio_radiated = np.asarray(rows_radiated["power_radiated_MW"] / bremsstrahlung_MW)

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        ratio_histogram(axes[0], {"P_oh / Spitzer": ratio_ohmic}, "measured P_oh / Spitzer ohmic power", log_ratio=True)
        ratio_histogram(axes[1], {"P_rad / bremsstrahlung": ratio_radiated}, "measured P_rad / bremsstrahlung", log_ratio=True)
        save_device_figure(fig, OUTPUT_DIR, request, device, "measured powers over their physics scales")

        # Neoclassical resistivity, Z_eff, and the current profile put the measured ohmic power above the Spitzer scale
        assert 0.5 < np.median(ratio_ohmic) < 15.0
        # Line radiation puts the measured radiated power far above hydrogenic bremsstrahlung
        assert 10.0 < np.median(ratio_radiated) < 1e3
