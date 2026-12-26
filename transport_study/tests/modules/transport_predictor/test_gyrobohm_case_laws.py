"""Tests of the fits of the constants of the Bohm-gyroBohm TORAX transport predictor"""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from popsim.ml.utils import pad_time_with_epsilon

from transport_study import RADIAL_DIM, TIME_COORD, TIME_DIM
from transport_study.config import RHO_GRID, StudyConfig, config, load_config
from transport_study.modules.transport_predictor import gyrobohm_heat_laws
from transport_study.modules.transport_predictor.gyrobohm_case_laws import (
    DENSITY_LAWS_FITTED,
    INPUT_NAMES,
    CaseLaws,
    _drawn_timeslices,
    _energy_rates_MW,
    fit_case_laws,
)
from transport_study.modules.transport_predictor.gyrobohm_density_laws import (
    law_values,
    settled_log_density,
)
from transport_study.modules.transport_predictor.module import (
    Inputs,
    energy_mhd_from_profiles,
)
from transport_study.modules.transport_predictor.train_configs import (
    PEDESTAL_TOP_RHO_NORM,
)
from transport_study.plot_style import DEVICE_COLORS, figure_theme
from transport_study.tests.modules.transport_predictor.synthetic_plasma import (
    known_case_laws,
)

OUTPUT_DIR = Path(__file__).parents[2] / "test_outputs" / "modules" / "transport_predictor" / "test_gyrobohm_case_laws"

RHO = np.asarray(RHO_GRID)
# Ranges the inputs of a synthetic device are drawn from
DEVICE_RANGES = {
    "cmod": {
        "ip_MA": (0.5, 1.2),
        "b_geo": (3.0, 6.0),
        "n_e_line_average_1e20": (0.8, 2.5),
        "geometric_axis_r": (0.67, 0.69),
        "minor_radius": (0.21, 0.23),
        "elongation_volumetric": (1.4, 1.7),
        "power_additional_MW": (0.0, 5.0),
    },
    "mast": {
        "ip_MA": (0.4, 0.9),
        "b_geo": (0.35, 0.6),
        "n_e_line_average_1e20": (0.15, 0.5),
        "geometric_axis_r": (0.8, 0.9),
        "minor_radius": (0.55, 0.62),
        "elongation_volumetric": (1.6, 2.0),
        "power_additional_MW": (0.0, 4.0),
    },
    "tcv": {
        "ip_MA": (0.1, 0.35),
        "b_geo": (1.3, 1.45),
        "n_e_line_average_1e20": (0.2, 0.7),
        "geometric_axis_r": (0.86, 0.9),
        "minor_radius": (0.21, 0.25),
        "elongation_volumetric": (1.2, 1.7),
        "power_additional_MW": (0.0, 1.5),
    },
    "d3d": {
        "ip_MA": (0.8, 1.5),
        "b_geo": (1.5, 2.1),
        "n_e_line_average_1e20": (0.2, 0.7),
        "geometric_axis_r": (1.65, 1.75),
        "minor_radius": (0.55, 0.62),
        "elongation_volumetric": (1.5, 1.9),
        "power_additional_MW": (0.0, 10.0),
    },
}


def _load_devices_config(devices: tuple[str, ...]) -> None:
    dataset_paths = {device: Path(f"unused_{device}.nc") for device in devices}
    load_config(StudyConfig(study_name="test_case_laws", dataset_paths=dataset_paths, target_device=devices[-1]))


def _steady_plasma(laws: CaseLaws, inputs: Inputs) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the stored energy [MJ] a plasma settles at, its ohmic power [MW], and its H-mode share"""
    absorption_fraction = gyrobohm_heat_laws.absorption_fraction(laws.absorption_depth, inputs, 0.0)
    power_absorbed_MW = inputs.power_additional_MW * absorption_fraction
    log_energy = jnp.log(0.01 * inputs.volume_m3)
    for _ in range(100):
        energy_MJ = jnp.exp(log_energy)
        power_ohm_MW = gyrobohm_heat_laws.ohmic_power_MW(laws.ohmic_to_spitzer, inputs, energy_MJ)
        power_MW = power_absorbed_MW + power_ohm_MW
        time_s = gyrobohm_heat_laws.confinement_time_s(laws.confinement_law, inputs, power_MW)
        log_energy = 0.6 * log_energy + 0.4 * jnp.log(time_s * power_MW)
    power_heating_MW = inputs.power_additional_MW + power_ohm_MW
    share_h_mode = gyrobohm_heat_laws.h_mode_share(laws.access_law, inputs, power_heating_MW, jnp.zeros(2))
    return energy_MJ, power_ohm_MW, share_h_mode


def _synthetic_samples(devices: tuple[str, ...], n_samples_per_device: int, n_steps: int = 4) -> xr.Dataset:
    """Return training samples of steady plasmas that follow known_case_laws, with error bars of one percent

    A pedestal is drawn for each sample with the probability of its H-mode share.
    A fifth of the samples hold no measured ohmic power.
    The shots of a third of the samples end at the second step.
    A flat density that follows no law marks the padded steps after it.
    """
    laws = known_case_laws()
    generator = np.random.default_rng(0)
    n_samples = n_samples_per_device * len(devices)
    device_of_sample = np.arange(n_samples) % len(devices)
    scalars = {"ds_source_idx": np.array([config.ds_source_to_idx[devices[position]] for position in device_of_sample], float)}
    for name in DEVICE_RANGES["cmod"]:
        bounds = np.array([DEVICE_RANGES[devices[position]][name] for position in device_of_sample])
        scalars[name] = generator.uniform(bounds[:, 0], bounds[:, 1])
    for name in ("triangularity_upper", "triangularity_lower"):
        scalars[name] = np.full(n_samples, 0.3)
    inputs = Inputs(**{name: jnp.asarray(scalars[name]) for name in INPUT_NAMES})
    energy_MJ, power_ohm_MW, shares_h_mode = _steady_plasma(laws, inputs)

    def density_of_laws(inputs_one: Inputs, share_h_mode: jax.Array) -> jax.Array:
        values = law_values(laws.density_laws, inputs_one, share_h_mode)
        log_density = settled_log_density(jnp.asarray(RHO), values, share_h_mode, laws.mean_to_line_average)
        return jnp.exp(log_density) * inputs_one.n_e_line_average_1e20

    ne = np.asarray(jax.vmap(density_of_laws)(inputs, shares_h_mode))
    # Lines through the LCFS and the pedestal top, and a parabola inside it whose height gives the stored energy
    mask_pedestal = generator.uniform(size=n_samples) < np.asarray(shares_h_mode)
    pedestal_fractions = np.where(mask_pedestal, laws.pedestal_fraction_h_mode, laws.pedestal_fraction_l_mode)
    place_in_edge = np.clip((1.0 - RHO) / (1.0 - PEDESTAL_TOP_RHO_NORM), 0.0, 1.0)
    edge_fraction = float(laws.edge_fraction)
    te_scale_keV = np.asarray(inputs.te_approx_from_energy_mhd(energy_MJ))[:, None]
    te_edge = te_scale_keV * (edge_fraction + (pedestal_fractions[:, None] - edge_fraction) * place_in_edge)
    te_core = te_scale_keV * np.maximum(1.0 - (RHO / PEDESTAL_TOP_RHO_NORM) ** 2, 0.0)
    energy_edge_MJ = np.asarray(energy_mhd_from_profiles(ne, te_edge, RHO, inputs.volume_m3))
    energy_core_MJ = np.asarray(energy_mhd_from_profiles(ne, te_core, RHO, inputs.volume_m3))
    core_height = (np.asarray(energy_MJ) - energy_edge_MJ) / energy_core_MJ
    te = te_edge + core_height[:, None] * te_core

    scalars["power_ohm_MW"] = np.where(np.arange(n_samples) % 5 == 0, np.nan, np.asarray(power_ohm_MW))
    data = {name: (("sample", TIME_DIM), np.tile(values[:, None], (1, n_steps))) for name, values in scalars.items()}
    data["fresh_profile"] = (("sample", TIME_DIM), np.ones((n_samples, n_steps)))
    for channel, profile in (("n_e_1e20", ne), ("t_e_keV", te)):
        peak = profile.max(axis=1, keepdims=True)
        profile_by_name = {
            channel: profile,
            f"{channel}_gradient": np.gradient(profile, RHO, axis=1),
            f"{channel}_latent_error": 0.01 * peak * np.ones_like(profile),
            f"{channel}_gradient_error": 0.1 * peak * np.ones_like(profile),
        }
        for name, values in profile_by_name.items():
            data[name] = (("sample", TIME_DIM, RADIAL_DIM), np.tile(values[:, None, :], (1, n_steps, 1)))
    time_s = np.tile(1e-3 * np.arange(n_steps, dtype=np.float32), (n_samples, 1))
    mask_ending = np.arange(n_samples) // len(devices) % 3 == 0
    time_s[mask_ending] = np.asarray(pad_time_with_epsilon(jnp.array([0.0, 1e-3, np.nan, np.nan])))
    data["n_e_1e20"][1][mask_ending, 2:] = scalars["n_e_line_average_1e20"][mask_ending][:, None, None]
    data["n_e_1e20_gradient"][1][mask_ending, 2:] = 0.0
    # JAX arrays, as the training loader holds them
    data_jax = {name: (dims, jnp.asarray(values)) for name, (dims, values) in data.items()}
    return xr.Dataset(data_jax, coords={TIME_COORD: (("sample", TIME_DIM), time_s), RADIAL_DIM: RHO})


@pytest.mark.parametrize("device_shares", [None, {"cmod": 0.8, "d3d": 0.2}])
def test_fit_takes_every_real_timeslice_and_weighs_devices(device_shares):
    """Draw the timeslices of every shot up to its last one, none of the padded steps, with weights that add up to the device shares"""
    _load_devices_config(("cmod", "d3d"))
    ds_train = _synthetic_samples(("cmod", "d3d"), 100)
    ds_drawn = _drawn_timeslices(ds_train, device_shares, prng_seed=0)
    density = ds_drawn["n_e_1e20"].values
    assert np.all(density[:, 0] > density[:, -1])
    # Two real steps where the shot ends, four elsewhere
    n_real = sum(2 if sample % 3 == 0 else 4 for sample in range(100))
    for device in ("cmod", "d3d"):
        mask_device = ds_drawn["ds_source_idx"].values == config.ds_source_to_idx[device]
        assert mask_device.sum() == n_real
        share = 0.5 if device_shares is None else device_shares[device]
        assert ds_drawn["fit_weight"].values[mask_device].sum() == pytest.approx(share)


def test_energy_rate_reads_only_fresh_profiles_nearby():
    """Recover the slope of a line through uneven fresh profiles, and take zero where fewer than three are near"""
    time_s = np.tile(1e-3 * np.arange(200), (2, 1))
    mask_fresh = np.zeros((2, 200), dtype=bool)
    mask_fresh[0, [50, 70, 100, 130]] = True
    mask_fresh[1, [20, 100, 110]] = True
    energy_MJ = 0.5 + 3.0 * time_s
    # Another slope before the window, and no value between the profiles
    energy_MJ[0, 20] = 100.0
    mask_fresh[0, 20] = True
    energy_MJ[~mask_fresh] = np.nan
    rates_MW = _energy_rates_MW(time_s, energy_MJ, mask_fresh, np.array([100, 100]))
    np.testing.assert_allclose(rates_MW, [3.0, 0.0], atol=1e-9)


@pytest.mark.slow
def test_fit_recovers_laws_of_synthetic_plasmas():
    """Recover the laws that made the plasmas of three small devices and a larger one

    The exponents of a power law trade against each other within the plasmas of four devices,
    so the confinement time and the H-mode share are compared at the plasmas in place of their constants.
    """
    devices = ("cmod", "mast", "tcv", "d3d")
    _load_devices_config(devices)
    ds_train = _synthetic_samples(devices, 1000)
    laws_known = known_case_laws()
    laws = fit_case_laws(ds_train, dict.fromkeys(devices, 0.25), prng_seed=0)

    ds_first = ds_train.isel({TIME_DIM: 0})
    inputs = Inputs(**{name: jnp.asarray(ds_first[name].values) for name in INPUT_NAMES})
    _, power_ohm_MW, shares_known = _steady_plasma(laws_known, inputs)
    power_heating_MW = inputs.power_additional_MW + power_ohm_MW
    shares_fitted = gyrobohm_heat_laws.h_mode_share(laws.access_law, inputs, power_heating_MW, jnp.zeros(2))
    times_known_s = gyrobohm_heat_laws.confinement_time_s(laws_known.confinement_law, inputs, power_heating_MW)
    times_fitted_s = gyrobohm_heat_laws.confinement_time_s(laws.confinement_law, inputs, power_heating_MW)
    mask_fitted = np.array(DENSITY_LAWS_FITTED)
    density_known = np.asarray(laws_known.density_laws)[mask_fitted]
    density_fitted = np.asarray(laws.density_laws)[mask_fitted]

    fig_dir = OUTPUT_DIR / "test_fit_recovers_laws_of_synthetic_plasmas"
    fig_dir.mkdir(parents=True, exist_ok=True)
    with figure_theme("dark"):
        fig, (ax_time, ax_share, ax_density) = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
        for device in devices:
            mask_device = ds_first["ds_source_idx"].values == config.ds_source_to_idx[device]
            color = DEVICE_COLORS[device].active
            ax_time.plot(1e3 * times_known_s[mask_device], 1e3 * times_fitted_s[mask_device], ".", color=color, label=device)
            ax_share.plot(shares_known[mask_device], shares_fitted[mask_device], ".", color=color, label=device)
        ax_density.plot(density_known, density_fitted, "o")
        ax_time.set(xscale="log", yscale="log", xlabel="Confinement time of the plasmas [ms]", ylabel="Fitted confinement time [ms]")
        ax_share.set(xlabel="H-mode share of the plasmas", ylabel="Fitted H-mode share")
        ax_density.set(xlabel="Constants of the density laws of the plasmas", ylabel="Fitted constants")
        for ax in (ax_time, ax_share, ax_density):
            ax.axline((0.1, 0.1), (1.0, 1.0), linewidth=1, linestyle="--")
        ax_time.legend()
        fig.savefig(fig_dir / "fitted_over_known.png", dpi=150)
        plt.close(fig)

    for name in ("ohmic_to_spitzer", "pedestal_fraction_h_mode", "pedestal_fraction_l_mode", "edge_fraction", "mean_to_line_average"):
        assert float(getattr(laws, name)) == pytest.approx(float(getattr(laws_known, name)), rel=0.02), name
    np.testing.assert_allclose(times_fitted_s, times_known_s, rtol=0.05)
    share_error = np.sqrt(np.mean((shares_fitted - shares_known) ** 2))
    assert share_error < 0.05
    np.testing.assert_allclose(density_fitted, density_known, atol=0.1)


@pytest.mark.slow
@pytest.mark.parametrize("devices", [("d3d",), ("cmod", "mast", "tcv")])
def test_fit_finite_without_other_devices(devices):
    """Fit a single device, whose size does not vary, and the three small devices alone"""
    _load_devices_config(devices)
    ds_train = _synthetic_samples(devices, 60)
    laws = fit_case_laws(ds_train, None, prng_seed=0)
    for leaf in jax.tree.leaves(eqx.filter(laws, eqx.is_array)):
        assert np.all(np.isfinite(leaf))
