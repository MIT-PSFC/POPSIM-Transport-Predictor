"""Tests of the density laws of the Bohm-gyroBohm TORAX transport predictor and of the fit of their constants"""

from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from popsim.ml.utils import pad_time_with_epsilon

from transport_study import RADIAL_DIM, TIME_COORD, TIME_DIM
from transport_study.config import RHO_GRID, StudyConfig, config, load_config
from transport_study.modules.torax_common import (
    build_geometry,
    geometry_shape_coefficients,
)
from transport_study.modules.transport_predictor.gyrobohm_density_laws import (
    INPUT_NAMES,
    LAW_NAMES,
    LAWS_FITTED,
    LAWS_PRIOR,
    MEAN_TO_LINE_AVERAGE,
    _drawn_timeslices,
    _law_values,
    _settled_log_density,
    density_coefficients,
    fit_density_laws,
)
from transport_study.modules.transport_predictor.gyrobohm_heat_laws import (
    h_mode_share,
    ohmic_power_MW,
)
from transport_study.modules.transport_predictor.module import (
    Inputs,
    energy_mhd_from_profiles,
)
from transport_study.plot_style import figure_theme
from transport_study.tests.modules.transport_predictor.synthetic_plasma import (
    make_inputs,
)

OUTPUT_DIR = Path(__file__).parents[2] / "test_outputs" / "modules" / "transport_predictor" / "test_gyrobohm_density_laws"

RHO = np.asarray(RHO_GRID)
# Constants of the laws within the range fits on the four devices give
LAWS_KNOWN = np.array([[0.4, 0.0, 0.1], [0.5, -0.4, -0.5], [0.6, 0.0, -0.6], [-0.4, 0.9, 0.5]])


def _settled_density_1e20(inputs: Inputs, share_h_mode: jax.Array, rho: np.ndarray = RHO) -> jax.Array:
    """Return the density [1e20 m^-3] of LAWS_KNOWN on rho"""
    values = _law_values(jnp.asarray(LAWS_KNOWN), inputs, share_h_mode)
    log_density = _settled_log_density(jnp.asarray(rho), values, share_h_mode)
    return jnp.exp(log_density) * inputs.n_e_line_average_1e20


@pytest.mark.parametrize("share_h_mode", [0.0, 0.5, 1.0])
def test_settled_density_holds_line_average_and_falls_to_lcfs(share_h_mode):
    """Check the mean over rho on the grid of the study and the pedestal of an H-mode, a density that stays high out to rho 0.9"""
    inputs = make_inputs(geometric_axis_r=1.7, minor_radius=0.6)
    density = np.asarray(_settled_density_1e20(inputs, jnp.asarray(share_h_mode)))
    density_mean = np.trapezoid(density, RHO)
    assert density_mean == pytest.approx(MEAN_TO_LINE_AVERAGE * inputs.n_e_line_average_1e20, rel=5e-3)
    assert np.all(np.diff(density) < 0)
    density_l_mode = np.asarray(_settled_density_1e20(inputs, jnp.asarray(0.0)))
    if share_h_mode > 0:
        assert density[45] / density[25] > 1.1 * density_l_mode[45] / density_l_mode[25]


@pytest.mark.parametrize("geometry_builder", ["circular", "miller"])
@pytest.mark.parametrize("share_h_mode", [0.0, 1.0])
def test_pinch_balances_diffusion_at_settled_density(share_h_mode, geometry_builder):
    """Add up the pinch over the TORAX cells from the LCFS inward and compare the density it holds there with that of the laws"""
    rho_face = np.linspace(0.0, 1.0, 51)
    rho_cells = 0.5 * (rho_face[1:] + rho_face[:-1])
    rho_hires = np.linspace(0.0, 1.0, 201)
    inputs = make_inputs(geometric_axis_r=1.7, minor_radius=0.6, b_geo=2.0, elongation_volumetric=1.7)
    shape_coefficients = geometry_shape_coefficients(geometry_builder, inputs, 0.5)
    geometry = build_geometry(geometry_builder, inputs, shape_coefficients, tuple(rho_face), tuple(rho_hires), 2.0)
    share = jnp.asarray(share_h_mode)
    nn_changes = {name: jnp.zeros(()) for name in ("diffusivity", "gradient_core", "gradient_outer", "edge_density")}
    coeffs = density_coefficients(jnp.asarray(LAWS_KNOWN), inputs, geometry, share, 0.1, nn_changes)

    # The particle flux of TORAX is g0 V n - g1 / V' D dn/drho.
    # Its exponential scheme holds this log ratio of the density on the two sides of every face at zero flux,
    # and the last cell center is half a cell from the LCFS
    spacing = np.append(np.full(49, 0.02), 0.01)
    convection = np.asarray(geometry.g0_face * coeffs["density_V"])[1:]
    diffusion = np.asarray(geometry.g1_over_vpr_face * coeffs["density_D"])[1:]
    log_ratio = -convection / diffusion * spacing
    log_rise_from_lcfs = np.cumsum(log_ratio[::-1])[::-1]
    density_lcfs = np.asarray(coeffs["n_e_right_bc"])
    log_density_cells = np.log(density_lcfs) + log_rise_from_lcfs

    rho_fine = np.linspace(0.0, 1.0, 2001)
    density_fine = np.asarray(_settled_density_1e20(inputs, share, rho_fine))
    log_density_fine = np.log(density_fine)
    log_density_laws = np.interp(rho_cells, rho_fine, log_density_fine)
    np.testing.assert_allclose(log_density_cells, log_density_laws, atol=0.01)


def _synthetic_samples(n_samples: int = 200, n_steps: int = 4) -> xr.Dataset:
    """Return training samples of steady plasmas on C-Mod and DIII-D whose densities follow LAWS_KNOWN, with error bars of one percent

    The shots of a third of the samples end at the second step.
    A flat density that follows no law marks the padded steps after it
    """
    generator = np.random.default_rng(0)
    device_scalars = {
        "cmod": {"geometric_axis_r": 0.68, "minor_radius": 0.22, "b_geo": 5.4, "ip_MA": 1.0, "elongation_volumetric": 1.5},
        "d3d": {"geometric_axis_r": 1.7, "minor_radius": 0.6, "b_geo": 2.0, "ip_MA": 1.2, "elongation_volumetric": 1.7},
    }
    scalars = {name: [] for name in INPUT_NAMES}
    for sample in range(n_samples):
        device = ("cmod", "d3d")[sample % 2]
        drawn = {
            "n_e_line_average_1e20": generator.uniform(1.0, 2.5) if device == "cmod" else generator.uniform(0.2, 0.7),
            "power_additional_MW": generator.uniform(0.0, 5.0) if device == "cmod" else generator.uniform(0.0, 10.0),
            "ds_source_idx": config.ds_source_to_idx[device],
        }
        inputs = make_inputs(**device_scalars[device], **drawn)
        for name, values in scalars.items():
            values.append(getattr(inputs, name))
    inputs = Inputs(**{name: jnp.asarray(values) for name, values in scalars.items()})
    rho = jnp.asarray(RHO)
    te = np.tile(1.5 * (1.0 - RHO**2) + 0.05, (n_samples, 1))

    def density_of_laws(inputs_one: Inputs, te_one: jax.Array) -> jax.Array:
        # The fit takes the H-mode share at the energy of the density itself, three passes close the loop
        density = jnp.full(len(RHO), inputs_one.n_e_line_average_1e20)
        for _ in range(3):
            energy_mhd_MJ = energy_mhd_from_profiles(density, te_one, rho, inputs_one.volume_m3)
            power_ohm_MW = ohmic_power_MW(inputs_one, energy_mhd_MJ)
            power_heating_MW = inputs_one.power_additional_MW + power_ohm_MW
            share_h_mode = h_mode_share(inputs_one, power_heating_MW, jnp.zeros(2))
            density = _settled_density_1e20(inputs_one, share_h_mode)
        return density

    ne = np.asarray(jax.vmap(density_of_laws)(inputs, jnp.asarray(te)))
    data = {name: (("sample", TIME_DIM), np.tile(np.asarray(values)[:, None], (1, n_steps))) for name, values in scalars.items()}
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
    mask_ending = np.arange(n_samples) % 3 == 0
    time_s[mask_ending] = np.asarray(pad_time_with_epsilon(jnp.array([0.0, 1e-3, np.nan, np.nan])))
    line_average = np.asarray(inputs.n_e_line_average_1e20)[mask_ending]
    data["n_e_1e20"][1][mask_ending, 2:] = line_average[:, None, None]
    data["n_e_1e20_gradient"][1][mask_ending, 2:] = 0.0
    # JAX arrays, as the training loader holds them
    data_jax = {name: (dims, jnp.asarray(values)) for name, (dims, values) in data.items()}
    return xr.Dataset(data_jax, coords={TIME_COORD: (("sample", TIME_DIM), time_s), RADIAL_DIM: RHO})


def _load_two_device_config() -> None:
    dataset_paths = {device: Path(f"unused_{device}.nc") for device in ("cmod", "d3d")}
    load_config(StudyConfig(study_name="test_density_laws", dataset_paths=dataset_paths, target_device="d3d"))


@pytest.mark.parametrize("device_shares", [None, {"cmod": 0.8, "d3d": 0.2}])
def test_fit_takes_every_real_timeslice_and_weighs_devices(device_shares):
    """Draw the timeslices of every shot up to its last one, none of the padded steps, with weights that add up to the device shares"""
    _load_two_device_config()
    ds_train = _synthetic_samples()
    ds_drawn = _drawn_timeslices(ds_train, device_shares, prng_seed=0)
    density = ds_drawn["n_e_1e20"].values
    assert np.all(density[:, 0] > density[:, -1])
    for device, sample_start in (("cmod", 0), ("d3d", 1)):
        # Two real steps where the shot ends, four elsewhere
        n_real = sum(2 if sample % 3 == 0 else 4 for sample in range(sample_start, 200, 2))
        mask_device = ds_drawn["ds_source_idx"].values == config.ds_source_to_idx[device]
        assert mask_device.sum() == n_real
        share = n_real / len(density) if device_shares is None else device_shares[device]
        assert ds_drawn["fit_weight"].values[mask_device].sum() == pytest.approx(share)


@pytest.mark.slow
def test_fit_recovers_laws_of_synthetic_profiles():
    """Recover the constants that made the profiles of two devices of different size"""
    _load_two_device_config()
    laws_prior = jnp.array(LAWS_PRIOR)
    ds_train = _synthetic_samples()
    device_shares = {"cmod": 0.5, "d3d": 0.5}
    laws = fit_density_laws(laws_prior, ds_train, device_shares, prng_seed=0)
    laws_fitted = np.asarray(laws)

    fig_dir = OUTPUT_DIR / "test_fit_recovers_laws_of_synthetic_profiles"
    fig_dir.mkdir(parents=True, exist_ok=True)
    with figure_theme("dark"):
        fig, ax = plt.subplots(figsize=(6, 5))
        mask_fitted = np.array(LAWS_FITTED)
        for row, name in enumerate(LAW_NAMES):
            ax.plot(LAWS_KNOWN[row][mask_fitted[row]], laws_fitted[row][mask_fitted[row]], "o", label=name)
        ax.axline((0, 0), slope=1, linewidth=1, linestyle="--")
        ax.set_xlabel("Constant that made the profiles")
        ax.set_ylabel("Fitted constant")
        ax.legend()
        fig.savefig(fig_dir / "fitted_over_known.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    np.testing.assert_allclose(laws_fitted, LAWS_KNOWN, atol=0.05)
