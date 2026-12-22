"""TaueScalingLaw: published units of its laws, their conversion to the factors of the Bohm feature sets, and the blend"""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.ticker import NullFormatter

from transport_study.modules import plasma_parameters
from transport_study.modules.normalization import (
    BOHM_FEATURE_SETS,
    EMBEDDING_FEATURE_SET,
    FEATURE_SET_SLOTS,
    IGNORABLE_SLOTS,
    InputNormalizer,
    network_input_count,
)
from transport_study.modules.power_balance.module import TauePredictorOutputs
from transport_study.modules.power_balance.sciml_taue_scalinglaw import (
    REFERENCE_PLASMA,
    TaueScalingLaw,
)
from transport_study.plot_style import BACKGROUND_COLOR, LEGEND_STYLE, TEXT_COLOR, style_axis

OUTPUT_DIR = Path(__file__).parents[2] / "test_outputs" / "modules" / "power_balance" / "test_sciml_taue_scalinglaw"

# C-Mod-like operating point, DD plasma
IP_MA = 1.0
B0_T = 5.4
NE20 = 1.5
R0_M = 0.68
A_MINOR_M = 0.2176
KAPPA = 1.6
ISOTOPE_MASS = 2.0
P_AUX_MW = 1.0
P_OH_MW = 1.0
ENERGY_MJ = 0.08

# Rounded 5 and 95 percentiles of the heated timeslices of each device store
DEVICE_RANGES = {
    "cmod": {
        "ip_MA": (0.56, 1.27),
        "b_geo": (2.6, 7.7),
        "geometric_axis_r": (0.67, 0.68),
        "minor_radius": (0.21, 0.23),
        "elongation_volumetric": (1.3, 1.5),
        "n_e_line_average_1e20": (0.7, 2.8),
        "power_MW": (1.0, 4.8),
        "energy_mhd_MJ": (0.015, 0.14),
    },
    "mast": {
        "ip_MA": (0.42, 0.91),
        "b_geo": (0.46, 0.57),
        "geometric_axis_r": (0.72, 0.88),
        "minor_radius": (0.52, 0.62),
        "elongation_volumetric": (1.3, 1.7),
        "n_e_line_average_1e20": (0.12, 0.39),
        "power_MW": (1.2, 4.2),
        "energy_mhd_MJ": (0.015, 0.12),
    },
    "tcv": {
        "ip_MA": (0.12, 0.33),
        "b_geo": (1.4, 1.5),
        "geometric_axis_r": (0.85, 0.89),
        "minor_radius": (0.22, 0.24),
        "elongation_volumetric": (1.3, 1.6),
        "n_e_line_average_1e20": (0.28, 0.89),
        "power_MW": (0.3, 1.2),
        "energy_mhd_MJ": (0.005, 0.018),
    },
    "d3d": {
        "ip_MA": (0.57, 1.1),
        "b_geo": (1.7, 2.1),
        "geometric_axis_r": (1.64, 1.7),
        "minor_radius": (0.51, 0.6),
        "elongation_volumetric": (1.4, 1.7),
        "n_e_line_average_1e20": (0.17, 0.71),
        "power_MW": (2.6, 12.8),
        "energy_mhd_MJ": (0.14, 0.9),
    },
}
N_PLASMAS_PER_DEVICE = 200
# The sets whose laws hold the 7 dimensionless factors alone.
# The 8 factors of a set of IGNORABLE_SLOTS span the 8 engineering variables
SEVEN_FACTOR_SETS = ("dimensionless-zero", EMBEDDING_FEATURE_SET)


def _law_inputs(plasma: dict) -> InputNormalizer.Inputs:
    """Inputs of one plasma keyed by ENGINEERING_SLOTS, the whole heating power passed as P_aux"""
    return InputNormalizer.Inputs(
        ip_MA=plasma["ip_MA"],
        b_geo=plasma["b_geo"],
        geometric_axis_r=plasma["geometric_axis_r"],
        minor_radius=plasma["minor_radius"],
        elongation_volumetric=plasma["elongation_volumetric"],
        n_e_line_average_1e20=plasma["n_e_line_average_1e20"],
        power_additional_MW=plasma["power_MW"],
        ds_source_idx=0,
    )


def _untrained_predictor(feature_set: str) -> TaueScalingLaw:
    return TaueScalingLaw(feature_set, nn_width=8, nn_depth=2, prng_seed=0)


def _predict(feature_set: str, plasma: dict) -> TauePredictorOutputs:
    """Untrained prediction at one plasma, whose blend network reads zero features"""
    predictor = _untrained_predictor(feature_set)
    inputs = _law_inputs(plasma)
    no_features = jnp.zeros(network_input_count("power_balance", feature_set))
    return predictor(inputs, 0.0, plasma["energy_mhd_MJ"], no_features)


def _predict_laws(feature_set: str, plasmas: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Untrained L-mode and H-mode tau_E at many plasmas"""

    def _predict_one(plasma: dict) -> dict:
        return _predict(feature_set, plasma).debug_info

    return jax.vmap(_predict_one)(plasmas)


def _random_plasmas(device: str) -> dict[str, np.ndarray]:
    """Independent log-uniform draws of every engineering variable inside the ranges of a device"""
    device_seed = list(DEVICE_RANGES).index(device)
    rng = np.random.default_rng(device_seed)
    plasmas = {}
    for slot, (low, high) in DEVICE_RANGES[device].items():
        log_low, log_high = np.log(low), np.log(high)
        log_draws = rng.uniform(log_low, log_high, N_PLASMAS_PER_DEVICE)
        plasmas[slot] = np.exp(log_draws)
    return plasmas


def _coulomb_logarithm(plasma: dict) -> np.ndarray:
    volume_m3 = plasma_parameters.volume_elliptic_torus(plasma["geometric_axis_r"], plasma["minor_radius"], plasma["elongation_volumetric"])
    temperature_keV = plasma_parameters.stored_energy_temperature_keV(plasma["energy_mhd_MJ"], plasma["n_e_line_average_1e20"], volume_m3)
    ln_lambda = plasma_parameters.coulomb_logarithm(temperature_keV, plasma["n_e_line_average_1e20"])
    return np.asarray(ln_lambda)


def test_confinement_laws_match_published_units():
    """The default L- and H-mode coefficients reproduce ITER89-P and IPB98(y,2) in their published units.

    Both fits take the line-averaged density in 1e19 m^-3 (ITER89-P is written in 1e20 m^-3 with the coefficient rescaled),
    while the module receives ne20, so a wrong density conversion shows up here.
    The references are written independently of the module, in the published variable set.
    """
    ne19 = 10.0 * NE20
    p_abs_mw = P_AUX_MW + P_OH_MW
    epsilon = A_MINOR_M / R0_M
    ipb98_s = (
        0.0562 * IP_MA**0.93 * B0_T**0.15 * ne19**0.41 * p_abs_mw**-0.69 * R0_M**1.97 * KAPPA**0.78 * epsilon**0.58 * ISOTOPE_MASS**0.19
    )
    iter89p_s = 0.048 * ISOTOPE_MASS**0.5 * IP_MA**0.85 * R0_M**1.2 * A_MINOR_M**0.3 * KAPPA**0.5 * NE20**0.1 * B0_T**0.2 * p_abs_mw**-0.5

    predictor = _untrained_predictor("engineering")
    no_features = jnp.zeros(len(FEATURE_SET_SLOTS["power_balance"]["engineering"]))
    inputs = InputNormalizer.Inputs(
        ip_MA=IP_MA,
        b_geo=B0_T,
        geometric_axis_r=R0_M,
        minor_radius=A_MINOR_M,
        elongation_volumetric=KAPPA,
        n_e_line_average_1e20=NE20,
        power_additional_MW=P_AUX_MW,
        ds_source_idx=0,
    )
    output = predictor(inputs, P_OH_MW, ENERGY_MJ, no_features)

    assert ipb98_s == pytest.approx(0.0541, rel=1e-2)
    assert float(output.debug_info["taue_hmode"]) == pytest.approx(ipb98_s, rel=1e-6)
    # The module's ITER89 coefficient 0.038 is 0.048 * 10^-0.1 rounded, hence the looser tolerance
    assert float(output.debug_info["taue_lmode"]) == pytest.approx(iter89p_s, rel=5e-3)


@pytest.mark.parametrize("device", DEVICE_RANGES)
@pytest.mark.parametrize("feature_set", IGNORABLE_SLOTS)
def test_eight_factor_laws_equal_published_laws_up_to_coulomb_logarithm(feature_set, device):
    """The converted laws differ from the published ones by (ln Lambda / ln Lambda_ref)^alpha_nu alone, at most 3 percent"""
    plasmas = _random_plasmas(device)
    published = _predict_laws("engineering", plasmas)
    converted = _predict_laws(feature_set, plasmas)
    ln_lambda = _coulomb_logarithm(plasmas)
    ln_lambda_reference = _coulomb_logarithm(REFERENCE_PLASMA)
    predictor = _untrained_predictor(feature_set)

    for output_name, law_field in (("taue_lmode", "scaling_lmode"), ("taue_hmode", "scaling_hmode")):
        alpha_nu_star = float(getattr(predictor, law_field)["alpha_nu_star"])
        coulomb_ratio = (ln_lambda / ln_lambda_reference) ** alpha_nu_star
        np.testing.assert_allclose(converted[output_name], published[output_name] * coulomb_ratio, rtol=1e-6)
        np.testing.assert_allclose(coulomb_ratio, 1.0, atol=0.03)


@pytest.mark.parametrize("feature_set", SEVEN_FACTOR_SETS)
def test_seven_factor_laws_equal_published_laws_at_reference_plasma(feature_set):
    published = _predict("engineering", REFERENCE_PLASMA)
    converted = _predict(feature_set, REFERENCE_PLASMA)
    for output_name in ("taue_lmode", "taue_hmode"):
        np.testing.assert_allclose(converted.debug_info[output_name], published.debug_info[output_name], rtol=1e-6)
    np.testing.assert_allclose(converted.taue_pred, published.taue_pred, rtol=1e-6)


def test_blend_network_starts_at_equal_weights_and_learns_from_every_device():
    """An untrained model gives the mean of both laws, and its weight has a gradient on every device, however far P is above the threshold"""

    @eqx.filter_grad
    def _taue_grad(predictor: TaueScalingLaw):
        output = predictor(inputs, 0.0, plasma["energy_mhd_MJ"], no_features)
        return output.taue_pred

    no_features = jnp.zeros(len(FEATURE_SET_SLOTS["power_balance"]["dimensionless-fgw"]))
    predictor = _untrained_predictor("dimensionless-fgw")
    for device, ranges in DEVICE_RANGES.items():
        plasma = {slot: (low * high) ** 0.5 for slot, (low, high) in ranges.items()}
        inputs = _law_inputs(plasma)
        output = _predict("dimensionless-fgw", plasma)
        taue_mean = 0.5 * (output.debug_info["taue_lmode"] + output.debug_info["taue_hmode"])
        np.testing.assert_allclose(output.taue_pred, taue_mean, rtol=1e-6, err_msg=device)
        gradients = _taue_grad(predictor)
        bias_gradient = float(gradients.blend_nn.layers[-1].bias[0])
        taue_difference = output.debug_info["taue_hmode"] - output.debug_info["taue_lmode"]
        # The slope of a sigmoid at zero is 1 / 4
        np.testing.assert_allclose(bias_gradient, 0.25 * taue_difference, rtol=1e-6, err_msg=device)


@pytest.mark.slow
def test_converted_laws_against_published_laws_figure():
    """Plot the untrained tau_E of each Bohm set over that of the published laws, for random plasmas of every device

    The sets with an ignorable parameter stay within the Coulomb logarithm of 1.
    The sets of the 7 dimensionless factors leave out the exponent of R_geo, so a device sits off 1 by its size.
    """
    laws = {"taue_lmode": "ITER89-P", "taue_hmode": "IPB98(y,2)"}
    fig, axes = plt.subplots(
        len(laws), len(BOHM_FEATURE_SETS), figsize=(4 * len(BOHM_FEATURE_SETS), 3.2 * len(laws)), sharex="row", sharey=True
    )
    fig.patch.set_facecolor(BACKGROUND_COLOR)
    for col, feature_set in enumerate(BOHM_FEATURE_SETS):
        for device in DEVICE_RANGES:
            plasmas = _random_plasmas(device)
            published = _predict_laws("engineering", plasmas)
            converted = _predict_laws(feature_set, plasmas)
            for row, output_name in enumerate(laws):
                ratio = converted[output_name] / published[output_name]
                axes[row, col].scatter(published[output_name], ratio, s=5, label=device)
        axes[0, col].set_title(feature_set, color=TEXT_COLOR)
    for row, law_label in enumerate(laws.values()):
        axes[row, 0].set_ylabel(f"{law_label}, converted / published", color=TEXT_COLOR)
        for ax in axes[row]:
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.axhline(1.0, color=TEXT_COLOR, linewidth=0.8)
            ax.set_xlabel(f"published {law_label} [s]", color=TEXT_COLOR)
            style_axis(ax)
    axes[0, 0].legend(**LEGEND_STYLE)
    fig.tight_layout()
    fig_dir = OUTPUT_DIR / "test_converted_laws_against_published_laws_figure"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "converted_over_published.png", dpi=150)
    plt.close(fig)
