"""Output heads of the p_oh / p_rad submodules: the physics scale of each power and what a network output far from zero does to it"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from transport_study.modules import plasma_parameters
from transport_study.modules.normalization import InputNormalizer, make_normalizer
from transport_study.modules.power_balance.p_oh.module import OhmicPower
from transport_study.modules.power_balance.p_rad.module import RadiatedPower
from transport_study.modules.power_balance.scalar_power import (
    POWER_LEAK_SLOPE,
    RADIATED_POWER_MULTIPLE_START,
)

# Far enough below the softplus knee that its gradient, sigmoid(-50) ~ 2e-22, is dead
DEAD_NN_OUT = -50.0
ENERGY_MHD_MJ = 0.12


def _inputs() -> InputNormalizer.Inputs:
    return InputNormalizer.Inputs(
        ip_MA=1.2,
        b_geo=5.4,
        geometric_axis_r=0.68,
        minor_radius=0.22,
        elongation_volumetric=1.6,
        n_e_line_average_1e20=1.5,
        power_additional_MW=2.0,
        ds_source_idx=0,
    )


def _module_with_constant_output(module_cls, model_type: str):
    """A small module whose last layer has zero weights, so its last bias is the network output"""
    normalizer = make_normalizer("power_balance", "dimensionless-fgw", "none", None, ("cmod",), target_idx=0, prng_seed=0)
    module = module_cls.init(model_type, {"nn_width": 4, "nn_depth": 1, "prng_seed": 0}, normalizer)
    zero_weights = jnp.zeros_like(module.nn.layers[-1].weight)
    return eqx.tree_at(lambda m: m.nn.layers[-1].weight, module, zero_weights)


def _temperature_and_volume(inputs: InputNormalizer.Inputs) -> tuple[float, float]:
    volume_m3 = plasma_parameters.volume_elliptic_torus(inputs.geometric_axis_r, inputs.minor_radius, inputs.elongation_volumetric)
    temperature_keV = plasma_parameters.stored_energy_temperature_keV(ENERGY_MHD_MJ, inputs.n_e_line_average_1e20, volume_m3)
    return temperature_keV, volume_m3


def test_very_negative_ohmic_network_keeps_its_gradient():
    """With the network output at -50 a plain softplus would leave no gradient.
    The leak keeps d(P_oh) / d(last bias) at POWER_LEAK_SLOPE times the Spitzer power of the plasma at its stored energy."""
    module = _module_with_constant_output(OhmicPower, "p_oh")
    inputs = _inputs()
    dead_bias = jnp.full_like(module.nn.layers[-1].bias, DEAD_NN_OUT)

    def _power(bias):
        biased_module = eqx.tree_at(lambda m: m.nn.layers[-1].bias, module, bias)
        output = biased_module(inputs, ENERGY_MHD_MJ)
        return output.power_ohm_MW_pred

    power_gradient_fn = jax.grad(_power)
    gradient = power_gradient_fn(dead_bias)
    temperature_keV, _ = _temperature_and_volume(inputs)
    spitzer_power_MW = plasma_parameters.spitzer_ohmic_power_MW(
        inputs.ip_MA, temperature_keV, inputs.geometric_axis_r, inputs.minor_radius, inputs.elongation_volumetric
    )
    assert spitzer_power_MW > 0.0
    np.testing.assert_allclose(gradient, POWER_LEAK_SLOPE * spitzer_power_MW, rtol=1e-6)


def test_radiated_power_starts_at_multiple_of_bremsstrahlung_and_stays_finite():
    """A zero network output gives RADIATED_POWER_MULTIPLE_START times the bremsstrahlung of the plasma at its stored energy,
    and a runaway output a finite power with a finite gradient, a factor 100 from the start at most."""
    module = _module_with_constant_output(RadiatedPower, "p_rad")
    inputs = _inputs()

    def _power(bias):
        biased_module = eqx.tree_at(lambda m: m.nn.layers[-1].bias, module, bias)
        output = biased_module(inputs, ENERGY_MHD_MJ)
        return output.power_radiated_MW_pred

    temperature_keV, volume_m3 = _temperature_and_volume(inputs)
    bremsstrahlung_power_MW = plasma_parameters.bremsstrahlung_power_MW(inputs.n_e_line_average_1e20, temperature_keV, volume_m3)
    start_power_MW = RADIATED_POWER_MULTIPLE_START * bremsstrahlung_power_MW
    zero_bias = jnp.zeros_like(module.nn.layers[-1].bias)
    np.testing.assert_allclose(_power(zero_bias), start_power_MW, rtol=1e-6)

    power_and_gradient_fn = jax.value_and_grad(_power)
    # Inside the bounds the output is the logarithm of the multiplier, so the gradient is the power itself
    _, gradient_at_start = power_and_gradient_fn(zero_bias)
    np.testing.assert_allclose(np.sum(gradient_at_start), start_power_MW, rtol=1e-6)
    for runaway_output, bound_multiple in ((1e4, 100.0), (-1e4, 0.01)):
        runaway_bias = jnp.full_like(zero_bias, runaway_output)
        power, gradient = power_and_gradient_fn(runaway_bias)
        np.testing.assert_allclose(power, bound_multiple * start_power_MW, rtol=1e-6)
        assert np.isfinite(gradient).all()
