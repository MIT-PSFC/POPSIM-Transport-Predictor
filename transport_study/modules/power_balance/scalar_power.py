"""Output heads of the ohmic and radiated power predictions, shared by the p_oh / p_rad submodules and the power heads of the transformer

Each power is a physics scale of the plasma at its stored energy times a multiplier a network output sets,
so a network learns a number of order 1 on every device.
"""

import jax
from jaxtyping import Array, ArrayLike

from transport_study.modules import plasma_parameters
from transport_study.modules.normalization import InputNormalizer
from transport_study.modules.power_balance.module import log_head_multiplier

# Slope of the linear leak added to the softplus, the gradient never drops below it
POWER_LEAK_SLOPE = 0.01
# Radiated power over the bremsstrahlung scale at a zero network output.
# Line radiation dominates the measured power: its median is 60 to 250 times the scale on the four devices
RADIATED_POWER_MULTIPLE_START = 100.0


def leaky_softplus(x: ArrayLike) -> Array:
    """softplus(x) + POWER_LEAK_SLOPE x.

    The softplus gradient is sigmoid(x) ~ exp(x) far below 0,
    so a network pushed to very negative outputs stops learning.
    The leak keeps the gradient at least POWER_LEAK_SLOPE everywhere.
    The output goes negative below x ~ -3.4, by POWER_LEAK_SLOPE per unit of x.

    P_oh signal is so terrible on DIII-D that this is necessary to prevent
    the exnihilo module from just throwing up its hands and ouputting 0 all the time
    """
    softplus_x = jax.nn.softplus(x)
    return softplus_x + POWER_LEAK_SLOPE * x


def _stored_energy_temperature_keV(inputs: InputNormalizer.Inputs, energy_mhd_MJ: ArrayLike) -> tuple[ArrayLike, ArrayLike]:
    """Temperature T = W / (3 n V) [keV] of a positive stored energy, and the plasma volume V [m^3] it is taken over"""
    volume_m3 = plasma_parameters.volume_elliptic_torus(inputs.geometric_axis_r, inputs.minor_radius, inputs.elongation_volumetric)
    temperature_keV = plasma_parameters.stored_energy_temperature_keV(energy_mhd_MJ, inputs.n_e_line_average_1e20, volume_m3)
    return temperature_keV, volume_m3


def ohmic_power_MW(network_output: ArrayLike, inputs: InputNormalizer.Inputs, energy_mhd_MJ: ArrayLike) -> ArrayLike:
    """P_oh [MW] of a network output: the Spitzer ohmic power of the plasma times leaky_softplus(output)

    The scale is the Spitzer power at T = W / (3 n V) and Z_eff = 1, so the multiplier holds Z_eff, the trapped particles, and the profiles.
    It is positive except for the leak that keeps a very negative network learning, and 0.69 at a zero output.
    The measured power over the scale has a median of 1.2 to 6.5 on the four devices.
    """
    temperature_keV, _ = _stored_energy_temperature_keV(inputs, energy_mhd_MJ)
    # The Spitzer scale is written for the areal elongation, the volumetric one stands in for it
    spitzer_power_MW = plasma_parameters.spitzer_ohmic_power_MW(
        inputs.ip_MA, temperature_keV, inputs.geometric_axis_r, inputs.minor_radius, inputs.elongation_volumetric
    )
    spitzer_multiple = leaky_softplus(network_output)
    return spitzer_power_MW * spitzer_multiple


def radiated_power_MW(network_output: ArrayLike, inputs: InputNormalizer.Inputs, energy_mhd_MJ: ArrayLike) -> ArrayLike:
    """P_rad [MW] of a network output: the bremsstrahlung power of the plasma times RADIATED_POWER_MULTIPLE_START exp(output)

    The scale is the hydrogenic bremsstrahlung of a uniform plasma at T = W / (3 n V).
    The multiplier spans about a decade inside a device, so the output is its logarithm (module.log_head_multiplier),
    always positive and bounded to a factor 100 each way of the start.
    """
    temperature_keV, volume_m3 = _stored_energy_temperature_keV(inputs, energy_mhd_MJ)
    bremsstrahlung_power_MW = plasma_parameters.bremsstrahlung_power_MW(inputs.n_e_line_average_1e20, temperature_keV, volume_m3)
    start_multiple = log_head_multiplier(network_output)
    bremsstrahlung_multiple = RADIATED_POWER_MULTIPLE_START * start_multiple
    return bremsstrahlung_power_MW * bremsstrahlung_multiple
