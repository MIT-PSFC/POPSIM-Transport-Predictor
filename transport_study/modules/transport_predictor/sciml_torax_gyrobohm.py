"""Bohm-gyroBohm TORAX transport predictor whose networks correct scaling laws


TODO(ZanderKeith): Remove this, just trying something.
This architecture is pushing the bounds of what I would consider a 'fair' comparison

Every network output starts at zero, a correction of one:
- the H-mode share, 0 to 1, from the prescribed density and heating power over those of the L-H transition (h_mode_share)
- the transport level from the ITER98(y,2) confinement time, at an H98 of 1 in H-mode and L_MODE_H98 in L-mode
- a pedestal temperature that moves with the H-mode share
- a fueling control that holds the prescribed line-averaged density

Every network gives one set of outputs for H-mode and one change of it in L-mode, blended with the H-mode share.
The design relies on inputs with a stat stage and on a strong weight decay, which pulls the networks back to the laws.
"""

from typing import ClassVar

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike
from scipy.constants import eV
from torax import experimental as torax_experimental

from transport_study.modules import plasma_parameters
from transport_study.modules.power_balance.sciml_taue_scalinglaw import (
    IPB98Y2_HMODE,
    power_law,
    scaling_law_factors,
    trainable_scaling,
)
from transport_study.modules.torax_common import (
    N_EDGE_OUTPUTS,
    TE_SCALE_BOUNDS_KEV,
    TORAX_MODEL_LABELS,
    TRANSPORT_COEFFICIENT_NAMES,
    bound_edge_coefficients,
    bound_transport_coefficients,
    geometry_shape_coefficients,
    interp_core_profiles,
)
from transport_study.modules.transport_predictor.module import Inputs
from transport_study.modules.transport_predictor.sciml_torax import (
    SOURCE_SHAPE_COEFFICIENT_NAMES,
    TransportPredictorSciMLTorax,
)

# Smallest heating power [MW] inside the laws, a plasma without any would have an infinite confinement time
MIN_HEATING_POWER_MW = 0.02

# Steepness of the two sigmoids of the H-mode share, in ln(density) and in ln(power)
ACCESS_SHARPNESS = 6.0

# H98 of an L-mode plasma, half that of an H-mode one
L_MODE_H98 = 0.5
# Half-width of the range of the transport level and of the gyroBohm to Bohm power ratio, in their logs
LOG_TRANSPORT_RANGE = 2.0
# Range of the multipliers handed to the Bohm and gyroBohm terms of TORAX
CHI_MULTIPLIER_BOUNDS = (1e-3, 1e3)
# Range of rho_norm the conducted power of the Bohm and gyroBohm terms is averaged over,
# without the axis, where the gradients vanish.
# It ends beyond the pedestal top, where TORAX sets the turbulent transport to zero,
# so the plasma conducts less than the average says, and the more so the steeper its edge
CONDUCTED_POWER_RHO_RANGE = (0.3, 0.95)

# Pedestal top temperature over the clipped te_approx in H-mode and in L-mode, and the half-width of the range around it in its log
PEDESTAL_FRACTION_H_MODE = 0.25
PEDESTAL_FRACTION_L_MODE = 0.15
LOG_PEDESTAL_RANGE = 1.5
# LCFS temperature over the clipped te_approx, and the half-width of the range around it in its log
EDGE_FRACTION = 0.05
LOG_EDGE_RANGE = 2.0
# Floors [keV] of the pedestal top and of the LCFS temperature
PEDESTAL_FLOOR_KEV = 0.02
EDGE_FLOOR_KEV = 0.01

# Time constant [s] of the fueling that holds the line-averaged density
DENSITY_CONTROL_TIME_S = 0.005
# Mean over rho_tor_norm of a measured density profile over its line average, the same within a few percent on every device
RHO_MEAN_TO_LINE_AVERAGE = 0.97
# Largest removal of particles, in inventories per second
MAX_REMOVAL_PER_S = 10.0
# The removal fades out while the density at EDGE_DENSITY_RHO falls over this range of the line average.
# Removal acts at the edge, and would empty it and end the solve in NaN
EDGE_DENSITY_RHO = 0.95
REMOVAL_FADE_RANGE = (0.1, 0.4)

# Raw network outputs in place of a zero output, by coefficient, the starting plasma of an untrained model:
# two thirds of the power conducted by the Bohm term
TRANSPORT_OUTPUT_BIASES = {"chi_gyrobohm_multiplier": -0.4}
# a mild inward pinch in L-mode alone
TRANSPORT_L_MODE_BIASES = {"V_face_coeff": 0.4}
# heating in the core, and little fueling beside that of the density control
SOURCE_OUTPUT_BIASES = {"S_total": -3.0, "gaussian_location": -1.5, "gaussian_width": 0.5}

# Coefficients of the edge network with an H-mode and an L-mode output:
# those of bound_edge_coefficients and the pedestal temperature
N_BLENDED_EDGE_OUTPUTS = N_EDGE_OUTPUTS + 1
# Outputs of the edge network for h_mode_share itself, which come after the blended ones
N_ACCESS_OUTPUTS = 2


def h_mode_share(inputs: Inputs, power_heating_MW: ArrayLike, nn_access_out: Array) -> Array:
    """Return the share of H-mode, 0 to 1, a sigmoid in density times a sigmoid in heating power

    The density is compared with that of the lowest L-H threshold power (plasma_parameters.lh_minimum_density_1e20),
    the power with the threshold power (plasma_parameters.lh_threshold_power_MW).
    nn_access_out: Two raw network outputs, a shift of ln(density) by up to 1 and a log factor of up to 1 on the density sharpness
    """
    plasma = (inputs.ip_MA, inputs.b_geo, inputs.geometric_axis_r, inputs.minor_radius)
    density_minimum_1e20 = plasma_parameters.lh_minimum_density_1e20(*plasma)
    threshold_MW = plasma_parameters.lh_threshold_power_MW(*plasma, inputs.elongation_volumetric, inputs.n_e_line_average_1e20)
    density_shift, log_sharpness_factor = jnp.tanh(nn_access_out)
    density_sharpness = ACCESS_SHARPNESS * jnp.exp(log_sharpness_factor)
    log_density_ratio = jnp.log(inputs.n_e_line_average_1e20 / density_minimum_1e20)
    power_MW = jnp.maximum(power_heating_MW, MIN_HEATING_POWER_MW)
    log_power_ratio = jnp.log(power_MW / threshold_MW)
    share_density = jax.nn.sigmoid(density_sharpness * (log_density_ratio + density_shift))
    share_power = jax.nn.sigmoid(ACCESS_SHARPNESS * log_power_ratio)
    return share_density * share_power


def iter98_confinement_time_s(inputs: Inputs, power_heating_MW: ArrayLike) -> Array:
    """Return the confinement time [s] of the IPB98(y,2) law at a heating power"""
    plasma: dict[str, ArrayLike] = {
        "ip_MA": inputs.ip_MA,
        "b_geo": inputs.b_geo,
        "geometric_axis_r": inputs.geometric_axis_r,
        "minor_radius": inputs.minor_radius,
        "elongation_volumetric": inputs.elongation_volumetric,
        "n_e_line_average_1e20": inputs.n_e_line_average_1e20,
        "power_MW": jnp.maximum(power_heating_MW, MIN_HEATING_POWER_MW),
    }
    factors = scaling_law_factors("engineering", plasma)
    scaling = trainable_scaling(IPB98Y2_HMODE)
    return power_law(scaling, factors)


def unit_conducted_powers_MW(sim_state: torax_experimental.SimState) -> tuple[Array, Array]:
    """Return the power [MW] the Bohm and the gyroBohm term conduct at multipliers of 1, at the profiles of a TORAX state

    The two chi are those of the TORAX bohm_gyrobohm model at its default coefficients,
    chi_i twice chi_e in the Bohm term and half of it in the gyroBohm term, over every face up to the LCFS.
    Each power is the mean over the faces within CONDUCTED_POWER_RHO_RANGE.
    """
    geo, core_profiles = sim_state.geometry, sim_state.core_profiles
    kinetic = core_profiles.kinetic
    # Density [m^-3], temperatures [keV], and the size of their gradients over rho_norm on the faces
    n_e, t_e_keV = kinetic.n_e.face_value(), kinetic.T_e.face_value()
    n_e_gradient = jnp.abs(kinetic.n_e.face_grad())
    t_e_gradient = jnp.abs(kinetic.T_e.face_grad())
    t_i_gradient = jnp.abs(kinetic.T_i.face_grad())
    pressure_gradient = n_e_gradient * t_e_keV + t_e_gradient * n_e
    q_face = core_profiles.poloidal_flux.q_face
    chi_e_bohm = 8e-5 * geo.r_mid_face * q_face**2 / (geo.B_0 * n_e) * pressure_gradient * 1e3 / geo.rho_b
    chi_e_gyrobohm = 5e-6 * jnp.sqrt(t_e_keV * 1e3) / geo.B_0**2 * t_e_gradient * 1e3 / geo.rho_b
    rho_low, rho_high = CONDUCTED_POWER_RHO_RANGE
    mask_averaged = (geo.rho_face_norm > rho_low) & (geo.rho_face_norm < rho_high)
    keV_to_MJ = eV * 1e3 / 1e6

    def averaged_power_MW(chi_e: Array, chi_ion_ratio: float) -> Array:
        heat_flux_keV = n_e * chi_e * (t_e_gradient + chi_ion_ratio * t_i_gradient)
        power_MW = geo.g1_over_vpr_face * heat_flux_keV * keV_to_MJ
        return jnp.mean(power_MW, where=mask_averaged)

    return averaged_power_MW(chi_e_bohm, 2.0), averaged_power_MW(chi_e_gyrobohm, 0.5)


def density_control_source_1e21_per_s(inputs: Inputs, ne: Array, rho: Array) -> Array:
    """Return the particle source [1e21 / s], negative for a removal, that pulls the density ne on rho to the prescribed line average"""
    ne_mean_prescribed = RHO_MEAN_TO_LINE_AVERAGE * inputs.n_e_line_average_1e20
    ne_mean = jnp.trapezoid(ne, rho)
    density_excess = ne_mean / ne_mean_prescribed - 1.0
    edge_density_ratio = jnp.interp(EDGE_DENSITY_RHO, rho, ne) / inputs.n_e_line_average_1e20
    fade_low, fade_high = REMOVAL_FADE_RANGE
    removal_share = jnp.clip((edge_density_ratio - fade_low) / (fade_high - fade_low), 0.0, 1.0)
    fueling_max_per_s = 1.0 / DENSITY_CONTROL_TIME_S
    source_per_s = jnp.clip(-density_excess / DENSITY_CONTROL_TIME_S, -MAX_REMOVAL_PER_S * removal_share, fueling_max_per_s)
    # Particle inventory in 1e21 electrons
    inventory_1e21 = 0.1 * inputs.n_e_line_average_1e20 * inputs.volume_m3
    return source_per_s * inventory_1e21


def _output_biases(names: tuple[str, ...], biases: dict[str, float]) -> Array:
    """Return the biases in the order of the coefficient names, 0 for a coefficient without one"""
    return jnp.array([biases.get(name, 0.0) for name in names])


def _blended_modes(nn_out: Array, share_h_mode: ArrayLike) -> Array:
    """Return the H-mode half of raw network outputs plus the L-mode share of the other half, the change in L-mode"""
    outputs_h_mode, change_l_mode = jnp.split(nn_out, 2)
    return outputs_h_mode + (1.0 - share_h_mode) * change_l_mode


class TransportPredictorSciMLToraxGyroBohm(TransportPredictorSciMLTorax):
    """TORAX transport predictor on the Bohm-gyroBohm model, scaled to confinement and L-H transition laws

    The networks read the same inputs as in the base class and correct the laws of this module (see its docstring).
    The transport config holds the TORAX pedestal model, which build_provider hands the predicted temperature of the pedestal top.
    """

    MODEL_TYPES: ClassVar[dict[str, str]] = {"sciml-torax-gyrobohm": TORAX_MODEL_LABELS["sciml-torax-gyrobohm"]}
    ZERO_LAST_LAYERS: ClassVar[bool] = True

    @classmethod
    def network_output_sizes(cls, model_type: str) -> tuple[int, int, int]:
        n_transport_coefficients = len(TRANSPORT_COEFFICIENT_NAMES[cls.TRANSPORT_MODELS[model_type]])
        n_source_coefficients = len(SOURCE_SHAPE_COEFFICIENT_NAMES)
        return 2 * n_transport_coefficients, 2 * n_source_coefficients, 2 * N_BLENDED_EDGE_OUTPUTS + N_ACCESS_OUTPUTS

    def transport_coefficients(self, nn_transport_out: jax.Array, minor_radius: ArrayLike) -> dict:
        """Bound the raw transport-network outputs to physical ranges, the density ones with bound_transport_coefficients

        The two chi multipliers are not those of TORAX yet but the conducted powers of the two terms,
        as shares of the power the confinement law asks for: a level of exp(+-LOG_TRANSPORT_RANGE) split between the two terms.
        nn_coefficients turns them into multipliers.
        """
        log_level, log_gyrobohm_to_bohm = LOG_TRANSPORT_RANGE * jnp.tanh(nn_transport_out[:2])
        level = jnp.exp(log_level)
        gyrobohm_share = jax.nn.sigmoid(log_gyrobohm_to_bohm)
        coefficients = bound_transport_coefficients(self.transport_model, nn_transport_out, minor_radius)
        return coefficients | {
            "chi_bohm_multiplier": jnp.atleast_1d(level * (1.0 - gyrobohm_share)),
            "chi_gyrobohm_multiplier": jnp.atleast_1d(level * gyrobohm_share),
        }

    @staticmethod
    def edge_coefficients(nn_edge_out: jax.Array, share_h_mode: ArrayLike, inputs: Inputs, te_approx_keV: ArrayLike) -> dict:
        """Bound the raw edge-network outputs: the LCFS density of bound_edge_coefficients, and the LCFS and pedestal temperatures

        Both temperatures are log-uniform around a fraction of the clipped te_approx,
        that of the pedestal top between its L-mode and its H-mode fraction by share_h_mode.
        """
        te_scale_keV = jnp.clip(te_approx_keV, *TE_SCALE_BOUNDS_KEV)
        log_edge_factor = LOG_EDGE_RANGE * jnp.tanh(nn_edge_out[1:2])
        log_pedestal_factor = LOG_PEDESTAL_RANGE * jnp.tanh(nn_edge_out[2:3])
        edge_factor = jnp.exp(log_edge_factor)
        pedestal_factor = jnp.exp(log_pedestal_factor)
        pedestal_fraction = PEDESTAL_FRACTION_L_MODE * (PEDESTAL_FRACTION_H_MODE / PEDESTAL_FRACTION_L_MODE) ** share_h_mode
        coefficients = bound_edge_coefficients(nn_edge_out, inputs.n_e_line_average_1e20, te_approx_keV)
        return coefficients | {
            "T_e_right_bc": EDGE_FLOOR_KEV + te_scale_keV * EDGE_FRACTION * edge_factor,
            "T_e_top": PEDESTAL_FLOOR_KEV + te_scale_keV * pedestal_fraction * pedestal_factor,
        }

    def nn_coefficients(self, inputs: Inputs, energy_mhd_MJ: ArrayLike, state: TransportPredictorSciMLTorax.State | None = None) -> dict:
        """Transport, source, and edge coefficients from the networks and the H-mode share

        state: State the solver step starts from, None for the seed of a segment.
        With a state the transport is scaled to the confinement law and the fueling holds the density (_scaled_to_state).
        The seed takes no ohmic power into account, and its transport and fueling do not enter the state
        """
        power_ohm_MW = 0.0 if state is None else state.power_ohm_MW
        nn_inputs = self.normalizer(inputs, energy_mhd_MJ)
        nn_transport_out = self.nn_transport(nn_inputs)
        nn_sources_out = self.nn_sources(nn_inputs)
        nn_edge_out = self.nn_edge(nn_inputs)
        nn_edge_modes_out, nn_access_out = jnp.split(nn_edge_out, [2 * N_BLENDED_EDGE_OUTPUTS])
        share_h_mode = h_mode_share(inputs, inputs.power_additional_MW + power_ohm_MW, nn_access_out)

        transport_names = TRANSPORT_COEFFICIENT_NAMES[self.transport_model]
        transport_biases = _output_biases(transport_names, TRANSPORT_OUTPUT_BIASES)
        transport_biases_l_mode = _output_biases(transport_names, TRANSPORT_L_MODE_BIASES)
        source_biases = _output_biases(SOURCE_SHAPE_COEFFICIENT_NAMES, SOURCE_OUTPUT_BIASES)
        transport_blended = _blended_modes(nn_transport_out, share_h_mode)
        transport_raw = transport_blended + transport_biases + (1.0 - share_h_mode) * transport_biases_l_mode
        sources_raw = _blended_modes(nn_sources_out, share_h_mode) + source_biases
        edge_raw = _blended_modes(nn_edge_modes_out, share_h_mode)
        te_approx_keV = inputs.te_approx_from_energy_mhd(energy_mhd_MJ)
        coeffs = {
            "h_mode_share": share_h_mode,
            **self.transport_coefficients(transport_raw, inputs.minor_radius),
            **self.source_coefficients(sources_raw, inputs),
            **self.edge_coefficients(edge_raw, share_h_mode, inputs, te_approx_keV),
            **geometry_shape_coefficients(self.geometry_builder, inputs, energy_mhd_MJ),
        }
        if state is None:
            return coeffs
        return self._scaled_to_state(coeffs, state, inputs, energy_mhd_MJ)

    def _scaled_to_state(self, coeffs: dict, state: TransportPredictorSciMLTorax.State, inputs: Inputs, energy_mhd_MJ: ArrayLike) -> dict:
        """Scale the transport to the confinement law, and add the density control to the fueling

        The conducted power the law asks for is W / (H98 tau_98), with H98 between L_MODE_H98 and 1 by the H-mode share
        and tau_98 at the absorbed heating power.
        """
        power_absorbed_MW = inputs.power_additional_MW * coeffs["absorption_fraction"] + state.power_ohm_MW
        confinement_time_s = iter98_confinement_time_s(inputs, power_absorbed_MW)
        h98 = L_MODE_H98 ** (1.0 - coeffs["h_mode_share"])
        power_conducted_MW = energy_mhd_MJ / (h98 * confinement_time_s)
        power_bohm_MW, power_gyrobohm_MW = unit_conducted_powers_MW(state.sim_state)
        chi_bohm_multiplier = coeffs["chi_bohm_multiplier"] * power_conducted_MW / power_bohm_MW
        chi_gyrobohm_multiplier = coeffs["chi_gyrobohm_multiplier"] * power_conducted_MW / power_gyrobohm_MW
        rho = jnp.array(self.rhogrid)
        ne, _ = interp_core_profiles(state.sim_state.core_profiles, self._face_centers, rho)
        density_control_source = density_control_source_1e21_per_s(inputs, ne, rho)
        return coeffs | {
            "chi_bohm_multiplier": jnp.clip(chi_bohm_multiplier, *CHI_MULTIPLIER_BOUNDS),
            "chi_gyrobohm_multiplier": jnp.clip(chi_gyrobohm_multiplier, *CHI_MULTIPLIER_BOUNDS),
            "S_total": coeffs["S_total"] + density_control_source,
        }

    def coefficient_mapping(self, inputs: Inputs, coeffs: dict) -> dict:
        t_top_update = torax_experimental.TimeVaryingScalarUpdate(value=coeffs["T_e_top"])
        # TORAX leaves a channel free where its internal boundary value is 0
        n_e_top_update = torax_experimental.TimeVaryingScalarUpdate(value=jnp.zeros(1))
        return super().coefficient_mapping(inputs, coeffs) | {
            "pedestal.structure_model.T_e_top": t_top_update,
            "pedestal.structure_model.T_i_top": t_top_update,
            "pedestal.structure_model.n_e_top": n_e_top_update,
        }
