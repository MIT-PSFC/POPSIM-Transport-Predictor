"""Bohm-gyroBohm TORAX transport predictor whose networks correct scaling laws


TODO(ZanderKeith): Remove this, just trying something.
This architecture is pushing the bounds of what I would consider a 'fair' comparison

Every network output starts at zero, no change of the laws:
- the absorbed and the ohmic power, the H-mode share, 0 to 1, and the confinement time at them (gyrobohm_heat_laws)
- the transport level that makes a steady plasma hold the stored energy of the confinement time
- a pedestal temperature that moves with the H-mode share
- the density profile, whose constants are fitted to the training profiles of a case (gyrobohm_density_laws)
- a fueling control that holds the prescribed line-averaged density

Every network gives one set of outputs for H-mode and one change of it in L-mode, blended with the H-mode share.
The design relies on inputs with a stat stage and on a strong weight decay, which pulls the networks back to the laws.

Only the gradients and the LCFS density of the density laws (LAW_NAMES) are fitted to the training data of a case.
The confinement time and the L-H threshold are published laws, fitted to shots of many tokamaks, DIII-D among them.
The other constants of the heating, the H-mode share, the pedestal, and the density laws are set by hand,
most of them from measurements that include DIII-D shots.
So a case with few target shots still holds knowledge of the target from outside its training data.
"""

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import xarray as xr
from jaxtyping import Array, ArrayLike
from torax import experimental as torax_experimental

from transport_study.modules.torax_common import (
    TE_SCALE_BOUNDS_KEV,
    TORAX_MODEL_LABELS,
    build_geometry,
    geometry_shape_coefficients,
    interp_core_profiles,
)
from transport_study.modules.transport_predictor import (
    gyrobohm_density_laws,
    gyrobohm_heat_laws,
)
from transport_study.modules.transport_predictor.module import Inputs
from transport_study.modules.transport_predictor.sciml_torax import (
    SOURCE_SHAPE_COEFFICIENT_NAMES,
    TransportPredictorSciMLTorax,
)

# Half-width of the range of the transport level and of the gyroBohm to Bohm power ratio, in their logs
LOG_TRANSPORT_RANGE = 2.0
# Range of the multipliers handed to the Bohm and gyroBohm terms of TORAX
CHI_MULTIPLIER_BOUNDS = (1e-3, 1e3)

# Pedestal top temperature over the clipped te_approx in H-mode and in L-mode, and the half-width of the range around it in its log.
# te_approx is twice T = W / (3 n V).
# The measured T_e at rho 0.9 is 0.48 to 0.51 T with a pedestal on C-Mod, DIII-D, and TCV, and 0.14 to 0.32 T without one
PEDESTAL_FRACTION_H_MODE = 0.27
PEDESTAL_FRACTION_L_MODE = 0.12
LOG_PEDESTAL_RANGE = 1.5
# LCFS temperature over the clipped te_approx, and the half-width of the range around it in its log
EDGE_FRACTION = 0.05
LOG_EDGE_RANGE = 2.0
# Floors [keV] of the pedestal top and of the LCFS temperature
PEDESTAL_FLOOR_KEV = 0.005
EDGE_FLOOR_KEV = 0.01

# Time constant [s] of the fueling that holds the line-averaged density
DENSITY_CONTROL_TIME_S = 0.005
# Largest removal of particles, in inventories per second
MAX_REMOVAL_PER_S = 10.0
# The removal fades out while the density at EDGE_DENSITY_RHO falls over this range of the line average.
# Removal acts at the edge, and would empty it and end the solve in NaN
EDGE_DENSITY_RHO = 0.95
REMOVAL_FADE_RANGE = (0.1, 0.4)

# Outputs of the transport network, the edge network, and the sources network in either mode.
# The transport network gives the level of the conducted power, the log ratio of its gyroBohm to its Bohm part,
# and three changes of the density laws.
# The sources network gives no fueling, the density control alone fuels the plasma
TRANSPORT_OUTPUT_NAMES = ("level", "gyrobohm_to_bohm", "diffusivity", "gradient_core", "gradient_outer")
EDGE_OUTPUT_NAMES = ("edge_density", "T_e_right_bc", "T_e_top")
SOURCE_OUTPUT_NAMES = tuple(name for name in SOURCE_SHAPE_COEFFICIENT_NAMES if name != "S_total")
# Outputs of the edge network for the H-mode share itself, which come after the blended ones
N_ACCESS_OUTPUTS = 2

# Raw network outputs in place of a zero output, the starting plasma of an untrained model:
# two thirds of the turbulent power conducted by the Bohm term, and heating in the core
TRANSPORT_OUTPUT_BIASES = {"gyrobohm_to_bohm": -0.4}
SOURCE_OUTPUT_BIASES = {"gaussian_location": -1.5, "gaussian_width": 0.5}


def density_control_source_1e21_per_s(inputs: Inputs, ne: Array, rho: Array) -> Array:
    """Return the particle source [1e21 / s], negative for a removal, that pulls the density ne on rho to the prescribed line average"""
    ne_mean_prescribed = gyrobohm_density_laws.MEAN_TO_LINE_AVERAGE * inputs.n_e_line_average_1e20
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


def _named_outputs(nn_out: Array, names: tuple[str, ...], share_h_mode: ArrayLike, biases: dict[str, float]) -> dict[str, Array]:
    """Return the outputs of a network by name: the H-mode half, plus the L-mode share of the other half, plus the bias of the output"""
    outputs_h_mode, change_l_mode = jnp.split(nn_out, 2)
    outputs = outputs_h_mode + (1.0 - share_h_mode) * change_l_mode
    return {name: output + biases.get(name, 0.0) for name, output in zip(names, outputs, strict=True)}


class TransportPredictorSciMLToraxGyroBohm(TransportPredictorSciMLTorax):
    """TORAX transport predictor on the Bohm-gyroBohm model, scaled to confinement and L-H transition laws

    The networks read the same inputs as in the base class and correct the laws of this module (see its docstring).
    The transport config holds the TORAX pedestal model, which build_provider hands the predicted temperature of the pedestal top,
    and a prescribed particle transport, which it hands the profiles of the density laws.
    """

    MODEL_TYPES: ClassVar[dict[str, str]] = {"sciml-torax-gyrobohm": TORAX_MODEL_LABELS["sciml-torax-gyrobohm"]}
    ZERO_LAST_LAYERS: ClassVar[bool] = True
    # A strong decay pulls the networks back to the laws.
    # The sweep scores held-out shots of the source devices, which do not tell how far a model extrapolates,
    # so it does not vary the decay.
    # A step of AdamW shrinks a weight by lr0 x weight_decay, which has to stay below 2 at the largest lr0 of the sweep
    OPTIMIZER_DEFAULTS: ClassVar[dict] = {"weight_decay": 30.0}

    # Constants of the density laws, fitted_to sets them and no training step changes them.
    # A checkpoint holds them, so a transfer case keeps those of its pretrain twin
    density_laws: Array = eqx.field(default_factory=lambda: jnp.array(gyrobohm_density_laws.LAWS_PRIOR))

    @classmethod
    def network_output_sizes(cls, model_type: str) -> tuple[int, int, int]:
        return 2 * len(TRANSPORT_OUTPUT_NAMES), 2 * len(SOURCE_OUTPUT_NAMES), 2 * len(EDGE_OUTPUT_NAMES) + N_ACCESS_OUTPUTS

    def fitted_to(self, ds_train: xr.Dataset, model_init_config: dict) -> "TransportPredictorSciMLToraxGyroBohm":
        device_shares = model_init_config.get("stat_device_shares")
        density_laws = gyrobohm_density_laws.fit_density_laws(self.density_laws, ds_train, device_shares, model_init_config["prng_seed"])
        return eqx.tree_at(lambda module: module.density_laws, self, density_laws)

    @staticmethod
    def edge_coefficients(edge_out: dict[str, Array], share_h_mode: ArrayLike, te_approx_keV: ArrayLike) -> dict:
        """Bound the raw outputs of the edge network for the LCFS and the pedestal temperatures

        Both temperatures are log-uniform around a fraction of the clipped te_approx,
        that of the pedestal top between its L-mode and its H-mode fraction by share_h_mode.
        """
        te_scale_keV = jnp.clip(te_approx_keV, *TE_SCALE_BOUNDS_KEV)
        log_edge_factor = LOG_EDGE_RANGE * jnp.tanh(edge_out["T_e_right_bc"])
        log_pedestal_factor = LOG_PEDESTAL_RANGE * jnp.tanh(edge_out["T_e_top"])
        edge_factor = jnp.exp(log_edge_factor)
        pedestal_factor = jnp.exp(log_pedestal_factor)
        pedestal_fraction = PEDESTAL_FRACTION_L_MODE * (PEDESTAL_FRACTION_H_MODE / PEDESTAL_FRACTION_L_MODE) ** share_h_mode
        return {
            "T_e_right_bc": jnp.atleast_1d(EDGE_FLOOR_KEV + te_scale_keV * EDGE_FRACTION * edge_factor),
            "T_e_top": jnp.atleast_1d(PEDESTAL_FLOOR_KEV + te_scale_keV * pedestal_fraction * pedestal_factor),
        }

    def nn_coefficients(self, inputs: Inputs, energy_mhd_MJ: ArrayLike, state: TransportPredictorSciMLTorax.State | None = None) -> dict:
        """Transport, source, and edge coefficients from the laws and their network corrections

        state: State the solver step starts from, None for the seed of a segment.
        With a state the transport is scaled to the confinement law and the fueling holds the density (_scaled_to_state).
        The transport and the fueling of the seed do not enter the state
        """
        nn_inputs = self.normalizer(inputs, energy_mhd_MJ)
        nn_transport_out = self.nn_transport(nn_inputs)
        nn_sources_out = self.nn_sources(nn_inputs)
        nn_edge_out = self.nn_edge(nn_inputs)
        nn_edge_modes_out, nn_access_out = jnp.split(nn_edge_out, [2 * len(EDGE_OUTPUT_NAMES)])
        power_ohm_MW = gyrobohm_heat_laws.ohmic_power_MW(inputs, energy_mhd_MJ)
        share_h_mode = gyrobohm_heat_laws.h_mode_share(inputs, inputs.power_additional_MW + power_ohm_MW, nn_access_out)
        transport_out = _named_outputs(nn_transport_out, TRANSPORT_OUTPUT_NAMES, share_h_mode, TRANSPORT_OUTPUT_BIASES)
        sources_out = _named_outputs(nn_sources_out, SOURCE_OUTPUT_NAMES, share_h_mode, SOURCE_OUTPUT_BIASES)
        edge_out = _named_outputs(nn_edge_modes_out, EDGE_OUTPUT_NAMES, share_h_mode, {})

        # A zero fueling stands in for the output the sources network does not have
        sources_raw = [sources_out.get(name, jnp.zeros(())) for name in SOURCE_SHAPE_COEFFICIENT_NAMES]
        source_coefficients = self.source_coefficients(jnp.stack(sources_raw), inputs)
        absorption_fraction = gyrobohm_heat_laws.absorption_fraction(sources_out["absorption_fraction"], inputs)
        power_absorbed_MW = inputs.power_additional_MW * absorption_fraction + power_ohm_MW
        confinement_time_s = gyrobohm_heat_laws.confinement_time_s(inputs, power_absorbed_MW, share_h_mode)
        # Conducted powers of the two turbulent terms over the one the confinement law asks for
        log_level = LOG_TRANSPORT_RANGE * jnp.tanh(transport_out["level"])
        log_gyrobohm_to_bohm = LOG_TRANSPORT_RANGE * jnp.tanh(transport_out["gyrobohm_to_bohm"])
        level = jnp.exp(log_level)
        gyrobohm_share = jax.nn.sigmoid(log_gyrobohm_to_bohm)
        nn_density_changes = {name: transport_out[name] for name in ("diffusivity", "gradient_core", "gradient_outer")}
        nn_density_changes["edge_density"] = edge_out["edge_density"]
        shape_coefficients = geometry_shape_coefficients(self.geometry_builder, inputs, energy_mhd_MJ)
        geometry = build_geometry(
            self.geometry_builder, inputs, shape_coefficients, self._face_centers, self._rho_hires_norm, self.delta_exponent
        )
        te_approx_keV = inputs.te_approx_from_energy_mhd(energy_mhd_MJ)
        coeffs = {
            "h_mode_share": share_h_mode,
            "power_ohm_MW": power_ohm_MW,
            "power_absorbed_MW": power_absorbed_MW,
            "confinement_time_s": confinement_time_s,
            "chi_bohm_multiplier": jnp.atleast_1d(level * (1.0 - gyrobohm_share)),
            "chi_gyrobohm_multiplier": jnp.atleast_1d(level * gyrobohm_share),
            **source_coefficients,
            "absorption_fraction": jnp.atleast_1d(absorption_fraction),
            "S_total": jnp.zeros(1),
            **self.edge_coefficients(edge_out, share_h_mode, te_approx_keV),
            **gyrobohm_density_laws.density_coefficients(
                self.density_laws, inputs, geometry, share_h_mode, confinement_time_s, nn_density_changes
            ),
            **shape_coefficients,
        }
        if state is None:
            return coeffs
        return coeffs | self._scaled_to_state(coeffs, state, inputs, energy_mhd_MJ)

    def _scaled_to_state(self, coeffs: dict, state: TransportPredictorSciMLTorax.State, inputs: Inputs, energy_mhd_MJ: ArrayLike) -> dict:
        """Return the coefficients that depend on the profiles of the state

        The multipliers at which the plasma conducts W / (tau P) times its heating,
        the conductivity that brings the ohmic power of TORAX to that of the law, and the fueling of the density control.
        """
        power_absorbed_MW = jnp.maximum(coeffs["power_absorbed_MW"], gyrobohm_heat_laws.MIN_HEATING_POWER_MW)
        loss_over_heating = energy_mhd_MJ / (coeffs["confinement_time_s"] * power_absorbed_MW)
        chi_bohm_multiplier, chi_gyrobohm_multiplier = gyrobohm_heat_laws.turbulent_multipliers(
            coeffs["chi_bohm_multiplier"], coeffs["chi_gyrobohm_multiplier"], state.sim_state, loss_over_heating
        )
        conductivity_multiplier = gyrobohm_heat_laws.conductivity_multiplier(
            state.conductivity_multiplier, state.power_ohm_MW, coeffs["power_ohm_MW"]
        )
        rho = jnp.array(self.rhogrid)
        ne, _ = interp_core_profiles(state.sim_state.core_profiles, self._face_centers, rho)
        density_control_source = density_control_source_1e21_per_s(inputs, ne, rho)
        return {
            "chi_bohm_multiplier": jnp.clip(chi_bohm_multiplier, *CHI_MULTIPLIER_BOUNDS),
            "chi_gyrobohm_multiplier": jnp.clip(chi_gyrobohm_multiplier, *CHI_MULTIPLIER_BOUNDS),
            "conductivity_multiplier": conductivity_multiplier,
            "S_total": jnp.atleast_1d(density_control_source),
        }

    def coefficient_mapping(self, inputs: Inputs, coeffs: dict) -> dict:
        t_top_update = torax_experimental.TimeVaryingScalarUpdate(value=coeffs["T_e_top"])
        # TORAX leaves a channel free where its internal boundary value is 0
        n_e_top_update = torax_experimental.TimeVaryingScalarUpdate(value=jnp.zeros(1))
        rho_face = jnp.array(self._face_centers)
        mapping = super().coefficient_mapping(inputs, coeffs) | gyrobohm_density_laws.density_provider_mapping(coeffs, rho_face)
        if "conductivity_multiplier" in coeffs:
            mapping["neoclassical.conductivity.conductivity_multiplier"] = coeffs["conductivity_multiplier"]
        return mapping | {
            "pedestal.structure_model.T_e_top": t_top_update,
            "pedestal.structure_model.T_i_top": t_top_update,
            "pedestal.structure_model.n_e_top": n_e_top_update,
        }
