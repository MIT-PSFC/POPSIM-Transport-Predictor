import math
from typing import ClassVar

import chex
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike
from popsim.ml.rtd_mlp import RtdMLP
from popsim.simulate import StepperType
from torax import PostProcessedOutputs
from torax import experimental as torax_experimental
from transport_validation_datasets.machine.generic import UNIFORM_TIMEBASE_DT

from transport_study.modules.model_types import NN_INIT_DEFAULTS, zeroed_linear
from transport_study.modules.normalization import (
    MAX_FEATURE_COUNT,
    InputNormalizer,
    network_input_count,
)
from transport_study.modules.profile_predictor.module import static_rhogrid
from transport_study.modules.torax_common import (
    N_EDGE_OUTPUTS,
    TORAX_MODEL_LABELS,
    TORAX_TRANSPORT_MODELS,
    TRANSPORT_COEFFICIENT_NAMES,
    advance_clamped_step,
    bound_edge_coefficients,
    bound_source_coefficients,
    bound_transport_coefficients,
    build_geometry,
    check_torax_choices,
    current_formula_psi,
    geometry_shape_coefficients,
    interp_core_profiles,
    make_step_fn_and_grid,
    make_torax_networks,
    sample_runtime_params_provider,
    shared_provider_mapping,
    torax_networks_parameter_count,
)
from transport_study.modules.transport_predictor.module import (
    Inputs,
    Output,
    TransportPredictor,
    TransportPredictorEnv,
    energy_mhd_from_profiles,
)
from transport_study.modules.transport_predictor.train_configs import (
    make_transport_torax_config,
)

# Floors applied to profiles used to seed a TORAX state.
# zero-value cells NaN the TORAX solve regardless of the predicted coefficients
TE_SEED_FLOOR_KEV = 0.05
NE_SEED_FLOOR_20 = 0.02


# Coefficients predicted by the transport predictor sources network, in the
# order of the network outputs. Unlike ProfilePredictorSciMLTorax there is no
# P_aux_total entry: the auxiliary heating magnitude is a prescribed input here,
# the NN only predicts the deposition shape, the particle fueling,
# the absorbed fraction of the injected power, and the exponent of the prescribed current profile.
SOURCE_SHAPE_COEFFICIENT_NAMES = (
    "S_total",
    "gaussian_location",
    "gaussian_width",
    "electron_heat_fraction",
    "absorption_fraction",
    "current_profile_nu",
)

# Bias on the absorption network output, softplus(2.95) = 3:
# a zero output starts the optical depth at 3 per 1e20 m^-2 of line-integrated density
ABSORPTION_DEPTH_BIAS = 2.95

# Exponent nu of the prescribed current profile j_0 (1 - rho_norm^2)^nu that a zero network output gives,
# and the half-width of its range in ln(nu): nu in (1, 4)
# Below 1 the current sits at the edge and heats it, above 4 q on axis falls well under 1
# A larger nu peaks the current and lowers q on axis:
# on a C-Mod-like circular geometry q on axis is q at the LCFS over 3.0 at nu 1 and over 4.7 at nu 2
CURRENT_PROFILE_NU_REFERENCE = 2.0
CURRENT_PROFILE_NU_LOG_RANGE = math.log(2.0)


class TransportPredictorSciMLTorax(TransportPredictor):
    """TORAX transport predictor carrying the TORAX simulation state between steps.

    Serves the constant and qlknn transport models.
    TransportPredictorSciMLToraxGyroBohm extends it with the scaling laws of the gyrobohm one.

    Not a ProfilePredictorSciMLTorax subclass, the two only share the free functions of torax_common:
    that module is a relaxation estimator which has to infer the auxiliary heating magnitude with a NN,
    while here P_aux is an input fed straight to the generic_heat source,
    and the sources network only predicts the deposition shape, the particle fueling,
    the density-dependent absorbed fraction of the injected power, and the exponent of the prescribed current profile.
    Every beta-derived feature comes from the stored energy implied by the profile state, there is no input stored energy.

    The State holds the TORAX SimState, so T_i and every other TORAX internal persist over a rollout:
    the ion channel evolves, and no TORAX state is rebuilt between steps.
    The current is not evolved:
    psi of every step comes from the current-profile formula of TORAX at the measured Ip, the geometry of the step,
    and the exponent the sources network predicts for the step (build_provider), so q follows the measured Ip and never relaxes.
    A segment starts from seed_state: the measured ne / te, T_i equal to T_e, and that formula psi.
    One __call__ reports the state at the current time and advances it by exactly one solver step of sim_dt
    under the runtime params and the geometry of the current inputs,
    so the time step calculator of the torax config must hold dt == sim_dt and never cut a step.
    The module returns its next state, which is a TORAX pytree no state partition can split, so it runs under the DISCRETE stepper.
    rhogrid must span [0, 1] inclusive, it doubles as the initial-condition grid.
    """

    PARADIGM: ClassVar[str] = "sciml"
    MODEL_TYPES: ClassVar[dict[str, str]] = {
        model_type: TORAX_MODEL_LABELS[model_type] for model_type in ("sciml-torax-constant", "sciml-torax-qlknn")
    }
    WIDTH_HYPERPARAMETERS: ClassVar[dict[str, int]] = {"nn_width": 1}
    # No hidden layer is narrower than the inputs of the network
    WIDTH_FLOORS: ClassVar[dict[str, int]] = {"nn_width": MAX_FEATURE_COUNT["transport"]}
    # TORAX transport model of each model type
    TRANSPORT_MODELS: ClassVar[dict[str, str]] = TORAX_TRANSPORT_MODELS
    STEPPER_TYPE: ClassVar[StepperType] = StepperType.DISCRETE
    BUILDS_GEOMETRY: ClassVar[bool] = True
    # Whether the last layer of every network starts at zero, so an untrained model runs on the biases of its coefficients alone
    ZERO_LAST_LAYERS: ClassVar[bool] = False
    # The stored energy and the ohmic power TORAX infers from its state (inferred_outputs)
    MULTIOBJECTIVE_SIGNALS: ClassVar[tuple[str, ...]] = ("energy_mhd_MJ", "power_ohm_MW")

    rhogrid: tuple = eqx.field(static=True)
    # TORAX transport model the transport network parameterizes, a TRANSPORT_COEFFICIENT_NAMES key
    transport_model: str = eqx.field(static=True)
    # Per-sample geometry builder, one of VALID_GEOMETRY_BUILDERS
    geometry_builder: str = eqx.field(static=True)
    # Radial exponent p in delta(r) = delta_edge * (r / a)**p, only used by the miller builder
    delta_exponent: float = eqx.field(static=True)

    nn_transport: RtdMLP
    nn_sources: RtdMLP
    nn_edge: RtdMLP
    # Network inputs at the stored energy of the state, its statistics are frozen and only its device embedding trains
    normalizer: InputNormalizer

    step_fn: torax_experimental.SimulationStepFn = eqx.field(static=True)

    # Static mesh info for the JAX-differentiable geometry construction, see make_step_fn_and_grid
    _face_centers: tuple = eqx.field(static=True)
    _rho_hires_norm: tuple = eqx.field(static=True)
    # Outer simulation time step [s], the fixed dt of the torax config
    sim_dt: float = eqx.field(static=True)

    @chex.dataclass
    class State:
        # TORAX state at the current time
        sim_state: torax_experimental.SimState
        # Post-processed outputs of the segment start, handed to every step unchanged (see __call__)
        post_processed_initial: PostProcessedOutputs
        # Stored thermal energy [MJ] and ohmic power [MW] TORAX computes for sim_state (inferred_outputs)
        energy_thermal_MJ: Array
        power_ohm_MW: Array
        # Factor on the TORAX conductivity that power_ohm_MW was computed with, 1 in a model without an ohmic law
        conductivity_multiplier: Array

    @classmethod
    def model_init_defaults(cls, model_type: str) -> dict:
        return {
            **NN_INIT_DEFAULTS,
            "torax_config": make_transport_torax_config(cls.TRANSPORT_MODELS[model_type]),
            "delta_exponent": 1.0,
            # One TORAX solver step per dataset timestep
            "sim_dt": UNIFORM_TIMEBASE_DT,
        }

    @classmethod
    def trainable_parameter_count(cls, model_type: str, model_init_config: dict) -> int:
        n_features = network_input_count("transport", model_init_config["data_normalization"])
        output_sizes = cls.network_output_sizes(model_type)
        return torax_networks_parameter_count(n_features, output_sizes, model_init_config["nn_width"], model_init_config["nn_depth"])

    @classmethod
    def network_output_sizes(cls, model_type: str) -> tuple[int, int, int]:
        """Return the output counts of the transport, sources, and edge networks"""
        transport_model = cls.TRANSPORT_MODELS[model_type]
        return len(TRANSPORT_COEFFICIENT_NAMES[transport_model]), len(SOURCE_SHAPE_COEFFICIENT_NAMES), N_EDGE_OUTPUTS

    @classmethod
    def init(
        cls,
        model_type: str,
        model_init_config: dict,
        rhogrid: ArrayLike,
        normalizer: InputNormalizer | None,
        submodules: tuple | None,
    ) -> "TransportPredictorSciMLTorax":
        transport_model = cls.TRANSPORT_MODELS[model_type]
        geometry_builder = model_init_config["geometry_builder"]
        sim_dt = float(model_init_config["sim_dt"])
        check_torax_choices(transport_model, geometry_builder)
        prng_key = jax.random.PRNGKey(model_init_config["prng_seed"])
        networks = make_torax_networks(
            normalizer.n_features,
            cls.network_output_sizes(model_type),
            model_init_config["nn_width"],
            model_init_config["nn_depth"],
            prng_key,
        )
        if cls.ZERO_LAST_LAYERS:
            last_layers = [network.layers[-1] for network in networks]
            last_layers_zeroed = [zeroed_linear(layer) for layer in last_layers]
            networks = eqx.tree_at(lambda nets: [network.layers[-1] for network in nets], networks, last_layers_zeroed)
        nn_transport, nn_sources, nn_edge = networks
        step_fn, face_centers, rho_hires_norm = make_step_fn_and_grid(model_init_config["torax_config"], transport_model)

        # One solver step of sim_dt per __call__:
        # the fixed dt must equal it, and no step may be cut by backtracking or at t_final
        provider = step_fn.runtime_params_provider
        time_steps = provider.time_step_calculator
        if time_steps.allow_backtracking:
            raise ValueError("One __call__ is one solver step, time_step_calculator.allow_backtracking must be False")
        dt = float(time_steps.dt.get_value(0.0))
        if abs(dt - sim_dt) > 1e-9:
            raise ValueError(f"The torax config steps by dt = {dt} s, but the outer simulation dt is {sim_dt} s")
        if time_steps.exact_t_final:
            raise ValueError("One __call__ is one solver step of sim_dt, time_step_calculator.exact_t_final must be False")
        # The step function of TORAX returns a sawtooth crash in place of a solver step
        if provider.mhd.sawtooth is not None:
            raise ValueError("One __call__ is one solver step, the torax config must hold no sawtooth model")
        # build_provider prescribes psi every step, which TORAX reads only from profile_conditions with the current not evolved
        if provider.numerics.evolve_current or provider.profile_conditions.psi is None:
            raise ValueError(
                "TransportPredictorSciMLTorax prescribes psi: numerics.evolve_current False and psi_source 'profile_conditions'"
            )
        return cls(
            model_type=model_type,
            # A tuple: arrays in static fields break pytree metadata equality when two module instances coexist
            rhogrid=static_rhogrid(rhogrid),
            transport_model=transport_model,
            geometry_builder=geometry_builder,
            delta_exponent=float(model_init_config["delta_exponent"]),
            nn_transport=nn_transport,
            nn_sources=nn_sources,
            nn_edge=nn_edge,
            normalizer=normalizer,
            step_fn=step_fn,
            _face_centers=face_centers,
            _rho_hires_norm=rho_hires_norm,
            sim_dt=sim_dt,
        )

    def initial_state(self, observations: dict[str, ArrayLike]) -> "TransportPredictorSciMLTorax.State":
        # asarray: eager callers hand numpy-backed xr data, and seed_state indexes the profiles with jax-only ops (.at)
        ne0 = jnp.asarray(observations["n_e_1e20"].data)
        te0 = jnp.asarray(observations["t_e_keV"].data)
        inputs_initial = TransportPredictorEnv.create_inputs(observations)
        return self.seed_state(inputs_initial, ne0, te0)

    def trainable_leaves(self, transfer: bool, freeze_submodules: list[str]) -> list | dict:
        networks = {"nn_transport": self.nn_transport, "nn_sources": self.nn_sources, "nn_edge": self.nn_edge}
        if transfer:
            last_layer_leaves = []
            for network in networks.values():
                last_layer_leaves += [network.layers[-1].weight, network.layers[-1].bias]
            return last_layer_leaves
        trainable = {name: eqx.filter(network, eqx.is_inexact_array) for name, network in networks.items()}
        trainable["normalizer"] = self.normalizer.trainable_leaves()
        return trainable

    def transport_coefficients(self, nn_transport_out: jax.Array, minor_radius: ArrayLike) -> dict:
        """Bound the raw transport-network outputs to physical ranges, see bound_transport_coefficients."""
        return bound_transport_coefficients(self.transport_model, nn_transport_out, minor_radius)

    def nn_coefficients(self, inputs: Inputs, energy_mhd_MJ: ArrayLike, state: "TransportPredictorSciMLTorax.State | None" = None) -> dict:
        """Transport, source and edge coefficients from the networks, bounded so the TORAX solver stays stable.

        The edge BCs are bound_edge_coefficients,
        the edge temperature scale from the state-implied stored energy instead of a measured one.
        state: State the solver step starts from, None for the seed of a segment.
        Only TransportPredictorSciMLToraxGyroBohm reads it, for the transport and the fueling
        """
        nn_inputs = self.normalizer(inputs, energy_mhd_MJ)
        nn_transport_out = self.nn_transport(nn_inputs)
        nn_sources_out = self.nn_sources(nn_inputs)
        nn_edge_out = self.nn_edge(nn_inputs)
        te_approx_keV = inputs.te_approx_from_energy_mhd(energy_mhd_MJ)
        return {
            **self.transport_coefficients(nn_transport_out, inputs.minor_radius),
            **self.source_coefficients(nn_sources_out, inputs),
            **bound_edge_coefficients(nn_edge_out, inputs.n_e_line_average_1e20, te_approx_keV),
            **geometry_shape_coefficients(self.geometry_builder, inputs, energy_mhd_MJ),
        }

    @staticmethod
    def source_coefficients(nn_sources_out: jax.Array, inputs: Inputs) -> dict:
        """Bound the raw sources-network outputs to physical ranges, the shared ones with bound_source_coefficients

        The heating MAGNITUDE is not here, it is the measured power_additional_MW input (coefficient_mapping).
        The network only predicts its absorbed fraction, 1 - exp(-softplus x n_e_line_average_1e20 x a):
        a dimensionless optical depth per 1e20 m^-2 of line-integrated density n_e a,
        linear in it when optically thin and saturating smoothly toward 1.
        ABSORPTION_DEPTH_BIAS starts the depth at 3 per 1e20 m^-2.
        current_profile_nu, the exponent of the prescribed current profile (build_provider),
        is CURRENT_PROFILE_NU_REFERENCE exp(CURRENT_PROFILE_NU_LOG_RANGE tanh(output)).
        """
        absorption_idx = SOURCE_SHAPE_COEFFICIENT_NAMES.index("absorption_fraction")
        absorption_opacity = jax.nn.softplus(nn_sources_out[absorption_idx : absorption_idx + 1] + ABSORPTION_DEPTH_BIAS)
        nu_idx = SOURCE_SHAPE_COEFFICIENT_NAMES.index("current_profile_nu")
        nu_log_offset = CURRENT_PROFILE_NU_LOG_RANGE * jnp.tanh(nn_sources_out[nu_idx : nu_idx + 1])
        current_profile_nu = CURRENT_PROFILE_NU_REFERENCE * jnp.exp(nu_log_offset)
        line_density_1e20_m2 = inputs.n_e_line_average_1e20 * inputs.minor_radius
        return {
            **bound_source_coefficients(SOURCE_SHAPE_COEFFICIENT_NAMES, nn_sources_out, inputs.n_e_line_average_1e20, inputs.volume_m3),
            "absorption_fraction": 1.0 - jnp.exp(-absorption_opacity * line_density_1e20_m2),
            "current_profile_nu": current_profile_nu,
        }

    def coefficient_mapping(self, inputs: Inputs, coeffs: dict) -> dict:
        """Runtime-params overrides of the predicted coefficients, the measured Ip, and the measured auxiliary heating"""
        return shared_provider_mapping(inputs.ip_MA, self.transport_model, coeffs) | {
            # Measured auxiliary heating, the NN-predicted absorption_fraction scales it into absorbed power inside TORAX
            "sources.generic_heat.P_total": torax_experimental.TimeVaryingScalarUpdate(
                value=jnp.atleast_1d(inputs.power_additional_MW * 1e6)
            ),
            "sources.generic_heat.absorption_fraction": torax_experimental.TimeVaryingScalarUpdate(value=coeffs["absorption_fraction"]),
        }

    def build_provider(
        self,
        inputs: Inputs,
        coeffs: dict,
        ne_ic: Array | None = None,
        te_ic: Array | None = None,
    ) -> torax_experimental.RuntimeParamsProvider:
        """Runtime params provider of the current inputs, holding the per-sample geometry and the psi prescribed on it.

        psi is the current-profile formula at the measured Ip with the exponent coeffs["current_profile_nu"].
        ne_ic / te_ic on rhogrid set the initial profile conditions of a seed, T_i equal to T_e.
        """
        geo = build_geometry(self.geometry_builder, inputs, coeffs, self._face_centers, self._rho_hires_norm, self.delta_exponent)
        current_profile_nu = jnp.squeeze(coeffs["current_profile_nu"])
        psi = current_formula_psi(geo, inputs.ip_MA * 1e6, current_profile_nu)
        psi_update = torax_experimental.TimeVaryingArrayUpdate(value=psi[jnp.newaxis, :], rho_norm=geo.rho_norm)
        mapping = self.coefficient_mapping(inputs, coeffs) | {"profile_conditions.psi": psi_update}
        if ne_ic is not None and te_ic is not None:
            rho_ic = jnp.array(self.rhogrid)
            t_ic_update = torax_experimental.TimeVaryingArrayUpdate(value=te_ic[jnp.newaxis, :], rho_norm=rho_ic)
            # The ion temperature is assumed equal to the electron one
            mapping["profile_conditions.T_e"] = t_ic_update
            mapping["profile_conditions.T_i"] = t_ic_update
            mapping["profile_conditions.n_e"] = torax_experimental.TimeVaryingArrayUpdate(
                value=1e20 * ne_ic[jnp.newaxis, :], rho_norm=rho_ic
            )
        return sample_runtime_params_provider(self.step_fn, mapping, geo)

    @staticmethod
    def inferred_outputs(post_processed: PostProcessedOutputs) -> dict:
        """Stored thermal energy [MJ] and ohmic power [MW] TORAX computes for a state, keyed by their State fields.

        The thermal stored energy counts ions and impurities at T_i, no fast ions.
        A multiobjective case anchors it to the measured energy_mhd, which counts the fast ions too,
        so on beam-heated shots the anchor pulls the thermal energy up by the fast-ion share, a known bias.
        The ohmic power is the flux-surface-averaged sigma <E.B>^2 / <B^2> at the Sauter conductivity of the state.
        """
        return {
            "energy_thermal_MJ": post_processed.W_thermal_total / 1e6,
            "power_ohm_MW": post_processed.P_ohmic_e / 1e6,
        }

    def seed_state(self, inputs: Inputs, ne: Array, te: Array) -> "TransportPredictorSciMLTorax.State":
        """Build the state of a segment start from ne / te profiles on rhogrid.

        The profiles are floored first, measured ones can hold exact-zero te points (see TE_SEED_FLOOR_KEV),
        and their edge points are pinned to the NN Dirichlet BCs, a discontinuity at the LCFS can NaN the solver.
        T_i starts equal to T_e, psi is the one build_provider prescribes.
        """
        rho = jnp.array(self.rhogrid)
        ne_floored = jnp.maximum(ne, NE_SEED_FLOOR_20)
        te_floored = jnp.maximum(te, TE_SEED_FLOOR_KEV)
        energy_mhd_MJ = energy_mhd_from_profiles(ne_floored, te_floored, rho, inputs.volume_m3)
        coeffs = self.nn_coefficients(inputs, energy_mhd_MJ)
        te_ic = te_floored.at[-1].set(jnp.squeeze(coeffs["T_e_right_bc"]))
        ne_ic = ne_floored.at[-1].set(jnp.squeeze(coeffs["n_e_right_bc"]))
        provider = self.build_provider(inputs, coeffs, ne_ic=ne_ic, te_ic=te_ic)
        sim_state, post_processed = torax_experimental.get_initial_state_and_post_processed_outputs(
            step_fn=self.step_fn,
            runtime_params_overrides=provider,
        )
        inferred = self.inferred_outputs(post_processed)
        return TransportPredictorSciMLTorax.State(
            sim_state=sim_state,
            post_processed_initial=post_processed,
            energy_thermal_MJ=inferred["energy_thermal_MJ"],
            power_ohm_MW=inferred["power_ohm_MW"],
            conductivity_multiplier=jnp.ones_like(inferred["power_ohm_MW"]),
        )

    def __call__(self, state: "TransportPredictorSciMLTorax.State", inputs: Inputs) -> tuple:
        rho = jnp.array(self.rhogrid)
        # Profiles at the current time on rhogrid, edge values included
        ne_now, te_now = interp_core_profiles(state.sim_state.core_profiles, self._face_centers, rho)
        energy_mhd_MJ = energy_mhd_from_profiles(ne_now, te_now, rho, inputs.volume_m3)
        coeffs = self.nn_coefficients(inputs, energy_mhd_MJ, state)
        provider = self.build_provider(inputs, coeffs)

        # Every step is handed the post-processed outputs of the segment start, never those of the step before.
        # TORAX reads the previous outputs only for dW/dt and the cumulative energies, which no prediction reads,
        # and carried through a rollout their cumulative sums make the XLA GPU compiler reject the loop with a fusion cycle.
        # The stored energy and the ohmic power of a step depend on its state alone, which is all inferred_outputs reads
        sim_state_next, post_processed_next = advance_clamped_step(self.step_fn, state.sim_state, state.post_processed_initial, provider)

        ne_now, te_now, debug_info = self.positive_profiles(ne_now, te_now)
        debug_info.update(energy_mhd_MJ_state=energy_mhd_MJ)
        output = Output(
            ne=ne_now,
            te=te_now,
            rho=rho,
            energy_mhd_MJ_pred=state.energy_thermal_MJ,
            power_ohm_MW_pred=state.power_ohm_MW,
            debug_info=debug_info,
        )
        inferred_next = self.inferred_outputs(post_processed_next)
        state_next = TransportPredictorSciMLTorax.State(
            sim_state=sim_state_next,
            post_processed_initial=state.post_processed_initial,
            energy_thermal_MJ=inferred_next["energy_thermal_MJ"],
            power_ohm_MW=inferred_next["power_ohm_MW"],
            conductivity_multiplier=coeffs.get("conductivity_multiplier", state.conductivity_multiplier),
        )
        return state_next, output
