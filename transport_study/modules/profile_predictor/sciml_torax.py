import copy
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from jaxtyping import ArrayLike
from popsim.ml import DataLoader
from popsim.ml.rtd_mlp import RtdMLP
from torax import experimental as torax_experimental
from torax._src.geometry import geometry as torax_geometry

from transport_study import RADIAL_DIM
from transport_study.modules.model_types import NN_INIT_DEFAULTS
from transport_study.modules.normalization import (
    MAX_FEATURE_COUNT,
    InputNormalizer,
    network_input_count,
)
from transport_study.modules.profile_predictor.module import (
    Inputs,
    Outputs,
    ProfilePredictor,
    profile_outputs,
    static_rhogrid,
)
from transport_study.modules.profile_predictor.train_configs import (
    PROFILE_PREDICTOR_TORAX_CONFIGS,
    relaxation_time_step_calculator,
)
from transport_study.modules.torax_common import (
    N_EDGE_OUTPUTS,
    TAU_REF_S,
    TORAX_MODEL_LABELS,
    TORAX_TRANSPORT_MODELS,
    TRANSPORT_COEFFICIENT_NAMES,
    advance_clamped_step,
    bound_edge_coefficients,
    bound_source_coefficients,
    bound_transport_coefficients,
    build_geometry,
    check_torax_choices,
    geometry_shape_coefficients,
    interp_core_profiles,
    make_step_fn_and_grid,
    make_torax_networks,
    sample_runtime_params_provider,
    shared_provider_mapping,
    torax_networks_parameter_count,
)

# Coefficients predicted by the sources network, in the order of the network outputs
SOURCE_COEFFICIENT_NAMES = (
    "S_total",
    "P_aux_total",
    "gaussian_location",
    "gaussian_width",
    "electron_heat_fraction",
)


class ProfilePredictorSciMLTorax(ProfilePredictor):
    """Steady-state profile estimate from a differentiable TORAX relaxation with NN-predicted coefficients."""

    PARADIGM: ClassVar[str] = "sciml"
    MODEL_TYPES: ClassVar[dict[str, str]] = TORAX_MODEL_LABELS
    WIDTH_HYPERPARAMETERS: ClassVar[dict[str, int]] = {"nn_width": 1}
    # No hidden layer is narrower than the inputs of the network
    WIDTH_FLOORS: ClassVar[dict[str, int]] = {"nn_width": MAX_FEATURE_COUNT["profile"]}
    # TORAX transport model of each model type
    TRANSPORT_MODELS: ClassVar[dict[str, str]] = TORAX_TRANSPORT_MODELS
    BUILDS_GEOMETRY: ClassVar[bool] = True

    # TORAX transport model the transport network parameterizes, a TRANSPORT_COEFFICIENT_NAMES key
    transport_model: str = eqx.field(static=True)
    # Per-sample geometry builder, one of VALID_GEOMETRY_BUILDERS
    geometry_builder: str = eqx.field(static=True)
    # Radial exponent p in delta(rho_norm) = delta_edge * rho_norm**p, only used by the miller builder
    delta_exponent: float = eqx.field(static=True)

    nn_transport: RtdMLP
    nn_sources: RtdMLP
    nn_edge: RtdMLP

    step_fn: torax_experimental.SimulationStepFn = eqx.field(static=True)

    # Static mesh info for the JAX-differentiable geometry construction, see make_step_fn_and_grid
    _face_centers: tuple = eqx.field(static=True)
    _rho_hires_norm: tuple = eqx.field(static=True)
    # Solver steps of one relaxation, the window of the time step calculator over its fixed dt
    n_solver_steps: int = eqx.field(static=True)

    @classmethod
    def model_init_defaults(cls, model_type: str) -> dict:
        transport_model = cls.TRANSPORT_MODELS[model_type]
        torax_defaults = PROFILE_PREDICTOR_TORAX_CONFIGS[transport_model]["model_init_config"]
        return {
            **NN_INIT_DEFAULTS,
            "torax_config": torax_defaults["torax_config"],
            "delta_exponent": torax_defaults["delta_exponent"],
            "n_solver_steps": torax_defaults["n_solver_steps"],
        }

    @classmethod
    def trainable_parameter_count(cls, model_type: str, model_init_config: dict) -> int:
        n_features = network_input_count("profile", model_init_config["data_normalization"])
        output_sizes = cls.network_output_sizes(model_type)
        return torax_networks_parameter_count(n_features, output_sizes, model_init_config["nn_width"], model_init_config["nn_depth"])

    @classmethod
    def network_output_sizes(cls, model_type: str) -> tuple[int, int, int]:
        """Return the output counts of the transport, sources, and edge networks"""
        transport_model = cls.TRANSPORT_MODELS[model_type]
        return len(TRANSPORT_COEFFICIENT_NAMES[transport_model]), len(SOURCE_COEFFICIENT_NAMES), N_EDGE_OUTPUTS

    @classmethod
    def init(
        cls, model_type: str, model_init_config: dict, rhogrid: ArrayLike, normalizer: InputNormalizer, fit_dl: DataLoader | None
    ) -> "ProfilePredictorSciMLTorax":
        """Build the model, its relaxation window n_solver_steps of the fixed RELAXATION_DT_S"""
        transport_model = cls.TRANSPORT_MODELS[model_type]
        geometry_builder = model_init_config["geometry_builder"]
        check_torax_choices(transport_model, geometry_builder)
        torax_config = copy.deepcopy(model_init_config["torax_config"])
        relaxation_window = relaxation_time_step_calculator(model_init_config["n_solver_steps"])
        torax_config["time_step_calculator"].update(relaxation_window)
        prng_key = jax.random.PRNGKey(model_init_config["prng_seed"])
        nn_transport, nn_sources, nn_edge = make_torax_networks(
            normalizer.n_features,
            cls.network_output_sizes(model_type),
            model_init_config["nn_width"],
            model_init_config["nn_depth"],
            prng_key,
        )
        step_fn, face_centers, rho_hires_norm = make_step_fn_and_grid(torax_config, transport_model)

        # The relaxation scans a fixed number of steps,
        # so the window must be whole steps of the fixed dt and no step may be cut by backtracking
        time_steps = step_fn.runtime_params_provider.time_step_calculator
        if time_steps.allow_backtracking:
            raise ValueError("The relaxation takes a fixed number of steps, time_step_calculator.allow_backtracking must be False")
        dt = float(time_steps.dt.get_value(0.0))
        t_span = float(time_steps.t_final - time_steps.t_initial)
        n_solver_steps = round(t_span / dt)
        if n_solver_steps < 1 or abs(n_solver_steps * dt - t_span) > 1e-9:
            raise ValueError(f"The relaxation window t_final - t_initial = {t_span} s is not a positive whole number of dt = {dt} s steps")
        return cls(
            model_type=model_type,
            # A tuple: arrays in static fields break pytree metadata equality when two module instances coexist
            rhogrid=static_rhogrid(rhogrid),
            normalizer=normalizer,
            transport_model=transport_model,
            geometry_builder=geometry_builder,
            delta_exponent=float(model_init_config["delta_exponent"]),
            nn_transport=nn_transport,
            nn_sources=nn_sources,
            nn_edge=nn_edge,
            step_fn=step_fn,
            _face_centers=face_centers,
            _rho_hires_norm=rho_hires_norm,
            n_solver_steps=n_solver_steps,
        )

    def networks(self) -> tuple:
        return (self.nn_transport, self.nn_sources, self.nn_edge)

    def _coerce_inputs(self, inputs: Inputs | xr.Dataset) -> Inputs:
        if isinstance(inputs, xr.Dataset):
            inputs = Inputs.from_dataset(inputs, jnp.array(self.rhogrid))
        return inputs

    def transport_coefficients(self, nn_transport_out: jax.Array, minor_radius: ArrayLike) -> dict:
        """Bound the raw transport-network outputs to physical ranges, see bound_transport_coefficients."""
        return bound_transport_coefficients(self.transport_model, nn_transport_out, minor_radius)

    def nn_coefficients(self, inputs: Inputs, debug: bool = False) -> dict:
        """Transport, source and edge coefficients from the networks, bounded so the TORAX solver stays stable.

        The shared source coefficients and edge BCs are bound_source_coefficients and bound_edge_coefficients.
        The auxiliary heating magnitude P_aux_total is NN-inferred here (the stored energy input is what it sustains),
        so every profile model family has identical inputs:
        0 - 4x the energy_mhd_MJ / TAU_REF_S power scale [MW],
        the -2 bias starts the random-init solver near ohmic-only behavior.
        """
        nn_inputs = self.normalizer(inputs, inputs.energy_mhd_MJ)
        nn_sources_out = self.nn_sources(nn_inputs)
        nn_transport_out = self.nn_transport(nn_inputs)
        te_approx_keV = inputs.te_approx_from_energy_mhd(inputs.energy_mhd_MJ)
        p_aux_idx = SOURCE_COEFFICIENT_NAMES.index("P_aux_total")
        coeffs = {
            **self.transport_coefficients(nn_transport_out, inputs.minor_radius),
            **bound_source_coefficients(SOURCE_COEFFICIENT_NAMES, nn_sources_out, inputs.n_e_line_average_1e20, inputs.volume_m3),
            "P_aux_total": 4.0 * jax.nn.sigmoid(nn_sources_out[p_aux_idx : p_aux_idx + 1] - 2.0) * inputs.energy_mhd_MJ / TAU_REF_S,
            **bound_edge_coefficients(self.nn_edge(nn_inputs), inputs.n_e_line_average_1e20, te_approx_keV),
            **geometry_shape_coefficients(self.geometry_builder, inputs, inputs.energy_mhd_MJ),
        }
        if debug:
            fmt = " ".join(f"{name}={{{name}}}" for name in coeffs)
            jax.debug.print("[nn] " + fmt + " nn_in={nn_in}", nn_in=nn_inputs, **coeffs)
        return coeffs

    def build_provider(self, inputs: Inputs, coeffs: dict) -> torax_experimental.RuntimeParamsProvider:
        """Runtime params provider of one relaxation, holding the per-sample geometry.

        The initial profiles are parabolic (1 - rho^2) from a core anchor down to the NN edge BC,
        sampled on the static cell-center grid plus both endpoints (static shapes, so no retracing).
        Core = edge + positive keeps them strictly decreasing and continuous with the BC for any NN output,
        a discontinuity at the LCFS or an exactly flat profile can NaN the solver.
        """
        ne_right_bc = coeffs["n_e_right_bc"]
        te_right_bc = coeffs["T_e_right_bc"]
        rho_ic = jnp.array(np.concatenate([[0.0], self.rho_norm_grid, [1.0]]))
        ic_shape = 1.0 - rho_ic**2

        # Temperature core anchor: edge BC + ~2x te_approx, so the relaxation starts near the expected equilibrium
        # (a flat 0.3 keV start is several keV short on hot C-Mod samples and burns the few fixed steps on the transient).
        # The clip keeps a 0.3 keV floor where te_approx is small or unreliable
        te_approx_keV = inputs.te_approx_from_energy_mhd(inputs.energy_mhd_MJ)
        te_core_init = te_right_bc + jnp.clip(2.0 * te_approx_keV, 0.3, 10.0)
        t_init_update = torax_experimental.TimeVaryingArrayUpdate(
            value=(te_right_bc + (te_core_init - te_right_bc) * ic_shape)[jnp.newaxis, :],
            rho_norm=rho_ic,
        )
        # Density core anchor so the midplane chord average of the parabola matches the measured line average:
        # the chord mean of (1 - rho^2) is 2/3, so core = bc + 1.5 (line_avg - bc), above the BC since the BC is a fraction below 1
        ne_core_init = ne_right_bc + 1.5 * (inputs.n_e_line_average_1e20 - ne_right_bc)
        n_init_update = torax_experimental.TimeVaryingArrayUpdate(
            value=1e20 * (ne_right_bc + (ne_core_init - ne_right_bc) * ic_shape)[jnp.newaxis, :],
            rho_norm=rho_ic,
        )

        mapping = shared_provider_mapping(inputs.ip_MA, self.transport_model, coeffs) | {
            "profile_conditions.n_e": n_init_update,
            "profile_conditions.T_e": t_init_update,
            "profile_conditions.T_i": t_init_update,
            # NN-inferred auxiliary heating, absorption_fraction stays at its config value (degenerate with P_total)
            "sources.generic_heat.P_total": torax_experimental.TimeVaryingScalarUpdate(value=coeffs["P_aux_total"] * 1e6),
        }
        geo = build_geometry(self.geometry_builder, inputs, coeffs, self._face_centers, self._rho_hires_norm, self.delta_exponent)
        return sample_runtime_params_provider(self.step_fn, mapping, geo)

    @property
    def rho_norm_grid(self) -> np.ndarray:
        """Cell-center grid the TORAX core profiles are evolved on: rho_norm, which is the rho_tor_norm the datasets use"""
        rho_faces = np.asarray(self._face_centers)
        return torax_geometry.face_to_cell(rho_faces)

    def __call__(self, inputs: Inputs | xr.Dataset, debug: bool = False) -> Outputs:
        inputs = self._coerce_inputs(inputs)
        coeffs = self.nn_coefficients(inputs, debug=debug)
        provider = self.build_provider(inputs, coeffs)

        initial_state, initial_post = torax_experimental.get_initial_state_and_post_processed_outputs(
            step_fn=self.step_fn,
            runtime_params_overrides=provider,
        )
        if debug:
            kinetic_initial = initial_state.core_profiles.kinetic
            jax.debug.print(
                "[init] Te[min,max]=[{te_lo},{te_hi}] ne[min,max]=[{ne_lo},{ne_hi}]",
                te_lo=kinetic_initial.T_e.value.min(),
                te_hi=kinetic_initial.T_e.value.max(),
                ne_lo=kinetic_initial.n_e.value.min(),
                ne_hi=kinetic_initial.n_e.value.max(),
            )

        # The relaxation reads no post-processed output, so every step is handed the initial ones and only the state is carried.
        # Carried, their cumulative sums make the XLA GPU compiler reject the scan with a fusion cycle
        # whenever the scan is compiled alone, as popsim's unjitted evaluation does
        def relaxation_step(state, _):
            state, _post = advance_clamped_step(self.step_fn, state, initial_post, provider)
            if debug:
                kinetic = state.core_profiles.kinetic
                jax.debug.print(
                    "[loop] t={t} dt={dt} err={err} Te[min,max]=[{te_lo},{te_hi}] ne[min,max]=[{ne_lo},{ne_hi}]",
                    t=state.t,
                    dt=state.dt,
                    err=state.solver_numeric_outputs.solver_error_state,
                    te_lo=kinetic.T_e.value.min(),
                    te_hi=kinetic.T_e.value.max(),
                    ne_lo=kinetic.n_e.value.min(),
                    ne_hi=kinetic.n_e.value.max(),
                )
            return state, None

        state, _ = jax.lax.scan(relaxation_step, initial_state, None, length=self.n_solver_steps)

        # TORAX evolves the profiles on rho_norm, which is the data's rho_tor_norm, so no coordinate mapping is needed
        ne, te = interp_core_profiles(state.core_profiles, self._face_centers, inputs.rho)
        return profile_outputs(self.rhogrid, ne, te)

    def evolve(
        self,
        inputs: Inputs | xr.Dataset,
        prescribed: dict | None = None,
    ) -> tuple[list[dict], dict]:
        """Run the TORAX relaxation step by step, recording the core profiles after every step.

        Diagnostic counterpart of __call__: same provider construction and the same clamped steps,
        but in a plain Python loop instead of the jitted scan, so the intermediate states are observable.
        Do not use for training.

        Args:
            inputs: Same as __call__ (Inputs or single-timeslice xr.Dataset).
            prescribed: Optional dict overriding NN outputs. Valid keys are the
                transport coefficients of the configured model
                (TRANSPORT_COEFFICIENT_NAMES[self.transport_model]) plus the
                source coefficients (SOURCE_COEFFICIENT_NAMES) and
                {n_e_right_bc, T_e_right_bc}, values are floats in the same
                units the NN outputs use (S_total in 1e21 particles/s,
                P_aux_total in MW, gaussian_location/gaussian_width in
                rho_norm, electron_heat_fraction dimensionless, n_e_right_bc
                in 1e20 m^-3, T_e_right_bc in keV, chi/D/V in m^2/s or m/s
                for the constant model, dimensionless otherwise).
                Keys not given (or None) keep the NN prediction.

        Returns:
            (steps, coeffs):
                steps: list of dicts, one per TORAX state including the initial one, with keys
                    t [s], n_e_1e20 [1e20 m^-3], t_e_keV [keV] and rho_tor_norm
                    (the static rho_norm cell grid).
                coeffs: the transport/source coefficients actually used, as floats.
        """
        inputs = self._coerce_inputs(inputs)
        coeffs = self.nn_coefficients(inputs)
        if prescribed is not None:
            unknown = set(prescribed) - set(coeffs)
            if unknown:
                raise ValueError(f"Unknown prescribed coefficients {unknown}, valid keys: {sorted(coeffs)}")
            for name, value in prescribed.items():
                if value is not None:
                    # Match the NN output dtype exactly: a weakly-typed scalar would get
                    # demoted to float32 inside TORAX and fail its float64 checks
                    coeffs[name] = jnp.full_like(coeffs[name], float(value))
        provider = self.build_provider(inputs, coeffs)

        state, initial_post = torax_experimental.get_initial_state_and_post_processed_outputs(
            step_fn=self.step_fn,
            runtime_params_overrides=provider,
        )

        def record(sim_state) -> dict:
            kinetic = sim_state.core_profiles.kinetic
            return {
                "t": float(sim_state.t),
                "n_e_1e20": np.asarray(kinetic.n_e.value) / 1e20,
                "t_e_keV": np.asarray(kinetic.T_e.value),
                RADIAL_DIM: self.rho_norm_grid,
            }

        steps = [record(state)]
        for _ in range(self.n_solver_steps):
            state, _post = advance_clamped_step(self.step_fn, state, initial_post, provider)
            steps.append(record(state))

        coeffs_out = {name: float(np.asarray(value).squeeze()) for name, value in coeffs.items()}
        return steps, coeffs_out
