import copy
import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from popsim.ml import TrainConfig
from popsim.ml.launch import launch_train
from torax import ToraxConfig
from torax import experimental as torax_experimental

from transport_study import RADIAL_DIM
from transport_study.config import RHO_GRID
from transport_study.modules.profile_predictor.module import Inputs
from transport_study.modules.profile_predictor.torax_module import (
    TRANSPORT_COEFFICIENT_NAMES,
    bound_transport_coefficients,
    build_circular_geometry_jax,
    build_miller_geometry_jax,
    clamp_core_profiles,
    current_formula_psi,
    make_step_fn_and_grid,
    sample_runtime_params_provider,
    transport_provider_mapping,
    validate_transport_model_name,
)
from transport_study.modules.profile_predictor.train_configs import (
    TORAX_CONFIG_BASE,
    TORAX_TRANSPORT_BLOCKS,
)
from transport_study.modules.profile_predictor.trb import (
    relaxation_time_step_calculator,
)
from transport_study.profile_transfer.profile_study import ProfileStudy
from transport_study.tests.sample_data import SAMPLE_DIR, requires_sample_data

TRANSPORT_MODELS = ("constant", "gyrobohm", "qlknn")

# TORAX runtime-param field -> the bounded NN coefficient that must land in it.
# gyrobohm applies one multiplier to both species
RUNTIME_FIELD_TO_COEFFICIENT = {
    "constant": {"chi_i": "chi_i", "chi_e": "chi_e", "D_e": "D_e", "V_e": "V_e"},
    "gyrobohm": {
        "chi_e_bohm_multiplier": "chi_bohm_multiplier",
        "chi_i_bohm_multiplier": "chi_bohm_multiplier",
        "chi_e_gyrobohm_multiplier": "chi_gyrobohm_multiplier",
        "chi_i_gyrobohm_multiplier": "chi_gyrobohm_multiplier",
        "D_face_c1": "D_face_c1",
        "D_face_c2": "D_face_c2",
        "V_face_coeff": "V_face_coeff",
    },
    "qlknn": {
        "ITG_flux_ratio_correction": "ITG_flux_ratio_correction",
        "ETG_correction_factor": "ETG_correction_factor",
        "collisionality_multiplier": "collisionality_multiplier",
    },
}


def _torax_config(transport: dict) -> ToraxConfig:
    config_dict = copy.deepcopy(TORAX_CONFIG_BASE)
    config_dict["transport"] = copy.deepcopy(transport)
    return ToraxConfig.from_dict(config_dict)


def _batch_inputs() -> Inputs:
    """Two C-Mod-like timeslices differing in Ip, beta_tor_norm, and density."""
    n_batch = 2
    return Inputs(
        ip_MA=jnp.array([1.0, 0.8]),
        b0=jnp.full(n_batch, 5.56),
        b_geo=jnp.full(n_batch, 5.4),
        beta_tor_norm=jnp.array([1.2, 0.9]),
        n_e_line_average_1e20=jnp.array([1.5, 1.2]),
        geometric_axis_r=jnp.full(n_batch, 0.68),
        minor_radius=jnp.full(n_batch, 0.22),
        elongation=jnp.full(n_batch, 1.6),
        triangularity_upper=jnp.full(n_batch, 0.4),
        triangularity_lower=jnp.full(n_batch, 0.5),
        ds_source_idx=jnp.zeros(n_batch),
        rho=jnp.tile(jnp.asarray(RHO_GRID), (n_batch, 1)),
    )


@pytest.mark.parametrize("transport_model", TRANSPORT_MODELS)
def test_transport_provider_mapping_reaches_runtime_params(transport_model):
    """Every NN transport coefficient lands in the TORAX runtime params of the single core model.

    Regression test for the TORAX transport schema:
    the config must validate, validate_transport_model_name must accept it,
    and each provider path in transport_provider_mapping must resolve and replace the placeholder.
    """
    torax_config = _torax_config(TORAX_TRANSPORT_BLOCKS[transport_model])
    validate_transport_model_name(torax_config, transport_model)
    provider = torax_experimental.make_step_fn(torax_config).runtime_params_provider

    n_coefficients = len(TRANSPORT_COEFFICIENT_NAMES[transport_model])
    raw_outputs = 0.5 + 0.37 * jnp.arange(n_coefficients)
    coeffs = bound_transport_coefficients(transport_model, raw_outputs, minor_radius=0.22)
    mapping = transport_provider_mapping(transport_model, coeffs)
    updated_provider = provider.update_provider_from_mapping(mapping)

    params_placeholder = provider(t=0.0).transport.core_transport_model_params[transport_model]
    params_updated = updated_provider(t=0.0).transport.core_transport_model_params[transport_model]
    field_to_coefficient = RUNTIME_FIELD_TO_COEFFICIENT[transport_model]
    assert {key.rsplit(".", 1)[1] for key in mapping} == set(field_to_coefficient)
    for field, coefficient in field_to_coefficient.items():
        expected = float(np.squeeze(np.asarray(coeffs[coefficient])))
        updated = np.asarray(getattr(params_updated, field))
        placeholder = np.asarray(getattr(params_placeholder, field))
        # Constant-model coefficients are flat radial profiles, every face carries the value
        np.testing.assert_allclose(updated, np.full(updated.shape, expected), err_msg=field)
        assert not np.allclose(placeholder, expected), field


@pytest.mark.parametrize(
    ("transport", "transport_model"),
    [
        (TORAX_TRANSPORT_BLOCKS["qlknn"], "gyrobohm"),
        # No core models: TORAX silently injects a single prescribed one
        ({}, "gyrobohm"),
        ({"core_transport_models": {"other": {"model_name": "bohm_gyrobohm"}}}, "gyrobohm"),
        (
            {
                "core_transport_models": {
                    "gyrobohm": {"model_name": "bohm_gyrobohm"},
                    "extra": {"model_name": "prescribed", "rho_min": 0.9},
                }
            },
            "gyrobohm",
        ),
        (
            {
                "core_transport_models": {"gyrobohm": {"model_name": "bohm_gyrobohm"}},
                "pedestal_transport_models": {"ped": {"model_name": "prescribed"}},
            },
            "gyrobohm",
        ),
    ],
    ids=["wrong_model", "default_prescribed", "wrong_key", "extra_core_model", "pedestal_model"],
)
def test_validate_transport_model_name_rejects_mismatch(transport, transport_model):
    """Any transport config the NN overrides cannot address exactly is rejected."""
    torax_config = _torax_config(transport)
    with pytest.raises(ValueError, match="requires exactly the core transport models"):
        validate_transport_model_name(torax_config, transport_model)


def _smoke_study(tmp_path, model_type: str, device: str, geometry_builder: str = "circular") -> ProfileStudy:
    """A one-case profile study on a device's samples, so the smoke trains exactly the production config."""
    cfg = ProfileStudy.Config(
        study_name=f"test_{model_type}_{device}_{geometry_builder}",
        working_dir_base=tmp_path,
        dataset_paths={
            f"{device}-low1": SAMPLE_DIR / f"{device}-low1.nc",
            f"{device}-high": SAMPLE_DIR / f"{device}-high.nc",
        },
        target_device=f"{device}-high",
        # Ten shots keep the smoke cheap, the production batch over the whole sample OOMs the GPU
        max_ds_size=10,
        max_epochs=4,
        epochs_per_val=2,
        model_types=(model_type,),
        geometry_builders=(geometry_builder,),
        data_normalization_methods=("physics-coral",),
        hyperparam_data_normalization="physics-coral",
        training_datasets=(f"{device}-low1",),
        domain_adaptation_methods=(None,),
        num_target_shots_options=(0,),
        target_test_set_size=4,
    )
    return ProfileStudy(cfg)


def _smoke_train_config(study: ProfileStudy) -> TrainConfig:
    """The hyperparam case's production train config at a batch the smoke sample fits."""
    (case,) = study.cases
    train_config = study.make_train_config(case)
    return train_config.model_copy(update={"dataloader_config": {**train_config.dataloader_config, "batch_size": 512}})


@pytest.mark.slow
@requires_sample_data
@pytest.mark.parametrize("transport_model", ["constant", "gyrobohm", "qlknn"])
def test_torax_predictor(tmp_path, transport_model):
    study = _smoke_study(tmp_path, f"torax-{transport_model}", "cmod")
    launch_train(_smoke_train_config(study))


# qlknn training blew up on MAST samples with the circular geometry,
# so it and gyrobohm, the other stiff model, are the smoke coverage for the miller builder
@pytest.mark.slow
@requires_sample_data
@pytest.mark.parametrize("transport_model", ["gyrobohm", "qlknn"])
def test_torax_predictor_mast_miller(tmp_path, transport_model):
    study = _smoke_study(tmp_path, f"torax-{transport_model}", "mast", geometry_builder="miller")
    launch_train(_smoke_train_config(study))


@pytest.mark.slow
@requires_sample_data
def test_torax_heat_source_response(make_torax_module, sample_timeslices):
    # Pins the generic_heat wiring end to end: prescribing more auxiliary
    # power through the NN-controlled source must heat the relaxed profile
    module = make_torax_module("gyrobohm")
    timeslice = sample_timeslices("cmod-high.nc")[0]

    steps_cold, coeffs_cold = module.evolve(timeslice, prescribed={"P_aux_total": 0.0})
    steps_hot, coeffs_hot = module.evolve(timeslice, prescribed={"P_aux_total": 10.0})

    assert coeffs_cold["P_aux_total"] == pytest.approx(0.0)
    assert coeffs_hot["P_aux_total"] == pytest.approx(10.0)
    for steps in (steps_cold, steps_hot):
        for step in steps:
            assert np.all(np.isfinite(step["n_e_1e20"]))
            assert np.all(np.isfinite(step["t_e_keV"]))

    te_cold = steps_cold[-1]["t_e_keV"].mean()
    te_hot = steps_hot[-1]["t_e_keV"].mean()
    assert te_hot > te_cold * 1.05


@pytest.mark.slow
@requires_sample_data
def test_torax_output_hits_edge_bc_and_smooth_init(make_torax_module, sample_timeslices):
    module = make_torax_module("gyrobohm")
    timeslice = sample_timeslices("cmod-high.nc")[0]

    # The 51-point output must pass through the exact Dirichlet edge BC at
    # rho = 1 instead of flat-holding the outermost cell value
    outputs = module(timeslice)
    steps, coeffs = module.evolve(timeslice)
    assert outputs.te.values[-1] == pytest.approx(coeffs["T_e_right_bc"], rel=1e-3)
    assert outputs.ne.values[-1] == pytest.approx(coeffs["n_e_right_bc"], rel=1e-3)

    # The initial condition sampled on the cell grid must be a smooth parabola
    for key in ("t_e_keV", "n_e_1e20"):
        init = steps[0][key]
        d2 = np.diff(init, n=2)
        scale = np.abs(init).max()
        assert np.all(np.abs(d2 - d2.mean()) < 1e-3 * scale), key


def test_clamp_core_profiles_is_identity_in_range(make_torax_module):
    """Repeated clamping leaves in-range profiles bitwise unchanged.

    The clamp runs after every solver step, so an in-range shift accumulates per step
    (a 4 keV softplus width removed 2-27 eV per call).
    """
    module = make_torax_module("gyrobohm")
    inputs = jax.tree_util.tree_map(lambda x: x[0], _batch_inputs())
    provider = module.build_provider(inputs, module.nn_coefficients(inputs))
    state, _ = torax_experimental.get_initial_state_and_post_processed_outputs(step_fn=module.step_fn, runtime_params_overrides=provider)
    clamped = state
    for _ in range(100):
        clamped = clamp_core_profiles(clamped)
    kinetic_initial = state.core_profiles.kinetic
    kinetic_clamped = clamped.core_profiles.kinetic
    for name in ("T_e", "T_i", "n_e"):
        clamped_values = getattr(kinetic_clamped, name).value
        initial_values = getattr(kinetic_initial, name).value
        np.testing.assert_array_equal(clamped_values, initial_values)

    # Out-of-range cell values are clipped in the profiles the solver state is built from
    te_collapsed = dataclasses.replace(kinetic_initial.T_e, value=kinetic_initial.T_e.value.at[0].set(-1.0))
    kinetic_collapsed = dataclasses.replace(kinetic_initial, T_e=te_collapsed)
    core_profiles_collapsed = dataclasses.replace(state.core_profiles, kinetic=kinetic_collapsed)
    state_collapsed = dataclasses.replace(state, core_profiles=core_profiles_collapsed)
    solver_state = clamp_core_profiles(state_collapsed).core_profiles.to_solver_state()
    assert float(solver_state.T_e.value[0]) == pytest.approx(0.005)
    np.testing.assert_array_equal(solver_state.T_e.value[1:], kinetic_initial.T_e.value[1:])


def test_torax_n_solver_steps_from_time_step_window(make_torax_module):
    """The relaxation scans exactly the steps of the time step window, and refuses a window that is not whole steps"""
    module = make_torax_module("gyrobohm", time_step_overrides=relaxation_time_step_calculator(10))
    assert module.n_solver_steps == 10
    with pytest.raises(ValueError, match="whole number"):
        make_torax_module("gyrobohm", time_step_overrides={"t_final": 0.19})
    with pytest.raises(ValueError, match="allow_backtracking"):
        make_torax_module("gyrobohm", time_step_overrides={"allow_backtracking": True})


# Circular plasmas spanning the aspect ratios of the devices: a C-Mod-like and a MAST-like one
CIRCULAR_GEOMETRIES = {
    "cmod_like": {"R_major": 0.68, "a_minor": 0.22, "B_0": 5.4, "elongation_LCFS": 1.6},
    "mast_like": {"R_major": 0.85, "a_minor": 0.6, "B_0": 0.5, "elongation_LCFS": 1.9},
}


def _gyrobohm_config_dict(geometry: dict) -> dict:
    """Gyrobohm relaxation config at 1 MA with the given geometry entries over the placeholders"""
    config_dict = copy.deepcopy(TORAX_CONFIG_BASE)
    config_dict["transport"] = copy.deepcopy(TORAX_TRANSPORT_BLOCKS["gyrobohm"])
    config_dict["geometry"].update(geometry)
    config_dict["profile_conditions"]["I_p"] = 1.0e6
    return config_dict


def _one_step(step_fn, provider) -> tuple:
    """State and post-processed outputs after the initial state and one solver step under provider"""
    state, post = torax_experimental.get_initial_state_and_post_processed_outputs(step_fn, runtime_params_overrides=provider)
    return step_fn(state, post, runtime_params_overrides=provider)


@pytest.mark.parametrize("geometry_name", sorted(CIRCULAR_GEOMETRIES))
def test_circular_builder_matches_torax_circular_geometry(geometry_name):
    """Every field of the JAX circular geometry equals the geometry TORAX builds from the same config values"""
    geometry = CIRCULAR_GEOMETRIES[geometry_name]
    config_dict = _gyrobohm_config_dict(geometry)
    step_fn, face_centers, rho_hires_norm = make_step_fn_and_grid(config_dict, "gyrobohm")
    geo_torax = step_fn.runtime_params_provider(t=0.0).geometry.geometry
    geo_built = build_circular_geometry_jax(
        **{name: jnp.asarray(value) for name, value in geometry.items()},
        face_centers=np.array(face_centers),
        rho_hires_norm_np=np.array(rho_hires_norm),
    )
    assert geo_built.geometry_type == geo_torax.geometry_type
    n_compared = 0
    for field in dataclasses.fields(geo_torax):
        value_torax = getattr(geo_torax, field.name)
        if not isinstance(value_torax, np.ndarray | jax.Array):
            continue
        value_built = np.asarray(getattr(geo_built, field.name))
        np.testing.assert_allclose(value_built, np.asarray(value_torax), rtol=1e-12, err_msg=field.name)
        n_compared += 1
    assert n_compared > 40


@pytest.mark.parametrize("geometry_name", sorted(CIRCULAR_GEOMETRIES))
def test_current_formula_psi_matches_torax_formula_state(geometry_name):
    """current_formula_psi equals the psi of the state TORAX initializes from its current-profile formula"""
    current_profile_nu = 1.5
    ip_A = 1.0e6
    config_dict = _gyrobohm_config_dict(CIRCULAR_GEOMETRIES[geometry_name])
    config_dict["profile_conditions"]["current_profile_nu"] = current_profile_nu
    step_fn, _, _ = make_step_fn_and_grid(config_dict, "gyrobohm")
    state_torax, _ = torax_experimental.get_initial_state_and_post_processed_outputs(step_fn)
    geo_torax = step_fn.runtime_params_provider(t=0.0).geometry.geometry
    psi = current_formula_psi(geo_torax, ip_A, current_profile_nu)
    np.testing.assert_allclose(np.asarray(psi), np.asarray(state_torax.core_profiles.poloidal_flux.psi.value), rtol=1e-12)
    # The exponent is a network output in the transport predictor, so psi must differentiate with respect to it,
    # also at the LCFS where the formula current vanishes
    psi_exponent_jacobian = jax.jacfwd(lambda nu: current_formula_psi(geo_torax, ip_A, nu))
    psi_exponent_gradient = np.asarray(psi_exponent_jacobian(current_profile_nu))
    assert np.all(np.isfinite(psi_exponent_gradient))
    assert np.any(psi_exponent_gradient != 0.0)


@pytest.mark.parametrize("geometry_name", sorted(CIRCULAR_GEOMETRIES))
def test_sample_provider_geometry_reaches_solver(geometry_name):
    """A step under a provider holding a built geometry equals the step of a config with that geometry.

    Pins sample_runtime_params_provider: TORAX has no geometry argument on its step,
    so the per-sample geometry only acts if the provider carries it into the initial state and the solve.
    """
    geometry = CIRCULAR_GEOMETRIES[geometry_name]
    config_dict_geometry = _gyrobohm_config_dict(geometry)
    config_dict_placeholder = _gyrobohm_config_dict({})
    step_fn_configured, face_centers, rho_hires_norm = make_step_fn_and_grid(config_dict_geometry, "gyrobohm")
    step_fn_placeholder, _, _ = make_step_fn_and_grid(config_dict_placeholder, "gyrobohm")
    geo_built = build_circular_geometry_jax(
        **{name: jnp.asarray(value) for name, value in geometry.items()},
        face_centers=np.array(face_centers),
        rho_hires_norm_np=np.array(rho_hires_norm),
    )
    provider_sample = sample_runtime_params_provider(step_fn_placeholder, {}, geo_built)

    state_sample, post_sample = _one_step(step_fn_placeholder, provider_sample)
    state_configured, post_configured = _one_step(step_fn_configured, None)
    state_placeholder, _ = _one_step(step_fn_placeholder, None)
    kinetic_sample = state_sample.core_profiles.kinetic
    kinetic_configured = state_configured.core_profiles.kinetic
    for name in ("T_e", "T_i", "n_e"):
        values_sample = getattr(kinetic_sample, name).value
        values_configured = getattr(kinetic_configured, name).value
        np.testing.assert_allclose(values_sample, values_configured, rtol=1e-10, err_msg=name)
    psi_sample = state_sample.core_profiles.poloidal_flux.psi.value
    psi_configured = state_configured.core_profiles.poloidal_flux.psi.value
    np.testing.assert_allclose(psi_sample, psi_configured, rtol=1e-10)
    np.testing.assert_allclose(post_sample.P_ohmic_e, post_configured.P_ohmic_e, rtol=1e-10)
    # The placeholder geometry gives another answer, so the comparison above is not vacuous
    assert not np.allclose(kinetic_sample.T_e.value, state_placeholder.core_profiles.kinetic.T_e.value)


def test_miller_geometry_reaches_solver_without_circular_q_correction():
    """A miller geometry in the provider of a circular config is the geometry of the stepped state, with q uncorrected"""
    config_dict = _gyrobohm_config_dict({})
    step_fn, face_centers, rho_hires_norm = make_step_fn_and_grid(config_dict, "gyrobohm")
    geo_miller = build_miller_geometry_jax(
        **{name: jnp.asarray(value) for name, value in CIRCULAR_GEOMETRIES["mast_like"].items()},
        triangularity_upper=jnp.asarray(0.4),
        triangularity_lower=jnp.asarray(0.3),
        axis_elongation_fraction=jnp.asarray(0.7),
        shafranov_shift_norm=jnp.asarray(0.1),
        face_centers=np.array(face_centers),
        rho_hires_norm_np=np.array(rho_hires_norm),
    )
    provider = sample_runtime_params_provider(step_fn, {}, geo_miller)
    state, _post = _one_step(step_fn, provider)
    np.testing.assert_allclose(state.geometry.vpr_face, geo_miller.vpr_face, rtol=1e-12)
    np.testing.assert_allclose(state.geometry.delta_face, geo_miller.delta_face, rtol=1e-12)
    assert float(state.geometry.q_correction_factor) == 1.0
    assert np.all(np.isfinite(state.core_profiles.kinetic.T_e.value))
    assert np.all(np.isfinite(state.core_profiles.poloidal_flux.q_face))


@pytest.mark.slow
def test_torax_relaxation_loop_matches_step_replay(make_torax_module):
    """The jitted relaxation scan in __call__ runs to t_final and matches evolve's step-by-step replay.

    Both apply the same steps and clamps, so the final cell profiles must agree
    once interpolated onto the output grid the way __call__ does.
    """
    module = make_torax_module("constant")
    inputs = jax.tree_util.tree_map(lambda x: x[0], _batch_inputs())

    outputs = module(inputs)
    steps, coeffs = module.evolve(inputs)

    time_steps = module.step_fn.runtime_params_provider.time_step_calculator
    assert steps[-1]["t"] == pytest.approx(float(time_steps.t_final))
    rho_full = np.concatenate([[0.0], steps[-1][RADIAL_DIM], [1.0]])
    ne_full = np.concatenate([steps[-1]["n_e_1e20"][:1], steps[-1]["n_e_1e20"], [coeffs["n_e_right_bc"]]])
    te_full = np.concatenate([steps[-1]["t_e_keV"][:1], steps[-1]["t_e_keV"], [coeffs["T_e_right_bc"]]])
    np.testing.assert_allclose(outputs.ne.values, np.interp(RHO_GRID, rho_full, ne_full), rtol=1e-6)
    np.testing.assert_allclose(outputs.te.values, np.interp(RHO_GRID, rho_full, te_full), rtol=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("transport_model", ["constant", "gyrobohm", "qlknn"])
def test_torax_batched_gradients_finite(make_torax_module, transport_model):
    """Gradient of a vmapped batch through the relaxation loop is finite for every trainable network.

    Production training differentiates the vmapped forward,
    which runs the checkpointed relaxation scan batched rather than on a single sample.
    """
    module = make_torax_module(transport_model, geometry_builder="miller")
    inputs = _batch_inputs()

    def loss(mod):
        def one_sample(sample_inputs):
            out = mod(sample_inputs)
            return jnp.sum(out.te.data) + jnp.sum(out.ne.data)

        per_sample = jax.vmap(one_sample)(inputs)
        return jnp.sum(per_sample)

    value, grads = eqx.filter_jit(eqx.filter_value_and_grad(loss))(module)
    assert np.isfinite(float(value))
    for name in ("nn_transport", "nn_sources", "nn_edge"):
        leaves = jax.tree_util.tree_leaves(eqx.filter(getattr(grads, name), eqx.is_inexact_array))
        assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves), name
        assert any(bool(jnp.any(leaf != 0.0)) for leaf in leaves), name
