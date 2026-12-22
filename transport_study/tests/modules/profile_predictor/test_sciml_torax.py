"""Tests of the TORAX profile predictor: training smokes, the relaxation loop, and its gradients"""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from popsim.ml import TrainConfig
from popsim.ml.launch import launch_train
from torax import experimental as torax_experimental

from transport_study import RADIAL_DIM
from transport_study.config import RHO_GRID
from transport_study.modules.profile_predictor.module import Inputs
from transport_study.modules.torax_common import (
    clamp_core_profiles,
)
from transport_study.profile_transfer.profile_study import ProfileStudy
from transport_study.tests.sample_data import SAMPLE_DIR, SAMPLE_TARGET_SPLITS, requires_sample_data


def _batch_inputs() -> Inputs:
    """Two C-Mod-like timeslices differing in Ip, stored energy, and density."""
    n_batch = 2
    return Inputs(
        ip_MA=jnp.array([1.0, 0.8]),
        b_geo=jnp.full(n_batch, 5.4),
        energy_mhd_MJ=jnp.array([0.13, 0.08]),
        n_e_line_average_1e20=jnp.array([1.5, 1.2]),
        geometric_axis_r=jnp.full(n_batch, 0.68),
        minor_radius=jnp.full(n_batch, 0.22),
        elongation_volumetric=jnp.full(n_batch, 1.5),
        triangularity_upper=jnp.full(n_batch, 0.4),
        triangularity_lower=jnp.full(n_batch, 0.5),
        ds_source_idx=jnp.zeros(n_batch),
        rho=jnp.tile(jnp.asarray(RHO_GRID), (n_batch, 1)),
    )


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
        data_normalization_methods=("dimensionless-fgw",),
        stat_normalization_methods=("zscore-local",),
        hyperparam_stat_normalization="zscore-local",
        training_datasets=(f"{device}-low1",),
        domain_adaptation_methods=(None,),
        num_target_shots_options=(0,),
        **SAMPLE_TARGET_SPLITS[f"{device}-high"],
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
    study = _smoke_study(tmp_path, f"sciml-torax-{transport_model}", "cmod")
    launch_train(_smoke_train_config(study))


# qlknn training blew up on MAST samples with the circular geometry,
# so it and gyrobohm, the other stiff model, are the smoke coverage for the miller builder
@pytest.mark.slow
@requires_sample_data
@pytest.mark.parametrize("transport_model", ["gyrobohm", "qlknn"])
def test_torax_predictor_mast_miller(tmp_path, transport_model):
    study = _smoke_study(tmp_path, f"sciml-torax-{transport_model}", "mast", geometry_builder="miller")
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
    """Relaxation scans exactly n_solver_steps, and refuses a window that is not whole steps"""
    module = make_torax_module("gyrobohm", n_solver_steps=10)
    assert module.n_solver_steps == 10
    # A window that starts off 0 is no longer n_solver_steps of the fixed step
    with pytest.raises(ValueError, match="whole number"):
        make_torax_module("gyrobohm", time_step_overrides={"t_initial": 0.01})
    with pytest.raises(ValueError, match="allow_backtracking"):
        make_torax_module("gyrobohm", time_step_overrides={"allow_backtracking": True})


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


@pytest.mark.slow
@requires_sample_data
@pytest.mark.parametrize("transport_model", ["gyrobohm", "qlknn"])
def test_miller_evolve_mast_no_nan(transport_model, make_torax_module, sample_timeslices):
    # Direct replay of the failure mode behind the NaN/Inf training
    # retries: run MAST samples through the full TORAX relaxation with
    # the shaped geometry and require finite profiles at every step
    timeslices = sample_timeslices("mast-high.nc", n_slices=2)
    module = make_torax_module(transport_model, geometry_builder="miller")

    for timeslice in timeslices:
        steps, _coeffs = module.evolve(timeslice)
        for step in steps:
            assert np.all(np.isfinite(step["n_e_1e20"])), f"NaN n_e_1e20 at t={step['t']}"
            assert np.all(np.isfinite(step["t_e_keV"])), f"NaN t_e_keV at t={step['t']}"
