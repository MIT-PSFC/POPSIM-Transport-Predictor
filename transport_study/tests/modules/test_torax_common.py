"""Tests of the TORAX functions the profile and transport predictors share

The Miller surfaces must carry the toroidal-flux label exactly (closed forms for concentric ellipses),
reduce to the metrics of the circular builder at large aspect ratio, give the elliptic-cylinder edge q,
stay finite and physical in the MAST spherical-tokamak regime,
and stay differentiable in every shape parameter.
The circular builder must equal the circular geometry of TORAX, both builders must enclose the plasma volume of the reconstruction,
a built geometry must reach the solver,
and every bounded transport coefficient must reach the runtime params.
"""

import copy
import dataclasses
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.constants import mu_0
from torax import ToraxConfig
from torax import experimental as torax_experimental

from transport_study.config import RHO_GRID
from transport_study.modules.plasma_parameters import volumetric_elongation
from transport_study.modules.profile_predictor.module import Inputs
from transport_study.modules.profile_predictor.train_configs import (
    TORAX_CONFIG_BASE,
    TORAX_TRANSPORT_BLOCKS,
)
from transport_study.modules.torax_common import (
    TRANSPORT_COEFFICIENT_NAMES,
    _miller_lcfs_elongation,
    _shafranov_shift_norm,
    bound_transport_coefficients,
    build_circular_geometry_jax,
    build_geometry,
    build_miller_geometry_jax,
    current_formula_psi,
    geometry_shape_coefficients,
    make_step_fn_and_grid,
    make_torax_networks,
    sample_runtime_params_provider,
    torax_networks_parameter_count,
    transport_provider_mapping,
    validate_transport_model_name,
)
from transport_study.plot_style import figure_theme
from transport_study.tests.device_stores import (
    DEVICE_PATHS,
    load_device_store,
    ratio_histogram,
    save_device_figure,
)

N_FACES = 26

# Fields passed to the Geometry constructor, used for finiteness checks
GEOMETRY_FIELDS = [
    "Phi",
    "Phi_face",
    "volume",
    "volume_face",
    "area",
    "area_face",
    "vpr",
    "vpr_face",
    "spr",
    "spr_face",
    "delta_face",
    "trapped_fraction_face",
    "g0",
    "g0_face",
    "g1",
    "g1_face",
    "g2",
    "g2_face",
    "g3",
    "g3_face",
    "gm4",
    "gm4_face",
    "gm5",
    "gm5_face",
    "g2g3_over_rhon",
    "g2g3_over_rhon_face",
    "g2g3_over_rhon_hires",
    "F",
    "F_face",
    "F_hires",
    "R_in",
    "R_in_face",
    "R_out",
    "R_out_face",
    "elongation",
    "elongation_face",
    "spr_hires",
]

# The circular builder drops O(epsilon^2) terms in these, so they only
# agree with the Miller quadrature at small inverse aspect ratio
APPROX_FIELDS = [
    "g0",
    "g0_face",
    "g1",
    "g1_face",
    "g2",
    "g2_face",
    "g3",
    "g3_face",
    "gm4",
    "gm4_face",
    "gm5",
    "gm5_face",
    "g2g3_over_rhon",
    "g2g3_over_rhon_face",
]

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


def make_mesh() -> tuple[np.ndarray, np.ndarray]:
    face_centers = np.linspace(0.0, 1.0, N_FACES)
    rho_hires_norm = np.linspace(0.0, 1.0, 4 * (N_FACES - 1) + 1)
    return face_centers, rho_hires_norm


def build_miller(
    R_major,
    a_minor,
    B_0,
    kappa,
    triangularity_upper,
    triangularity_lower,
    axis_elongation_fraction=0.7,
    shafranov_shift_norm=0.0,
):
    face_centers, rho_hires_norm = make_mesh()
    return build_miller_geometry_jax(
        R_major=jnp.asarray(R_major),
        a_minor=jnp.asarray(a_minor),
        B_0=jnp.asarray(B_0),
        elongation_volumetric=jnp.asarray(kappa),
        triangularity_upper=jnp.asarray(triangularity_upper),
        triangularity_lower=jnp.asarray(triangularity_lower),
        axis_elongation_fraction=jnp.asarray(axis_elongation_fraction),
        shafranov_shift_norm=jnp.asarray(shafranov_shift_norm),
        face_centers=face_centers,
        rho_hires_norm_np=rho_hires_norm,
    )


def build_circular(R_major, a_minor, B_0, kappa):
    face_centers, rho_hires_norm = make_mesh()
    return build_circular_geometry_jax(
        R_major=jnp.asarray(R_major),
        a_minor=jnp.asarray(a_minor),
        B_0=jnp.asarray(B_0),
        elongation_LCFS=jnp.asarray(kappa),
        face_centers=face_centers,
        rho_hires_norm_np=rho_hires_norm,
    )


@pytest.mark.parametrize("kappa", [1.0, 1.8])
def test_miller_flux_label_exact_for_concentric_ellipse(kappa):
    # A concentric ellipse of constant elongation encloses the vacuum toroidal flux
    # Phi(r) = 2 pi kappa B_0 R (R - sqrt(R^2 - r^2)) and the volume 2 pi^2 R r^2 kappa at any aspect ratio,
    # so at MAST's aspect ratio every mesh point must land on the surface of its toroidal-flux radius
    R_major, a_minor, B_0 = 0.81, 0.58, 0.5
    geo = build_miller(R_major, a_minor, B_0, kappa, 0.0, 0.0, axis_elongation_fraction=1.0)

    phi_b = 2.0 * np.pi * kappa * B_0 * R_major * (R_major - np.sqrt(R_major**2 - a_minor**2))
    np.testing.assert_allclose(float(geo.Phi_face[-1]), phi_b, rtol=1e-10)

    rho_face_norm = np.linspace(0.0, 1.0, N_FACES)
    phi_face = phi_b * rho_face_norm**2
    r_face = np.sqrt(R_major**2 - (R_major - phi_face / (2.0 * np.pi * kappa * B_0 * R_major)) ** 2)
    np.testing.assert_allclose(np.asarray(geo.R_out_face) - R_major, r_face, atol=1e-5 * a_minor)
    np.testing.assert_allclose(np.asarray(geo.volume_face), 2.0 * np.pi**2 * R_major * r_face**2 * kappa, rtol=1e-4, atol=1e-12)


def test_miller_vpr_spr_integrate_to_volume_area():
    # vpr and spr are dV / drho_norm and dA / drho_norm through the flux-label chain rule,
    # so integrating them over the toroidal-flux mesh must recover the contour volume and area
    # for a fully shaped, shifted MAST surface
    geo = build_miller(0.85, 0.6, 0.5, 1.7, 0.4, 0.1, shafranov_shift_norm=0.15)
    rho_face_norm = np.linspace(0.0, 1.0, N_FACES)
    volume_from_vpr = np.concatenate([[0.0], np.cumsum(0.5 * np.diff(rho_face_norm) * (geo.vpr_face[1:] + geo.vpr_face[:-1]))])
    area_from_spr = np.concatenate([[0.0], np.cumsum(0.5 * np.diff(rho_face_norm) * (geo.spr_face[1:] + geo.spr_face[:-1]))])
    np.testing.assert_allclose(volume_from_vpr[1:], np.asarray(geo.volume_face)[1:], rtol=5e-3)
    np.testing.assert_allclose(area_from_spr[1:], np.asarray(geo.area_face)[1:], rtol=5e-3)


def test_miller_edge_q_elliptic_cylinder_limit():
    # TORAX's edge q from the Ip boundary condition is g2g3_over_rhon * F / (8 pi^3 mu_0 Ip),
    # at large aspect ratio an ellipse must give the elliptic-cylinder q = 2 pi a^2 B_0 / (mu_0 R Ip) (1 + kappa^2) / 2,
    # with q_correction_factor 1 so nothing rescales it
    R_major, a_minor, B_0, kappa, ip_A = 100.0, 1.0, 2.0, 1.8, 1e6
    geo = build_miller(R_major, a_minor, B_0, kappa, 0.0, 0.0, axis_elongation_fraction=1.0)
    q_edge = float(geo.g2g3_over_rhon_face[-1] * geo.F_face[-1] / (8.0 * np.pi**3 * mu_0 * ip_A) * geo.q_correction_factor)
    q_cylinder = 2.0 * np.pi * a_minor**2 * B_0 / (mu_0 * R_major * ip_A) * (1.0 + kappa**2) / 2.0
    np.testing.assert_allclose(q_edge, q_cylinder, rtol=1e-3)


def test_miller_circular_limit_metrics_small_epsilon():
    # At edge inverse aspect ratio 0.1 and kappa = 1 the circular
    # builder's large-aspect-ratio metric approximations are accurate to
    # O(epsilon^2) ~ 1%, so the Miller quadrature must land within 2%
    circ = build_circular(3.0, 0.3, 2.5, 1.0)
    miller = build_miller(3.0, 0.3, 2.5, 1.0, 0.0, 0.0)
    for field in APPROX_FIELDS:
        np.testing.assert_allclose(
            np.asarray(getattr(miller, field)),
            np.asarray(getattr(circ, field)),
            rtol=2e-2,
            atol=1e-12,
            err_msg=field,
        )


def test_miller_mast_invariants():
    geo = build_miller(0.85, 0.6, 0.5, 1.7, 0.4, 0.1, shafranov_shift_norm=0.15)
    for field in GEOMETRY_FIELDS:
        values = np.asarray(getattr(geo, field))
        assert np.all(np.isfinite(values)), field

    # Positivity on the cell grid (cell centers exclude the axis)
    for field in ["vpr", "spr", "g0", "g1", "g2", "g3", "gm4", "gm5", "volume", "area"]:
        assert np.all(np.asarray(getattr(geo, field)) > 0.0), field

    # Volume strictly increasing with rho
    assert np.all(np.diff(np.asarray(geo.volume_face)) > 0.0)

    # Cauchy-Schwarz with the flux-surface-average weights
    gm4 = np.asarray(geo.gm4)
    gm5 = np.asarray(geo.gm5)
    assert np.all(gm4 * gm5 >= 1.0 - 1e-10)
    g0 = np.asarray(geo.g0)
    g1 = np.asarray(geo.g1)
    assert np.all(g1 >= g0**2 * (1.0 - 1e-10))

    # Axis values of the rigorous g2*g3/rho_norm form are zeroed
    assert float(geo.g2g3_over_rhon_face[0]) == 0.0
    assert float(geo.g2g3_over_rhon_hires[0]) == 0.0

    # Triangularity actually threaded into the geometry
    delta_face = np.asarray(geo.delta_face)
    assert delta_face[0] == 0.0
    np.testing.assert_allclose(delta_face[-1], 0.25, rtol=1e-6)


def test_miller_extreme_triangularity_finite():
    # DIII-D stores hold edge triangularities up to 0.9 (the builder's clip),
    # where Sauter's trapped-fraction fit has a negative effective inverse aspect ratio,
    # every geometry field must stay finite there
    geo = build_miller(1.67, 0.58, 2.0, 1.93, 0.9, 0.9, shafranov_shift_norm=0.3)
    for field in GEOMETRY_FIELDS:
        assert np.all(np.isfinite(np.asarray(getattr(geo, field)))), field


@pytest.mark.parametrize(("triangularity_upper", "triangularity_lower"), [(0.9, 0.9), (-0.9, -0.9)])
def test_miller_surfaces_do_not_cross(triangularity_upper, triangularity_lower):
    """The volume between neighboring surfaces equals the integral of vpr for a DIII-D plasma at the triangularity clip

    vpr takes the size of the contour Jacobian, so where two surfaces cross it counts volume that is not there.
    """
    geo = build_miller(1.67, 0.58, 2.0, 1.75, triangularity_upper, triangularity_lower, shafranov_shift_norm=0.3)
    rho_face_norm = np.linspace(0.0, 1.0, N_FACES)
    vpr_face = np.asarray(geo.vpr_face)
    volume_face = np.asarray(geo.volume_face)
    volume_shell_from_vpr = 0.5 * np.diff(rho_face_norm) * (vpr_face[1:] + vpr_face[:-1])
    np.testing.assert_allclose(volume_shell_from_vpr, np.diff(volume_face), rtol=5e-3)


def test_miller_updown_swap_invariant():
    # The parameterization is Z-symmetric, so swapping triangularity_upper and
    # triangularity_lower mirrors the contour about the midplane and all
    # flux-surface-averaged metrics must be unchanged
    geo_a = build_miller(0.85, 0.6, 0.5, 1.7, 0.4, 0.1, shafranov_shift_norm=0.15)
    geo_b = build_miller(0.85, 0.6, 0.5, 1.7, 0.1, 0.4, shafranov_shift_norm=0.15)
    for field in GEOMETRY_FIELDS:
        np.testing.assert_allclose(
            np.asarray(getattr(geo_a, field)),
            np.asarray(getattr(geo_b, field)),
            rtol=1e-6,
            atol=1e-12,
            err_msg=field,
        )


def test_miller_geometry_differentiable():
    def scalar(args):
        R_major, a_minor, B_0, kappa, triangularity_upper, triangularity_lower, axis_fraction, shift_norm, exponent = args
        face_centers, rho_hires_norm = make_mesh()
        geo = build_miller_geometry_jax(
            R_major=R_major,
            a_minor=a_minor,
            B_0=B_0,
            elongation_volumetric=kappa,
            triangularity_upper=triangularity_upper,
            triangularity_lower=triangularity_lower,
            axis_elongation_fraction=axis_fraction,
            shafranov_shift_norm=shift_norm,
            face_centers=face_centers,
            rho_hires_norm_np=rho_hires_norm,
            delta_exponent=exponent,
        )
        return (
            jnp.sum(geo.g1_face)
            + jnp.sum(geo.gm4)
            + jnp.sum(geo.gm5)
            + jnp.sum(geo.volume)
            + jnp.sum(geo.vpr_face)
            + jnp.sum(geo.g2g3_over_rhon_face)
            + jnp.sum(geo.trapped_fraction_face)
        )

    args = tuple(jnp.asarray(v) for v in (0.85, 0.6, 0.5, 1.7, 0.4, 0.1, 0.7, 0.15, 1.0))
    grads = jax.grad(scalar)(args)
    names = (
        "R_major",
        "minor_radius",
        "B_0",
        "elongation",
        "triangularity_upper",
        "triangularity_lower",
        "axis_elongation_fraction",
        "shafranov_shift_norm",
        "delta_exponent",
    )
    for name, grad in zip(names, grads, strict=True):
        assert np.isfinite(float(grad)), name
    # The shape-profile knobs must reach the geometry, a later network can only learn them through these gradients
    for name, grad in zip(names[6:], grads[6:], strict=True):
        assert float(grad) != 0.0, name
    grad_top = float(grads[4])
    grad_bot = float(grads[5])
    assert grad_top != 0.0
    assert grad_bot != 0.0
    # At an up-down asymmetric point the two sensitivities must differ
    assert grad_top != grad_bot


def _torax_config(transport: dict) -> ToraxConfig:
    config_dict = copy.deepcopy(TORAX_CONFIG_BASE)
    config_dict["transport"] = copy.deepcopy(transport)
    return ToraxConfig.from_dict(config_dict)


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


def _solovev_axis_shift(epsilon: float, kappa: float, delta: float, pressure_share: float) -> tuple[float, float]:
    """Axis shift over a and beta_p of the Solov'ev equilibrium bounded by a Miller contour, in units of the major radius

    The equation is R d/dR(1 / R dpsi/dR) + d^2 psi / dZ^2 = -(pressure_share R^2 + 1 - pressure_share),
    solved by a particular solution plus the up-down symmetric polynomial solutions of Cerfon and Freidberg 2010,
    their weights fitted to psi = 0 on the contour.
    """

    def contour(radius, theta):
        sin_theta = np.sin(theta)
        angle_shaped = theta + np.arcsin(delta) * sin_theta
        return radius * np.cos(angle_shaped), radius * kappa * sin_theta

    def homogeneous(x, z):
        R, Z = 1.0 + epsilon * x, epsilon * z
        ln_R = np.log(R)
        solutions = [
            np.ones_like(R),
            R**2,
            Z**2 - R**2 * ln_R,
            R**4 - 4 * R**2 * Z**2,
            2 * Z**4 - 9 * R**2 * Z**2 + 3 * R**4 * ln_R - 12 * R**2 * Z**2 * ln_R,
            R**6 - 12 * R**4 * Z**2 + 8 * R**2 * Z**4,
        ]
        return np.stack(solutions, axis=-1)

    def particular(x, z):
        return -(pressure_share * (1.0 + epsilon * x) ** 4 / 8 + (1.0 - pressure_share) * (epsilon * z) ** 2 / 2)

    theta = np.linspace(0.0, 2.0 * np.pi, 400, endpoint=False)
    x_edge, z_edge = contour(1.0, theta)
    matrix_edge = homogeneous(x_edge, z_edge)
    psi_particular_edge = particular(x_edge, z_edge)
    weights, *_ = np.linalg.lstsq(matrix_edge, -psi_particular_edge, rcond=1e-15)

    x_midplane = np.linspace(-0.5, 0.5, 20001)
    z_midplane = np.zeros_like(x_midplane)
    matrix_midplane = homogeneous(x_midplane, z_midplane)
    psi_midplane = particular(x_midplane, z_midplane) + matrix_midplane @ weights
    idx_axis = np.argmax(psi_midplane)
    shift_norm = x_midplane[idx_axis]

    # Midpoint rule on a (radius, theta) mesh, the area of a cell from the Jacobian at its center
    n_radius = 300
    radius_center = (np.arange(n_radius) + 0.5) / n_radius
    radius_mesh, theta_mesh = np.meshgrid(radius_center, theta, indexing="ij")
    x_cell, z_cell = contour(radius_mesh, theta_mesh)
    dx_dtheta = np.gradient(x_cell, theta, axis=1)
    dz_dtheta = np.gradient(z_cell, theta, axis=1)
    jacobian = (x_cell * dz_dtheta - z_cell * dx_dtheta) / radius_mesh
    area_cell = epsilon**2 * jacobian * (theta[1] - theta[0]) / n_radius
    R_cell = 1.0 + epsilon * x_cell
    matrix_cell = homogeneous(x_cell, z_cell)
    psi_cell = particular(x_cell, z_cell) + matrix_cell @ weights
    current_density = (pressure_share * R_cell**2 + 1.0 - pressure_share) / R_cell
    current = np.sum(current_density * area_cell)
    pressure_mean = pressure_share * np.sum(psi_cell * R_cell * area_cell) / np.sum(R_cell * area_cell)
    perimeter = 2.0 * np.pi * epsilon * np.sqrt(0.5 * (1.0 + kappa**2))
    return shift_norm, 2.0 * pressure_mean * (perimeter / current) ** 2


@pytest.mark.parametrize(
    ("epsilon", "kappa", "delta", "pressure_share", "tolerance"),
    [
        (0.1, 1.0, 0.0, 1.0, 0.001),
        (0.1, 1.6, 0.0, 0.0, 0.001),
        (0.1, 1.6, 0.1, 1.0, 0.001),
        (0.1, 1.6, -0.1, 1.0, 0.001),
        # Shapes of C-Mod and DIII-D, beyond the first order the formula is exact to
        (0.3, 1.5, 0.4, 0.3, 0.01),
        (0.35, 1.8, 0.5, 1.0, 0.01),
    ],
)
def test_shafranov_shift_against_solovev_equilibrium(epsilon, kappa, delta, pressure_share, tolerance):
    """Closed form of the axis shift against an exact solution of the Grad-Shafranov equation on the same contour"""
    shift_solovev, beta_poloidal = _solovev_axis_shift(epsilon, kappa, delta, pressure_share)
    shift_norm = _shafranov_shift_norm(epsilon, kappa, delta, beta_poloidal)
    np.testing.assert_allclose(shift_norm, shift_solovev, atol=tolerance)


@pytest.mark.parametrize("geometry_builder", ["circular", "miller"])
def test_geometry_encloses_reconstruction_volume(geometry_builder):
    """Both geometries of an input enclose V = 2 pi^2 R_geo a^2 kappa_V, for a shifted D shape too"""
    inputs = Inputs(
        ip_MA=1.0,
        b_geo=5.4,
        energy_mhd_MJ=0.13,
        n_e_line_average_1e20=1.5,
        geometric_axis_r=0.68,
        minor_radius=0.22,
        elongation_volumetric=1.5,
        triangularity_upper=0.4,
        triangularity_lower=0.5,
        ds_source_idx=0.0,
        rho=jnp.asarray(RHO_GRID),
    )
    _, face_centers, rho_hires_norm = make_step_fn_and_grid(_gyrobohm_config_dict({}), "gyrobohm")
    coeffs = geometry_shape_coefficients(geometry_builder, inputs, inputs.energy_mhd_MJ)
    geo = build_geometry(geometry_builder, inputs, coeffs, face_centers, rho_hires_norm, delta_exponent=1.0)
    volume_expected_m3 = 2.0 * np.pi**2 * 0.68 * 0.22**2 * 1.5
    np.testing.assert_allclose(np.asarray(geo.volume_face)[-1], volume_expected_m3, rtol=1e-6)
    np.testing.assert_allclose(inputs.volume_m3, volume_expected_m3, rtol=1e-6)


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
    geometry = CIRCULAR_GEOMETRIES["mast_like"]
    geo_miller = build_miller_geometry_jax(
        R_major=jnp.asarray(geometry["R_major"]),
        a_minor=jnp.asarray(geometry["a_minor"]),
        B_0=jnp.asarray(geometry["B_0"]),
        elongation_volumetric=jnp.asarray(geometry["elongation_LCFS"]),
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


def test_torax_network_count_equals_built_networks():
    n_inputs, output_sizes, nn_width, nn_depth = 10, (4, 6, 2), 5, 3
    prng_key = jax.random.PRNGKey(0)
    networks = make_torax_networks(n_inputs, output_sizes, nn_width, nn_depth, prng_key)
    network_arrays = eqx.filter(networks, eqx.is_inexact_array)
    built_parameter_count = sum(leaf.size for leaf in jax.tree.leaves(network_arrays))
    assert torax_networks_parameter_count(n_inputs, output_sizes, nn_width, nn_depth) == built_parameter_count


OUTPUT_DIR = Path(__file__).parents[1] / "test_outputs" / "modules" / "test_torax_common"
CONTOUR_SIGNALS = ("geometric_axis_r", "minor_radius", "elongation", "triangularity_upper", "triangularity_lower", "volume")
# At most this many timeslices of a device, evenly spaced, enough for the spread
MAX_CONTOUR_ROWS = 20000


@pytest.mark.slow
@pytest.mark.parametrize("device", sorted(DEVICE_PATHS))
class TestMillerContourOnStores:
    @figure_theme("dark")
    def test_lcfs_elongation_against_stored_elongation(self, device, request):
        """Compare the contour elongation solved from the plasma volume with the elongation of the reconstructed LCFS"""
        if not DEVICE_PATHS[device].exists():
            pytest.skip(f"No {device} store at {DEVICE_PATHS[device]}")
        ds = load_device_store(device, [*CONTOUR_SIGNALS, "fresh_equilibrium"])
        mask_rows = ds["fresh_equilibrium"].values == 1
        for name in CONTOUR_SIGNALS:
            mask_rows &= np.isfinite(ds[name].values)
        rows = {}
        for name in CONTOUR_SIGNALS:
            values = ds[name].values[mask_rows].astype(np.float64)
            stride = len(values) // MAX_CONTOUR_ROWS + 1
            rows[name] = values[::stride]
        elongation_volumetric = volumetric_elongation(rows["volume"], rows["geometric_axis_r"], rows["minor_radius"])
        batched_elongation = jax.vmap(_miller_lcfs_elongation)
        elongation_solved = batched_elongation(
            rows["geometric_axis_r"], rows["minor_radius"], elongation_volumetric, rows["triangularity_upper"], rows["triangularity_lower"]
        )
        ratio_solved = np.asarray(elongation_solved) / rows["elongation"]
        ratio_volumetric = elongation_volumetric / rows["elongation"]

        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        ratios = {"Miller contour": ratio_solved, "volumetric": ratio_volumetric}
        ratio_histogram(ax, ratios, "elongation / stored LCFS elongation", log_ratio=False)
        save_device_figure(fig, OUTPUT_DIR, request, device, "elongation of the Miller contour with the plasma volume")

        assert abs(np.median(ratio_solved) - 1.0) < abs(np.median(ratio_volumetric) - 1.0)
