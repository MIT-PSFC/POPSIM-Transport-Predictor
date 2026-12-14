import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from scipy.constants import epsilon_0, eV, m_p

from transport_study.modules import plasma_parameters
from transport_study.modules.normalization import (
    CORAL_DEGENERATE_STD_FRAC,
    CORAL_EIGVAL_FLOOR,
    ENGINEERING_SLOTS,
    FEATURE_NORMALIZATIONS,
    FEATURE_SET_SLOTS,
    FEATURE_SETS,
    INPUT_NORMALIZATIONS,
    MIN_CORAL_SHOTS,
    N_FEATURES,
    NORM_INPUT_VARS,
    TAU_REF_S,
    CoralNormalizer,
    InputNormalizer,
    PhysicsNormalizer,
    PhysicsZScoreNormalizer,
    RawNormalizer,
    ZScoreFeatureNormalizer,
    ZScoreNormalizer,
    energy_rate_MW,
    feature_fit_arrays,
    feature_values,
    fit_coral_stats,
    flat_columns,
    logged_feature_vector,
    make_feature_normalizer,
    make_normalizer,
    stored_energy_bohm_time_s,
)
from transport_study.orchestration.organize_data import normalize_domain

RNG = np.random.default_rng(7)
N_DEVICES = 3  # global device registry size, device 2 is never fitted
TARGET_IDX = 1  # the device CORAL aligns the others to


def _toy_dataset(n_shots: int = 6, n_time: int = 40) -> xr.Dataset:
    """Two-device dataset with distinct distributions and a few NaNs.

    Shots split evenly between devices 0 and 1. CORAL fits gate source devices on
    MIN_CORAL_SHOTS distinct shots, so coral tests must request n_shots >= 16.
    The within-device stds are kept well above CORAL_DEGENERATE_STD_FRAC of the target spread,
    so every feature is live and the full-covariance alignment property holds exactly.
    """
    shape = (n_shots, n_time)
    device_of_shot = np.repeat([0, 1], n_shots // 2)

    def _var(mean0, mean1, scale0, scale1):
        vals = np.where(
            device_of_shot[:, None] == 0,
            RNG.normal(mean0, scale0, shape),
            RNG.normal(mean1, scale1, shape),
        )
        return (("shot", "time_idx"), np.abs(vals))

    ds = xr.Dataset(
        {
            "ip_MA": _var(1.0, 0.2, 0.2, 0.1),
            "b_geo": _var(5.0, 1.4, 0.5, 0.5),
            # The field at r0, which the visualization beta of normalize_domain normalizes with
            "b0": _var(5.2, 1.4, 0.5, 0.5),
            "geometric_axis_r": _var(0.68, 0.88, 0.04, 0.04),
            "minor_radius": _var(0.22, 0.25, 0.02, 0.02),
            "elongation": _var(1.6, 1.4, 0.1, 0.1),
            "n_e_line_average_1e20": _var(1.5, 0.5, 0.4, 0.15),
            "power_additional_MW": _var(2.0, 0.5, 0.8, 0.3),
            "energy_mhd_MJ": _var(0.15, 0.02, 0.05, 0.01),
            "ds_source_idx": (("shot",), device_of_shot.astype(float)),
        },
        coords={"shot": np.arange(n_shots)},
    )
    # A NaN row must not poison the statistics
    ds["ip_MA"][0, 0] = np.nan
    return ds


def _sample_inputs(ds: xr.Dataset, shot: int, t: int, device: int) -> InputNormalizer.Inputs:
    return InputNormalizer.Inputs(
        **{var: jnp.asarray(float(ds[var][shot, t])) for var in NORM_INPUT_VARS},
        ds_source_idx=jnp.asarray(float(device)),
    )


def test_raw_is_identity():
    ds = _toy_dataset()
    norm = RawNormalizer()
    inp = _sample_inputs(ds, 1, 3, 0)
    out = norm(inp)
    for var in NORM_INPUT_VARS:
        assert np.isclose(float(getattr(out, var)), float(getattr(inp, var)))


def test_physics_matches_normalize_domain():
    ds = _toy_dataset().assign_coords(ds_source=("shot", np.array(["dev_a"] * 3 + ["dev_b"] * 3)))
    ds_ref = normalize_domain(ds.copy(deep=True), method="physics")

    norm = PhysicsNormalizer()
    for shot, t in [(0, 5), (2, 10), (4, 0)]:
        out = norm(_sample_inputs(ds, shot, t, 0))
        assert np.isclose(float(out.ip_MA), float(ds["ip_MA"][shot, t]))
        assert np.isclose(float(out.b_geo), float(ds_ref["q_star"][shot, t]), rtol=1e-5)
        assert np.isclose(float(out.geometric_axis_r), float(ds_ref["epsilon"][shot, t]), rtol=1e-5)
        assert np.isclose(float(out.minor_radius), float(ds_ref["aB0"][shot, t]), rtol=1e-5)
        assert np.isclose(float(out.elongation), float(ds["elongation"][shot, t]))
        assert np.isclose(float(out.n_e_line_average_1e20), float(ds_ref["f_G"][shot, t]), rtol=1e-5)
        assert np.isclose(float(out.power_additional_MW), float(ds_ref["surface_power_density"][shot, t]), rtol=1e-5)


def _device_outputs(norm: InputNormalizer, ds: xr.Dataset, device: int) -> np.ndarray:
    """(N, N_FEATURES) normalized outputs of every timeslice of one device's shots."""
    rows = []
    for shot in np.flatnonzero(ds["ds_source_idx"].values == device):
        for t in range(ds.sizes["time_idx"]):
            out = norm(_sample_inputs(ds, int(shot), t, device))
            rows.append(out.to_vec())
    return np.array(rows)


@pytest.mark.parametrize("norm_cls", [ZScoreNormalizer, PhysicsZScoreNormalizer])
def test_z_score_standardizes_per_device(norm_cls):
    """Each fitted device comes out at zero mean and unit std, in the raw or the physics feature space."""
    ds = _toy_dataset()
    norm = norm_cls.fit(ds, n_devices=N_DEVICES)

    for device in (0, 1):
        outputs = _device_outputs(norm, ds, device)
        np.testing.assert_allclose(np.nanmean(outputs, axis=0), np.zeros(N_FEATURES), atol=0.05)
        np.testing.assert_allclose(np.nanstd(outputs, axis=0), np.ones(N_FEATURES), atol=0.05)


@pytest.mark.parametrize(("norm_cls", "unfitted_cls"), [(ZScoreNormalizer, RawNormalizer), (PhysicsZScoreNormalizer, PhysicsNormalizer)])
def test_z_score_unfitted_device_passthrough(norm_cls, unfitted_cls):
    """A device absent from the fit keeps the identity stats, so it gets the plain features of its space."""
    ds = _toy_dataset()
    norm = norm_cls.fit(ds, n_devices=N_DEVICES)
    inp = _sample_inputs(ds, 0, 1, device=2)

    np.testing.assert_allclose(norm(inp).to_vec(), unfitted_cls()(inp).to_vec(), rtol=1e-6)


def test_coral_aligns_source_covariance_to_target():
    """Device 0 is recolored to the target device's covariance, the target and the unfitted device pass through."""
    ds = _toy_dataset(n_shots=16, n_time=400)
    norm = CoralNormalizer.fit(ds, n_devices=N_DEVICES, target_idx=TARGET_IDX)

    features = np.column_stack([ds[var].values.ravel() for var in NORM_INPUT_VARS])
    idx = np.repeat(ds["ds_source_idx"].values, ds.sizes["time_idx"])
    valid = ~np.any(np.isnan(features), axis=1)
    cov_target = np.cov(features[valid & (idx == TARGET_IDX)], rowvar=False)

    rows = features[valid & (idx == 0)]
    transformed = (rows - np.asarray(norm.means[0])) @ np.asarray(norm.transforms[0]) + np.asarray(norm.means[0])
    np.testing.assert_allclose(np.cov(transformed, rowvar=False), cov_target, atol=1e-6 * np.abs(cov_target).max())
    # CORAL is second order only, the device keeps its own mean
    np.testing.assert_allclose(transformed.mean(axis=0), rows.mean(axis=0), rtol=1e-9)

    for device in (TARGET_IDX, 2):
        inp = _sample_inputs(ds, 0, 1, device=device)
        out = norm(inp)
        for var in NORM_INPUT_VARS:
            assert np.isclose(float(getattr(out, var)), float(getattr(inp, var)))


def _three_feature_rows(rng, n_shots: int, n_time: int, means: list, stds: list) -> np.ndarray:
    return rng.normal(means, stds, size=(n_shots * n_time, 3))


def test_coral_identity_slots():
    """Identity slots, with device 1 as the target:
    - device 0 is near-constant in feature 1 (std below CORAL_DEGENERATE_STD_FRAC of the target's),
      so feature 1 keeps an identity row and column on device 0 while its live features still align
    - device 2 has healthy spread in feature 1 and aligns in full (the guard is per device)
    - the target is constant in feature 2, which has nothing to align to and stays identity on every device
    """
    rng = np.random.default_rng(11)
    n_shots, n_time = 20, 30
    rows0 = _three_feature_rows(rng, n_shots, n_time, [1.0, 5.0, 2.0], [0.5, 0.001, 0.7])
    rows_target = _three_feature_rows(rng, n_shots, n_time, [2.0, 1.0, 3.0], [0.4, 0.8, 0.0])
    rows2 = _three_feature_rows(rng, n_shots, n_time, [0.0, 2.0, 1.0], [1.0, 2.0, 0.5])
    features = np.concatenate([rows0, rows_target, rows2])
    source_idx = np.repeat([0, 1, 2], n_shots * n_time)
    shot_idx = np.repeat(np.arange(3 * n_shots), n_time)

    stats = fit_coral_stats(features, source_idx, n_devices=3, shot_idx=shot_idx, target_idx=1)
    assert stats is not None
    means, transforms = (np.asarray(arr) for arr in stats)
    cov_target = np.cov(rows_target, rowvar=False)

    np.testing.assert_allclose(transforms[1], np.eye(3))
    for device in (0, 2):
        np.testing.assert_allclose(transforms[device][2, :], np.eye(3)[2])
        np.testing.assert_allclose(transforms[device][:, 2], np.eye(3)[2])
    np.testing.assert_allclose(transforms[0][1, :], np.eye(3)[1])
    np.testing.assert_allclose(transforms[0][:, 1], np.eye(3)[1])

    transformed0 = (rows0 - means[0]) @ transforms[0] + means[0]
    np.testing.assert_allclose(transformed0[:, 1:], rows0[:, 1:])
    np.testing.assert_allclose(np.var(transformed0[:, 0], ddof=1), cov_target[0, 0], rtol=1e-9)
    transformed2 = (rows2 - means[2]) @ transforms[2] + means[2]
    np.testing.assert_allclose(np.cov(transformed2[:, :2], rowvar=False), cov_target[:2, :2], atol=1e-9)


def test_coral_whitening_gain_bounded():
    """No entry of a fitted transform in target-std units (scale[i] * T[i, j] / scale[j]) exceeds ~1/CORAL_DEGENERATE_STD_FRAC,
    even when a source covariance is near-singular from two collinear features that each pass the per-feature guard.
    This pins the CORAL_EIGVAL_FLOOR backstop for non-axis-aligned degeneracy.
    """
    rng = np.random.default_rng(13)
    n_shots, n_time = 20, 30
    n_rows = n_shots * n_time
    base = rng.normal(1.0, 1.0, n_rows)
    rows0 = np.column_stack([base, base + rng.normal(0.0, 0.001, n_rows), rng.normal(0.0, 1.0, n_rows)])
    # The target is well spread in the direction device 0 is degenerate in
    rows_target = _three_feature_rows(rng, n_shots, n_time, [2.0, 0.5, 1.0], [1.0, 1.0, 1.0])
    features = np.concatenate([rows0, rows_target])
    source_idx = np.repeat([0, 1], n_rows)
    shot_idx = np.repeat(np.arange(2 * n_shots), n_time)

    stats = fit_coral_stats(features, source_idx, n_devices=2, shot_idx=shot_idx, target_idx=1)
    assert stats is not None
    _, transforms = (np.asarray(arr) for arr in stats)

    scale = np.std(rows_target, axis=0)
    gains = np.abs(scale[:, None] * transforms / scale[None, :])
    assert np.all(np.isfinite(gains))
    assert gains.max() <= 1.5 / CORAL_DEGENERATE_STD_FRAC
    # The scenario really exercises the cap, device 0 does get whitened hard
    assert gains[0].max() > 5.0


def test_coral_recoloring_stays_full_rank_for_a_collinear_target():
    """A target whose features 0 and 1 are collinear (a rank-deficient covariance, as a few target shots can give)
    still gives a well-spread source device a full-rank transform.
    Unfloored, the target re-coloring C_t^{1/2} has a zero eigenvalue and projects the device onto a plane.
    This pins the CORAL_EIGVAL_FLOOR on the target side, which bounds the smallest singular value in target-std units.
    """
    rng = np.random.default_rng(19)
    n_shots, n_time = 20, 30
    n_rows = n_shots * n_time
    rows0 = _three_feature_rows(rng, n_shots, n_time, [1.0, 2.0, 0.5], [1.0, 1.5, 0.7])
    target_base = rng.normal(2.0, 0.5, n_rows)
    rows_target = np.column_stack([target_base, 2.0 * target_base + 1.0, rng.normal(1.0, 0.3, n_rows)])
    features = np.concatenate([rows0, rows_target])
    source_idx = np.repeat([0, 1], n_rows)
    shot_idx = np.repeat(np.arange(2 * n_shots), n_time)

    stats = fit_coral_stats(features, source_idx, n_devices=2, shot_idx=shot_idx, target_idx=1)
    assert stats is not None
    _, transforms = (np.asarray(arr) for arr in stats)

    scale = np.std(rows_target, axis=0)
    transform_target_units = scale[:, None] * transforms[0] / scale[None, :]
    singular_values = np.linalg.svd(transform_target_units, compute_uv=False)
    assert singular_values.min() > 0.1 * np.sqrt(CORAL_EIGVAL_FLOOR)


def test_coral_shot_gates():
    """Source devices need MIN_CORAL_SHOTS distinct shots, the target needs only one:
    - a source with 1 shot of 1000 timeslices keeps the identity transform
    - a source with MIN_CORAL_SHOTS shots of a few slices each is fitted, against a 1-shot target
    - no target rows, or a target without spread (a single timeslice), returns None
    """
    rng = np.random.default_rng(17)

    def block(n_shots: int, n_time: int, first_shot: int, device: int, stds: list) -> tuple:
        rows = _three_feature_rows(rng, n_shots, n_time, [1.0, 2.0, 0.5], stds)
        return rows, np.full(n_shots * n_time, device), np.repeat(np.arange(first_shot, first_shot + n_shots), n_time)

    blocks = [
        block(1, 1000, 0, 0, [0.5, 1.0, 0.3]),
        block(MIN_CORAL_SHOTS, 5, 1, 1, [1.0, 2.0, 0.6]),
        block(1, 50, 100, 2, [0.2, 0.4, 0.1]),
    ]
    features, source_idx, shot_idx = (np.concatenate(parts) for parts in zip(*blocks, strict=True))
    stats = fit_coral_stats(features, source_idx, n_devices=3, shot_idx=shot_idx, target_idx=2)
    assert stats is not None
    means, transforms = (np.asarray(arr) for arr in stats)
    np.testing.assert_allclose(transforms[0], np.eye(3))
    np.testing.assert_allclose(means[0], np.zeros(3))
    assert not np.allclose(transforms[1], np.eye(3), atol=0.01)

    mask_without_target = source_idx != 2
    assert (
        fit_coral_stats(features[mask_without_target], source_idx[mask_without_target], 3, shot_idx[mask_without_target], target_idx=2)
        is None
    )
    mask_one_target_row = mask_without_target | (np.arange(len(source_idx)) == np.flatnonzero(source_idx == 2)[0])
    assert (
        fit_coral_stats(features[mask_one_target_row], source_idx[mask_one_target_row], 3, shot_idx[mask_one_target_row], target_idx=2)
        is None
    )


def _assert_same_layout(identity, fitted):
    """Same class, pytree structure, and array shapes and dtypes, so fitted buffers restore into the identity instance."""
    assert type(identity) is type(fitted)
    assert jax.tree.structure(identity) == jax.tree.structure(fitted)
    identity_leaves = jax.tree.leaves(eqx.filter(identity, eqx.is_array))
    fitted_leaves = jax.tree.leaves(eqx.filter(fitted, eqx.is_array))
    assert [(leaf.shape, leaf.dtype) for leaf in identity_leaves] == [(leaf.shape, leaf.dtype) for leaf in fitted_leaves]


@pytest.mark.parametrize("method", INPUT_NORMALIZATIONS)
def test_normalizer_without_data_matches_fitted_layout(method):
    """A transfer case builds its normalizer without data and restores the pretrain statistics into it."""
    ds = _toy_dataset(n_shots=2 * MIN_CORAL_SHOTS)

    identity = make_normalizer(method, train_ds=None, n_devices=N_DEVICES, target_idx=TARGET_IDX)
    fitted = make_normalizer(method, train_ds=ds, n_devices=N_DEVICES, target_idx=TARGET_IDX)

    _assert_same_layout(identity, fitted)


@pytest.mark.parametrize("method", FEATURE_NORMALIZATIONS)
def test_feature_normalizer_without_data_matches_fitted_layout(method):
    ds = _toy_dataset(n_shots=2 * MIN_CORAL_SHOTS)
    fit_data = feature_fit_arrays(ds, flat_columns(ds, NORM_INPUT_VARS))

    identity = make_feature_normalizer(method, None, N_DEVICES, N_FEATURES, TARGET_IDX)
    fitted = make_feature_normalizer(method, fit_data, N_DEVICES, N_FEATURES, TARGET_IDX)

    _assert_same_layout(identity, fitted)


@pytest.mark.parametrize("method", ["raw", "physics", "zscore", "physics-zscore"])
def test_energy_rate_scale_inverts_the_energy_slot(method):
    """One unit of the mlp's NN output is one unit of its normalized stored energy per time unit.

    The time unit is TAU_REF_S where the method normalizes the energy, 1 s where it stays in MJ (raw, MW out).
    """
    ds = _toy_dataset()
    normalizer = make_normalizer(method, train_ds=ds, n_devices=N_DEVICES, target_idx=TARGET_IDX, with_energy=True)
    time_unit_s = 1.0 if method == "raw" else TAU_REF_S
    for shot, device in [(0, 0), (4, 1)]:
        inputs = _sample_inputs(ds, shot, 3, device)
        energy_mhd_MJ = float(ds["energy_mhd_MJ"][shot, 3])

        slot_per_MJ = jax.grad(lambda energy, inputs=inputs: normalizer.normalize_with_energy(inputs, energy)[N_FEATURES])(energy_mhd_MJ)
        energy_rate_scale = normalizer.energy_rate_scale(inputs)

        assert float(slot_per_MJ * energy_rate_scale * time_unit_s) == pytest.approx(1.0, rel=1e-6)


def test_physics_energy_slot_is_beta_n():
    """The physics methods see the stored energy as beta_N, b_geo standing in for b0."""
    ds = _toy_dataset()
    inputs = _sample_inputs(ds, 1, 3, 0)
    energy_mhd_MJ = float(ds["energy_mhd_MJ"][1, 3])
    volume_m3 = plasma_parameters.volume_approx(inputs.geometric_axis_r, inputs.minor_radius, inputs.elongation)
    beta_n = plasma_parameters.beta_tor_norm_from_energy_mhd_MJ(energy_mhd_MJ, volume_m3, inputs.minor_radius, inputs.b_geo, inputs.ip_MA)

    energy_slot = PhysicsNormalizer().normalize_with_energy(inputs, energy_mhd_MJ)[N_FEATURES]

    assert float(energy_slot) == pytest.approx(float(beta_n), rel=1e-6)


def test_make_normalizer_rejects_unknown():
    with pytest.raises(ValueError, match="Unknown normalization method"):
        make_normalizer("bogus", train_ds=None, n_devices=N_DEVICES, target_idx=TARGET_IDX)


def test_stats_are_arrays_not_trainable_by_selectors():
    """Stats live in the pytree (checkpointable) but must never be selected as trainable.

    The env/TRB trainable selectors pick module.nn leaves explicitly. This test
    guards the contract those selectors rely on: the stats arrays are inexact
    array leaves, so any selector using a broad eqx.filter WOULD pick them up.
    """
    ds = _toy_dataset()
    norm = CoralNormalizer.fit(ds, n_devices=N_DEVICES, target_idx=TARGET_IDX)
    leaves = eqx.filter(norm, eqx.is_inexact_array)
    # Both stats arrays are pytree leaves (they checkpoint/restore with the model)
    assert leaves.means is not None
    assert leaves.transforms is not None


def test_zscore_feature_normalizer_standardizes_per_device():
    """Each fitted device comes out at zero mean and unit std per feature, an unfitted device passes through."""
    rng = np.random.default_rng(3)
    features = np.concatenate([rng.normal([1.0, -2.0], [0.5, 3.0], (200, 2)), rng.normal([4.0, 0.0], [2.0, 0.1], (100, 2))])
    source_idx = np.repeat([0, 1], [200, 100])
    norm = ZScoreFeatureNormalizer.fit_from_features(features, source_idx, n_devices=N_DEVICES)

    normalized = np.asarray(jax.vmap(norm)(jnp.asarray(features), jnp.asarray(source_idx)))
    for device in (0, 1):
        device_rows = normalized[source_idx == device]
        np.testing.assert_allclose(device_rows.mean(axis=0), 0.0, atol=1e-5)
        np.testing.assert_allclose(device_rows.std(axis=0), 1.0, atol=1e-5)
    np.testing.assert_allclose(norm(jnp.asarray(features[0]), 2), features[0], rtol=1e-6)


def test_feature_fit_arrays_drops_unattributed_rows():
    """Rows without a device index (NaN padding of a concatenation) are dropped, the rest stay aligned with their device and shot."""
    ds = _toy_dataset(n_shots=4, n_time=3)
    ds["ds_source_idx"][1] = np.nan
    features = flat_columns(ds, ["ip_MA", "b_geo"])

    kept_features, source_idx, shot_idx = feature_fit_arrays(ds, features)

    mask_attributed = np.repeat(ds["shot"].values != 1, ds.sizes["time_idx"])
    np.testing.assert_array_equal(kept_features, features[mask_attributed])
    np.testing.assert_array_equal(shot_idx, np.repeat([0, 2, 3], ds.sizes["time_idx"]))
    np.testing.assert_array_equal(source_idx, np.repeat(ds["ds_source_idx"].values[[0, 2, 3]], ds.sizes["time_idx"]).astype(int))


# Ranges of the 8 engineering inputs over the four devices, in the order of ENGINEERING_SLOTS
ENGINEERING_RANGES = ((0.1, 1.2), (0.5, 7.5), (0.65, 1.7), (0.2, 0.6), (1.2, 1.8), (0.1, 2.5), (0.5, 12.0), (0.005, 0.8))
N_PLASMAS = 16


def _random_plasmas() -> jnp.ndarray:
    """Heated plasmas as rows of the 8 engineering inputs, each input log-uniform over its range"""
    rng = np.random.default_rng(11)
    log_ranges = np.log(ENGINEERING_RANGES)
    log_inputs = rng.uniform(log_ranges[:, 0], log_ranges[:, 1], size=(N_PLASMAS, len(ENGINEERING_SLOTS)))
    return jnp.exp(log_inputs)


def _logged_features(engineering_inputs: jnp.ndarray, feature_set: str) -> jnp.ndarray:
    """Return the vector a network reads at one row of the 8 engineering inputs, the wall flag at 1"""
    inputs = dict(zip(ENGINEERING_SLOTS, engineering_inputs, strict=True))
    slot_values = feature_values(feature_set, **inputs, wall_flag=1.0)
    return logged_feature_vector(slot_values)


def test_bohm_slots_at_iter_baseline():
    """Every slot of the Bohm sets at the ITER Q = 10 point of Verdoolaege et al. 2021 section 3.2, against values worked by hand

    n = 9.06e19 [m^-3] and T = 8.6 [keV] at Ip 15 [MA], B_t 5.3 [T], R_geo 6.2 [m], a 2.0 [m], kappa_V 1.7, with 50 [MW] of power.
    The paper gives beta_t 2.24 percent, and nu* 0.014 at q_cyl 1.94, which the slot takes at q_star instead.
    rho* is at M = 2, the paper quotes 0.20 [1e-2] at M_eff = 2.5.
    """
    ip_MA, b_geo, geometric_axis_r, minor_radius, elongation_volumetric = 15.0, 5.3, 6.2, 2.0, 1.7
    n_e_1e20, temperature_keV, power_MW = 0.906, 8.6, 50.0
    volume_m3 = 2.0 * np.pi**2 * geometric_axis_r * minor_radius**2 * elongation_volumetric
    energy_mhd_MJ = 3.0 * n_e_1e20 * 1e20 * temperature_keV * 1e3 * eV * volume_m3 / 1e6
    epsilon = minor_radius / geometric_axis_r
    q_cyl = 5.0 * minor_radius**2 * b_geo * elongation_volumetric / (geometric_axis_r * ip_MA)
    shaping_over_elongation = (1.0 + elongation_volumetric**2) / (2.0 * elongation_volumetric)
    aspect_ratio_term = (1.17 - 0.65 * epsilon) / (1.0 - epsilon**2) ** 2
    q_star = q_cyl * shaping_over_elongation * aspect_ratio_term
    bohm_time_s = 16.0 * minor_radius**2 * b_geo / (temperature_keV * 1e3)

    inputs = (ip_MA, b_geo, geometric_axis_r, minor_radius, elongation_volumetric, n_e_1e20, power_MW, energy_mhd_MJ)
    slot_values = {}
    for feature_set in ("normalized-fgw", "normalized-debye", "normalized-atomic-metal"):
        set_values = feature_values(feature_set, *inputs, wall_flag=1.0)
        assert tuple(set_values) == FEATURE_SET_SLOTS[feature_set]
        slot_values.update(set_values)

    expected = {
        "q_star": (q_star, 1e-6),
        "epsilon": (epsilon, 1e-6),
        "elongation_volumetric": (elongation_volumetric, 1e-6),
        "rho_star_percent": (100.0 * np.sqrt(2.0 * m_p * 2.0 * temperature_keV * 1e3 / eV) / (b_geo * minor_radius), 1e-6),
        "nu_star": (0.014 * q_star / 1.94, 0.04),
        "beta_t_percent": (2.24, 0.005),
        "bohm_heating_rate": (bohm_time_s * power_MW / energy_mhd_MJ, 1e-6),
        "greenwald_fraction": (n_e_1e20 * np.pi * minor_radius**2 / ip_MA, 1e-6),
        "debye_length_over_minor_radius": (np.sqrt(epsilon_0 * temperature_keV * 1e3 / (n_e_1e20 * 1e20 * eV)) / minor_radius, 1e-6),
        "temperature_over_rydberg": (temperature_keV * 1e3 / 13.6057, 1e-5),
        "wall_flag": (1.0, 0.0),
    }
    assert set(slot_values) == set(expected)
    for slot, (expected_value, rtol) in expected.items():
        np.testing.assert_allclose(slot_values[slot], expected_value, rtol=rtol, err_msg=slot)
    bohm_time_computed_s = stored_energy_bohm_time_s(energy_mhd_MJ, n_e_1e20, b_geo, geometric_axis_r, minor_radius, elongation_volumetric)
    np.testing.assert_allclose(bohm_time_computed_s, bohm_time_s, rtol=1e-6)
    # The heating slot and the conversion of the output share one time unit:
    # a network output of the slot less tau_B / tau_E is the energy balance dW/dt = P - W / tau_E
    confinement_time_s = 3.7
    bohm_rate = slot_values["bohm_heating_rate"] - bohm_time_s / confinement_time_s
    energy_rate = energy_rate_MW(bohm_rate, energy_mhd_MJ, bohm_time_s)
    np.testing.assert_allclose(energy_rate, power_MW - energy_mhd_MJ / confinement_time_s, rtol=1e-6)


@pytest.mark.parametrize(
    ("feature_set", "expected_rank"),
    [("engineering", 8), ("normalized-fgw", 8), ("normalized-debye", 8), ("normalized-atomic", 8), ("dimensionless", 7)],
)
def test_feature_set_spans_input_directions(feature_set, expected_rank):
    """The 7 dimensionless slots leave one direction of the 8 inputs out, and each eighth slot restores it"""

    def _features_of_log_inputs(log_inputs):
        engineering_inputs = jnp.exp(log_inputs)
        return _logged_features(engineering_inputs, feature_set)

    jacobian_fn = jax.jacfwd(_features_of_log_inputs)
    log_plasmas = jnp.log(_random_plasmas())
    jacobians = jax.vmap(jacobian_fn)(log_plasmas)
    ranks = np.linalg.matrix_rank(np.asarray(jacobians), tol=1e-6)
    np.testing.assert_array_equal(ranks, expected_rank)


@pytest.mark.parametrize("feature_set", FEATURE_SETS)
def test_ohmic_plasma_features_and_gradients_finite(feature_set):
    """No slot is logged or divided by the power, which is 0 in an ohmic plasma"""
    plasmas = _random_plasmas()
    power_idx = ENGINEERING_SLOTS.index("power_MW")
    ohmic_plasmas = plasmas.at[:, power_idx].set(0.0)
    features = jax.vmap(_logged_features, in_axes=(0, None))(ohmic_plasmas, feature_set)
    jacobian_fn = jax.jacfwd(_logged_features)
    jacobians = jax.vmap(jacobian_fn, in_axes=(0, None))(ohmic_plasmas, feature_set)
    assert np.isfinite(features).all()
    assert np.isfinite(jacobians).all()
    # The batched call with a scalar wall flag gives the rows of the per-plasma calls
    slot_values = feature_values(feature_set, *ohmic_plasmas.T, wall_flag=1.0)
    features_batched = logged_feature_vector(slot_values)
    np.testing.assert_allclose(features_batched, features, rtol=1e-6)
