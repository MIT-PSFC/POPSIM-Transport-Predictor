import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from scipy.constants import epsilon_0, eV, m_p

from transport_study.modules.normalization import (
    CORAL_DEGENERATE_STD_FRAC,
    CORAL_EIGVAL_FLOOR,
    EMBEDDING_FEATURE_SET,
    FEATURE_SET_SLOTS,
    FEATURE_SETS,
    MEASURED_INPUT_VARS,
    MIN_CORAL_SHOTS,
    MODEL_FAMILIES,
    NORM_INPUT_VARS,
    STAT_STAGES,
    InputNormalizer,
    energy_rate_MW,
    family_features,
    feature_fit_arrays,
    feature_name,
    feature_values,
    fit_coral_stats,
    fit_offsets_and_scales,
    flat_columns,
    make_feature_normalizer,
    make_normalizer,
    stored_energy_bohm_time_s,
)
from transport_study.modules.profile_predictor.module import Inputs as ProfileInputs
from transport_study.modules.transport_predictor.module import Inputs as TransportInputs
from transport_study.orchestration.organize_data import (
    STAT_STAGE_SUFFIXES,
    normalize_domain,
)

RNG = np.random.default_rng(7)
# Global device registry in index order, device 2 is never fitted
DEVICE_NAMES = ("mast", "cmod", "tcv")
N_DEVICES = len(DEVICE_NAMES)
TARGET_IDX = 1  # the device CORAL aligns the others to
INPUTS_BY_FAMILY = {"power_balance": InputNormalizer.Inputs, "profile": ProfileInputs, "transport": TransportInputs}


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
            "geometric_axis_r": _var(0.68, 0.88, 0.04, 0.04),
            "minor_radius": _var(0.22, 0.25, 0.02, 0.02),
            "elongation_volumetric": _var(1.6, 1.4, 0.1, 0.1),
            "n_e_line_average_1e20": _var(1.5, 0.5, 0.4, 0.15),
            "power_additional_MW": _var(2.0, 0.5, 0.8, 0.3),
            "energy_mhd_MJ": _var(0.15, 0.03, 0.03, 0.006),
            "triangularity_upper": _var(0.4, 0.3, 0.08, 0.06),
            "triangularity_lower": _var(0.5, 0.2, 0.08, 0.05),
            "ds_source_idx": (("shot",), device_of_shot.astype(float)),
        },
        coords={"shot": np.arange(n_shots)},
    )
    # A NaN row must not poison the statistics
    ds["ip_MA"][0, 0] = np.nan
    return ds


def _timeslice_features(norm: InputNormalizer, ds: xr.Dataset, shots_of_device: int, as_device: int) -> np.ndarray:
    """(N, F) outputs of a normalizer over every timeslice of the shots of one device, at the measured stored energy

    as_device is the device index the normalizer is told, which selects the statistics and the number of the device embedding.
    """
    ds_device = ds.isel(shot=np.flatnonzero(ds["ds_source_idx"].values == shots_of_device))
    input_vars = MEASURED_INPUT_VARS[norm.model_family]
    columns = flat_columns(ds_device, input_vars)
    input_values = {var: jnp.asarray(columns[:, column_idx]) for column_idx, var in enumerate(input_vars)}
    energy_column = flat_columns(ds_device, ["energy_mhd_MJ"])[:, 0]
    energy_mhd_MJ = jnp.asarray(energy_column)
    if norm.model_family == "profile":
        input_values["energy_mhd_MJ"] = energy_mhd_MJ
        input_values["rho"] = jnp.zeros((len(columns), 1))
    inputs = INPUTS_BY_FAMILY[norm.model_family](**input_values, ds_source_idx=jnp.full(len(columns), float(as_device)))
    features = jax.vmap(norm)(inputs, energy_mhd_MJ)
    return np.asarray(features)


@pytest.mark.parametrize("feature_set", ["engineering", "dimensionless-fgw"])
def test_z_score_standardizes_per_device(feature_set):
    """Each fitted device comes out at zero mean and unit std in every slot: the fit sees the vector the network reads"""
    ds = _toy_dataset()
    norm = make_normalizer("power_balance", feature_set, "zscore-local", ds, DEVICE_NAMES, TARGET_IDX, prng_seed=0)

    for device in (0, 1):
        features = _timeslice_features(norm, ds, device, device)
        np.testing.assert_allclose(np.nanmean(features, axis=0), 0.0, atol=1e-6)
        np.testing.assert_allclose(np.nanstd(features, axis=0), 1.0, atol=1e-6)


@pytest.mark.parametrize("feature_set", ["engineering", "dimensionless-fgw"])
def test_z_score_unfitted_device_passthrough(feature_set):
    """A device absent from the fit keeps the identity statistics, so it gets the plain features of its set"""
    ds = _toy_dataset()
    norm = make_normalizer("power_balance", feature_set, "zscore-local", ds, DEVICE_NAMES, TARGET_IDX, prng_seed=0)
    norm_plain = make_normalizer("power_balance", feature_set, "none", ds, DEVICE_NAMES, TARGET_IDX, prng_seed=0)

    features = _timeslice_features(norm, ds, 0, 2)
    features_plain = _timeslice_features(norm_plain, ds, 0, 2)

    # The identity of the stage none is a matrix product, which spreads a NaN slot over its row
    mask_complete = np.all(np.isfinite(features), axis=1)
    np.testing.assert_allclose(features[mask_complete], features_plain[mask_complete], rtol=1e-6)


def test_impute_statistics_against_hand_count():
    """Offset at the 10th percentile and scale at the median standard deviation within a shot, on 2 devices whose shot numbers overlap

    Device 0 has 3 shots of 10 rows, 0 to 9 times the step 1, 2, and 4 of the shot, device 1 one shot of 40 rows at step 3.
    The median shot of device 0 is that of step 2, and with every row alike the median of the 4 shots is the lower middle one, step 2 again.
    A share of 0.6 gives device 1 more than half of the shot weight, so its step sets the pooled scale,
    while the share over its many rows would leave it less than half.
    """
    ramp = np.arange(10.0)
    features = np.concatenate([ramp, 2.0 * ramp, 4.0 * ramp, np.tile(3.0 * ramp, 4)])[:, np.newaxis]
    source_idx = np.repeat([0, 0, 0, 1], [10, 10, 10, 40])
    shot_idx = np.repeat([7, 8, 9, 7], [10, 10, 10, 40])
    ramp_std = ramp.std()

    offsets, scales = fit_offsets_and_scales("impute-local", features, source_idx, shot_idx, 3, None)
    # The third smallest of the 30 rows of device 0 (0, 0, 0, 1, 2, 2, ...), and the fourth smallest of the 40 rows of device 1
    np.testing.assert_allclose(offsets[:, 0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(scales[:, 0], [2.0 * ramp_std, 3.0 * ramp_std, 1.0])

    shifted_features = features + 5.0
    offsets, scales = fit_offsets_and_scales("impute-global", shifted_features, source_idx, shot_idx, 3, None)
    np.testing.assert_allclose(offsets[:, 0], 5.0)
    np.testing.assert_allclose(scales[:, 0], 2.0 * ramp_std)
    device_shares = np.array([0.4, 0.6, np.nan])
    _, scales = fit_offsets_and_scales("impute-global", shifted_features, source_idx, shot_idx, 3, device_shares)
    np.testing.assert_allclose(scales[:, 0], 3.0 * ramp_std)


def test_impute_offset_tenth_percentile():
    features = np.arange(1.0, 101.0)[:, np.newaxis]
    offsets, _ = fit_offsets_and_scales("impute-local", features, np.zeros(100, dtype=int), np.zeros(100), 1, None)
    np.testing.assert_allclose(offsets, 10.0)


def test_impute_offset_follows_device_shares():
    """90 rows at 0 hold the 10th percentile of 100 rows, but not once their device has only 5 percent of the weight"""
    features = np.concatenate([np.zeros(90), np.arange(1.0, 11.0)])[:, np.newaxis]
    source_idx = np.repeat([0, 1], [90, 10])
    device_shares = np.array([0.05, 0.95])

    offsets_unweighted, _ = fit_offsets_and_scales("impute-global", features, source_idx, source_idx, 2, None)
    offsets_weighted, _ = fit_offsets_and_scales("impute-global", features, source_idx, source_idx, 2, device_shares)

    np.testing.assert_allclose(offsets_unweighted, 0.0)
    np.testing.assert_allclose(offsets_weighted, 1.0)


def test_constant_slots_keep_finite_scale():
    """A slot that is constant in most shots takes the standard deviation of all its rows, and a constant slot the scale 1

    The second slot repeats a value whose mean is off by rounding, so its standard deviation is not exactly 0.
    """
    mostly_ohmic = np.zeros((5, 20))
    mostly_ohmic[4, 10:] = 3.0
    features = np.column_stack([mostly_ohmic.ravel(), np.full(100, 0.1 + 0.2)])
    source_idx = np.zeros(100, dtype=int)
    shot_idx = np.repeat(np.arange(5), 20)
    for stat_stage in STAT_STAGES[1:-1]:
        _, scales = fit_offsets_and_scales(stat_stage, features, source_idx, shot_idx, 1, None)
        np.testing.assert_allclose(scales[0], [mostly_ohmic.std(), 1.0], err_msg=stat_stage)


def test_global_z_score_takes_device_shares_and_reaches_unfitted_device():
    """One mean and standard deviation for every device, the weighted ones of the rows of both fitted devices"""
    rng = np.random.default_rng(23)
    rows_0 = rng.normal(1.0, 0.5, 200)
    rows_1 = rng.normal(4.0, 2.0, 50)
    features = np.concatenate([rows_0, rows_1])[:, np.newaxis]
    features[3] = np.nan
    source_idx = np.repeat([0, 1], [200, 50])
    shot_idx = np.arange(250)
    rows_0 = np.delete(rows_0, 3)

    device_shares = np.array([1 / 3, 2 / 3, np.nan])
    offsets, scales = fit_offsets_and_scales("zscore-global", features, source_idx, shot_idx, 3, device_shares)

    # A share of 2/3 counts every row of device 1 eight times, 400 rows against the 200 of device 0
    rows_repeated = np.concatenate([rows_0, np.repeat(rows_1, 8)])
    np.testing.assert_allclose(offsets[:, 0], rows_repeated.mean())
    np.testing.assert_allclose(scales[:, 0], rows_repeated.std())


def test_device_embedding_one_number_per_device():
    """The last input of the embedding set is a number of the device alone, the others are the dimensionless slots after the stat stage

    The embedding is the one trained part of the normalizer, and no other feature set holds one.
    """
    ds = _toy_dataset()
    norm = make_normalizer("power_balance", EMBEDDING_FEATURE_SET, "zscore-local", ds, DEVICE_NAMES, TARGET_IDX, prng_seed=0)
    norm_zero = make_normalizer("power_balance", "dimensionless-zero", "zscore-local", ds, DEVICE_NAMES, TARGET_IDX, prng_seed=0)
    device_numbers = []
    for device in range(N_DEVICES):
        features = _timeslice_features(norm, ds, 1, device)
        features_zero = _timeslice_features(norm_zero, ds, 1, device)
        assert features.shape[1] == norm.n_features == features_zero.shape[1]
        np.testing.assert_allclose(features[:, :-1], features_zero[:, :-1], rtol=1e-12)
        np.testing.assert_array_equal(features[:, -1], features[0, -1])
        device_numbers.append(features[0, -1])
    assert len(set(device_numbers)) == N_DEVICES

    embedding_arrays = eqx.filter(norm.device_embedding, eqx.is_inexact_array)
    trained_ids = {id(leaf) for leaf in norm.trainable_leaves()}
    assert trained_ids == {id(leaf) for leaf in jax.tree.leaves(embedding_arrays)}
    assert norm_zero.trainable_leaves() == []


def test_coral_aligns_source_covariance_to_target():
    """Device 0 is recolored to the covariance of the target device, the target and the unfitted device pass through"""
    ds = _toy_dataset(n_shots=16, n_time=400)
    norm = make_normalizer("power_balance", "engineering", "coral", ds, DEVICE_NAMES, TARGET_IDX, prng_seed=0)
    norm_plain = make_normalizer("power_balance", "engineering", "none", ds, DEVICE_NAMES, TARGET_IDX, prng_seed=0)

    features_source = _timeslice_features(norm_plain, ds, 0, 0)
    features_target = _timeslice_features(norm_plain, ds, TARGET_IDX, TARGET_IDX)
    cov_target = np.cov(features_target, rowvar=False)

    aligned = _timeslice_features(norm, ds, 0, 0)
    mask_complete = np.all(np.isfinite(features_source), axis=1)
    np.testing.assert_allclose(np.cov(aligned[mask_complete], rowvar=False), cov_target, atol=1e-6 * np.abs(cov_target).max())
    # CORAL is second order only, the device keeps its mean
    np.testing.assert_allclose(aligned[mask_complete].mean(axis=0), features_source[mask_complete].mean(axis=0), rtol=1e-9)

    np.testing.assert_allclose(_timeslice_features(norm, ds, TARGET_IDX, TARGET_IDX), features_target, rtol=1e-9)
    np.testing.assert_allclose(_timeslice_features(norm, ds, TARGET_IDX, 2), features_target, rtol=1e-9)


@pytest.mark.parametrize("stat_stage", ["none", "zscore-local"])
def test_network_energy_rate_closes_energy_balance(stat_stage):
    """A Bohm network output of the heating slot less tau_B / tau_E is dW/dt = P_aux - W / tau_E, whatever the stat stage,

    and an engineering network output is dW/dt [MW] itself.
    """
    ds = _toy_dataset()
    norm = make_normalizer("power_balance", "dimensionless-fgw", stat_stage, ds, DEVICE_NAMES, TARGET_IDX, prng_seed=0)
    norm_engineering = make_normalizer("power_balance", "engineering", stat_stage, ds, DEVICE_NAMES, TARGET_IDX, prng_seed=0)
    inputs = InputNormalizer.Inputs(**{var: float(ds[var][1, 3]) for var in NORM_INPUT_VARS}, ds_source_idx=0.0)
    energy_mhd_MJ = float(ds["energy_mhd_MJ"][1, 3])
    confinement_time_s = 0.04
    bohm_time_s = stored_energy_bohm_time_s(
        energy_mhd_MJ,
        inputs.n_e_line_average_1e20,
        inputs.b_geo,
        inputs.geometric_axis_r,
        inputs.minor_radius,
        inputs.elongation_volumetric,
    )
    network_output = bohm_time_s * inputs.power_additional_MW / energy_mhd_MJ - bohm_time_s / confinement_time_s

    energy_rate = norm.network_energy_rate_MW(network_output, inputs, energy_mhd_MJ)

    np.testing.assert_allclose(energy_rate, inputs.power_additional_MW - energy_mhd_MJ / confinement_time_s, rtol=1e-9)
    assert norm_engineering.network_energy_rate_MW(-3.0, inputs, energy_mhd_MJ) == -3.0


@pytest.mark.parametrize("feature_set", ["engineering", "dimensionless-debye"])
@pytest.mark.parametrize("model_family", MODEL_FAMILIES)
def test_normalize_domain_matches_normalizer(model_family, feature_set):
    """Data visualization shows the vector the networks of each family read, slot by slot, before and after the stat stage"""
    ds = _toy_dataset()
    device_of_shot = ds["ds_source_idx"].values.astype(int)
    ds = ds.assign_coords(ds_source=("shot", np.array(DEVICE_NAMES)[device_of_shot]))
    slot_names = [feature_name(slot) for slot in FEATURE_SET_SLOTS[model_family][feature_set]]

    # CORAL needs the target device of a study config
    for stat_stage in STAT_STAGES[:-1]:
        suffix = STAT_STAGE_SUFFIXES.get(stat_stage, "")
        ds_visualized = normalize_domain(ds.copy(deep=True), feature_set, stat_stage, model_family)
        norm = make_normalizer(model_family, feature_set, stat_stage, ds, DEVICE_NAMES, TARGET_IDX, prng_seed=0)
        for device in (0, 1):
            features = _timeslice_features(norm, ds, device, device)
            ds_device = ds_visualized.isel(shot=np.flatnonzero(device_of_shot == device))
            visualized = flat_columns(ds_device, [f"{name}{suffix}" for name in slot_names])
            mask_complete = np.all(np.isfinite(features), axis=1)
            np.testing.assert_allclose(visualized[mask_complete], features[mask_complete], rtol=1e-6, atol=1e-9)


def test_stat_fits_ignore_entries_not_finite():
    """An infinite feature, the logarithm of a slot at 0, leaves the statistics those of the finite entries"""
    rng = np.random.default_rng(5)
    n_shots, n_time = 2 * MIN_CORAL_SHOTS, 30
    features = np.concatenate([_three_feature_rows(rng, n_shots, n_time, [1.0, 5.0, 2.0], [0.5, 1.0, 0.7]) for _ in range(2)])
    source_idx = np.repeat([0, 1], n_shots * n_time)
    shot_idx = np.repeat(np.arange(2 * n_shots), n_time)
    features_with_infinity = features.copy()
    features_with_infinity[3, 1] = -np.inf
    mask_finite_rows = np.arange(len(features)) != 3

    offsets, scales = fit_offsets_and_scales("zscore-local", features_with_infinity, source_idx, shot_idx, 2, None)
    np.testing.assert_allclose(offsets[0, 1], features[mask_finite_rows & (source_idx == 0), 1].mean(), rtol=1e-6)
    np.testing.assert_allclose(offsets[0, 0], features[source_idx == 0, 0].mean(), rtol=1e-6)
    assert np.isfinite(scales).all()

    stats = fit_coral_stats(features_with_infinity, source_idx, 2, shot_idx, target_idx=1)
    stats_finite_rows = fit_coral_stats(
        features[mask_finite_rows], source_idx[mask_finite_rows], 2, shot_idx[mask_finite_rows], target_idx=1
    )
    assert stats is not None and stats_finite_rows is not None
    for fitted, expected in zip(stats, stats_finite_rows, strict=True):
        np.testing.assert_allclose(fitted, expected, rtol=1e-9)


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


@pytest.mark.parametrize("stat_stage", STAT_STAGES)
@pytest.mark.parametrize("feature_set", ["engineering", "dimensionless-zero", "dimensionless-embedding"])
def test_normalizer_without_data_matches_fitted_layout(feature_set, stat_stage):
    """A transfer case builds its normalizer without data and restores the pretrain statistics into it."""
    ds = _toy_dataset(n_shots=2 * MIN_CORAL_SHOTS)

    identity = make_normalizer("power_balance", feature_set, stat_stage, None, DEVICE_NAMES, TARGET_IDX, prng_seed=0)
    fitted = make_normalizer("power_balance", feature_set, stat_stage, ds, DEVICE_NAMES, TARGET_IDX, prng_seed=0)

    _assert_same_layout(identity, fitted)


@pytest.mark.parametrize("stat_stage", STAT_STAGES)
def test_feature_normalizer_without_data_matches_fitted_layout(stat_stage):
    ds = _toy_dataset(n_shots=2 * MIN_CORAL_SHOTS)
    fit_data = feature_fit_arrays(ds, flat_columns(ds, NORM_INPUT_VARS))
    n_features = len(NORM_INPUT_VARS)

    identity = make_feature_normalizer(stat_stage, None, N_DEVICES, n_features, TARGET_IDX)
    fitted = make_feature_normalizer(stat_stage, fit_data, N_DEVICES, n_features, TARGET_IDX)

    _assert_same_layout(identity, fitted)


def test_stats_are_arrays_not_trainable_by_selectors():
    """Stats live in the pytree (checkpointable) but must never be selected as trainable.

    The env/TRB trainable selectors pick module.nn leaves explicitly. This test
    guards the contract those selectors rely on: the stats arrays are inexact
    array leaves, so any selector using a broad eqx.filter WOULD pick them up.
    """
    ds = _toy_dataset(n_shots=2 * MIN_CORAL_SHOTS)
    norm = make_normalizer("power_balance", "engineering", "coral", ds, DEVICE_NAMES, TARGET_IDX, prng_seed=0)
    leaves = eqx.filter(norm, eqx.is_inexact_array)
    # Both stats arrays are pytree leaves (they checkpoint/restore with the model)
    assert leaves.stat_normalizer.means is not None
    assert leaves.stat_normalizer.transforms is not None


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


# Range of each measured input and of the stored energy over the four devices
INPUT_RANGES = {
    "ip_MA": (0.1, 1.2),
    "b_geo": (0.5, 7.5),
    "geometric_axis_r": (0.65, 1.7),
    "minor_radius": (0.2, 0.6),
    "elongation_volumetric": (1.2, 1.8),
    "n_e_line_average_1e20": (0.1, 2.5),
    "power_additional_MW": (0.5, 12.0),
    "triangularity_upper": (0.05, 0.6),
    "triangularity_lower": (0.05, 0.6),
    "energy_mhd_MJ": (0.005, 0.8),
}
N_PLASMAS = 16


def _random_plasmas(model_family: str) -> jnp.ndarray:
    """Heated plasmas as rows of the measured inputs of a family and the stored energy, each log-uniform over its range"""
    rng = np.random.default_rng(11)
    log_ranges = np.log([INPUT_RANGES[var] for var in (*MEASURED_INPUT_VARS[model_family], "energy_mhd_MJ")])
    log_inputs = rng.uniform(log_ranges[:, 0], log_ranges[:, 1], size=(N_PLASMAS, len(log_ranges)))
    return jnp.exp(log_inputs)


def _features(plasma: jnp.ndarray, model_family: str, feature_set: str) -> jnp.ndarray:
    """Return the vector a network reads at one row of _random_plasmas, or at the columns of all of them"""
    measured_inputs = dict(zip(MEASURED_INPUT_VARS[model_family], plasma[:-1], strict=True))
    return family_features(model_family, feature_set, measured_inputs, plasma[-1])


def test_bohm_slots_at_iter_baseline():
    """Every slot of the Bohm sets, and beta_n of the profile family, at the ITER Q = 10 point of Verdoolaege et al. 2021 section 3.2, against values worked by hand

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

    dimensionless_sets = ("dimensionless-fgw", "dimensionless-debye", "dimensionless-atomic")
    slots = [slot for feature_set in dimensionless_sets for slot in FEATURE_SET_SLOTS["power_balance"][feature_set]]
    slot_values = feature_values(
        (*slots, "beta_n"),
        ip_MA=ip_MA,
        b_geo=b_geo,
        geometric_axis_r=geometric_axis_r,
        minor_radius=minor_radius,
        elongation_volumetric=elongation_volumetric,
        n_e_line_average_1e20=n_e_1e20,
        energy_mhd_MJ=energy_mhd_MJ,
        power_MW=power_MW,
    )

    expected = {
        "q_star": (q_star, 1e-6),
        "epsilon": (epsilon, 1e-6),
        "elongation_volumetric": (elongation_volumetric, 1e-6),
        "rho_star_percent": (100.0 * np.sqrt(2.0 * m_p * 2.0 * temperature_keV * 1e3 / eV) / (b_geo * minor_radius), 1e-6),
        "nu_star": (0.014 * q_star / 1.94, 0.04),
        "beta_t_percent": (2.24, 0.005),
        "beta_n": (2.24 * minor_radius * b_geo / ip_MA, 0.005),
        "bohm_heating_rate": (bohm_time_s * power_MW / energy_mhd_MJ, 1e-6),
        "greenwald_fraction": (n_e_1e20 * np.pi * minor_radius**2 / ip_MA, 1e-6),
        "debye_length_over_minor_radius": (np.sqrt(epsilon_0 * temperature_keV * 1e3 / (n_e_1e20 * 1e20 * eV)) / minor_radius, 1e-6),
        "temperature_over_rydberg": (temperature_keV * 1e3 / 13.6057, 1e-5),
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


@pytest.mark.parametrize("feature_set", [feature_set for feature_set in FEATURE_SETS if feature_set != EMBEDDING_FEATURE_SET])
@pytest.mark.parametrize("model_family", MODEL_FAMILIES)
def test_feature_set_spans_input_directions(model_family, feature_set):
    """Dimensionless slots leave one direction of the inputs out, and each last slot but the constant one restores it

    That holds without a power and with the triangularities, so no family loses a direction to the slots it drops or adds.
    """

    def _features_of_log_inputs(log_inputs):
        plasma = jnp.exp(log_inputs)
        return _features(plasma, model_family, feature_set)

    jacobian_fn = jax.jacfwd(_features_of_log_inputs)
    plasmas = _random_plasmas(model_family)
    jacobians = jax.vmap(jacobian_fn)(jnp.log(plasmas))
    ranks = np.linalg.matrix_rank(np.asarray(jacobians), tol=1e-6)
    directions_left_out = 1 if feature_set == "dimensionless-zero" else 0
    np.testing.assert_array_equal(ranks, plasmas.shape[1] - directions_left_out)


@pytest.mark.parametrize("feature_set", FEATURE_SETS)
@pytest.mark.parametrize("model_family", MODEL_FAMILIES)
def test_ohmic_plasma_features_and_gradients_finite(model_family, feature_set):
    """Set the power and the triangularities to 0, as in an ohmic plasma of a round cross section

    No slot is divided by them, a power is logged with an offset, and a triangularity is not logged.
    """
    input_vars = MEASURED_INPUT_VARS[model_family]
    zero_vars = [var for var in ("power_additional_MW", "triangularity_upper", "triangularity_lower") if var in input_vars]
    zero_idx = jnp.array([input_vars.index(var) for var in zero_vars])
    plasmas = _random_plasmas(model_family).at[:, zero_idx].set(0.0)
    features = jax.vmap(_features, in_axes=(0, None, None))(plasmas, model_family, feature_set)
    jacobian_fn = jax.jacfwd(_features)
    jacobians = jax.vmap(jacobian_fn, in_axes=(0, None, None))(plasmas, model_family, feature_set)
    assert np.isfinite(features).all()
    assert np.isfinite(jacobians).all()
    # The batched call gives the rows of the per-plasma calls, the scalar zero slot included
    features_batched = _features(plasmas.T, model_family, feature_set)
    np.testing.assert_allclose(features_batched, features, rtol=1e-6)
