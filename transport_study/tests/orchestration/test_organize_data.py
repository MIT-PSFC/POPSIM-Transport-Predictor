from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from transport_validation_datasets.machine.generic import normalized_beta

from transport_study import EPISODE_DIM, RADIAL_DIM, TIME_COORD, TIME_DIM
from transport_study.config import RHO_GRID, StudyConfig, load_config
from transport_study.modules import plasma_parameters
from transport_study.orchestration.organize_data import (
    ELONGATION_VOLUMETRIC,
    HAZARD_VARS,
    PROFILE_SHAPE_VARS,
    REQUIRED_SIGNALS,
    VOLUMETRIC_ELONGATION_SOURCES,
    TrainingData,
    add_volumetric_elongation,
    check_uniform_timebase,
    device_training_pool_shots,
    get_ds,
    get_train_test_datasets,
    get_train_val_datasets,
    keep_fresh_timeslices,
    merge_parts,
    parse_training_data,
)
from transport_study.orchestration.study import CaseGridConfig
from transport_study.orchestration.target_shots import TargetSplit
from transport_study.plot_style import TEXT_COLOR
from transport_study.signals import add_hazard
from transport_study.tests.datasets.synthetic_store import (
    DT,
    SHOT_LENGTHS,
    T_START,
    write_synthetic_store,
)
from transport_study.tests.device_stores import (
    DEVICE_PATHS,
    load_device_store,
    ratio_histogram,
    save_device_figure,
)
from transport_study.tests.sample_data import SAMPLE_DIR, requires_sample_data

OUTPUT_DIR = Path(__file__).parents[1] / "test_outputs" / "orchestration" / "test_organize_data"

SAMPLE_PATHS = {
    "cmod-low1": SAMPLE_DIR / "cmod-low1.nc",
    "cmod-low2": SAMPLE_DIR / "cmod-low2.nc",
    "cmod-high": SAMPLE_DIR / "cmod-high.nc",
    "mast-high": SAMPLE_DIR / "mast-high.nc",
}
MAX_DS_SIZE = 20


@pytest.fixture
def sample_dataset_config() -> StudyConfig:
    """Load the global config with the sample datasets, cmod-high as target."""
    return load_config(
        StudyConfig(
            study_name="test-organize-data",
            dataset_paths=dict(SAMPLE_PATHS),
            target_device="cmod-high",
            max_ds_size=MAX_DS_SIZE,
        )
    )


class TestGetDs:
    @requires_sample_data
    @pytest.mark.parametrize("source_ds", ["cmod-low1", "mast-high"])
    @pytest.mark.parametrize("study_type", ["profile_transfer", "power_balance_transfer"])
    def test_get_ds_returns_dataset_and_dims(self, sample_dataset_config, source_ds, study_type):
        ds = get_ds(source_ds, study_type)
        assert ds is not None
        assert TIME_COORD in ds.coords
        assert TIME_DIM in ds.dims

    @pytest.mark.parametrize("study_type", ["profile_transfer", "power_balance_transfer"])
    def test_get_ds_unknown_source_raises(self, sample_dataset_config, study_type):
        with pytest.raises(ValueError, match="Unknown source dataset"):
            get_ds("nonexistent_device", study_type)

    @requires_sample_data
    def test_get_ds_unknown_study_type_raises(self, sample_dataset_config):
        with pytest.raises(ValueError, match="Unknown study type"):
            get_ds("cmod-low1", "not_a_study")

    @requires_sample_data
    def test_get_ds_profile_transfer_has_shape_vars(self, sample_dataset_config):
        ds = get_ds("cmod-low1", "profile_transfer")
        assert "t_e_shape" in ds
        assert "n_e_shape" in ds

    @requires_sample_data
    def test_get_ds_power_balance_has_aux_power(self, sample_dataset_config):
        ds = get_ds("cmod-low1", "power_balance_transfer")
        assert "power_additional_MW" in ds

    @requires_sample_data
    def test_get_ds_max_ds_size_limits_shots(self, sample_dataset_config):
        ds = get_ds("cmod-low1", "power_balance_transfer")
        assert ds.sizes[EPISODE_DIM] <= MAX_DS_SIZE


@requires_sample_data
class TestAddHazard:
    @pytest.mark.parametrize("study_type", ["profile_transfer", "power_balance_transfer"])
    def test_add_hazard_adds_variables(self, sample_dataset_config, study_type):
        ds = get_ds("cmod-low1", study_type)
        result = add_hazard(ds)
        assert "hazard" in result
        assert "ip_MA_p95" in result
        assert "energy_mhd_MJ_p95" in result
        assert result["hazard"].dims == (EPISODE_DIM,)

    def test_add_hazard_nonnegative(self, sample_dataset_config):
        ds = get_ds("cmod-high", "power_balance_transfer")
        result = add_hazard(ds)
        valid = result["hazard"].values
        assert all(v >= 0 for v in valid if not np.isnan(v))


class TestTrainingData:
    def test_training_data_str_sorted(self):
        td = TrainingData(sources=["mast-high", "cmod-high"])
        assert str(td) == "cmod-high_mast-high"

    def test_training_data_exnihilo_str(self):
        td = TrainingData(sources=["cmod-low1"], exnihilo=True)
        assert str(td) == "exnihilo"

    def test_training_data_source_order_deterministic(self):
        td_1 = TrainingData(sources=["cmod-low1", "cmod-high"])
        td_2 = TrainingData(sources=["cmod-high", "cmod-low1"])
        assert td_1.sources == td_2.sources
        assert hash(td_1) == hash(td_2)

    def test_training_data_source_idxs_use_config(self, sample_dataset_config):
        td = TrainingData(sources=["cmod-low1", "cmod-high"])
        assert td.source_idxs == [sample_dataset_config.ds_source_to_idx[s] for s in td.sources]

    def test_parse_training_data_splits_on_underscore(self, sample_dataset_config):
        td = parse_training_data("cmod-low1_cmod-low2", dict(SAMPLE_PATHS), "cmod-high")
        assert td.sources == ["cmod-low1", "cmod-low2"]
        assert not td.exnihilo

    def test_parse_training_data_exnihilo_excludes_target(self, sample_dataset_config):
        td = parse_training_data("exnihilo", dict(SAMPLE_PATHS), "cmod-high")
        assert td.exnihilo
        assert "cmod-high" not in td.sources
        assert set(td.sources) == set(SAMPLE_PATHS) - {"cmod-high"}

    def test_parse_training_data_refuses_the_target_device(self):
        """The target's held-out test shots would land in the training set under weighted / addition."""
        with pytest.raises(ValueError, match="target device"):
            parse_training_data("cmod-low1_cmod-high", dict(SAMPLE_PATHS), "cmod-high")


class TestGetTrainValDatasets:
    @requires_sample_data
    def test_get_train_val_datasets_returns_split(self, sample_dataset_config):
        td = TrainingData(sources=["cmod-low1", "cmod-low2"])
        train_parts, val_ds = get_train_val_datasets(td, study_type="power_balance_transfer")
        assert len(train_parts) == 2, "one training part per source"
        train_ds = merge_parts(train_parts)
        assert train_ds.sizes[EPISODE_DIM] > 0
        assert val_ds.sizes[EPISODE_DIM] > 0
        # Train and val sets are disjoint per source
        for source_idx in np.unique(train_ds["ds_source_idx"].values):
            train_subset = train_ds.where(train_ds["ds_source_idx"] == source_idx, drop=True)
            val_subset = val_ds.where(val_ds["ds_source_idx"] == source_idx, drop=True)
            train_shots = set(train_subset[EPISODE_DIM].values)
            val_shots = set(val_subset[EPISODE_DIM].values)
            assert train_shots.isdisjoint(val_shots)
            # Validation shots have the higher hazard metric within each source
            assert val_subset["hazard"].values.min() >= train_subset["hazard"].values.max()

    def test_get_train_val_datasets_empty_sources_raises(self, sample_dataset_config):
        td = TrainingData(sources=[])
        with pytest.raises(ValueError, match="sources is empty"):
            get_train_val_datasets(td, study_type="power_balance_transfer")


@requires_sample_data
class TestGetTrainTestDatasets:
    def test_get_train_test_datasets_returns_split(self, sample_dataset_config):
        td = TrainingData(sources=["cmod-low1", "cmod-low2"])
        train_parts, test_ds = get_train_test_datasets(
            td,
            domain_adaptation="addition",
            target_split=TargetSplit(num_target_shots=2, target_shot_order="ascending", target_test_set_size=5, target_test_shots=()),
            study_type="power_balance_transfer",
        )
        # Each source's training then validation shots, then the target training shots
        assert len(train_parts) == 5
        train_ds = merge_parts(train_parts)
        assert train_ds.sizes[EPISODE_DIM] > 0
        assert test_ds.sizes[EPISODE_DIM] == 5

        # Only target device shots are in the test set
        target_idx = sample_dataset_config.ds_source_to_idx[sample_dataset_config.target_device]
        assert all(s == target_idx for s in test_ds["ds_source_idx"].values)

        # Target shots in training never overlap the held-out test shots
        train_target = train_ds.where(train_ds["ds_source_idx"] == target_idx, drop=True)
        train_shots = set(train_target[EPISODE_DIM].values)
        test_shots = set(test_ds[EPISODE_DIM].values)
        assert train_shots.isdisjoint(test_shots)

        # The test set holds the highest-hazard target shots
        assert test_ds["hazard"].values.min() >= train_target["hazard"].values.max()


def _time_series_ds(times, values) -> xr.Dataset:
    times = np.asarray(times, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    return xr.Dataset(
        data_vars={
            TIME_COORD: ((EPISODE_DIM, TIME_DIM), times),
            "energy_mhd_MJ": ((EPISODE_DIM, TIME_DIM), values),
            "ip_MA": ((EPISODE_DIM, TIME_DIM), 2.0 * values),
            "fresh_profile": ((EPISODE_DIM, TIME_DIM), np.ones_like(values)),
        },
        coords={EPISODE_DIM: 100 + np.arange(times.shape[0])},
    )


class TestCheckUniformTimebase:
    def test_contiguous_shots_with_trailing_padding_pass(self):
        nan = np.nan
        times = [[0.100, 0.101, 0.102, 0.103], [0.200, 0.201, nan, nan]]
        check_uniform_timebase(_time_series_ds(times, np.ones((2, 4))))

    def test_interior_gap_names_the_shot(self):
        nan = np.nan
        times = [[0.100, 0.101, 0.102, 0.103], [0.200, nan, 0.202, 0.203]]
        with pytest.raises(ValueError, match="101"):
            check_uniform_timebase(_time_series_ds(times, np.ones((2, 4))))

    def test_off_grid_step_names_the_shot(self):
        times = [[0.100, 0.101, 0.102, 0.103], [0.200, 0.201, 0.203, 0.204]]
        with pytest.raises(ValueError, match="101"):
            check_uniform_timebase(_time_series_ds(times, np.ones((2, 4))))


class TestAddHazardSynthetic:
    def test_p95_and_the_values_at_its_timeslice(self):
        """Hazard is the p95 of the normalized radius, the p95 columns hold ip and W at the closest timeslice."""
        nan = np.nan
        times = [[0.1, 0.101, 0.102, 0.103, 0.104], [0.1, 0.101, 0.102, nan, nan]]
        energy = [[1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 1.5, 2.0, nan, nan]]
        ds = add_hazard(_time_series_ds(times, energy))

        # ip_MA = 2 W everywhere, so the normalized radius is W / W_max sqrt(1 + 1) with W_max = 5
        hazard_expected = np.array([np.percentile([1, 2, 3, 4, 5], 95), np.percentile([1, 1.5, 2], 95)]) / 5.0 * np.sqrt(2.0)
        np.testing.assert_allclose(ds["hazard"].values, hazard_expected, rtol=1e-6)
        assert ds["hazard"].dims == (EPISODE_DIM,)
        # The p95 sits closest to the last valid timeslice of each shot
        np.testing.assert_allclose(ds["energy_mhd_MJ_p95"].values, [5.0, 2.0])
        np.testing.assert_allclose(ds["ip_MA_p95"].values, [10.0, 4.0])

    def test_shot_without_values_has_nan_hazard(self):
        nan = np.nan
        times = [[0.1, 0.101], [0.1, 0.101]]
        energy = [[1.0, 2.0], [nan, nan]]
        ds = add_hazard(_time_series_ds(times, energy))

        assert np.isnan(ds["hazard"].values[1])
        assert np.isnan(ds["ip_MA_p95"].values[1])
        assert np.isfinite(ds["hazard"].values[0])


def test_volumetric_elongation_held_from_fresh_equilibria():
    """Two shots of 7 steps, stored on (time_idx, shot), with a known reconstruction volume at every fresh step

    First shot: step 0 comes before any reconstruction, steps 2 and 3 hold the signals of step 1 while the measured current falls,
    step 4 is a fresh step without stored energy, and step 6 is padding. Its volumes are 1.0 and 1.2 [m^3].
    Second shot: fresh at steps 1 and 3 alone, with the volumes 2.0 and 1.5 [m^3], so its step 0 holds nothing of the first shot.
    """
    nan = np.nan
    minor_radius, geometric_axis_r, b0 = 0.5, 1.5, 2.0
    fresh_equilibrium = np.array([[0.0, 1.0, 0.0, 0.0, 1.0, 1.0, nan], [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
    ip_MA = np.array([[0.9, 1.0, 0.8, 0.6, 1.0, 1.0, nan], [0.5, 1.0, 1.1, 1.0, 0.9, 0.7, 0.4]])
    energy_mhd_MJ = np.array([[0.4, 0.4, 0.4, 0.4, 0.0, 0.5, nan], [0.3, 0.3, 0.3, 0.6, 0.6, 0.6, 0.6]])
    volume_at_fresh_m3 = np.array([[1.0, 1.0, 1.0, 1.0, 1.2, 1.2, nan], [2.0, 2.0, 2.0, 1.5, 1.5, 1.5, 1.5]])
    ip_at_fresh_MA = np.where(np.isfinite(ip_MA), 1.0, nan)
    # The store writes beta_tor_norm at a reconstruction and holds it, so the held steps keep the current of the fresh one
    beta_tor_norm = normalized_beta(energy_mhd_MJ * 1e6, volume_at_fresh_m3, minor_radius, b0, ip_at_fresh_MA * 1e6)
    # A fresh step without stored energy holds no beta_tor_norm either
    beta_tor_norm[0, 4] = 0.0
    dims = (EPISODE_DIM, TIME_DIM)
    constant = np.ones_like(ip_MA)
    ds_shot_first = xr.Dataset(
        data_vars={
            "beta_tor_norm": (dims, beta_tor_norm),
            "energy_mhd_MJ": (dims, energy_mhd_MJ),
            "minor_radius": (dims, minor_radius * constant),
            "geometric_axis_r": (dims, geometric_axis_r * constant),
            "b0": (dims, b0 * constant),
            "ip_MA": (dims, ip_MA),
            "fresh_equilibrium": (dims, fresh_equilibrium),
        },
        coords={EPISODE_DIM: [100, 101]},
    )
    ds = ds_shot_first.transpose(TIME_DIM, EPISODE_DIM)

    ds_out = add_volumetric_elongation(ds)

    torus_factor = 2.0 * np.pi**2 * geometric_axis_r * minor_radius**2
    volume_expected_m3 = np.array([[nan, 1.0, 1.0, 1.0, 1.0, 1.2, nan], [nan, 2.0, 2.0, 1.5, 1.5, 1.5, 1.5]])
    elongation_out = ds_out[ELONGATION_VOLUMETRIC].transpose(*dims)
    np.testing.assert_allclose(elongation_out.values, volume_expected_m3 / torus_factor, rtol=1e-10)


def test_keep_fresh_timeslices_masks_only_the_time_dependent_variables():
    times = [[0.1, 0.101, 0.102], [0.1, 0.101, 0.102]]
    energy = [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]
    ds = _time_series_ds(times, energy)
    ds["fresh_profile"][0, 1] = 0.0
    ds["fresh_profile"][1, :] = 0.0
    ds["hazard"] = ((EPISODE_DIM,), np.array([0.5, 0.7], dtype=np.float32))

    ds_fresh = keep_fresh_timeslices(ds)

    assert ds_fresh[EPISODE_DIM].values.tolist() == [100], "a shot without a fresh slice is dropped"
    assert ds_fresh["hazard"].dims == (EPISODE_DIM,)
    np.testing.assert_allclose(ds_fresh["hazard"].values, [0.5])
    # The fresh slices move to the front of the time axis, which is cut to the most any shot holds
    np.testing.assert_allclose(ds_fresh["energy_mhd_MJ"].values, [[1.0, 3.0]])
    np.testing.assert_allclose(ds_fresh[TIME_COORD].values, [[0.1, 0.102]])


def test_fresh_timeslice_compaction_keeps_every_fresh_sample_in_order():
    """Compacting each shot's fresh slices changes no timeslice sample the time-independent dataloader stacks.

    The reference masks the stale slices in place, as the profile prep did before the compaction.
    popsim stacks (shot, time_idx) shot-major and drops every sample with a NaN,
    so both layouts must give the same samples, values and times, in the same order.
    Only the time_idx label of a sample changes, to its position among its shot's fresh slices.
    """
    rng = np.random.default_rng(3)
    n_shots, n_times = 6, 40
    times = 0.1 + 1e-3 * np.tile(np.arange(n_times), (n_shots, 1))
    ds = _time_series_ds(times, rng.normal(size=(n_shots, n_times)))
    fresh = (rng.uniform(size=(n_shots, n_times)) < 0.2).astype(np.float32)
    fresh[2] = 0.0
    ds["fresh_profile"] = ((EPISODE_DIM, TIME_DIM), fresh)
    ds["ip_MA"][4, 7] = np.nan

    reference = ds.where(ds["fresh_profile"] == 1)
    reference = reference.set_coords(TIME_COORD).isel({EPISODE_DIM: fresh.any(axis=1)})
    compact = keep_fresh_timeslices(ds).set_coords(TIME_COORD)
    assert compact.sizes[TIME_DIM] == int(fresh.sum(axis=1).max())

    def stacked(ds_layout):
        return ds_layout.drop_vars(TIME_DIM, errors="ignore").stack(sample=(EPISODE_DIM, TIME_DIM)).dropna("sample")

    samples_reference, samples_compact = stacked(reference), stacked(compact)
    np.testing.assert_array_equal(samples_reference[EPISODE_DIM].values, samples_compact[EPISODE_DIM].values)
    for name in ("energy_mhd_MJ", "ip_MA", "fresh_profile", TIME_COORD):
        np.testing.assert_array_equal(samples_reference[name].values, samples_compact[name].values)


@pytest.fixture
def synthetic_store_config(tmp_path) -> StudyConfig:
    """A tiny store in the TVD schema as the one device of the global config."""
    store_path = tmp_path / "synthetic.zarr"
    write_synthetic_store(store_path, internal=False)
    return load_config(
        StudyConfig(
            study_name="test-organize-data-synthetic",
            dataset_paths={"synthetic": store_path},
            target_device="synthetic",
        )
    )


class TestGetDsSyntheticStore:
    @pytest.mark.parametrize("study_type", list(REQUIRED_SIGNALS))
    def test_study_signals_hazard_and_time_coordinate(self, synthetic_store_config, study_type):
        ds = get_ds("synthetic", study_type)

        assert TIME_COORD in ds.coords
        for name in REQUIRED_SIGNALS[study_type]:
            assert name in ds.variables, name
        assert "r0" not in ds and "power_ic_MW" not in ds, "only the study signals stay"
        for name in HAZARD_VARS:
            assert ds[name].dims == (EPISODE_DIM,), name
        assert ds["hazard"].notnull().all()
        # Most recent shots first
        assert ds[EPISODE_DIM].values.tolist() == sorted(SHOT_LENGTHS, reverse=True)

    @pytest.mark.parametrize("study_type", list(REQUIRED_SIGNALS))
    def test_hazard_is_the_same_for_every_study(self, synthetic_store_config, study_type):
        """The hazard comes from the full 0D series before any study prep, so every study holds out the same shots."""
        ds = get_ds("synthetic", study_type)

        # The synthetic store grows ip and W with the shot index, so the hazard orders the shots as listed
        hazard_by_shot = ds["hazard"].sel({EPISODE_DIM: list(SHOT_LENGTHS)}).values
        assert np.all(np.diff(hazard_by_shot) > 0)

    def test_magnitudes_and_working_units(self, synthetic_store_config):
        ds = get_ds("synthetic", "power_balance_transfer")

        assert (ds["ip_MA"].fillna(1.0) > 0).all(), "the signed shot is a magnitude now"
        np.testing.assert_allclose(ds["energy_mhd_MJ"].isel({EPISODE_DIM: 0}).dropna(TIME_DIM).values[0], 0.06 * 1.4, rtol=1e-5)
        time_shot = ds[TIME_COORD].isel({EPISODE_DIM: 0}).dropna(TIME_DIM).values
        np.testing.assert_allclose(time_shot[:3], T_START + DT * np.arange(3), atol=1e-6)

    @pytest.mark.parametrize("study_type", list(REQUIRED_SIGNALS))
    def test_train_val_split_holds_out_the_highest_hazard_shots(self, synthetic_store_config, study_type):
        """The 80/20 split runs end to end on a real store and the val shots are the top-hazard fifth."""
        train_parts, val_ds = get_train_val_datasets(TrainingData(sources=["synthetic"]), study_type=study_type)

        shots_train = set(merge_parts(train_parts)[EPISODE_DIM].values.tolist())
        shots_val = set(val_ds[EPISODE_DIM].values.tolist())
        assert shots_train | shots_val == set(SHOT_LENGTHS)
        assert shots_train.isdisjoint(shots_val)
        # The synthetic hazard grows with the listed shot order, so the last listed shot is the val shot
        assert shots_val == {list(SHOT_LENGTHS)[-1]}

    @pytest.mark.parametrize("study_type", ["profile_transfer", "transport_transfer"])
    def test_profiles_on_rho_grid(self, synthetic_store_config, study_type):
        ds = get_ds("synthetic", study_type)

        np.testing.assert_allclose(ds[RADIAL_DIM].values, RHO_GRID)
        # Only the profile view's sciml-shape families read the shapes
        if study_type == "profile_transfer":
            assert set(PROFILE_SHAPE_VARS) <= set(ds.data_vars)
        else:
            assert not set(PROFILE_SHAPE_VARS) & set(ds.data_vars)
        assert all(not ds[name].attrs for name in ds.variables), "attrs are static jit metadata"


def test_training_pool_holds_no_test_shot_of_target_and_no_validation_shot_of_source(synthetic_device_stores, tmp_path):
    """Every target shot below the test cutoff is a pool shot, and of a source the training shots of the hazard split"""
    load_config(
        CaseGridConfig(
            study_name="test-training-pool",
            working_dir_base=tmp_path,
            dataset_paths=synthetic_device_stores,
            target_device="mast",
            target_test_set_size=2,
            training_datasets=("cmod",),
        )
    )
    # The synthetic hazard grows with the listed shot order
    shots_by_hazard = list(SHOT_LENGTHS)

    target_pool_shots = device_training_pool_shots("mast")
    source_pool_shots = device_training_pool_shots("cmod")

    assert target_pool_shots.tolist() == shots_by_hazard[:1]
    assert sorted(source_pool_shots.tolist()) == shots_by_hazard[:2]


def test_debug_caps_only_the_source_devices(tmp_path, monkeypatch):
    """A debug run keeps the most recent DEBUG_MAX_SOURCE_SHOTS source shots and every target shot."""
    store_path = tmp_path / "synthetic.zarr"
    write_synthetic_store(store_path, internal=False)
    load_config(
        StudyConfig(
            study_name="test-organize-data-debug",
            dataset_paths={"source": store_path, "target": store_path},
            target_device="target",
            debug=True,
        )
    )
    monkeypatch.setattr("transport_study.orchestration.organize_data.DEBUG_MAX_SOURCE_SHOTS", 2)

    ds_source = get_ds("source", "power_balance_transfer")
    ds_target = get_ds("target", "power_balance_transfer")

    assert ds_source[EPISODE_DIM].values.tolist() == sorted(SHOT_LENGTHS, reverse=True)[:2]
    assert ds_target.sizes[EPISODE_DIM] == len(SHOT_LENGTHS)


# The power balance inputs but the heating power, which is 0 in an ohmic plasma, and the stored energy:
# a step is complete where all are finite and positive
POWER_BALANCE_COMPLETE_SIGNALS = (
    "ip_MA",
    "b_geo",
    "geometric_axis_r",
    "minor_radius",
    "elongation",
    "n_e_line_average_1e20",
    "energy_mhd_MJ",
)


@pytest.mark.slow
@pytest.mark.parametrize("device", sorted(DEVICE_PATHS))
class TestVolumetricElongationOnStores:
    def test_held_elongation_against_lcfs_elongation(self, device, request):
        """Compare add_volumetric_elongation on every complete step of a store with the LCFS elongation and with the value of each step alone"""
        if not DEVICE_PATHS[device].exists():
            pytest.skip(f"No {device} store at {DEVICE_PATHS[device]}")
        # A dict keeps the first of each name in order
        unique_signals = dict.fromkeys([*POWER_BALANCE_COMPLETE_SIGNALS, *VOLUMETRIC_ELONGATION_SOURCES])
        study_signals = list(unique_signals)
        ds = load_device_store(device, study_signals)
        ds_out = add_volumetric_elongation(ds)

        mask_complete = np.ones(ds["ip_MA"].shape, dtype=bool)
        for name in POWER_BALANCE_COMPLETE_SIGNALS:
            values = ds[name].values
            mask_finite = np.isfinite(values)
            mask_complete &= mask_finite & (values > 0)
        elongation_lcfs = ds["elongation"].values[mask_complete].astype(np.float64)
        elongation_held = ds_out[ELONGATION_VOLUMETRIC].values[mask_complete]
        rows = {name: ds[name].values[mask_complete].astype(np.float64) for name in VOLUMETRIC_ELONGATION_SOURCES}
        with np.errstate(divide="ignore", invalid="ignore"):
            volume_step_m3 = plasma_parameters.volume_from_beta_tor_norm(
                rows["beta_tor_norm"], rows["energy_mhd_MJ"], rows["minor_radius"], rows["b0"], rows["ip_MA"]
            )
            elongation_step = plasma_parameters.volumetric_elongation(volume_step_m3, rows["geometric_axis_r"], rows["minor_radius"])
            ratio_step = elongation_lcfs / elongation_step
            ratio_held = elongation_lcfs / elongation_held
        mask_has_value = np.isfinite(elongation_held)
        share_without_value = 1.0 - mask_has_value.mean()
        step_over_held = ratio_step[mask_has_value] / ratio_held[mask_has_value]
        mask_step_far = np.abs(step_over_held - 1.0) > 0.1
        share_step_far = mask_step_far.mean()
        mask_held_low = ratio_held[mask_has_value] < 0.9
        share_held_low = mask_held_low.mean()

        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        ratios = {"held from fresh equilibria": ratio_held, "each step alone": ratio_step}
        ratio_histogram(ax, ratios, "LCFS elongation / volumetric elongation", log_ratio=False)
        ax.set_title(
            f"no value on {100 * share_without_value:.2f} percent of complete steps, "
            f"each step alone off by more than 10 percent on {100 * share_step_far:.2f} percent, "
            f"held ratio below 0.9 on {100 * share_held_low:.2f} percent",
            color=TEXT_COLOR,
            fontsize=8,
        )
        save_device_figure(fig, OUTPUT_DIR, request, device, "volumetric elongation held from fresh equilibria")

        assert share_without_value < 0.01
        # A shaped LCFS holds less area than the ellipse of its height and width
        ratio_median = np.median(ratio_held[mask_has_value])
        assert 1.0 < ratio_median < 1.35
        # TCV holds 2.8 percent here, whole shots whose volume reads back high at fresh steps
        assert share_held_low < 0.05
