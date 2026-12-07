"""Shared builders for the TORAX-backed profile predictor tests."""

import jax
import pytest
import xarray as xr

from transport_study.config import RHO_GRID
from transport_study.modules.normalization import CoralFeatureNormalizer
from transport_study.modules.profile_predictor.module import N_NN_INPUTS
from transport_study.modules.profile_predictor.sciml_torax import (
    ProfilePredictorSciMLTorax,
)
from transport_study.modules.profile_predictor.train_configs import (
    PROFILE_PREDICTOR_TORAX_CONFIGS,
)
from transport_study.profile_transfer.plot_torax_evolution import valid_timesteps
from transport_study.signals import convert_to_working_units
from transport_study.tests.sample_data import SAMPLE_DIR


@pytest.fixture
def sample_timeslices():
    """Load timeslices with a valid TORAX input state from a sample file.

    Tests using this fixture must carry requires_sample_data.

    The first and last valid slice of each shot are taken, so a small request
    still spans the shot's parameter range. Sample files are device stores in SI,
    so they are converted to working units, and they lack the device index
    organize_data adds, which the modules read to pick a normalizer row.
    """

    def _load(sample_name: str, n_slices: int = 1) -> list[xr.Dataset]:
        ds_sample = xr.open_dataset(SAMPLE_DIR / sample_name)
        ds = convert_to_working_units(ds_sample)
        slices: list[xr.Dataset] = []
        for shot in ds["shot"].values:
            shot_ds = ds.sel(shot=shot)
            valid = valid_timesteps(shot_ds)
            if len(valid) == 0:
                continue
            for time_idx in sorted({int(valid[0]), int(valid[-1])}):
                timeslice = shot_ds.isel(time_idx=time_idx)
                timeslice["ds_source_idx"] = 0.0
                slices.append(timeslice)
                if len(slices) >= n_slices:
                    return slices
        if not slices:
            raise ValueError(f"No valid timeslice in {sample_name}")
        return slices

    return _load


@pytest.fixture
def make_torax_module():
    """Build a ProfilePredictorSciMLTorax at the production config for a transport model."""

    def _make(
        transport_model: str,
        geometry_builder: str = "circular",
        time_step_overrides: dict | None = None,
    ) -> ProfilePredictorSciMLTorax:
        model_cfg = PROFILE_PREDICTOR_TORAX_CONFIGS[transport_model]["model_init_config"]
        torax_config = model_cfg["torax_config"]
        if time_step_overrides:
            time_step_calculator = {**torax_config["time_step_calculator"], **time_step_overrides}
            torax_config = {**torax_config, "time_step_calculator": time_step_calculator}
        return ProfilePredictorSciMLTorax(
            nn_width=model_cfg["nn_width"],
            nn_depth=model_cfg["nn_depth"],
            rhogrid=tuple(RHO_GRID.tolist()),
            torax_config=torax_config,
            key=jax.random.PRNGKey(42),
            normalizer=CoralFeatureNormalizer.identity(1, N_NN_INPUTS),
            transport_model=transport_model,
            geometry_builder=geometry_builder,
            delta_exponent=model_cfg["delta_exponent"],
        )

    return _make
