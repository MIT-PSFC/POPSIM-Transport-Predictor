from itertools import product

import numpy as np
import pytest
import xarray as xr

from transport_study.orchestration.comparison_figures import comparison_figures
from transport_study.orchestration.shot_subsets import SUBSET_NAMES
from transport_study.orchestration.stages import STAGE_AGG_NAMES
from transport_study.plot_style import figure_theme
from transport_study.power_balance_transfer.plotting import (
    COMPARISON_FAMILIES,
    LAYOUT,
    SUBSET_LAYOUT,
)
from transport_study.power_balance_transfer.study_metrics import METRIC_NAMES


@pytest.fixture()
def results_ds() -> xr.Dataset:
    """Synthetic collected_results.nc matching PowerBalanceStudy.collect_results:
    one row per case along case_idx with the case-grid coords and err_E_D_S vars."""
    model_types = ["sciml-taue-scalinglaw", "sciml-taue-nn", "dd-mlp", "dd-transformer", "p_oh"]
    training_datasets = ["cmod", "exnihilo"]
    normalizations = ["engineering", "dimensionless-fgw"]
    adaptations = ["none", "weighted", "addition", "transfer"]
    shots_options = [0, 1, 10]

    rows = []
    for mt, td, dn, da, shots in product(model_types, training_datasets, normalizations, adaptations, shots_options):
        # Mirror the case grid: no-adaptation baselines only exist at shots=0,
        # transfer and exnihilo need at least one target shot
        if da == "none" and td != "exnihilo" and shots != 0:
            continue
        if (da == "transfer" or td == "exnihilo") and shots == 0:
            continue
        rows.append((mt, td, dn, da, False, shots, "ascending", False, "default", True, "none"))
        # Without target shots every case takes the base order
        if shots > 0:
            rows.append((mt, td, dn, da, False, shots, "spanning", False, "default", True, "none"))
        # The child-study axes: frozen sciml submodules, sciml without a dedicated P_rad, and multiobjective transformers
        if mt.startswith("sciml"):
            rows.append((mt, td, dn, da, True, shots, "ascending", False, "default", True, "none"))
            rows.append((mt, td, dn, da, False, shots, "ascending", False, "default", False, "none"))
        if mt == "dd-transformer":
            rows.append((mt, td, dn, da, False, shots, "ascending", True, "default", True, "none"))
        # The stat stage axis, a CORAL stage beside no stage where target shots train beside the sources
        if da != "none" and td != "exnihilo" and shots > 0:
            rows.append((mt, td, dn, da, False, shots, "ascending", False, "default", True, "coral"))
        # The model_size child axis, a half-size mlp beside the default size
        if mt == "dd-mlp":
            rows.append((mt, td, dn, da, False, shots, "ascending", False, "half", True, "none"))

    # The horizon axes: every case above starts its training segments from the measurement,
    # and the plain transformer also trains under every other horizon method
    measured_start = ("data", 1.0, 0.1, 0.0)
    horizon_starts = [
        ("long", 1.0, 0.1, 0.0),
        ("noise", 1.0, 0.03, 0.0),
        ("noise", 1.0, 0.1, 0.0),
        ("noise", 1.0, 0.3, 0.0),
    ]
    # The gtf method at two blended shares, each without a coin and with two
    for alpha_blend, alpha_coin in product((0.25, 0.0), (0.0, 0.25, 0.5)):
        horizon_starts.append(("gtf", alpha_blend, 0.1, alpha_coin))
    base_rows = rows
    rows = [(*row, *measured_start) for row in base_rows]
    for row in base_rows:
        is_plain_transformer = row[0] == "dd-transformer" and row[6:] == ("ascending", False, "default", True, "none")
        if is_plain_transformer:
            rows.extend((*row, *start) for start in horizon_starts)

    rng = np.random.default_rng(0)
    n = len(rows)
    ds = xr.Dataset(coords={"case_idx": np.arange(n)})
    for coord_name, idx in zip(
        (
            "model_type",
            "training_data",
            "data_normalization",
            "domain_adaptation",
            "freeze_submodules",
            "num_target_shots",
            "target_shot_order",
            "multiobjective",
            "model_size",
            "dedicated_p_rad",
            "stat_normalization",
            "horizon_method",
            "gtf_alpha_blend",
            "start_noise_width",
            "gtf_alpha_coin",
        ),
        range(15),
        strict=True,
    ):
        ds = ds.assign_coords({coord_name: ("case_idx", [row[idx] for row in rows])})

    # The grid holds no other order without target shots
    ds = ds.assign_coords(every_order=ds["num_target_shots"] == 0)
    for domain in ("shot", "ts"):
        for suffix in ("", "_best", "_seed_std"):
            ds[f"diverged_{domain}_mean{suffix}"] = ("case_idx", rng.uniform(0.0, 0.1, n))

    for err in ("err_abs", "err_rel"):
        for domain in ("shot", "ts"):
            for stat in ("mean", "std", "med", "p25", "p75", "min", "max"):
                for suffix in ("", "_best", "_seed_std"):
                    ds[f"{err}_{domain}_{stat}{suffix}"] = ("case_idx", rng.uniform(0.01, 1.0, n))

    # One diverged case to exercise the divergence masking
    ds["err_abs_shot_mean"][0] = 1e6
    return ds


@pytest.mark.slow
@pytest.mark.parametrize("family", COMPARISON_FAMILIES, ids=lambda family: family.name)
@figure_theme("dark")
def test_comparison_figures(results_ds, tmp_path, family):
    comparison_figures(results_ds, LAYOUT, family, tmp_path, inputs_changed_at=0.0)
    family_dir = tmp_path / "comparison" / family.name
    figures = list(family_dir.glob("*.png"))
    assert figures, f"No {family.name} figures were generated"

    # Submodule prereq cases predict P_oh/P_rad, not Wtot, and must not
    # appear as figures of their own
    assert not [fig for fig in figures if fig.name.startswith("p_oh")]


def test_subset_layout_reads_every_stage_of_each_subset():
    """Every panel of the subset grid reads the "all" stage of its subset, for every row metric the study scores"""
    n_cases = 2
    stage_idx = np.arange(len(STAGE_AGG_NAMES))[None, None, :]
    subset_idx = np.arange(len(SUBSET_NAMES))[None, :, None]
    case_idx = np.arange(n_cases)[:, None, None]
    # A different value in every (case, subset, stage) cell
    values = 100.0 * case_idx + 10.0 * subset_idx + stage_idx
    dims = ("case_idx", "subset", "stage")
    data_vars = {}
    for metric in METRIC_NAMES:
        data_vars[f"{metric}_mean"] = (dims, values)
        data_vars[f"{metric}_mean_seed_std"] = (dims, 0.5 * values)
    subsets_ds = xr.Dataset(
        data_vars, coords={"case_idx": np.arange(n_cases), "subset": list(SUBSET_NAMES), "stage": list(STAGE_AGG_NAMES)}
    )
    all_stage_pos = STAGE_AGG_NAMES.index("all")

    for metric in SUBSET_LAYOUT.row_labels:
        for subset_pos, subset in enumerate(SUBSET_LAYOUT.col_labels):
            means, stds = SUBSET_LAYOUT.series_stats(subsets_ds, metric, subset)
            expected_means = values[:, subset_pos, all_stage_pos]
            np.testing.assert_array_equal(means, expected_means)
            np.testing.assert_array_equal(stds, 0.5 * expected_means)


def test_empty_results_skip(tmp_path):
    for family in COMPARISON_FAMILIES:
        comparison_figures(xr.Dataset(), LAYOUT, family, tmp_path, inputs_changed_at=0.0)
    assert not (tmp_path / "comparison").exists()
