"""The data visualization figures, rendered for a look by eye"""

import os
from pathlib import Path

import pytest

from transport_study import PACKAGE_ROOT
from transport_study.config import env_dataset_paths, load_config
from transport_study.orchestration.data_visualization import target_shot_order_figure
from transport_study.orchestration.target_shots import TARGET_SHOT_ORDERS
from transport_study.plot_style import FIGURE_THEMES, figure_theme, theme_figure_dir
from transport_study.power_balance_transfer.data_visualization import DataVisualization
from transport_study.power_balance_transfer.power_balance_study import PowerBalanceStudy
from transport_study.tests.orchestration.fake_target import (
    fake_pivot,
    fake_target,
    load_split_config,
)

TEST_SIDES = ("older", "newer", "any")
OUTPUT_DIR = Path(__file__).parents[1] / "test_outputs" / "orchestration" / "test_data_visualization"
# The positive target shot counts the fake target figures draw
FAKE_FIGURE_SHOT_COUNTS = [1, 3, 10, 30]

# The device stores in PTPS_DATASET_PATHS, each the target of one figure test
DEVICE_PATHS = env_dataset_paths()
# The production pivot of each device a store figure is drawn for
STORE_PIVOT_SHOTS = {"d3d": 187053}
# The production ladder of positive target shot counts
STORE_FIGURE_SHOT_COUNTS = (1, 2, 3, 10, 20, 30, 70, 137)


@pytest.mark.slow
@pytest.mark.parametrize("target_test_side", TEST_SIDES)
def test_target_shot_order_figures_on_fake_target(target_test_side):
    """Render every order on a fake target of 150 shots, for a look by eye at the roles and the pick order.

    Figures go to test_outputs/orchestration/test_data_visualization/test_target_shot_order_figures_on_fake_target.
    """
    ds_target = fake_target(n_shots=150, n_times=40, seed=1)
    pivot_shot = fake_pivot(ds_target, target_test_side)
    load_split_config(pivot_shot, target_test_side)
    figure_dir = OUTPUT_DIR / "test_target_shot_order_figures_on_fake_target"
    fig_paths = [figure_dir / f"{target_test_side}_order_{order}.png" for order in TARGET_SHOT_ORDERS]
    for order, fig_path in zip(TARGET_SHOT_ORDERS, fig_paths, strict=True):
        with figure_theme("dark"):
            target_shot_order_figure(ds_target, FAKE_FIGURE_SHOT_COUNTS, order, fig_path)
    assert all(fig_path.exists() for fig_path in fig_paths)


def _store_figure_dir() -> Path:
    working_dir_base = os.environ.get("PTPS_TEST_WORKING_DIR_BASE", None)
    if working_dir_base is None:
        working_dir_base = PACKAGE_ROOT / "tests" / "test_outputs"
    return Path(working_dir_base) / "target_shot_orders"


@pytest.mark.slow
@pytest.mark.parametrize("target_device", sorted(DEVICE_PATHS))
def test_target_shot_order_figures(target_device):
    """Render the target_shot_orders figures of each device store with a production pivot, for a look by eye.

    Figures go to PTPS_TEST_WORKING_DIR_BASE/target_shot_orders/<theme>_mode/data_visualization/target_shot_orders.
    """
    if target_device not in STORE_PIVOT_SHOTS:
        pytest.skip(f"No production pivot for {target_device}")
    if not DEVICE_PATHS[target_device].exists():
        pytest.skip(f"No {target_device} store at {DEVICE_PATHS[target_device]}")
    load_config(
        PowerBalanceStudy.Config(
            study_name="test-target-shot-order-figures",
            dataset_paths=dict(DEVICE_PATHS),
            target_device=target_device,
            target_pivot_shot=STORE_PIVOT_SHOTS[target_device],
            working_dir_base=_store_figure_dir(),
            training_datasets=("exnihilo",),
            num_target_shots_options=STORE_FIGURE_SHOT_COUNTS,
            target_shot_orders=TARGET_SHOT_ORDERS,
        )
    )

    figure_dir = _store_figure_dir()
    fig_paths = [
        theme_figure_dir(figure_dir, theme) / "data_visualization" / "target_shot_orders" / f"{target_device}_order_{order}.png"
        for theme in FIGURE_THEMES
        for order in TARGET_SHOT_ORDERS
    ]
    # The visualization skips figures that exist, so stale ones are cleared first
    for fig_path in fig_paths:
        fig_path.unlink(missing_ok=True)
    DataVisualization.target_shot_orders(figure_dir)
    assert all(fig_path.exists() for fig_path in fig_paths)
