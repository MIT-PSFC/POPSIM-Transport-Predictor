"""Tests of the transport predictor composed of a power balance and a profile predictor"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from popsim.ml.partition import make_partition_by_members

from transport_study.modules.transport_predictor.trb import TransportPredictorTRB
from transport_study.transport_transfer.transport_transfer_study import TransportStudy


def test_sciml_power_balance_subtree_runs_at_the_submodule_lr(sciml_module, tmp_path):
    """The submodule_lr_factors keys of the study must name the pytree paths of sciml-taue-shape,
    or the subtree silently trains at the full rate.

    Adam normalizes the first-step update to the learning rate, so the update ratio between the groups is the factor.
    """
    study = TransportStudy(
        TransportStudy.Config(
            study_name="test-sciml-lr-groups",
            working_dir_base=tmp_path,
            dataset_paths={"cmod": Path("path/to/cmod.zarr"), "mast": Path("path/to/mast.zarr")},
            target_device="mast",
            target_test_set_size=1,
            training_datasets=("cmod",),
        )
    )
    optimizer_config = study.base_optimizer_config()
    optimizer = TransportPredictorTRB.get_optimizer(optimizer_config)
    trainable, _ = make_partition_by_members(lambda module: module)(sciml_module)

    grads = jax.tree.map(jnp.ones_like, trainable)
    updates, _ = optimizer.update(grads, optimizer.init(trainable), trainable)

    update_sizes = {"power_balance": [], "profile_predictor": []}
    for path, leaf in jax.tree_util.tree_leaves_with_path(updates):
        path_str = jax.tree_util.keystr(path)
        for group, sizes in update_sizes.items():
            if f".{group}" in path_str:
                sizes.append(float(jnp.abs(leaf).mean()))
    update_ratio = np.mean(update_sizes["power_balance"]) / np.mean(update_sizes["profile_predictor"])
    assert update_ratio == pytest.approx(optimizer_config["submodule_lr_factors"]["power_balance"], rel=1e-2)
