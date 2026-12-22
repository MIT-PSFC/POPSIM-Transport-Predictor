"""Shared TrainRunBuilder for the scalar power predictors (P_oh, P_rad)."""

from collections.abc import Callable
from typing import Any, ClassVar

import jax.numpy as jnp
import optax
from popsim.ml import DataLoader, TrainRunBuilder
from popsim.ml.eval import EvaluationSuite

from transport_study.modules.model_types import config_with_fitted_widths
from transport_study.modules.normalization import make_normalizer
from transport_study.modules.trb_utils import (
    DIVERGED_SCALAR_LIMIT,
    device_names_by_idx,
    make_exponential_adamw,
    make_loss_eval_suite,
    module_build_config,
    normalizer_fit_dataset,
    per_sample_device_values,
    per_sample_residual_scale,
    relative_error_scale,
    replace_diverged_values,
    restore_from_checkpoint,
    scalar_study_results,
    target_device_idx,
    transfer_checkpoint_to_restore,
)


class ScalarPowerTRB(TrainRunBuilder):
    """TrainRunBuilder for a scalar power predictor used in transfer learning.

    Subclasses set SIGNAL (the target variable, e.g. "power_ohm_MW")
    and MODULE_CLS (the predictor module class).
    """

    SIGNAL: ClassVar[str]
    MODULE_CLS: ClassVar[type]

    @staticmethod
    def get_dataloaders(dataloader_config: dict):
        """The scalar power cases load their data through dataloader_config["data_train_run_builder"]."""
        raise NotImplementedError("The scalar power cases build their dataloaders with dataloader_config['data_train_run_builder']")

    @classmethod
    def model_init(cls, train_dl: DataLoader, model_init_config: dict) -> Any:
        """The predictor with its normalizer fitted on the training data, restored from the transfer checkpoint when one is set.

        Under skip_data_init it is an unrestored skeleton (see trb_utils.module_build_config).
        """
        # A sweep trial fits its widths here, at the entries wandb picked for it
        model_init_config = config_with_fitted_widths(cls.MODULE_CLS, model_init_config)
        build_config = module_build_config(model_init_config)
        normalizer = make_normalizer(
            "power_balance",
            model_init_config["data_normalization"],
            model_init_config["stat_normalization"],
            normalizer_fit_dataset(train_dl, build_config),
            device_names_by_idx(),
            target_device_idx(),
            model_init_config["prng_seed"],
            model_init_config.get("stat_device_shares"),
        )
        module = cls.MODULE_CLS.init(model_init_config["model_type"], model_init_config, normalizer)
        transfer_checkpoint = transfer_checkpoint_to_restore(model_init_config)
        if transfer_checkpoint:
            module = restore_from_checkpoint(module, transfer_checkpoint)
        return module

    @classmethod
    def _make_loss_fn(cls, loss_config: dict, training: bool) -> Callable[[Any, Any], jnp.ndarray]:
        """Device-weighted error on the predicted power.

        Training: huber on the residual divided by the device's typical power
        (loss_config residual_scales, from the case's own training data, see trb_utils.residual_scales),
        so every device weighs alike whatever its scale and the swept huber_delta reads as a fraction of the typical value.
        Validation: the relative error of the test suite (trb_utils.relative_error_scale), which reads no delta,
        so the sweep metric val/loss.mean cannot be gamed by shrinking it.
        A non-finite prediction leaves the training loss non-finite, so popsim masks its sample.
        Validation replaces a diverged prediction (non-finite or beyond DIVERGED_SCALAR_LIMIT, trb_utils.replace_diverged_values)
        by the target and charges divergence_penalty_val instead,
        so the validation loss is non-finite only when the data is.
        """
        device_weights = loss_config.get("device_weights", {})
        residual_scales = loss_config["residual_scales"] if training else {}
        divergence_penalty_val = None if training else loss_config["divergence_penalty_val"]
        signal = cls.SIGNAL

        def loss_fn(pred, targ):
            ds_source_idx = targ["ds_source_idx"].data
            sample_weights = per_sample_device_values(ds_source_idx, device_weights, 1.0)
            power_targ = targ[signal].data
            power_pred = getattr(pred, f"{signal}_pred")
            if not training:
                power_pred, diverged = replace_diverged_values(power_pred, power_targ, DIVERGED_SCALAR_LIMIT)
                errors = jnp.abs(power_pred - power_targ) / relative_error_scale(power_targ, signal)
                diverged_weights = sample_weights * diverged.astype(errors.dtype)
                return jnp.mean(sample_weights * errors) + divergence_penalty_val * jnp.mean(diverged_weights)

            power_scale = per_sample_residual_scale(ds_source_idx, residual_scales, signal)
            errors = optax.huber_loss((power_pred - power_targ) / power_scale, delta=loss_config["huber_delta"])
            return jnp.mean(sample_weights * errors)

        return loss_fn

    @classmethod
    def get_loss_fn(cls, loss_config: dict) -> Callable[[Any, Any], jnp.ndarray]:
        return cls._make_loss_fn(loss_config, training=True)

    @classmethod
    def get_val_loss_fn(cls, loss_config: dict) -> Callable[[Any, Any], jnp.ndarray]:
        return cls._make_loss_fn(loss_config, training=False)

    @staticmethod
    def get_optimizer(optimizer_config: dict) -> optax.GradientTransformation:
        return make_exponential_adamw(optimizer_config)

    @classmethod
    def get_val_eval_suite(cls, suite_config) -> EvaluationSuite | None:
        """Validation suite computing the delta-free loss (sweep metric val/loss.mean)."""
        if suite_config is None:
            return None
        return make_loss_eval_suite(cls.get_val_loss_fn(suite_config["loss_config"]))

    @classmethod
    def get_test_eval_suite(cls, suite_config) -> EvaluationSuite | None:
        """The power study results (trb_utils.scalar_study_results), None for sweep trials."""
        if not suite_config:
            return None
        signal = cls.SIGNAL
        return {"study_results": lambda eval_data: scalar_study_results(eval_data, signal, f"{signal}_pred")}

    @staticmethod
    def get_trainable_getter(model_init_config: dict) -> Callable[[Any], Any] | None:
        """Return the selection of the NN and the device embedding of the normalizer, or of the last layer alone in a transfer case

        The normalizer statistics are frozen buffers.

        Returning None here would let the trainer train every array leaf.
        """
        if model_init_config["domain_adaptation"] == "transfer":
            return lambda module: module.nn.layers[-1]
        return lambda module: (module.nn, module.normalizer.trainable_leaves())
