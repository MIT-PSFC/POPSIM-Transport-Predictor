from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import ArrayLike

from transport_study.modules.model_types import NN_INIT_DEFAULTS
from transport_study.modules.normalization import FeatureNormalizer
from transport_study.modules.power_balance.module import PowerBalance
from transport_study.modules.profile_predictor.module import ProfilePredictor
from transport_study.modules.transport_predictor.module import (
    Inputs,
    Output,
    TransportPredictor,
)


class TransportPredictorSciMLTaueShape(TransportPredictor):
    """Transport predictor using a time-dependent power balance and a
    time-independent profile predictor.

    The power balance evolves the stored energy state. Each step the evolving
    Wtot is converted to a normalized beta through the store's own betan formula
    with volume_approx as the volume, exact up to the volume_approx / reconstruction
    volume ratio since the store used the reconstruction volume,
    and fed to the profile predictor, so profile-loss gradients flow into
    the power balance networks and the profiles follow the predicted dynamics.

    The Output surfaces the power balance's Wtot / P_oh / P_rad predictions
    so the training loss can anchor them to the measured signals while the
    whole module trains on the profiles (see TransportPredictorTRB).
    """

    PARADIGM: ClassVar[str] = "sciml"
    MODEL_TYPES: ClassVar[dict[str, str]] = {"sciml-taue-shape": "SciML tau_E + shape"}
    TAKES_SUBMODULES: ClassVar[bool] = True
    # Each submodule normalizes its features with the statistics restored with it
    NORMALIZES_INPUTS: ClassVar[bool] = False
    # The stored energy and the powers the power balance predicts
    ANCHORED_SIGNALS: ClassVar[tuple[str, ...]] = ("energy_mhd_MJ", "power_ohm_MW", "power_radiated_MW")

    power_balance: PowerBalance
    profile_predictor: ProfilePredictor

    State = PowerBalance.State

    @classmethod
    def model_init_defaults(cls, model_type: str) -> dict:
        # No network is built by this class: the config holds no size, and no init reads the seed
        return {"prng_seed": NN_INIT_DEFAULTS["prng_seed"]}

    @classmethod
    def trainable_parameter_count(cls, model_type: str, model_init_config: dict) -> int:
        """No parameter: every network of the model is a submodule restored from its case"""
        return 0

    @classmethod
    def init(
        cls,
        model_type: str,
        model_init_config: dict,
        rhogrid: ArrayLike,
        normalizer: FeatureNormalizer | None,
        submodules: tuple | None,
    ) -> "TransportPredictorSciMLTaueShape":
        power_balance, profile_predictor = submodules
        return cls(model_type=model_type, power_balance=power_balance, profile_predictor=profile_predictor)

    def initial_state(self, observations: dict[str, ArrayLike]) -> PowerBalance.State:
        return self.power_balance.initial_state(observations)

    def trainable_leaves(self, transfer: bool, freeze_submodules: list[str]) -> list | dict:
        """Selection of the power balance, so the two studies agree on what trains, and the network of the profile predictor"""
        power_balance_leaves = self.power_balance.trainable_leaves(transfer, freeze_submodules)
        profile_nn = self.profile_predictor.nn
        if transfer:
            return [*power_balance_leaves, profile_nn.layers[-1].weight, profile_nn.layers[-1].bias]
        return {
            "power_balance": power_balance_leaves,
            "profile_predictor": eqx.filter(profile_nn, eqx.is_inexact_array),
        }

    def __call__(self, state: PowerBalance.State, inputs: Inputs) -> tuple[PowerBalance.State, Output]:
        # The power balance model normalizes internally with its own stats
        pb_state_dot, pb_output = self.power_balance(state=state, inputs=inputs.to_power_balance_inputs())

        # energy_mhd_MJ_pred is the floored current-state estimate (positive_wtot)
        energy_mhd_MJ = pb_output.energy_mhd_MJ_pred
        beta_tor_norm_used = inputs.beta_tor_norm_from_energy_mhd(energy_mhd_MJ)

        rho = jnp.array(self.profile_predictor.rhogrid)
        pp_output = self.profile_predictor(inputs.to_profile_predictor_inputs(rho=rho, beta_tor_norm=beta_tor_norm_used))

        # Unwrap the xr.DataArray profiles: xarray leaves do not survive the
        # stepper output stacking
        ne, te, debug_info = self.positive_profiles(pp_output.ne.data, pp_output.te.data)
        debug_info.update(
            P_cond_MW=pb_output.P_cond_MW,
            taue_pred=pb_output.taue_predictor_output.taue_pred,
            beta_tor_norm_used=beta_tor_norm_used,
        )

        output = Output(
            ne=ne,
            te=te,
            rho=rho,
            energy_mhd_MJ_pred=energy_mhd_MJ,
            power_ohm_MW_pred=pb_output.power_ohm_MW_pred,
            power_radiated_MW_pred=pb_output.power_radiated_MW_pred,
            debug_info=debug_info,
        )
        return pb_state_dot, output
