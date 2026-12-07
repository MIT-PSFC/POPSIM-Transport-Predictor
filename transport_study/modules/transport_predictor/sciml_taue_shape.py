import jax.numpy as jnp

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

    power_balance: PowerBalance
    profile_predictor: ProfilePredictor

    State = PowerBalance.State

    @classmethod
    def init(
        cls,
        power_balance: PowerBalance,
        profile_predictor: ProfilePredictor,
    ) -> "TransportPredictorSciMLTaueShape":
        return cls(power_balance=power_balance, profile_predictor=profile_predictor)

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
