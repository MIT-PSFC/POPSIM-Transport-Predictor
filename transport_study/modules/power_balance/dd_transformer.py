import chex
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array
from popsim import discrete_no_save_field
from popsim.ml.dataloading import HISTORY_VAR_SUFFIX

from transport_study.modules.normalization import N_FEATURES, InputNormalizer
from transport_study.modules.power_balance.module import (
    PowerBalance,
    TauePredictorOutputs,
)

# Measured Wtot of the steps before a sample, attached by the dataloader of a transformer case (history_vars)
WTOT_HISTORY_VAR = f"energy_mhd_MJ{HISTORY_VAR_SUFFIX}"


class PowerBalanceTransformer(PowerBalance):
    """Purely data-driven dW/dt predictor with recurrent causal attention.

    A rolling buffer of the Wtot of the last history_len steps is carried in the module State as a DISCRETE field.
    It starts as the measured Wtot of the steps before the sample, and every step shifts a predicted value into it.
    The simple-Euler stepper integrates only continuous state (energy_mhd_MJ)
    and passes discrete fields through as the next state directly
    (see popsim.simulate._single_step and popsim.modules.delay.DelayBuffer for the pattern),
    so the buffer update is an exact discrete shift.
    no_save keeps the (history_len,) buffer out of the recorded simulation output.

    Each step: shift the current (floored) Wtot state into the buffer,
    embed the normalized 7 inputs to a query token,
    embed each buffered Wtot value plus a learned per-slot position embedding to key/value tokens,
    attend (causal by construction, the buffer only ever contains current and past values),
    then a residual connection and an MLP head produce a bounded energy_mhd_MJ_dot.
    Scalar Wtot tokens are indistinguishable beyond their value,
    so without the position embedding attention would be
    permutation-invariant over the history and unable to read trends.
    As in the mlp, the normalizer (built with_energy) scales every buffered Wtot at the current inputs
    and maps the head output back to dW/dt (normalize_with_energy, energy_rate_scale).

    With predicts_powers (a multiobjective case) the head has two more outputs,
    P_oh and P_rad on the same normalized power scale as dW/dt.
    They do not enter the Wtot update, they only give the training loss extra targets to anchor.
    """

    normalizer: InputNormalizer
    feature_embed: eqx.nn.Linear
    wtot_embed: eqx.nn.Linear
    pos_embed: Array
    attention: eqx.nn.MultiheadAttention
    head: eqx.nn.MLP
    history_len: int = eqx.field(static=True)
    d_model: int = eqx.field(static=True)
    predicts_powers: bool = eqx.field(static=True)

    @chex.dataclass
    class State:
        energy_mhd_MJ: float
        # (history_len,) energy_mhd_MJ of the steps before the current one, most recent last:
        # measured before the sample, predicted within it
        history: Array = discrete_no_save_field(default=None)

    def __call__(self, state: "PowerBalanceTransformer.State", inputs: InputNormalizer.Inputs) -> tuple:
        # Shift the buffer by one and insert the current predicted Wtot at the end
        wtot_now = self.positive_wtot(state.energy_mhd_MJ)
        new_history = jnp.concatenate([state.history[1:], wtot_now[None]])

        # Every buffered Wtot normalized at the current inputs, the last row holds the current state
        normalized_vecs = jax.vmap(lambda energy_mhd_MJ: self.normalizer.normalize_with_energy(inputs, energy_mhd_MJ))(new_history)
        query = self.feature_embed(normalized_vecs[-1, :N_FEATURES])
        normalized_history = normalized_vecs[:, N_FEATURES]

        tokens = jax.vmap(self.wtot_embed)(normalized_history[:, None]) + self.pos_embed
        attn_out = self.attention(query[None, :], tokens, tokens)[0]
        latent = query + attn_out
        # [dW/dt] or, with predicts_powers, [dW/dt, P_oh, P_rad], all on the normalized power scale
        nn_out = self.head(latent)
        energy_rate_scale = self.normalizer.energy_rate_scale(inputs)
        energy_mhd_MJ_dot_unbounded = energy_rate_scale * nn_out[0]
        energy_mhd_MJ_dot = self.bound_wtot_dot(state.energy_mhd_MJ, energy_mhd_MJ_dot_unbounded)
        state_out = PowerBalanceTransformer.State(energy_mhd_MJ=energy_mhd_MJ_dot, history=new_history)
        power_ohm_MW_pred = energy_rate_scale * nn_out[1] if self.predicts_powers else jnp.nan
        power_radiated_MW_pred = energy_rate_scale * nn_out[2] if self.predicts_powers else jnp.nan
        output = PowerBalance.Output(
            energy_mhd_MJ_pred=wtot_now,
            P_cond_MW=jnp.nan,  # Not predicted in this model
            taue_predictor_output=TauePredictorOutputs(taue_pred=jnp.nan, debug_info={"nn_out": nn_out[0]}),
            power_ohm_MW_pred=power_ohm_MW_pred,
            power_radiated_MW_pred=power_radiated_MW_pred,
        )
        return state_out, output

    @classmethod
    def init(
        cls,
        d_model: int,
        num_heads: int,
        history_len: int,
        nn_width: int,
        nn_depth: int,
        normalizer: InputNormalizer,
        predicts_powers: bool,
        prng_seed: int = 42,
    ) -> "PowerBalanceTransformer":
        key_embed, key_wtot, key_pos, key_attn, key_head = jax.random.split(jax.random.PRNGKey(prng_seed), 5)
        feature_embed = eqx.nn.Linear(N_FEATURES, d_model, key=key_embed)
        wtot_embed = eqx.nn.Linear(1, d_model, key=key_wtot)
        # Small random init breaks slot symmetry when the buffer holds a constant history
        # (a sample at the start of a shot)
        pos_embed = 0.02 * jax.random.normal(key_pos, (history_len, d_model))
        attention = eqx.nn.MultiheadAttention(num_heads=num_heads, query_size=d_model, key=key_attn)
        head = eqx.nn.MLP(
            in_size=d_model,
            out_size=3 if predicts_powers else 1,
            width_size=nn_width,
            depth=nn_depth,
            key=key_head,
        )
        return cls(
            normalizer=normalizer,
            feature_embed=feature_embed,
            wtot_embed=wtot_embed,
            pos_embed=pos_embed,
            attention=attention,
            head=head,
            history_len=history_len,
            d_model=d_model,
            predicts_powers=predicts_powers,
        )
