"""Random layers the module tests of every family share"""

import equinox as eqx
import jax


def random_linear(linear: eqx.nn.Linear, seed: int = 0) -> eqx.nn.Linear:
    """Return the layer with a small random weight and bias, as training returns the zero last layer of a data-driven model"""
    key = jax.random.PRNGKey(seed)
    key_weight, key_bias = jax.random.split(key)
    weight_normal = jax.random.normal(key_weight, linear.weight.shape)
    bias_normal = jax.random.normal(key_bias, linear.bias.shape)
    weight = 0.1 * weight_normal
    bias = 0.1 * bias_normal
    return eqx.tree_at(lambda layer: (layer.weight, layer.bias), linear, (weight, bias))
