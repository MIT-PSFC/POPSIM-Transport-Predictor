"""Small transport predictor modules shared by the transport predictor tests"""

import jax
import pytest

from transport_study.modules.normalization import (
    CoralFeatureNormalizer,
    RawNormalizer,
)
from transport_study.modules.power_balance.p_oh.module import OhmicPower
from transport_study.modules.power_balance.p_rad.module import RadiatedPower
from transport_study.modules.power_balance.sciml_taue_nn import PowerBalanceSciMLTaueNN
from transport_study.modules.profile_predictor.dd_mlp import ProfilePredictorMLP
from transport_study.modules.profile_predictor.module import N_NN_INPUTS
from transport_study.modules.transport_predictor.dd_transformer import (
    TransportPredictorTransformer,
)
from transport_study.modules.transport_predictor.module import (
    make_transport_nn_input_normalizer,
)
from transport_study.modules.transport_predictor.sciml_taue_shape import (
    TransportPredictorSciMLTaueShape,
)
from transport_study.modules.transport_predictor.sciml_torax import (
    TransportPredictorSciMLTorax,
)
from transport_study.modules.transport_predictor.train_configs import (
    make_transport_torax_config,
)
from transport_study.tests.modules.transport_predictor.synthetic_plasma import (
    RHO,
    fresh_transformer,
    with_random_head,
)


@pytest.fixture(scope="module")
def transformer_module() -> TransportPredictorTransformer:
    """A transformer as training leaves it, with a non-zero head."""
    module = fresh_transformer()
    return with_random_head(module)


@pytest.fixture(scope="module")
def sciml_module() -> TransportPredictorSciMLTaueShape:
    p_oh = OhmicPower.init(nn_width=4, nn_depth=1, prng_seed=0, normalizer=RawNormalizer())
    p_rad = RadiatedPower.init(nn_width=4, nn_depth=1, prng_seed=1, normalizer=RawNormalizer())
    power_balance = PowerBalanceSciMLTaueNN.init(
        nn_width=4,
        nn_depth=1,
        p_oh_predictor=p_oh,
        p_rad_predictor=p_rad,
        normalizer=RawNormalizer(),
        prng_seed=42,
    )
    profile_predictor = ProfilePredictorMLP(
        nn_width=4,
        nn_depth=1,
        rhogrid=tuple(RHO.tolist()),
        key=jax.random.PRNGKey(0),
        normalizer=CoralFeatureNormalizer.identity(2, N_NN_INPUTS),
    )
    return TransportPredictorSciMLTaueShape.init(power_balance=power_balance, profile_predictor=profile_predictor)


@pytest.fixture(scope="module")
def torax_module() -> TransportPredictorSciMLTorax:
    return TransportPredictorSciMLTorax.init(
        rhogrid=RHO,
        torax_config=make_transport_torax_config("constant"),
        nn_width=8,
        nn_depth=2,
        prng_seed=0,
        normalizer=make_transport_nn_input_normalizer("physics", None, 2, target_idx=0),
        sim_dt=0.001,
        transport_model="constant",
        geometry_builder="circular",
        delta_exponent=2.0,
    )
