"""Small transport predictor modules shared by the transport predictor tests"""

import pytest

from transport_study.modules.normalization import (
    CoralFeatureNormalizer,
    make_normalizer,
)
from transport_study.modules.power_balance.p_oh.module import OhmicPower
from transport_study.modules.power_balance.p_rad.module import RadiatedPower
from transport_study.modules.power_balance.sciml_taue_nn import PowerBalanceSciMLTaueNN
from transport_study.modules.profile_predictor.module import N_NN_INPUTS
from transport_study.modules.profile_predictor.sciml_shape import (
    ProfilePredictorSciMLShape,
)
from transport_study.modules.transport_predictor.dd_transformer import (
    TransportPredictorTransformer,
)
from transport_study.modules.transport_predictor.sciml_taue_shape import (
    TransportPredictorSciMLTaueShape,
)
from transport_study.modules.transport_predictor.sciml_torax import (
    TransportPredictorSciMLTorax,
)
from transport_study.tests.modules.transport_predictor.synthetic_plasma import (
    RHO,
    fresh_transformer,
    small_torax,
    with_random_head,
)


@pytest.fixture(scope="module")
def transformer_module() -> TransportPredictorTransformer:
    """A transformer as training leaves it, with a non-zero head."""
    module = fresh_transformer()
    return with_random_head(module)


@pytest.fixture(scope="module")
def sciml_module() -> TransportPredictorSciMLTaueShape:
    small_nn_config = {"nn_width": 4, "nn_depth": 1}
    normalizer = make_normalizer("dimensionless-fgw", "none", None, ("cmod", "mast"), target_idx=1, prng_seed=0)
    p_oh = OhmicPower.init("p_oh", {**small_nn_config, "prng_seed": 0}, normalizer)
    p_rad = RadiatedPower.init("p_rad", {**small_nn_config, "prng_seed": 1}, normalizer)
    power_balance = PowerBalanceSciMLTaueNN.init("sciml-taue-nn", {**small_nn_config, "prng_seed": 42}, normalizer, (p_oh, p_rad))
    profile_normalizer = CoralFeatureNormalizer.identity(2, N_NN_INPUTS)
    # No fit data: the shapes are the zero skeleton a restore fills, which the selection and state tests never evaluate
    profile_init_config = {**small_nn_config, "prng_seed": 0, "n_shapes": 3, "in_size": N_NN_INPUTS}
    profile_predictor = ProfilePredictorSciMLShape.init("sciml-shape-pca", profile_init_config, RHO, profile_normalizer, None)
    return TransportPredictorSciMLTaueShape.init("sciml-taue-shape", {}, RHO, None, (power_balance, profile_predictor))


@pytest.fixture(scope="module")
def torax_module() -> TransportPredictorSciMLTorax:
    return small_torax("constant")
