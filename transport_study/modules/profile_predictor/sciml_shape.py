from enum import IntEnum
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from jaxtyping import Array, ArrayLike
from loguru import logger
from popsim import TimeIndepModule
from popsim.basis import Basis1DProtocol, BSplineBasis, InterpedLinearBasis
from popsim.ml import DataLoader
from popsim.ml.rtd_mlp import Activation, RtdMLP

from transport_study import RADIAL_DIM
from transport_study.config import N_RHO_POINTS
from transport_study.modules.model_types import (
    NN_INIT_DEFAULTS,
    mlp_parameter_count,
)
from transport_study.modules.normalization import (
    MAX_FEATURE_COUNT,
    InputNormalizer,
    network_input_count,
)
from transport_study.modules.profile_predictor.module import (
    Inputs,
    Outputs,
    ProfilePredictor,
    static_rhogrid,
)


class ProfileShape(TimeIndepModule):
    """
    A module defining a profile shape on the rho_tor_norm grid [0, 1].

    The profile shape can be specified either directly with points on the rho grid or with a set of coefficients for a B-spline basis.
    """

    basis: Basis1DProtocol  # B-spline basis used to define the profile shape
    coeffs: Array  # Coefficients for the B-spline basis
    normalize: bool = eqx.field(static=True)  # Whether to normalize the profile shape

    def __init__(self, basis: Basis1DProtocol, coeffs: Array, normalize: bool = True):
        self.basis = basis
        self.coeffs = coeffs
        self.normalize = normalize

    def __call__(self, rho: Array, n_normalize: int = 100) -> Array:
        """Evaluate the profile shape at the given rho values.

        Args:
            rho (Array): Grid values at which to evaluate the profile shape.
            n_normalize (int, optional): Number of points to use for normalization. Defaults to 100.

        Returns:
            Array: The profile shape evaluated at each rho value.
        """

        # Check that rho values are between 0 and 1.2
        rho = eqx.error_if(
            rho,
            jnp.any(jnp.logical_or(rho < 0.0, rho > 1.2)),
            "rho values must be in the range [0, 1.2]",
        )

        vals = self.basis(self.coeffs, rho)
        if self.normalize:
            vals = vals / self.integral(n_normalize=n_normalize)
        return vals

    def integral(
        self,
        n_normalize: int = 100,
    ) -> float:
        """Integral of the profile shape over the rho grid domain [0, 1], where the data shapes have unit integral."""
        rho_norm = jnp.linspace(0, 1, n_normalize)
        vals_rho_norm = self.basis(self.coeffs, rho_norm)
        integral = jnp.trapezoid(vals_rho_norm, rho_norm)
        return integral

    @classmethod
    def make_bspline(cls, coeffs: Array, normalize: bool = True) -> "ProfileShape":
        """Create a ProfileShape with a B-spline basis.

        Args:
            coeffs (Array): Coefficients for the B-spline basis.
            normalize (bool, optional): Whether to normalize the profile shape. Defaults to True.

        Returns:
            ProfileShape: A ProfileShape with the specified B-spline basis and coefficients.
        """
        n_splines = coeffs.size
        basis = BSplineBasis(n_comps=n_splines)

        return cls(basis=basis, coeffs=coeffs, normalize=normalize)

    @classmethod
    def make_points(cls, points: Array, grid: Array | np.ndarray, normalize: bool = True) -> "ProfileShape":
        """Create a ProfileShape with points on the grid. To evaluate the profile shape on an arbitrary grid, we use interpolation.

        Args:
            points (Array): points defining the profile shape.
            grid (Array): grid points at which the profile shape is defined.
            normalize (bool, optional): Whether to normalize the profile shape. Defaults to True.

        Returns:
            ProfileShape: A ProfileShape with the specified points and grid.
        """
        assert points.size == grid.size
        # In this case, the "coeffs" are just the points on the grid.
        basis = InterpedLinearBasis(
            grid=grid,
        )
        return cls(basis=basis, coeffs=points, normalize=normalize)


class ShapeType(IntEnum):
    PCA_LIKE = 0
    CONVEX_COMBINATION = 1


def kmeans_initial_guess(
    n_shapes: int,
    te_data: xr.DataArray,
    ne_data: xr.DataArray,
    sample_dim: str,
    seed: int,
):
    """k-means centers of the unit-integral training shapes, seeded so every training seed of a case clusters on its own."""
    from sklearn.cluster import KMeans

    te_data = te_data.transpose(sample_dim, ...)
    ne_data = ne_data.transpose(sample_dim, ...)

    # Small datasets may have fewer samples than shapes
    # (e.g. exnihilo with 1 target shot and it happens to only have 2 or 3 valid profile fits)
    n_clusters = min(n_shapes, te_data.sizes[sample_dim])
    if n_clusters < n_shapes:
        logger.warning(
            f"Only {te_data.sizes[sample_dim]} samples available for {n_shapes} k-means shapes, clustering into {n_clusters} and repeating centers"
        )

    te_kmeans = KMeans(n_clusters=n_clusters, random_state=seed).fit(te_data.values)
    ne_kmeans = KMeans(n_clusters=n_clusters, random_state=seed).fit(ne_data.values)

    # The centers are means of unit-integral shapes, so unit-integral already.
    # normalize is a static field, so it must match the skeleton (ProfilePredictorSciMLShape.init) a restore fills
    te_shapes = [
        ProfileShape.make_points(points=te_kmeans.cluster_centers_[i % n_clusters], grid=te_data[RADIAL_DIM].values, normalize=False)
        for i in range(n_shapes)
    ]
    ne_shapes = [
        ProfileShape.make_points(points=ne_kmeans.cluster_centers_[i % n_clusters], grid=ne_data[RADIAL_DIM].values, normalize=False)
        for i in range(n_shapes)
    ]
    return te_shapes, ne_shapes


def pca_initial_guess(n_shapes: int, te_data: xr.DataArray, ne_data: xr.DataArray, sample_dim: str):
    from xeofs.single import EOF

    # Small datasets may have fewer samples than shapes
    # (e.g. exnihilo with 1 target shot and it happens to only have 2 or 3 valid profile fits)
    n_modes = min(n_shapes, te_data.sizes[sample_dim])
    if n_modes < n_shapes:
        logger.warning(
            f"Only {te_data.sizes[sample_dim]} samples available for {n_shapes} PCA shapes, fitting {n_modes} modes and repeating them"
        )

    # Uncentered, so the leading mode follows the average profile.
    # A centered basis spans only the variations about the mean and cannot represent the profiles themselves.
    te_eof = EOF(n_modes=n_modes, center=False)
    te_eof.fit(te_data, dim=sample_dim)
    te_components = te_eof.components()
    te_shapes = [
        ProfileShape.make_points(
            points=te_components.sel(mode=te_components.mode.values[i % n_modes]).values,
            grid=te_data[RADIAL_DIM].values,
            normalize=False,
        )
        for i in range(n_shapes)
    ]
    ne_eof = EOF(n_modes=n_modes, center=False)
    ne_eof.fit(ne_data, dim=sample_dim)
    ne_components = ne_eof.components()
    ne_shapes = [
        ProfileShape.make_points(
            points=ne_components.sel(mode=ne_components.mode.values[i % n_modes]).values,
            grid=ne_data[RADIAL_DIM].values,
            normalize=False,
        )
        for i in range(n_shapes)
    ]
    return te_shapes, ne_shapes


class ProfilePredictorSciMLShape(ProfilePredictor):
    PARADIGM: ClassVar[str] = "sciml"
    MODEL_TYPES: ClassVar[dict[str, str]] = {"sciml-shape-pca": "SciML shape (PCA)", "sciml-shape-kmeans": "SciML shape (k-means)"}
    WIDTH_HYPERPARAMETERS: ClassVar[dict[str, int]] = {"nn_width": 1}
    # No hidden layer is narrower than the inputs of the network
    WIDTH_FLOORS: ClassVar[dict[str, int]] = {"nn_width": MAX_FEATURE_COUNT["profile"]}
    # The shape points a case may train are outside the sized count
    SIZING_CASE_AXES: ClassVar[dict] = {"freeze_shapes": True}
    HAS_SHAPES: ClassVar[bool] = True
    # How the network outputs combine the shapes of each model type, which also names the fit of its shape basis
    SHAPE_TYPES: ClassVar[dict[str, ShapeType]] = {
        "sciml-shape-pca": ShapeType.PCA_LIKE,
        "sciml-shape-kmeans": ShapeType.CONVEX_COMBINATION,
    }

    nn: RtdMLP
    te_shapes: list[ProfileShape]
    ne_shapes: list[ProfileShape]

    shape_type: ShapeType = eqx.field(static=True)

    @classmethod
    def model_init_defaults(cls, model_type: str) -> dict:
        return {
            **NN_INIT_DEFAULTS,
            # The unit-integral training profiles the shape basis is fitted on
            "te_shape_var": "t_e_shape",
            "ne_shape_var": "n_e_shape",
            "n_shapes": 3,
        }

    @classmethod
    def trainable_parameter_count(cls, model_type: str, model_init_config: dict) -> int:
        """Count the parameters of the network, and the points of the shapes in a case that trains them"""
        n_shapes = model_init_config["n_shapes"]
        num_outputs = 2 * n_shapes + 2
        n_features = network_input_count("profile", model_init_config["data_normalization"])
        network = mlp_parameter_count(n_features, num_outputs, model_init_config["nn_width"], model_init_config["nn_depth"])
        shape_points = 0 if model_init_config["freeze_shapes"] else 2 * n_shapes * N_RHO_POINTS
        return network + shape_points

    @classmethod
    def init(
        cls, model_type: str, model_init_config: dict, rhogrid: ArrayLike, normalizer: InputNormalizer, fit_dl: DataLoader | None
    ) -> "ProfilePredictorSciMLShape":
        """Build the model with its shape basis fitted on the training shapes of fit_dl

        Without fit_dl the shapes are zeros, a skeleton of the same structure for a restore to fill:
        a transfer finetune dataset can also hold fewer samples than shapes.
        """
        n_shapes = model_init_config["n_shapes"]
        shape_type = cls.SHAPE_TYPES[model_type]
        if fit_dl is None:
            rhogrid_jax = jnp.array(rhogrid)
            te_shapes = [
                ProfileShape.make_points(points=jnp.zeros_like(rhogrid_jax), grid=rhogrid_jax, normalize=False) for _ in range(n_shapes)
            ]
            ne_shapes = [
                ProfileShape.make_points(points=jnp.zeros_like(rhogrid_jax), grid=rhogrid_jax, normalize=False) for _ in range(n_shapes)
            ]
        else:
            te_data = fit_dl.ds[model_init_config["te_shape_var"]]
            ne_data = fit_dl.ds[model_init_config["ne_shape_var"]]
            sample_dim = fit_dl.dataset.training_metadata.sample_dim
            if shape_type == ShapeType.PCA_LIKE:
                te_shapes, ne_shapes = pca_initial_guess(n_shapes, te_data, ne_data, sample_dim)
            else:
                te_shapes, ne_shapes = kmeans_initial_guess(n_shapes, te_data, ne_data, sample_dim, seed=model_init_config["prng_seed"])

        prng_key = jax.random.PRNGKey(model_init_config["prng_seed"])
        _key, subkey = jax.random.split(prng_key)
        nn = RtdMLP(
            in_size=normalizer.n_features,
            out_size=len(te_shapes) + len(ne_shapes) + 2,
            width_size=model_init_config["nn_width"],
            depth=model_init_config["nn_depth"],
            activation=Activation.RELU,
            final_activation=Activation.IDENTITY,
            key=subkey,
        )
        return cls(
            model_type=model_type,
            rhogrid=static_rhogrid(rhogrid),
            normalizer=normalizer,
            nn=nn,
            te_shapes=te_shapes,
            ne_shapes=ne_shapes,
            shape_type=shape_type,
        )

    def networks(self) -> tuple:
        return (self.nn,)

    def trainable_leaves(self, transfer: bool, model_init_config: dict) -> list:
        """Leaves of the network and of the device embedding, and the unfrozen shape points

        The shape points train in a case that does not freeze them and is no transfer finetune.
        Never the rho grid of a shape (InterpedLinearBasis.grid).
        """
        if transfer or model_init_config["freeze_shapes"]:
            return super().trainable_leaves(transfer, model_init_config)
        shape_points = [shape.coeffs for shape in (*self.te_shapes, *self.ne_shapes)]
        embedding_leaves = self.normalizer.trainable_leaves()
        return self.leaves_of([self.nn, embedding_leaves, *shape_points])

    def __call__(self, inputs: Inputs | xr.Dataset, debug: bool = False) -> Outputs:
        if isinstance(inputs, xr.Dataset):
            inputs = Inputs.from_dataset(inputs, jnp.array(self.rhogrid))

        nn_inputs = self.normalizer(inputs, inputs.energy_mhd_MJ)

        # Predict the ne then te shape coefficients, then the te and ne correction factors
        coeffs_and_corrections = self.nn(nn_inputs)
        n_ne_shapes = len(self.ne_shapes)
        ne_coeffs = coeffs_and_corrections[:n_ne_shapes]
        te_coeffs = coeffs_and_corrections[n_ne_shapes:-2]
        corrections = coeffs_and_corrections[-2:]

        if self.shape_type == ShapeType.CONVEX_COMBINATION:
            te_coeffs = jax.nn.softmax(te_coeffs)
            ne_coeffs = jax.nn.softmax(ne_coeffs)
        elif self.shape_type == ShapeType.PCA_LIKE:
            # NN outputs are already ready to be used as coefficients.
            pass
        else:
            raise ValueError(f"Invalid shape type: {self.shape_type}")

        # Compute the shapes.
        ne_shapes = jnp.stack(
            [w * shape(inputs.rho) for shape, w in zip(self.ne_shapes, ne_coeffs, strict=True)],
            axis=0,
        )
        te_shapes = jnp.stack(
            [w * shape(inputs.rho) for shape, w in zip(self.te_shapes, te_coeffs, strict=True)],
            axis=0,
        )

        ne_points = jnp.sum(ne_shapes, axis=0) * inputs.n_e_line_average_1e20
        te_approx_keV = inputs.te_approx_from_energy_mhd(inputs.energy_mhd_MJ)
        te_points = jnp.sum(te_shapes, axis=0) * te_approx_keV

        if debug:
            debug_info = {
                "te_coeffs": te_coeffs,
                "ne_coeffs": ne_coeffs,
            }
        else:
            debug_info = None

        output_vector = jnp.concatenate([ne_points, te_points, corrections])
        return self.assemble_profile_outputs(output_vector, debug_info)
