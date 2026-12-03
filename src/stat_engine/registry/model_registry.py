"""Registry of machine-learning estimators (fit/predict layer)."""

from __future__ import annotations

from stat_engine.registry._metadata import ModelMetadata, ProblemType, SemanticDataType
from stat_engine.registry._registry import NamedRegistry

_NUMERIC = (SemanticDataType.NUMERIC,)


def _registry() -> NamedRegistry:
    registry = NamedRegistry()
    registry.register_many(
        (
            ModelMetadata(
                name="linear_regression",
                import_path=(
                    "stat_engine.machine_learning.supervised.regression"
                    ".linear_regression.LinearRegression"
                ),
                problem_type=ProblemType.PREDICTION,
                supported_data_types=_NUMERIC,
                required_inputs=("X", "y"),
                outputs=("predictions", "fitted_parameters"),
                supervised=True,
                description="Multivariate OLS regressor.",
                tags=("regression", "ols"),
            ),
            ModelMetadata(
                name="logistic_regression_ml",
                import_path=(
                    "stat_engine.machine_learning.supervised.classification"
                    ".logistic_regression.LogisticRegression"
                ),
                problem_type=ProblemType.PREDICTION,
                supported_data_types=_NUMERIC + (SemanticDataType.BINARY,),
                required_inputs=("X", "y"),
                outputs=("predictions", "predict_proba", "fitted_parameters"),
                supervised=True,
                supports_predict_proba=True,
                description="Binary logistic classifier (ML layer).",
                tags=("classification", "glm"),
            ),
            ModelMetadata(
                name="kmeans",
                import_path=(
                    "stat_engine.machine_learning.unsupervised.clustering"
                    ".kmeans.KMeans"
                ),
                problem_type=ProblemType.DESCRIPTION,
                supported_data_types=_NUMERIC,
                required_inputs=("X",),
                outputs=("cluster_labels", "cluster_centers", "inertia"),
                supervised=False,
                supports_transform=True,
                description="K-means clustering.",
                tags=("clustering",),
            ),
            ModelMetadata(
                name="pca",
                import_path=(
                    "stat_engine.machine_learning.unsupervised.dimensionality_reduction"
                    ".pca.PCA"
                ),
                problem_type=ProblemType.TRANSFORMATION,
                supported_data_types=_NUMERIC,
                required_inputs=("X",),
                outputs=("components", "transformed", "explained_variance_ratio"),
                supervised=False,
                supports_transform=True,
                description="Principal component analysis.",
                tags=("dimensionality_reduction",),
            ),
        )
    )
    return registry


MODEL_REGISTRY = _registry()