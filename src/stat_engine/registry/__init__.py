"""Algorithm catalogs for discovery outside the decision engine."""

from stat_engine.registry._metadata import (
    AlgorithmCategory,
    AlgorithmMetadata,
    CleaningMetadata,
    DistributionMetadata,
    GroupCountRequirement,
    ModelMetadata,
    ProblemType,
    SampleDesign,
    SemanticDataType,
    StatisticalTestMetadata,
)
from stat_engine.registry.algorithm_registry import (
    ALGORITHM_REGISTRY,
    algorithms_by_category,
    discover,
    iter_algorithm_metadata,
    iter_statistical_tests,
    load_algorithm,
    load_distribution,
    load_model,
    lookup,
    metadata_as_dict,
    registry_bundle,
    validate_registry,
)
from stat_engine.registry.cleaning_registry import CLEANING_REGISTRY
from stat_engine.registry.distribution_registry import DISTRIBUTION_REGISTRY
from stat_engine.registry.model_registry import MODEL_REGISTRY
from stat_engine.registry.test_registry import TEST_REGISTRY

__all__ = (
    "ALGORITHM_REGISTRY",
    "AlgorithmCategory",
    "AlgorithmMetadata",
    "CLEANING_REGISTRY",
    "CleaningMetadata",
    "DISTRIBUTION_REGISTRY",
    "DistributionMetadata",
    "GroupCountRequirement",
    "MODEL_REGISTRY",
    "ModelMetadata",
    "ProblemType",
    "SampleDesign",
    "SemanticDataType",
    "StatisticalTestMetadata",
    "TEST_REGISTRY",
    "algorithms_by_category",
    "discover",
    "iter_algorithm_metadata",
    "iter_statistical_tests",
    "load_algorithm",
    "load_distribution",
    "load_model",
    "lookup",
    "metadata_as_dict",
    "registry_bundle",
    "validate_registry",
)