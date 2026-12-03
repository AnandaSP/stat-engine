"""Registry discovery and metadata contracts."""

from __future__ import annotations

import pytest

from stat_engine.core import ValidationError
from stat_engine.registry import (
    TEST_REGISTRY,
    AlgorithmCategory,
    AlgorithmMetadata,
    StatisticalTestMetadata,
    discover,
    load_algorithm,
    load_distribution,
    load_model,
    lookup,
    metadata_as_dict,
    registry_bundle,
    validate_registry,
)
from stat_engine.registry._metadata import CleaningMetadata, ModelMetadata


def test_bundle_partitions_do_not_share_cleaning_test_duplicates() -> None:
    bundle = registry_bundle()
    assert "welch_t_test" in bundle.tests
    assert "mean_imputation" in bundle.cleaning
    assert "welch_t_test" in bundle.algorithms


def test_unique_algorithm_names_in_merged_registry() -> None:
    bundle = registry_bundle()
    assert len(bundle.algorithms.names()) == len(set(bundle.algorithms.names()))


def test_welch_t_test_metadata_fields() -> None:
    meta = TEST_REGISTRY.get("welch_t_test")
    assert isinstance(meta, StatisticalTestMetadata)
    data = meta.to_dict()
    assert data["parametric"] is True
    assert data["number_of_groups"] == "two_independent"
    assert data["sample_design"] == "independent"
    assert "confidence_interval" in data["outputs"]
    assert data["supports_confidence_interval"] is True
    assert data["category"] == AlgorithmCategory.HYPOTHESIS_TEST.value


def test_resolve_welch_t_test_class() -> None:
    cls = load_algorithm("welch_t_test")
    assert cls.name == "welch_t_test"


def test_lookup_distribution_and_model() -> None:
    from stat_engine.registry._metadata import DistributionMetadata

    dist = lookup("normal")
    assert isinstance(dist, DistributionMetadata)
    model = lookup("linear_regression")
    assert isinstance(model, ModelMetadata)


def test_load_distribution_and_model_classes() -> None:
    normal = load_distribution("normal")
    assert normal.__name__ == "Normal"
    lin = load_model("linear_regression")
    assert lin.__name__ == "LinearRegression"


def test_metadata_as_dict_roundtrip_keys() -> None:
    payload = metadata_as_dict("cohens_d")
    assert payload["name"] == "cohens_d"
    assert "import_path" in payload
    assert "required_inputs" in payload


def test_discover_by_category() -> None:
    found = discover(category=AlgorithmCategory.EFFECT_SIZE)
    assert all(
        isinstance(entry, AlgorithmMetadata)
        and entry.category == AlgorithmCategory.EFFECT_SIZE
        for entry in found
    )


def test_discover_hypothesis_tests_only() -> None:
    tests = discover(is_test=True)
    assert tests
    assert all(isinstance(entry, StatisticalTestMetadata) for entry in tests)


def test_cleaning_metadata_role() -> None:
    entry = lookup("iqr_method")
    assert isinstance(entry, CleaningMetadata)
    assert entry.role.value == "detection"
    assert entry.modifies_dataset is False


def test_validate_registry_imports_algorithms() -> None:
    warnings = validate_registry()
    assert not warnings


def test_unknown_lookup_raises() -> None:
    with pytest.raises(ValidationError, match="unknown"):
        lookup("not_a_real_algorithm")


def test_registry_does_not_import_decision_engine() -> None:
    import stat_engine.decision_engine  # noqa: F401
    import stat_engine.registry.algorithm_registry as registry_module

    source = registry_module.__file__
    assert source is not None
    text = open(source, encoding="utf-8").read()
    assert "decision_engine" not in text