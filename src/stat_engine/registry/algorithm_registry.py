"""Unified discovery of algorithm metadata across the engine."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

from stat_engine.core.errors import StatEngineError, ValidationError
from stat_engine.registry._general_catalog import general_algorithm_entries
from stat_engine.registry._metadata import (
    AlgorithmCategory,
    AlgorithmMetadata,
    DistributionMetadata,
    ModelMetadata,
    RegistryItem,
    StatisticalTestMetadata,
)
from stat_engine.registry._registry import (
    NamedRegistry,
    resolve_algorithm_class,
    resolve_callable,
)
from stat_engine.registry.cleaning_registry import CLEANING_REGISTRY
from stat_engine.registry.distribution_registry import DISTRIBUTION_REGISTRY
from stat_engine.registry.model_registry import MODEL_REGISTRY
from stat_engine.registry.test_registry import TEST_REGISTRY


@dataclass(frozen=True)
class RegistryBundle:
    """Separate views over catalogued capabilities."""

    algorithms: NamedRegistry
    tests: NamedRegistry
    cleaning: NamedRegistry
    distributions: NamedRegistry
    models: NamedRegistry


def _build_algorithms() -> NamedRegistry:
    registry = NamedRegistry()
    registry.register_many(general_algorithm_entries())
    registry.merge(TEST_REGISTRY)
    registry.merge(CLEANING_REGISTRY)
    return registry


ALGORITHM_REGISTRY = _build_algorithms()


def registry_bundle() -> RegistryBundle:
    """Return structured registry views for clients that avoid decision logic."""
    return RegistryBundle(
        algorithms=ALGORITHM_REGISTRY,
        tests=TEST_REGISTRY,
        cleaning=CLEANING_REGISTRY,
        distributions=DISTRIBUTION_REGISTRY,
        models=MODEL_REGISTRY,
    )


def iter_algorithm_metadata() -> Iterator[AlgorithmMetadata]:
    for entry in ALGORITHM_REGISTRY.values():
        if isinstance(entry, AlgorithmMetadata):
            yield entry


def iter_statistical_tests() -> Iterator[StatisticalTestMetadata]:
    for entry in TEST_REGISTRY.values():
        if isinstance(entry, StatisticalTestMetadata):
            yield entry


def algorithms_by_category(
    category: AlgorithmCategory,
) -> tuple[AlgorithmMetadata, ...]:
    return tuple(
        entry
        for entry in iter_algorithm_metadata()
        if entry.category == category
    )


def lookup(name: str) -> RegistryItem:
    """Resolve a name from any catalog (algorithms, distributions, models)."""
    if name in ALGORITHM_REGISTRY:
        return ALGORITHM_REGISTRY.get(name)
    if name in DISTRIBUTION_REGISTRY:
        return DISTRIBUTION_REGISTRY.get(name)
    if name in MODEL_REGISTRY:
        return MODEL_REGISTRY.get(name)
    raise ValidationError(f"unknown algorithm or model name {name!r}", field="name")


def metadata_as_dict(name: str) -> dict[str, object]:
    item = lookup(name)
    to_dict = getattr(item, "to_dict", None)
    if not callable(to_dict):
        raise StatEngineError(f"{name!r} metadata is not serializable")
    return dict(to_dict())


def load_algorithm(name: str) -> type[object]:
    item = lookup(name)
    if not isinstance(item, AlgorithmMetadata):
        raise ValidationError(
            f"{name!r} is not registered as an Algorithm",
            field="name",
        )
    return resolve_algorithm_class(item)


def load_model(name: str) -> type[object]:
    item = MODEL_REGISTRY.get(name)
    if not isinstance(item, ModelMetadata):
        raise ValidationError(f"{name!r} is not a model entry", field="name")
    return resolve_callable(item.import_path)


def load_distribution(name: str) -> type[object]:
    item = DISTRIBUTION_REGISTRY.get(name)
    if not isinstance(item, DistributionMetadata):
        raise ValidationError(
            f"{name!r} is not a distribution entry",
            field="name",
        )
    return resolve_callable(item.import_path)


def validate_registry(
    *,
    algorithm_loader: Callable[[AlgorithmMetadata], object] = resolve_algorithm_class,
) -> list[str]:
    """Import every Algorithm entry and confirm ``name`` alignment.

    Returns a list of warning strings (empty when all links resolve).
    """
    warnings: list[str] = []
    for metadata in iter_algorithm_metadata():
        try:
            algorithm_loader(metadata)
        except (StatEngineError, ValidationError, ImportError) as exc:
            warnings.append(f"{metadata.name}: {exc}")
    return warnings


def discover(
    *,
    category: AlgorithmCategory | None = None,
    tag: str | None = None,
    is_test: bool | None = None,
) -> tuple[RegistryItem, ...]:
    """Filter metadata without embedding selection rules for recommendations."""
    items: Iterable[RegistryItem]
    if is_test:
        items = TEST_REGISTRY.values()
    elif is_test is False:
        items = (
            entry
            for entry in ALGORITHM_REGISTRY.values()
            if not isinstance(entry, StatisticalTestMetadata)
        )
    else:
        items = ALGORITHM_REGISTRY.values()
    result: list[RegistryItem] = []
    for entry in items:
        if category is not None and isinstance(entry, AlgorithmMetadata):
            if entry.category != category:
                continue
        if tag is not None and isinstance(entry, AlgorithmMetadata):
            if tag not in entry.tags:
                continue
        result.append(entry)
    return tuple(result)