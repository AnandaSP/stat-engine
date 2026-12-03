"""Generic name-indexed registry with import resolution."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable
from typing import TypeVar

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import StatEngineError, ValidationError
from stat_engine.registry._metadata import (
    AlgorithmMetadata,
    RegistryItem,
)

TMeta = TypeVar("TMeta", bound=RegistryItem)


class NamedRegistry:
    """Mutable registry keyed by ``name``."""

    def __init__(self) -> None:
        self._entries: dict[str, RegistryItem] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))

    def items(self) -> tuple[tuple[str, RegistryItem], ...]:
        return tuple(sorted(self._entries.items(), key=lambda pair: pair[0]))

    def values(self) -> tuple[RegistryItem, ...]:
        return tuple(self._entries[name] for name in sorted(self._entries))

    def get(self, name: str) -> RegistryItem:
        if name not in self._entries:
            raise ValidationError(
                f"unknown registry entry {name!r}",
                field="name",
            )
        return self._entries[name]

    def metadata_dict(self, name: str) -> dict[str, object]:
        entry = self.get(name)
        to_dict = getattr(entry, "to_dict", None)
        if not callable(to_dict):
            raise StatEngineError(f"entry {name!r} has no to_dict")
        return dict(to_dict())

    def register(self, entry: RegistryItem) -> None:
        name = entry.name
        if not name.strip() or name != name.strip():
            raise ValidationError(
                "registry name must be a non-empty string",
                field="name",
            )
        if name in self._entries:
            raise ValidationError(
                f"duplicate registry name {name!r}",
                field="name",
            )
        self._entries[name] = entry

    def register_many(self, entries: Iterable[RegistryItem]) -> None:
        for entry in entries:
            self.register(entry)

    def filter(
        self,
        predicate: Callable[[RegistryItem], bool],
    ) -> tuple[RegistryItem, ...]:
        return tuple(entry for entry in self.values() if predicate(entry))

    def merge(self, other: NamedRegistry) -> None:
        for name in other.names():
            self.register(other.get(name))


def resolve_algorithm_class(metadata: AlgorithmMetadata) -> type[Algorithm]:
    """Import and return the :class:`Algorithm` subclass for ``metadata``."""
    if metadata.interface.value != "algorithm_run":
        raise ValidationError(
            f"{metadata.name} is not an Algorithm entry",
            field="import_path",
        )
    return _import_algorithm(metadata.import_path, expected_name=metadata.name)


def _import_algorithm(import_path: str, *, expected_name: str) -> type[Algorithm]:
    if "." not in import_path:
        raise ValidationError(
            "import_path must be a dotted module path",
            field="import_path",
        )
    module_name, _, class_name = import_path.rpartition(".")
    if not module_name or not class_name:
        raise ValidationError("invalid import_path", field="import_path")
    module = importlib.import_module(module_name)
    candidate = getattr(module, class_name, None)
    if not isinstance(candidate, type) or not issubclass(candidate, Algorithm):
        raise StatEngineError(
            f"{import_path} is not an Algorithm subclass",
        )
    declared = getattr(candidate, "name", None)
    if declared != expected_name:
        raise StatEngineError(
            f"{import_path}.name is {declared!r}, expected {expected_name!r}",
        )
    return candidate


def resolve_callable(import_path: str) -> type[object]:
    module_name, _, class_name = import_path.rpartition(".")
    if not module_name or not class_name:
        raise ValidationError("invalid import_path", field="import_path")
    module = importlib.import_module(module_name)
    candidate = getattr(module, class_name, None)
    if not isinstance(candidate, type):
        raise StatEngineError(f"{import_path} is not a class")
    return candidate