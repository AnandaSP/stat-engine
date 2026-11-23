"""JSON-compatible values stored inside immutable results."""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType

from stat_engine.core.errors import ValidationError

JSONScalar = str | int | float | bool | None
JSONValue = JSONScalar | list["JSONValue"] | dict[str, "JSONValue"]
FrozenJSON = JSONScalar | tuple["FrozenJSON", ...] | Mapping[str, "FrozenJSON"]


def freeze_json(value: object, *, field: str) -> FrozenJSON:
    """Copy a JSON-compatible value into an immutable structure."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValidationError(f"{field} must be finite", field=field)
        return value
    if isinstance(value, (list, tuple)):
        return tuple(
            freeze_json(item, field=f"{field}[{index}]")
            for index, item in enumerate(value)
        )
    if isinstance(value, Mapping):
        return _freeze_mapping(value, field=field)
    raise ValidationError(
        f"{field} must be JSON-compatible, got {type(value).__name__}",
        field=field,
    )


def freeze_mapping(value: object, *, field: str) -> Mapping[str, FrozenJSON]:
    """Copy a mapping into an immutable JSON-compatible mapping."""
    if isinstance(value, str) or not isinstance(value, Mapping):
        raise ValidationError(f"{field} must be a mapping", field=field)
    return _freeze_mapping(value, field=field)


def thaw_json(value: FrozenJSON) -> JSONValue:
    """Convert a frozen JSON structure into lists and dicts."""
    if isinstance(value, tuple):
        return [thaw_json(item) for item in value]
    if isinstance(value, Mapping):
        return {key: thaw_json(item) for key, item in value.items()}
    return value


def _freeze_mapping(
    value: Mapping[object, object],
    *,
    field: str,
) -> Mapping[str, FrozenJSON]:
    frozen: dict[str, FrozenJSON] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise ValidationError(
                f"{field} keys must be non-empty strings",
                field=field,
            )
        frozen[key] = freeze_json(item, field=f"{field}.{key}")
    return MappingProxyType(frozen)
