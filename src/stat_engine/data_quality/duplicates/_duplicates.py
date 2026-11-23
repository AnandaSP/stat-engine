"""Duplicate row detection helpers."""

from __future__ import annotations

from collections import defaultdict
from typing import cast

from stat_engine.core.errors import ValidationError
from stat_engine.data_quality.missing_data._table import FrameCopy
from stat_engine.profiling._table import is_missing


def require_keys(keys: object) -> tuple[str, ...]:
    if isinstance(keys, str) or not isinstance(keys, (list, tuple)):
        raise ValidationError("keys must be a sequence of column names", field="keys")
    if len(keys) == 0:
        raise ValidationError("keys must contain at least one column", field="keys")
    names: list[str] = []
    for index, key in enumerate(keys):
        if not isinstance(key, str) or key == "":
            raise ValidationError(
                "keys must contain non-empty strings",
                field=f"keys[{index}]",
            )
        if key in names:
            raise ValidationError(
                f"keys must not repeat {key!r}",
                field=f"keys[{index}]",
            )
        names.append(key)
    return tuple(names)


def exact_duplicate_groups(frame: FrameCopy) -> tuple[dict[str, object], ...]:
    """Return groups of row indices with identical values in every column."""
    buckets: dict[tuple[object, ...], list[int]] = defaultdict(list)
    for row in range(frame.row_count):
        signature = tuple(frame.columns[col][row] for col in range(len(frame.names)))
        buckets[signature].append(row)
    groups: list[dict[str, object]] = []
    for rows in buckets.values():
        if len(rows) < 2:
            continue
        groups.append(
            {
                "row_indices": tuple(sorted(rows)),
                "duplicate_count": len(rows),
            }
        )
    groups.sort(key=lambda item: cast(tuple[int, ...], item["row_indices"]))
    return tuple(groups)


def key_duplicate_groups(
    frame: FrameCopy,
    keys: tuple[str, ...],
) -> tuple[dict[str, object], ...]:
    """Return groups of row indices that share the same key values."""
    for key in keys:
        if key not in frame.names:
            raise ValidationError(f"column {key!r} is not in the frame", field="keys")
    indices = [frame.names.index(key) for key in keys]
    buckets: dict[tuple[object, ...], list[int]] = defaultdict(list)
    for row in range(frame.row_count):
        signature = tuple(frame.columns[index][row] for index in indices)
        if any(is_missing(part) for part in signature):
            continue
        buckets[signature].append(row)
    groups: list[dict[str, object]] = []
    for signature, rows in buckets.items():
        if len(rows) < 2:
            continue
        groups.append(
            {
                "keys": keys,
                "key_values": signature,
                "row_indices": tuple(sorted(rows)),
                "duplicate_count": len(rows),
            }
        )
    groups.sort(key=lambda item: cast(tuple[int, ...], item["row_indices"]))
    return tuple(groups)
