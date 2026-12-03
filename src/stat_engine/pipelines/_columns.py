"""Column slices used by pipelines. Frames are only read."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

from stat_engine.core.errors import ValidationError
from stat_engine.decision_engine._context import (
    likely_semantic_type,
    profile_columns,
)
from stat_engine.descriptive.variance import VarianceKind, calculate_variance
from stat_engine.profiling._table import column_sample, is_missing

_NUMERIC_ROLES = frozenset({"continuous", "discrete", "count"})
_GROUP_ROLES = frozenset(
    {"nominal_categorical", "ordinal_categorical", "binary", "categorical"}
)


def numeric_values(frame: object, column: str) -> tuple[object, ...]:
    """Return one column with missing cells left in place."""
    return column_sample(frame, column).values


def is_numeric_column(frame: object, column: str) -> bool:
    values = numeric_values(frame, column)
    observed = [value for value in values if not is_missing(value)]
    if not observed:
        return False
    return all(_is_number(value) for value in observed)


def split_groups(
    frame: object,
    *,
    outcome: str,
    grouping: str,
) -> tuple[tuple[str, tuple[object, ...]], ...]:
    """Return ``(level, outcome values)`` in first-seen group order."""
    labels = numeric_values(frame, grouping)
    outcomes = numeric_values(frame, outcome)
    if len(labels) != len(outcomes):
        raise ValidationError(
            "outcome and grouping columns differ in length",
            field="grouping_column",
        )
    order: list[str] = []
    buckets: dict[str, list[object]] = {}
    for label, value in zip(labels, outcomes, strict=True):
        if is_missing(label) or is_missing(value):
            continue
        key = str(label)
        if key not in buckets:
            order.append(key)
            buckets[key] = []
        buckets[key].append(value)
    return tuple((key, tuple(buckets[key])) for key in order)


def group_variances(
    groups: Sequence[tuple[str, Sequence[object]]],
) -> tuple[float, ...] | None:
    """Sample variances for groups with at least two finite numbers."""
    variances: list[float] = []
    for _name, values in groups:
        numbers = cast(
            list[int | float],
            [value for value in values if _is_number(value)],
        )
        if len(numbers) < 2:
            return None
        variance, _divisor = calculate_variance(numbers, kind=VarianceKind.SAMPLE)
        variances.append(variance)
    if len(variances) < 2:
        return None
    return tuple(variances)


def infer_column_roles(
    profile: Mapping[str, object],
    *,
    target_column: str | None,
    grouping_column: str | None,
) -> tuple[str | None, str | None, tuple[str, ...]]:
    """Fill missing roles only when the profile has a single candidate."""
    warnings: list[str] = []
    target = target_column
    grouping = grouping_column
    if target is None:
        numeric = _columns_with_roles(profile, _NUMERIC_ROLES)
        if len(numeric) == 1:
            target = numeric[0]
            warnings.append(
                f"Inferred target_column={target!r} "
                "because it is the only numeric semantic column."
            )
        elif len(numeric) > 1:
            warnings.append(
                "target_column was not set and several numeric columns exist."
            )
    if grouping is None:
        groups = _columns_with_roles(profile, _GROUP_ROLES)
        if target is not None:
            groups = tuple(name for name in groups if name != target)
        if len(groups) == 1:
            grouping = groups[0]
            warnings.append(
                f"Inferred grouping_column={grouping!r} "
                "because it is the only low-cardinality categorical column."
            )
        elif len(groups) > 1:
            warnings.append(
                "grouping_column was not set and several categorical columns exist."
            )
    return target, grouping, tuple(warnings)


def _columns_with_roles(
    profile: Mapping[str, object],
    roles: frozenset[str],
) -> tuple[str, ...]:
    names: list[str] = []
    for document in profile_columns(profile):
        meta = document.get("metadata")
        if not isinstance(meta, Mapping):
            continue
        name = meta.get("column")
        semantic = meta.get("likely_semantic_type")
        if (
            isinstance(name, str)
            and isinstance(semantic, str)
            and semantic in roles
            and semantic != "identifier"
        ):
            names.append(name)
    return tuple(names)


def semantic_type(profile: Mapping[str, object], column: str) -> str | None:
    return likely_semantic_type(profile, column)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
