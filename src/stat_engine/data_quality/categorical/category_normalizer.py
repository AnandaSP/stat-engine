"""Normalize string categories in a copied frame."""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.data_quality._quality import transformation_result
from stat_engine.data_quality.missing_data._result import DatasetChangeResult
from stat_engine.data_quality.missing_data._table import (
    BlankStringPolicy,
    read_frame,
    require_blank_policy,
    selected_names,
)
from stat_engine.profiling._table import is_missing


class CategoryCasePolicy(Enum):
    """How string categories are rewritten."""

    STRIP = "strip"
    LOWER = "lower"
    UPPER = "upper"
    STRIP_AND_LOWER = "strip_and_lower"
    STRIP_AND_UPPER = "strip_and_upper"
    COLLAPSE_WHITESPACE = "collapse_whitespace"


class CategoryNormalizer(Algorithm[object, DatasetChangeResult]):
    """Return a new frame with normalized string categories."""

    name = "category_normalizer"
    result_type = DatasetChangeResult

    def __init__(
        self,
        *,
        case: CategoryCasePolicy = CategoryCasePolicy.STRIP_AND_LOWER,
        columns: Sequence[str] | None = None,
        blanks: BlankStringPolicy = BlankStringPolicy.MISSING,
    ) -> None:
        self.case = _require_case(case)
        self.columns = columns
        self.blanks = require_blank_policy(blanks)

    def validate(self, data: object) -> None:
        read_frame(data, blanks=self.blanks)

    def execute(self, data: object) -> DatasetChangeResult:
        frame = read_frame(data, blanks=self.blanks)
        chosen = selected_names(frame, self.columns)
        explicit = self.columns is not None
        rebuilt = list(frame.columns)
        changed = 0
        affected: list[str] = []
        for name in chosen:
            index = frame.names.index(name)
            column, count = _normalize_column(frame.columns[index], policy=self.case)
            rebuilt[index] = column
            if count:
                affected.append(name)
                changed += count
        return transformation_result(
            self.name,
            blanks=self.blanks,
            frame=frame,
            columns=rebuilt,
            number_changed=changed,
            columns_affected=tuple(affected),
            operation=self.name,
            parameters={
                "case": self.case.value,
                "column_scope": "explicit" if explicit else "all",
            },
            limitations=(
                "Only string cells are rewritten. Numbers and booleans are unchanged.",
            ),
        )


def _normalize_column(
    values: tuple[object, ...],
    *,
    policy: CategoryCasePolicy,
) -> tuple[tuple[object, ...], int]:
    filled: list[object] = []
    changed = 0
    for value in values:
        if is_missing(value) or not isinstance(value, str):
            filled.append(value)
            continue
        normalized = _apply_policy(value, policy)
        if normalized != value:
            changed += 1
        filled.append(normalized)
    return tuple(filled), changed


def _apply_policy(text: str, policy: CategoryCasePolicy) -> str:
    if policy is CategoryCasePolicy.STRIP:
        return text.strip()
    if policy is CategoryCasePolicy.LOWER:
        return text.lower()
    if policy is CategoryCasePolicy.UPPER:
        return text.upper()
    if policy is CategoryCasePolicy.STRIP_AND_LOWER:
        return text.strip().lower()
    if policy is CategoryCasePolicy.STRIP_AND_UPPER:
        return text.strip().upper()
    collapsed = " ".join(text.split())
    return collapsed


def _require_case(case: object) -> CategoryCasePolicy:
    if not isinstance(case, CategoryCasePolicy):
        raise ValidationError("case must be a CategoryCasePolicy", field="case")
    return case
