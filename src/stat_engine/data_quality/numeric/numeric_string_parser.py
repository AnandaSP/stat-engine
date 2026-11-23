"""Parse numeric strings into numbers in a copied frame."""

from __future__ import annotations

import math
import numbers
import re
from collections.abc import Sequence

from stat_engine.core.algorithm import Algorithm
from stat_engine.data_quality._quality import transformation_result
from stat_engine.data_quality.missing_data._result import DatasetChangeResult
from stat_engine.data_quality.missing_data._table import (
    BlankStringPolicy,
    read_frame,
    require_blank_policy,
    selected_names,
)
from stat_engine.profiling._table import is_missing

_INTEGER = re.compile(r"[+-]?\d+")
_FLOAT = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?")


class NumericStringParser(Algorithm[object, DatasetChangeResult]):
    """Convert parseable string cells to int or float."""

    name = "numeric_string_parser"
    result_type = DatasetChangeResult

    def __init__(
        self,
        *,
        columns: Sequence[str] | None = None,
        blanks: BlankStringPolicy = BlankStringPolicy.MISSING,
    ) -> None:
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
            column, count = _parse_column(frame.columns[index])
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
            parameters={"column_scope": "explicit" if explicit else "all"},
            limitations=(
                "Unparseable strings are left unchanged.",
                "Bools and existing numbers are not rewritten.",
            ),
        )


def _parse_column(values: tuple[object, ...]) -> tuple[tuple[object, ...], int]:
    filled: list[object] = []
    changed = 0
    for value in values:
        parsed = _parse_value(value)
        if parsed is not None and parsed is not value:
            changed += 1
            filled.append(parsed)
        else:
            filled.append(value)
    return tuple(filled), changed


def _parse_value(value: object) -> object | None:
    if is_missing(value) or isinstance(value, bool):
        return None
    if isinstance(value, numbers.Real):
        return None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if _INTEGER.fullmatch(text):
        try:
            return int(text)
        except OverflowError:
            return None
    if _FLOAT.fullmatch(text):
        number = float(text)
        if math.isfinite(number):
            return number
    return None
