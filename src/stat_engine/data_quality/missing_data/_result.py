"""Results that either describe missingness or carry a new table.

Diagnosis never includes a replacement dataset. A transformation result
does, and it records that the caller's table was not modified.
"""

from __future__ import annotations

import datetime
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from stat_engine.core._json import JSONValue
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.data_quality.missing_data._table import BlankStringPolicy

DIAGNOSIS_LIMITATION = (
    "This result describes missingness. It does not change the dataset."
)
TRANSFORM_LIMITATION = (
    "This result contains a new dataset. The caller's dataset was not modified."
)


def diagnosis_result(
    algorithm_name: str,
    *,
    blanks: BlankStringPolicy,
    original_missing_count: int,
    limitations: Sequence[str] = (),
    warnings: Sequence[str] = (),
    evidence: Mapping[str, object],
) -> AnalysisResult:
    """Build a diagnosis that reports no data change."""
    return AnalysisResult(
        algorithm_name=algorithm_name,
        warnings=tuple(warnings),
        metadata={
            "modifies_dataset": False,
            "blank_policy": blanks.value,
            "number_changed": 0,
            "columns_affected": (),
            "original_missing_count": original_missing_count,
            "resulting_missing_count": original_missing_count,
            "limitations": (DIAGNOSIS_LIMITATION, *limitations),
            "evidence": dict(evidence),
        },
    )


def transform_result(
    algorithm_name: str,
    *,
    blanks: BlankStringPolicy,
    method: str,
    names: Sequence[str],
    columns: Sequence[Sequence[object]],
    original_missing_count: int,
    resulting_missing_count: int,
    number_changed: int,
    columns_affected: Sequence[str],
    limitations: Sequence[str] = (),
    warnings: Sequence[str] = (),
    evidence: Mapping[str, object] | None = None,
) -> DatasetChangeResult:
    """Build a new table and the record of what the transform changed."""
    return DatasetChangeResult(
        algorithm_name=algorithm_name,
        warnings=tuple(warnings),
        metadata={
            "modifies_dataset": True,
            "blank_policy": blanks.value,
            "method": method,
            "number_changed": number_changed,
            "columns_affected": tuple(columns_affected),
            "original_missing_count": original_missing_count,
            "resulting_missing_count": resulting_missing_count,
            "limitations": (TRANSFORM_LIMITATION, *limitations),
            "evidence": {} if evidence is None else dict(evidence),
        },
        dataset_columns=tuple(names),
        dataset_values=tuple(tuple(column) for column in columns),
    )


@dataclass(frozen=True)
class DatasetChangeResult(AnalysisResult):
    """Analysis result that also carries a replacement table.

    ``dataset_columns`` and ``dataset_values`` are a column-major copy.
    Algorithms assign this object instead of writing into the input frame.
    """

    dataset_columns: tuple[str, ...] = ()
    dataset_values: tuple[tuple[object, ...], ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.dataset_columns) != len(self.dataset_values):
            raise ValidationError(
                "dataset columns and values must have the same length",
                field="dataset",
            )
        width = len(self.dataset_values[0]) if self.dataset_values else 0
        for index, column in enumerate(self.dataset_values):
            if len(column) != width:
                raise ValidationError(
                    "dataset columns must have the same number of rows",
                    field=f"dataset_values[{index}]",
                )

    def to_dict(self) -> dict[str, JSONValue]:
        """Return a JSON document, including the replacement table."""
        document = super().to_dict()
        document["dataset"] = {
            "columns": list(self.dataset_columns),
            "values": [
                [_json_cell(value) for value in column]
                for column in self.dataset_values
            ],
        }
        return document


def _json_cell(value: object) -> JSONValue:
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationError("dataset values must be finite", field="dataset")
        return value
    if isinstance(value, datetime.datetime) or isinstance(value, datetime.date):
        return value.isoformat()
    return str(value)
