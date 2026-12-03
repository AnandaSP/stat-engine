"""Detection-only data-quality pass.

Imputation and other transforms are not run here. Each algorithm copies
what it needs and reports structured evidence.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from stat_engine.core.results import AnalysisResult
from stat_engine.data_quality.duplicates.exact_duplicates import ExactDuplicates
from stat_engine.data_quality.missing_data.missing_count import MissingCount
from stat_engine.data_quality.missing_data.missing_pattern import MissingPattern
from stat_engine.data_quality.missing_data.missing_percentage import MissingPercentage
from stat_engine.data_quality.outliers.iqr_method import IQRMethod
from stat_engine.pipelines._columns import is_numeric_column


@dataclass(frozen=True)
class QualityReport:
    """Structured quality detections. ``modifies_dataset`` is always false."""

    results: tuple[AnalysisResult, ...]
    modifies_dataset: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "modifies_dataset": self.modifies_dataset,
            "results": [result.to_dict() for result in self.results],
        }


class DataQualityPipeline:
    """Missingness, exact duplicates, and IQR flags. No row is dropped."""

    def run(self, frame: object) -> QualityReport:
        """Return detection results for ``frame``."""
        results: list[AnalysisResult] = [
            MissingCount().run(frame),
            MissingPercentage().run(frame),
            MissingPattern().run(frame),
            ExactDuplicates().run(frame),
        ]
        for column in _numeric_columns(frame):
            results.append(IQRMethod(column).run(frame))
        return QualityReport(results=tuple(results))


def _numeric_columns(frame: object) -> Sequence[str]:
    columns = getattr(frame, "columns", ())
    return tuple(
        name
        for name in tuple(columns)
        if isinstance(name, str) and is_numeric_column(frame, name)
    )
