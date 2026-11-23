"""Provisional profile of every column in a DataFrame.

Each column keeps its own confidence, evidence, and warnings. The dataset
result does not choose a cleaning action and does not drop columns.
"""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.profiling._table import column_names, column_sample
from stat_engine.profiling.column_profile import ColumnProfile


class DatasetProfile(Algorithm[object, AnalysisResult]):
    """Profile each column of a DataFrame.

    ``metadata["evidence"]["columns"]`` holds one column profile document per
    column, in frame order. ``metadata["confidence"]`` is null because
    confidence belongs to the columns.
    """

    name = "dataset_profile"

    def validate(self, data: object) -> None:
        """Raise ``ValidationError`` when ``data`` is not a usable frame."""
        column_names(data)

    def execute(self, data: object) -> AnalysisResult:
        """Return a provisional profile of each column."""
        names = column_names(data)
        documents: list[dict[str, object]] = []
        warnings: list[str] = []
        for name in names:
            result = ColumnProfile(column=name).run(data)
            documents.append(dict(result.to_dict()))
            warnings.extend(f"{name}: {warning}" for warning in result.warnings)
        row_count = column_sample(data, names[0]).row_count
        return AnalysisResult(
            algorithm_name=self.name,
            warnings=tuple(warnings),
            metadata={
                "provisional": True,
                "drops_columns": False,
                "confidence": None,
                "row_count": row_count,
                "column_count": len(names),
                "evidence": {"columns": tuple(documents)},
            },
        )
