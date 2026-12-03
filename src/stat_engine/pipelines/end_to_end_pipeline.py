"""Load a file and run the analysis stages in order.

The source file is never rewritten. Transforms run only when named in
``execute`` and their copies stay inside the report.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from stat_engine.core._json import JSONValue
from stat_engine.ingestion.loaders import load_table
from stat_engine.ingestion.table import validate_table
from stat_engine.pipelines._columns import infer_column_roles
from stat_engine.pipelines.data_quality_pipeline import (
    DataQualityPipeline,
    QualityReport,
)
from stat_engine.pipelines.profiling_pipeline import ProfilingPipeline
from stat_engine.pipelines.statistical_analysis_pipeline import (
    StatisticalAnalysisPipeline,
    StatisticalReport,
)


@dataclass(frozen=True)
class EndToEndReport:
    """Structured output of :meth:`StatisticalEngine.analyze`."""

    source_path: str
    source_format: str
    row_count: int
    columns: tuple[str, ...]
    target_column: str | None
    grouping_column: str | None
    dataset_profile: dict[str, JSONValue]
    quality_report: QualityReport
    statistical_report: StatisticalReport
    warnings: tuple[str, ...]
    modifies_source: bool = False

    def to_dict(self) -> dict[str, object]:
        statistical = self.statistical_report
        recommendations = statistical.recommendations
        return {
            "source_path": self.source_path,
            "source_format": self.source_format,
            "modifies_source": self.modifies_source,
            "row_count": self.row_count,
            "columns": list(self.columns),
            "target_column": self.target_column,
            "grouping_column": self.grouping_column,
            "warnings": list(self.warnings),
            "dataset_profile": self.dataset_profile,
            "quality_report": self.quality_report.to_dict(),
            "distribution": statistical.distribution.to_dict(),
            "cleaning_recommendations": [
                item.to_dict() for item in recommendations.cleaning
            ],
            "candidate_tests": [item.to_dict() for item in recommendations.tests],
            "candidate_analyses": [
                item.to_dict() for item in recommendations.analyses
            ],
            "candidate_models": [item.to_dict() for item in recommendations.models],
            "assumption_findings": recommendations.to_dict()["assumption_findings"],
            "executed_results": [item.to_dict() for item in statistical.executed],
        }


class StatisticalEngine:
    """End-to-end analysis from a CSV or Excel path."""

    def __init__(self) -> None:
        self.profiling = ProfilingPipeline()
        self.quality = DataQualityPipeline()
        self.statistical = StatisticalAnalysisPipeline()

    def analyze(
        self,
        path: str | Path,
        *,
        target_column: str | None = None,
        grouping_column: str | None = None,
        user_question: str | None = None,
        execute: Sequence[str] | None = None,
    ) -> EndToEndReport:
        """Load ``path`` and return profile, quality, and candidates.

        ``execute`` names algorithms to run. Omitting it runs none.
        """
        table, source_format = load_table(path)
        validate_table(table)
        profile = self.profiling.run(table)
        profile_document = profile.to_dict()
        profile_metadata = profile.metadata
        target, grouping, role_warnings = infer_column_roles(
            profile_metadata,
            target_column=target_column,
            grouping_column=grouping_column,
        )
        quality = self.quality.run(table)
        statistical = self.statistical.run(
            table,
            profile=profile_metadata,
            target_column=target,
            grouping_column=grouping,
            user_question=user_question,
            execute=execute,
        )
        warnings = list(profile.warnings) + list(role_warnings)
        warnings.extend(statistical.recommendations.engine_warnings)
        return EndToEndReport(
            source_path=str(path),
            source_format=source_format,
            row_count=len(table),
            columns=table.columns,
            target_column=target,
            grouping_column=grouping,
            dataset_profile=profile_document,
            quality_report=quality,
            statistical_report=statistical,
            warnings=tuple(warnings),
        )
