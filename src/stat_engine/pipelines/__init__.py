"""Pipelines that load a table and return structured analysis reports."""

from stat_engine.pipelines.data_quality_pipeline import (
    DataQualityPipeline,
    QualityReport,
)
from stat_engine.pipelines.end_to_end_pipeline import EndToEndReport, StatisticalEngine
from stat_engine.pipelines.profiling_pipeline import ProfilingPipeline
from stat_engine.pipelines.statistical_analysis_pipeline import (
    DistributionReport,
    StatisticalAnalysisPipeline,
    StatisticalReport,
)

__all__ = (
    "DataQualityPipeline",
    "DistributionReport",
    "EndToEndReport",
    "ProfilingPipeline",
    "QualityReport",
    "StatisticalAnalysisPipeline",
    "StatisticalEngine",
    "StatisticalReport",
)
