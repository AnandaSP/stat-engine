"""Shared algorithm, result, and recommendation contracts."""

from stat_engine.core._json import JSONValue
from stat_engine.core.algorithm import Algorithm, StatisticalAlgorithm
from stat_engine.core.errors import StatEngineError, ValidationError
from stat_engine.core.recommendation import Recommendation
from stat_engine.core.results import (
    AnalysisResult,
    ConfidenceInterval,
    EffectSize,
    StatisticalTestResult,
)

__all__ = [
    "Algorithm",
    "AnalysisResult",
    "ConfidenceInterval",
    "EffectSize",
    "JSONValue",
    "Recommendation",
    "StatEngineError",
    "StatisticalAlgorithm",
    "StatisticalTestResult",
    "ValidationError",
]
