"""Assemble time-series :class:`~stat_engine.core.results.AnalysisResult`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from stat_engine.core.results import AnalysisResult
from stat_engine.descriptive._numeric import MissingValuePolicy, missing_warnings


def time_series_result(
    algorithm_name: str,
    *,
    evidence: Mapping[str, object],
    warnings: Sequence[str] = (),
    interpretation: str | None = None,
    limitations: Sequence[str] = (),
    sample_size: int,
    missing_count: int = 0,
    missing: MissingValuePolicy = MissingValuePolicy.OMIT,
) -> AnalysisResult:
    return AnalysisResult(
        algorithm_name=algorithm_name,
        interpretation=interpretation,
        warnings=(*missing_warnings(missing_count), *warnings),
        metadata={
            "sample_size": sample_size,
            "missing_count": missing_count,
            "missing_policy": missing.value,
            "evidence": dict(evidence),
            "limitations": tuple(limitations),
        },
    )