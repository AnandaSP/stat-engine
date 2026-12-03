"""Analysis results for association coefficients (not significance tests)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from stat_engine.core.results import AnalysisResult, ConfidenceInterval


def association_result(
    algorithm_name: str,
    *,
    coefficient_name: str,
    coefficient: float | None,
    interpretation: str,
    assumptions: Sequence[str],
    association_kind: str,
    confidence_interval: ConfidenceInterval | None = None,
    warnings: Sequence[str] = (),
    diagnostics: Mapping[str, object] | None = None,
    sample_size: int | None = None,
) -> AnalysisResult:
    evidence: dict[str, object] = {
        "coefficient_name": coefficient_name,
        "coefficient": coefficient,
        "association_kind": association_kind,
        "assumptions": tuple(assumptions),
    }
    if confidence_interval is not None:
        evidence["confidence_interval"] = confidence_interval.to_dict()
    if sample_size is not None:
        evidence["sample_size"] = sample_size
    if diagnostics is not None:
        evidence["diagnostics"] = dict(diagnostics)
    return AnalysisResult(
        algorithm_name=algorithm_name,
        interpretation=interpretation,
        warnings=tuple(warnings),
        metadata={"evidence": evidence},
    )