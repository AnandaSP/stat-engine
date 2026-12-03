"""Build analysis results for effect-size procedures (not hypothesis tests)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from stat_engine.core.results import AnalysisResult, ConfidenceInterval, EffectSize


def effect_size_result(
    algorithm_name: str,
    *,
    effect_size: EffectSize | None,
    interpretation: str,
    assumptions: Sequence[str],
    confidence_interval: ConfidenceInterval | None = None,
    warnings: Sequence[str] = (),
    diagnostics: Mapping[str, object] | None = None,
    sample_size: int | None = None,
) -> AnalysisResult:
    """Return an :class:`AnalysisResult` focused on effect magnitude."""
    evidence: dict[str, object] = {
        "assumptions": tuple(assumptions),
        "population_parameter": (
            "The estimate targets a descriptive effect magnitude, not a "
            "significance probability."
        ),
    }
    if effect_size is not None:
        evidence["effect_size"] = effect_size.to_dict()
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