"""Assemble regression diagnostic :class:`~stat_engine.core.results.AnalysisResult`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from stat_engine.core.results import AnalysisResult

DEFAULT_LIMITATION = (
    "These quantities describe the supplied fit; they do not by themselves "
    "establish that assumptions are violated or satisfied."
)


def diagnostic_result(
    algorithm_name: str,
    *,
    evidence: Mapping[str, object],
    limitations: Sequence[str] = (),
    warnings: Sequence[str] = (),
    interpretation: str | None = None,
    model_kind: str = "ols",
) -> AnalysisResult:
    items = [DEFAULT_LIMITATION, *limitations]
    return AnalysisResult(
        algorithm_name=algorithm_name,
        interpretation=interpretation,
        warnings=tuple(warnings),
        metadata={
            "modifies_dataset": False,
            "model_kind": model_kind,
            "identifies_issue": False,
            "evidence": dict(evidence),
            "limitations": tuple(items),
        },
    )