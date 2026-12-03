"""Kendall rank correlation tau-b."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.correlation._core import kendall_tau_b
from stat_engine.correlation._result import association_result
from stat_engine.correlation._sample import require_paired_vectors


class KendallTau(Algorithm[object, AnalysisResult]):
    """Kendall tau-b: monotonic association with tie correction."""

    name = "kendall_tau"

    def validate(self, data: object) -> None:
        require_paired_vectors(data, min_size=2)

    def execute(self, data: object) -> AnalysisResult:
        x, y, missing = require_paired_vectors(data, min_size=2)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing pairs.")
        coefficient, diagnostics = kendall_tau_b(x, y)
        if coefficient is None:
            warnings.append(
                "Tie structure makes the tau-b denominator zero; tau is undefined."
            )
        interpretation = (
            "Kendall tau-b counts concordant minus discordant pairs, adjusted "
            "for ties in either variable. It describes ordinal agreement, not "
            "linear slope."
        )
        return association_result(
            self.name,
            coefficient_name="kendall_tau_b",
            coefficient=coefficient,
            interpretation=interpretation,
            association_kind="monotonic",
            assumptions=(
                "Pairs are jointly observed.",
                "Tau-b is appropriate when ties may occur on either axis.",
            ),
            warnings=warnings,
            diagnostics=diagnostics,
            sample_size=len(x),
        )