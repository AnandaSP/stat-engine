"""Distance correlation (general dependence)."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.correlation._core import distance_correlation
from stat_engine.correlation._result import association_result
from stat_engine.correlation._sample import require_paired_vectors


class DistanceCorrelation(Algorithm[object, AnalysisResult]):
    """Distance correlation captures **general** dependence (nonlinear allowed).

    Values lie in [0, 1] with zero if and only if variables are independent in
    the population under the distance-covariance framework.
    """

    name = "distance_correlation"

    def validate(self, data: object) -> None:
        require_paired_vectors(data, min_size=3)

    def execute(self, data: object) -> AnalysisResult:
        x, y, missing = require_paired_vectors(data, min_size=3)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing pairs.")
        coefficient = distance_correlation(x, y)
        if coefficient is None:
            warnings.append(
                "Distance variance is zero for at least one variable; "
                "dCor is undefined."
            )
        elif coefficient == 0.0:
            warnings.append(
                "Observed distance correlation is zero; this does not prove "
                "independence."
            )
        interpretation = (
            "Distance correlation measures dependence via averaged pairwise "
            "distances. It detects nonlinear relationships Pearson or Spearman "
            "may miss, but scales differ from ordinary correlation coefficients."
        )
        return association_result(
            self.name,
            coefficient_name="distance_correlation",
            coefficient=coefficient,
            interpretation=interpretation,
            association_kind="general_dependence",
            assumptions=(
                "Euclidean distances on real-valued coordinates.",
                "No confidence interval is provided here (test module optional).",
            ),
            warnings=warnings,
            sample_size=len(x),
        )