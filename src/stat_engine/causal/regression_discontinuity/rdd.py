"""Sharp regression discontinuity with local linear regression."""

from __future__ import annotations

from stat_engine.causal.regression_discontinuity._rdd import (
    CONTINUITY,
    NO_MANIPULATION,
    RegressionDiscontinuityData,
    default_bandwidth,
    density_bunching_screen,
    fit_local_polynomial_rdd,
    parse_rdd_data,
    rdd_statistical_result,
)
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import StatisticalTestResult
from stat_engine.hypothesis_testing._hypothesis import require_significance_level


class RegressionDiscontinuity(
    Algorithm[RegressionDiscontinuityData, StatisticalTestResult],
):
    """Local linear sharp RDD at a user-specified cutoff.

    ``cutoff`` defines treatment ``1[running >= cutoff]``. Observations outside
    the bandwidth are excluded from estimation. Continuity and no-manipulation
    assumptions are stated explicitly and are not validated statistically here.
    """

    name = "regression_discontinuity"

    def __init__(
        self,
        *,
        cutoff: float,
        bandwidth: float | None = None,
        alpha: float = 0.05,
        confidence_level: float = 0.95,
    ) -> None:
        self.cutoff = float(cutoff)
        self.bandwidth = bandwidth
        self.alpha = require_significance_level(alpha)
        self.confidence_level = require_significance_level(confidence_level)

    def validate(self, data: RegressionDiscontinuityData) -> None:
        parse_rdd_data(data, cutoff=self.cutoff)

    def execute(self, data: RegressionDiscontinuityData) -> StatisticalTestResult:
        sample = parse_rdd_data(data, cutoff=self.cutoff)
        bandwidth = (
            self.bandwidth
            if self.bandwidth is not None
            else default_bandwidth(sample.running, self.cutoff)
        )
        fit = fit_local_polynomial_rdd(
            sample,
            cutoff=self.cutoff,
            bandwidth=bandwidth,
            confidence_level=self.confidence_level,
        )
        warnings: list[str] = [CONTINUITY, NO_MANIPULATION]
        bunching = density_bunching_screen(
            sample.running,
            self.cutoff,
            bandwidth=bandwidth,
        )
        if bunching.get("manipulation_suspected"):
            warnings.append(
                "Imbalanced running-variable mass on either side of the cutoff."
            )
        if fit.n_below < 3 or fit.n_above < 3:
            warnings.append(
                "Few observations on one side of the cutoff inside the window."
            )
        return rdd_statistical_result(
            self.name,
            fit=fit,
            alpha=self.alpha,
            warnings=warnings,
            diagnostics=bunching,
        )