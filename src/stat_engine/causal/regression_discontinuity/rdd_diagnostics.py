"""RDD discontinuity diagnostics and placebo cutoff falsification."""

from __future__ import annotations

from dataclasses import dataclass

from stat_engine.causal.regression_discontinuity._rdd import (
    RegressionDiscontinuityData,
    default_bandwidth,
    fit_local_polynomial_rdd,
    parse_rdd_data,
    rdd_diagnostics_analysis,
)
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult


@dataclass(frozen=True)
class PlaceboCutoffRequest:
    """Estimate RDD at a placebo cutoff using placebo-centered running variable.

    True treatment assignment remains defined at the actual policy ``cutoff``;
    the placebo test centres the local regression at ``placebo_cutoff`` where
    no jump is expected.
    """

    data: RegressionDiscontinuityData
    cutoff: float
    placebo_cutoff: float
    bandwidth: float | None = None


class RegressionDiscontinuityDiagnostics(
    Algorithm[RegressionDiscontinuityData, AnalysisResult],
):
    """Density bunching screen and local discontinuity summary."""

    name = "regression_discontinuity_diagnostics"

    def __init__(
        self,
        *,
        cutoff: float,
        bandwidth: float | None = None,
        run_local_estimate: bool = True,
    ) -> None:
        self.cutoff = float(cutoff)
        self.bandwidth = bandwidth
        self.run_local_estimate = run_local_estimate

    def validate(self, data: RegressionDiscontinuityData) -> None:
        parse_rdd_data(data, cutoff=self.cutoff)

    def execute(self, data: RegressionDiscontinuityData) -> AnalysisResult:
        sample = parse_rdd_data(data, cutoff=self.cutoff)
        bandwidth = (
            self.bandwidth
            if self.bandwidth is not None
            else default_bandwidth(sample.running, self.cutoff)
        )
        fit = None
        if self.run_local_estimate:
            fit = fit_local_polynomial_rdd(
                sample,
                cutoff=self.cutoff,
                bandwidth=bandwidth,
            )
        return rdd_diagnostics_analysis(
            self.name,
            data=sample,
            cutoff=self.cutoff,
            bandwidth=bandwidth,
            fit=fit,
            placebo_fit=None,
        )


class PlaceboCutoffRdd(Algorithm[PlaceboCutoffRequest, AnalysisResult]):
    """Falsification: local effect at a placebo cutoff away from the true kink."""

    name = "placebo_cutoff_rdd"

    def __init__(self, *, confidence_level: float = 0.95) -> None:
        self.confidence_level = confidence_level

    def validate(self, data: PlaceboCutoffRequest) -> None:
        if data.placebo_cutoff == data.cutoff:
            raise ValidationError(
                "placebo_cutoff must differ from the true cutoff",
                field="placebo_cutoff",
            )
        parse_rdd_data(data.data, cutoff=data.cutoff)

    def execute(self, data: PlaceboCutoffRequest) -> AnalysisResult:
        sample = parse_rdd_data(data.data, cutoff=data.cutoff)
        bandwidth = (
            data.bandwidth
            if data.bandwidth is not None
            else default_bandwidth(sample.running, data.cutoff)
        )
        true_fit = fit_local_polynomial_rdd(
            sample,
            cutoff=data.cutoff,
            bandwidth=bandwidth,
            confidence_level=self.confidence_level,
        )
        placebo_fit = fit_local_polynomial_rdd(
            sample,
            cutoff=data.cutoff,
            bandwidth=bandwidth,
            confidence_level=self.confidence_level,
            placebo_cutoff=data.placebo_cutoff,
        )
        result = rdd_diagnostics_analysis(
            self.name,
            data=sample,
            cutoff=data.cutoff,
            bandwidth=bandwidth,
            fit=true_fit,
            placebo_fit=placebo_fit,
        )
        meta = dict(result.metadata)
        meta["true_cutoff_effect"] = true_fit.local_effect
        meta["placebo_cutoff"] = data.placebo_cutoff
        return AnalysisResult(
            algorithm_name=result.algorithm_name,
            interpretation=result.interpretation,
            warnings=result.warnings,
            metadata=meta,
        )