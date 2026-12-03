"""Two-group difference-in-differences ATT estimation."""

from __future__ import annotations

from stat_engine.causal.difference_in_differences._did import (
    SIGNIFICANCE_NOT_CAUSALITY,
    DidPanelData,
    cell_means,
    did_att_from_cells,
    did_coefficient_inference,
    did_statistical_result,
    parse_did_panel,
)
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import StatisticalTestResult
from stat_engine.hypothesis_testing._hypothesis import require_significance_level


class DifferenceInDifferences(Algorithm[DidPanelData, StatisticalTestResult]):
    """Estimate ATT with a treat-by-post interaction (2x2 DiD).

    Requires treated and control groups with pre- and post-period observations.
    Standard errors default to cluster-robust by ``unit_id`` when provided.
    Statistical significance does not imply causal identification.
    """

    name = "difference_in_differences"

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        confidence_level: float = 0.95,
        cluster_by_unit: bool = True,
    ) -> None:
        self.alpha = require_significance_level(alpha)
        self.confidence_level = require_significance_level(confidence_level)
        self.cluster_by_unit = cluster_by_unit

    def validate(self, data: DidPanelData) -> None:
        parse_did_panel(data)

    def execute(self, data: DidPanelData) -> StatisticalTestResult:
        sample = parse_did_panel(data)
        warnings: list[str] = [SIGNIFICANCE_NOT_CAUSALITY]
        if sample.unit_id is None:
            warnings.append(
                "No unit_id supplied; homoskedastic OLS standard errors may "
                "understate uncertainty in panel data."
            )
        if sample.time_index is None:
            warnings.append(
                "No time_index supplied; run ParallelTrendsTest when multiple "
                "pre-periods are available."
            )
        inference = did_coefficient_inference(
            sample,
            confidence_level=self.confidence_level,
            cluster_by_unit=self.cluster_by_unit and sample.unit_id is not None,
        )
        means = cell_means(sample)
        closed_form = did_att_from_cells(means)
        if abs(closed_form - inference.att_estimate) > 1e-8:
            warnings.append(
                "Regression DiD coefficient disagrees with cell-mean contrast."
            )
        diagnostics = {
            "closed_form_att": closed_form,
            "regression_att": inference.att_estimate,
        }
        return did_statistical_result(
            self.name,
            inference=inference,
            alpha=self.alpha,
            warnings=warnings,
            diagnostics=diagnostics,
        )