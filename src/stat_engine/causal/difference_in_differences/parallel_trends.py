"""Pre-treatment parallel-trends diagnostics."""

from __future__ import annotations

from stat_engine.causal.difference_in_differences._did import (
    PARALLEL_TRENDS,
    DidPanelData,
    _float_field,
    _float_list,
    center_time_index,
    parse_did_panel,
    pre_period_rows,
    unique_sorted_times,
)
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import ConfidenceInterval, StatisticalTestResult
from stat_engine.hypothesis_testing._hypothesis import require_significance_level
from stat_engine.regression.linear._inference import ols_inference
from stat_engine.regression.linear._ols import fit_ols


class ParallelTrendsTest(Algorithm[DidPanelData, StatisticalTestResult]):
    """Test differential pre-treatment linear trends (treated vs control).

    Uses only pre-period rows (``post_period == 0``) with at least three distinct
    ``time_index`` values. A significant interaction rejects equal linear trends
    and challenges the parallel-trends assumption. This is not a proof that
    parallel trends hold when the test is not rejected.
    """

    name = "parallel_trends_test"

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        confidence_level: float = 0.95,
    ) -> None:
        self.alpha = require_significance_level(alpha)
        self.confidence_level = require_significance_level(confidence_level)

    def validate(self, data: DidPanelData) -> None:
        sample = parse_did_panel(data)
        _require_trend_inputs(sample)

    def execute(self, data: DidPanelData) -> StatisticalTestResult:
        sample = parse_did_panel(data)
        pre = pre_period_rows(sample)
        if pre is None:
            raise ValidationError("no pre-period observations", field="post_period")
        assert pre.time_index is not None
        centered = center_time_index(pre.time_index)
        interaction = [
            float(t * x)
            for t, x in zip(pre.treatment_group, centered, strict=True)
        ]
        fit = fit_ols(
            list(pre.outcome),
            [
                [float(t) for t in pre.treatment_group],
                centered,
                interaction,
            ],
            include_intercept=True,
        )
        inference = ols_inference(fit, confidence_level=self.confidence_level)
        index = len(fit.coefficient_names) - 1
        coef = float(fit.coefficients[index])
        t_stats = _float_list(inference["t_statistics"], field="t_statistics")
        p_values = _float_list(inference["p_values"], field="p_values")
        ci_list = inference["confidence_intervals"]
        t_stat = t_stats[index]
        p_value = p_values[index]
        if not isinstance(ci_list, list):
            raise ValidationError(
                "invalid confidence interval list",
                field="confidence_intervals",
            )
        ci_dict = ci_list[index]
        if not isinstance(ci_dict, dict):
            raise ValidationError(
                "invalid confidence interval entry",
                field="confidence_intervals",
            )
        interval = ConfidenceInterval(
            lower=_float_field(ci_dict["lower"], field="ci_lower"),
            upper=_float_field(ci_dict["upper"], field="ci_upper"),
            level=self.confidence_level,
        )
        df = _float_field(
            inference["residual_degrees_of_freedom"],
            field="residual_degrees_of_freedom",
        )
        rejects = p_value < self.alpha
        warnings: list[str] = []
        if rejects:
            warnings.append(
                "Pre-period trend slopes differ between groups; parallel trends "
                "are questionable."
            )
        warnings.append(
            "Failure to reject does not prove parallel trends; unobserved "
            "confounders and non-linear departures may remain."
        )
        times = unique_sorted_times(pre.time_index)
        interpretation = (
            f"Pre-period trend-difference estimate = {coef:.6g}. "
            f"At alpha={self.alpha}, {'reject' if rejects else 'do not reject'} "
            f"H0: equal linear pre-trends (p_value={p_value:.6g}). "
            "This diagnostic alone does not establish or refute causal DiD "
            "identification."
        )
        diagnostics = {
            "pre_time_points": times,
            "n_pre_observations": len(pre.outcome),
            "parallel_trends_support": not rejects,
        }
        return StatisticalTestResult(
            algorithm_name=self.name,
            statistic=t_stat,
            p_value=p_value,
            degrees_of_freedom=(df,),
            effect_size=None,
            confidence_interval=interval,
            sample_size=len(pre.outcome),
            assumptions=(PARALLEL_TRENDS,),
            null_hypothesis=(
                "No differential linear pre-treatment trend (interaction is zero)."
            ),
            alternative_hypothesis=(
                "Treated and control units diverge linearly before treatment."
            ),
            diagnostics=diagnostics,
            warnings=tuple(warnings),
            interpretation=interpretation,
            metadata={
                "test_kind": "parallel_trends",
                "identifies_causal_effect": False,
            },
        )


def _require_trend_inputs(sample: DidPanelData) -> None:
    if sample.time_index is None:
        raise ValidationError(
            "time_index is required for parallel-trends diagnostics",
            field="time_index",
        )
    pre = pre_period_rows(sample)
    if pre is None or pre.time_index is None:
        raise ValidationError(
            "need pre-period observations with time_index",
            field="time_index",
        )
    distinct = unique_sorted_times(pre.time_index)
    if len(distinct) < 3:
        raise ValidationError(
            "need at least three distinct pre-period time_index values",
            field="time_index",
        )
    both_groups = {0, 1} <= set(pre.treatment_group)
    if not both_groups:
        raise ValidationError(
            "pre-period sample must include treated and control units",
            field="treatment_group",
        )


def level_only_parallel_trends_note(sample: DidPanelData) -> str | None:
    """Message when only one pre-period is available."""
    pre = pre_period_rows(sample)
    if pre is None or pre.time_index is None:
        return "Provide time_index with multiple pre periods to assess trends."
    if len(unique_sorted_times(pre.time_index)) < 2:
        return "Only one pre-period calendar time; slopes cannot be compared."
    return None