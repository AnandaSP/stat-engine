"""Distribution evidence, recommendations, and optional explicit execution.

Nothing in this pipeline writes to the caller's table or file. A requested
imputation returns a separate copy inside the report.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from stat_engine.core.errors import StatEngineError, ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.data_quality.missing_data.mean_imputation import MeanImputation
from stat_engine.data_quality.missing_data.median_imputation import MedianImputation
from stat_engine.decision_engine import DecisionContext, RecommendationEngine
from stat_engine.decision_engine._context import RecommendationBundle
from stat_engine.descriptive._numeric import MissingValuePolicy
from stat_engine.descriptive.frequency_table import FrequencyTable
from stat_engine.descriptive.summary_statistics import SummaryStatistics
from stat_engine.distribution_analysis.histogram_analysis import HistogramAnalysis
from stat_engine.distribution_analysis.normality_analysis import NormalityAnalysis
from stat_engine.distribution_analysis.overdispersion_detection import (
    OverdispersionDetection,
)
from stat_engine.distribution_analysis.skewness_analysis import SkewnessAnalysis
from stat_engine.hypothesis_testing.multi_group.one_way_anova import OneWayAnova
from stat_engine.hypothesis_testing.nonparametric.kruskal_wallis import (
    KruskalWallisTest,
)
from stat_engine.hypothesis_testing.nonparametric.mann_whitney_u import MannWhitneyUTest
from stat_engine.hypothesis_testing.two_sample.welch_t_test import WelchTTest
from stat_engine.pipelines._columns import (
    group_variances,
    is_numeric_column,
    numeric_values,
    semantic_type,
    split_groups,
)

_COUNT_ROLES = frozenset({"count", "discrete"})


@dataclass(frozen=True)
class DistributionReport:
    """Per-column distribution evidence. No distribution is named as truth."""

    columns: tuple[str, ...]
    results: tuple[AnalysisResult, ...]
    patterns: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "columns": list(self.columns),
            "patterns": list(self.patterns),
            "results": [result.to_dict() for result in self.results],
        }


@dataclass(frozen=True)
class ExecutedAnalysis:
    """One explicitly requested algorithm run."""

    algorithm_name: str
    status: str
    result: Mapping[str, object] | None = None
    message: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "algorithm_name": self.algorithm_name,
            "status": self.status,
            "result": dict(self.result) if self.result is not None else None,
            "message": self.message,
        }


@dataclass(frozen=True)
class StatisticalReport:
    """Recommendations plus any analyses the caller named."""

    distribution: DistributionReport
    recommendations: RecommendationBundle
    executed: tuple[ExecutedAnalysis, ...]
    characteristics: Mapping[str, object]
    source_modified: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "source_modified": self.source_modified,
            "distribution": self.distribution.to_dict(),
            "recommendations": self.recommendations.to_dict(),
            "characteristics": dict(self.characteristics),
            "executed": [item.to_dict() for item in self.executed],
        }


class StatisticalAnalysisPipeline:
    """Study distributions, recommend candidates, optionally execute names."""

    def run(
        self,
        frame: object,
        *,
        profile: Mapping[str, object],
        target_column: str | None,
        grouping_column: str | None,
        user_question: str | None = None,
        execute: Sequence[str] | None = None,
    ) -> StatisticalReport:
        """Return distribution evidence and recommendation candidates."""
        analyzed = _analysis_columns(frame, profile, target_column)
        distribution_results: list[AnalysisResult] = []
        patterns: list[str] = []
        distribution_evidence: dict[str, object] = {}
        for column in analyzed:
            sample = numeric_values(frame, column)
            column_evidence, column_patterns = _analyze_column(
                column,
                sample,
                semantic_type(profile, column),
                distribution_results,
            )
            distribution_evidence[column] = column_evidence
            patterns.extend(column_patterns)

        characteristics = _characteristics(
            frame,
            target_column=target_column,
            grouping_column=grouping_column,
            distribution_evidence=distribution_evidence,
        )
        if characteristics.get("unequal_variance") is True:
            patterns.append("unequal_group_variance")

        context = DecisionContext(
            dataset_profile=profile,
            target_column=target_column,
            grouping_column=grouping_column,
            user_question=user_question,
            data_characteristics=characteristics,
        )
        recommendations = RecommendationEngine().recommend(context)
        executed = _execute(
            frame,
            names=() if execute is None else tuple(execute),
            target_column=target_column,
            grouping_column=grouping_column,
        )
        return StatisticalReport(
            distribution=DistributionReport(
                columns=analyzed,
                results=tuple(distribution_results),
                patterns=tuple(dict.fromkeys(patterns)),
            ),
            recommendations=recommendations,
            executed=executed,
            characteristics=characteristics,
        )


def _analysis_columns(
    frame: object,
    profile: Mapping[str, object],
    target_column: str | None,
) -> tuple[str, ...]:
    if target_column is not None and is_numeric_column(frame, target_column):
        return (target_column,)
    if target_column is not None:
        return ()
    columns = getattr(frame, "columns", ())
    chosen: list[str] = []
    for name in tuple(columns):
        if not isinstance(name, str) or not is_numeric_column(frame, name):
            continue
        semantic = semantic_type(profile, name)
        if semantic == "identifier":
            continue
        chosen.append(name)
    return tuple(chosen)


def _analyze_column(
    column: str,
    sample: Sequence[object],
    semantic: str | None,
    results: list[AnalysisResult],
) -> tuple[dict[str, object], list[str]]:
    evidence: dict[str, object] = {"column": column}
    patterns: list[str] = []
    omit = MissingValuePolicy.OMIT
    for algorithm in (
        NormalityAnalysis(missing=omit),
        HistogramAnalysis(missing=omit),
        SkewnessAnalysis(missing=omit),
    ):
        result = _safe_run(algorithm, sample)
        if result is None:
            continue
        results.append(result)
        if result.algorithm_name == "normality_analysis":
            nested = result.metadata.get("evidence")
            if isinstance(nested, Mapping):
                evidence["jarque_bera"] = nested.get("jarque_bera")
                evidence["qq_correlation"] = nested.get("qq_correlation")
                jarque = nested.get("jarque_bera")
                if isinstance(jarque, Mapping):
                    p_value = jarque.get("p_value")
                    if isinstance(p_value, (int, float)) and p_value < 0.01:
                        patterns.append(f"{column}:strong_non_normality")
    if semantic in _COUNT_ROLES:
        overdispersion = _safe_run(
            OverdispersionDetection(missing=MissingValuePolicy.OMIT),
            sample,
        )
        if overdispersion is not None:
            results.append(overdispersion)
            nested = overdispersion.metadata.get("evidence")
            if isinstance(nested, Mapping) and nested.get("variance_exceeds_mean"):
                patterns.append(f"{column}:overdispersion")
    return evidence, patterns


def _safe_run(algorithm: object, sample: Sequence[object]) -> AnalysisResult | None:
    run = getattr(algorithm, "run", None)
    if run is None:
        return None
    try:
        result = run(sample)
    except (ValidationError, StatEngineError):
        return None
    if isinstance(result, AnalysisResult):
        return result
    return None


def _characteristics(
    frame: object,
    *,
    target_column: str | None,
    grouping_column: str | None,
    distribution_evidence: Mapping[str, object],
) -> dict[str, object]:
    payload: dict[str, object] = {
        "distribution_evidence": dict(distribution_evidence),
        "sample_design": "independent",
    }
    if target_column is None or grouping_column is None:
        return payload
    groups = split_groups(
        frame,
        outcome=target_column,
        grouping=grouping_column,
    )
    payload["group_count"] = len(groups)
    payload["group_levels"] = tuple(name for name, _values in groups)
    variances = group_variances(groups)
    if variances is not None:
        payload["group_variances"] = variances
        low = min(variances)
        if low > 0:
            payload["unequal_variance"] = max(variances) / low >= 2.0
    return payload


def _execute(
    frame: object,
    *,
    names: Sequence[str],
    target_column: str | None,
    grouping_column: str | None,
) -> tuple[ExecutedAnalysis, ...]:
    executed: list[ExecutedAnalysis] = []
    for name in names:
        executed.append(
            _run_named(
                frame,
                name,
                target_column=target_column,
                grouping_column=grouping_column,
            )
        )
    return tuple(executed)


def _run_named(
    frame: object,
    name: str,
    *,
    target_column: str | None,
    grouping_column: str | None,
) -> ExecutedAnalysis:
    try:
        result = _dispatch(
            frame,
            name,
            target_column=target_column,
            grouping_column=grouping_column,
        )
    except (ValidationError, StatEngineError) as error:
        return ExecutedAnalysis(
            algorithm_name=name,
            status="error",
            message=str(error),
        )
    if result is None:
        return ExecutedAnalysis(
            algorithm_name=name,
            status="unsupported",
            message=(
                f"{name} is not wired for automatic execution. "
                "Run it with an explicit input."
            ),
        )
    return ExecutedAnalysis(
        algorithm_name=name,
        status="ok",
        result=result.to_dict(),
    )


def _dispatch(
    frame: object,
    name: str,
    *,
    target_column: str | None,
    grouping_column: str | None,
) -> AnalysisResult | None:
    if target_column is None and name not in {
        "missing_count",
        "mean_imputation",
        "median_imputation",
    }:
        raise ValidationError(
            "target_column is required to execute this analysis",
            field="target_column",
        )
    sample = () if target_column is None else numeric_values(frame, target_column)
    groups: tuple[tuple[str, tuple[object, ...]], ...] = ()
    if target_column is not None and grouping_column is not None:
        groups = split_groups(
            frame,
            outcome=target_column,
            grouping=grouping_column,
        )
    if name == "summary_statistics":
        return SummaryStatistics(missing=MissingValuePolicy.OMIT).run(sample)
    if name == "frequency_table":
        return FrequencyTable(missing=MissingValuePolicy.OMIT).run(sample)
    if name == "normality_analysis":
        return NormalityAnalysis(missing=MissingValuePolicy.OMIT).run(sample)
    if name == "welch_t_test":
        return WelchTTest().run(_two_groups(groups))
    if name == "mann_whitney_u":
        return MannWhitneyUTest().run(_two_groups(groups))
    if name == "one_way_anova":
        return OneWayAnova().run(_many_groups(groups))
    if name == "kruskal_wallis":
        return KruskalWallisTest().run(_many_groups(groups))
    if name == "mean_imputation":
        columns = None if target_column is None else (target_column,)
        return MeanImputation(columns=columns).run(frame)
    if name == "median_imputation":
        columns = None if target_column is None else (target_column,)
        return MedianImputation(columns=columns).run(frame)
    return None


def _two_groups(
    groups: Sequence[tuple[str, tuple[object, ...]]],
) -> tuple[tuple[object, ...], tuple[object, ...]]:
    if len(groups) != 2:
        raise ValidationError(
            "this test needs exactly two observed groups",
            field="grouping_column",
        )
    return groups[0][1], groups[1][1]


def _many_groups(
    groups: Sequence[tuple[str, tuple[object, ...]]],
) -> tuple[tuple[object, ...], ...]:
    if len(groups) < 2:
        raise ValidationError(
            "this test needs at least two observed groups",
            field="grouping_column",
        )
    return tuple(values for _name, values in groups)
