"""Orchestrates rule-based selectors; returns candidates, not a single choice."""

from __future__ import annotations

from stat_engine.decision_engine._context import DecisionContext, RecommendationBundle
from stat_engine.decision_engine.analysis_selector import select_analyses
from stat_engine.decision_engine.assumption_checker import check_assumptions
from stat_engine.decision_engine.cleaning_selector import select_cleaning
from stat_engine.decision_engine.distribution_selector import (
    select_distribution_analyses,
)
from stat_engine.decision_engine.model_selector import select_models
from stat_engine.decision_engine.test_selector import select_tests


class RecommendationEngine:
    """Combine profiling, characteristics, and assumption evidence into candidates.

    The engine never returns exactly one mandated test when several rules apply.
    Callers choose or present alternatives using ``reason_strength`` and warnings.
    """

    def recommend(self, context: DecisionContext) -> RecommendationBundle:
        """Run assumption checking and all selectors."""
        warnings: list[str] = []
        if context.target_column is None:
            warnings.append("No target column; inferential test rules are limited.")
        if not context.assumption_findings:
            findings = check_assumptions(context)
        else:
            findings = dict(context.assumption_findings)

        enriched = DecisionContext(
            dataset_profile=context.dataset_profile,
            target_column=context.target_column,
            grouping_column=context.grouping_column,
            user_question=context.user_question,
            data_characteristics=context.data_characteristics,
            assumption_findings=findings,
        )

        return RecommendationBundle(
            tests=select_tests(enriched),
            analyses=select_analyses(enriched),
            cleaning=select_cleaning(enriched),
            distribution_analyses=select_distribution_analyses(enriched),
            models=select_models(enriched),
            assumption_findings=findings,
            engine_warnings=tuple(warnings),
        )


def recommend(context: DecisionContext) -> RecommendationBundle:
    """Module-level shortcut using the default engine."""
    return RecommendationEngine().recommend(context)