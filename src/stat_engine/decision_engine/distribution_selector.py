"""Rules for which distribution analyses to run before inference."""

from __future__ import annotations

from collections.abc import Mapping

from stat_engine.decision_engine._context import (
    AnalysisCandidate,
    CandidateKind,
    DecisionContext,
    OutcomeRole,
    ReasonStrength,
    likely_semantic_type,
)
from stat_engine.decision_engine._rules import registry_required_inputs
from stat_engine.decision_engine.assumption_checker import assumption_flags


def select_distribution_analyses(
    context: DecisionContext,
) -> tuple[AnalysisCandidate, ...]:
    """Return distribution-analysis algorithms justified by outcome type."""
    if not context.target_column:
        return ()

    flags = assumption_flags(context)
    outcome_raw = flags.get("outcome_role")
    try:
        outcome = OutcomeRole(str(outcome_raw)) if outcome_raw else OutcomeRole.UNKNOWN
    except ValueError:
        outcome = OutcomeRole.UNKNOWN
    if outcome == OutcomeRole.UNKNOWN:
        semantic = likely_semantic_type(context.dataset_profile, context.target_column)
        if semantic == "continuous":
            outcome = OutcomeRole.CONTINUOUS
        elif semantic == "count":
            outcome = OutcomeRole.COUNT

    evidence = {"target_column": context.target_column, "outcome_role": outcome.value}
    candidates: list[AnalysisCandidate] = []

    if outcome in (OutcomeRole.CONTINUOUS, OutcomeRole.DISCRETE):
        candidates.extend(
            [
                _candidate(
                    "normality_analysis",
                    "continuous_outcome_normality",
                    "Numeric outcome warrants normality evidence "
                    "before parametric tests.",
                    evidence,
                    ReasonStrength.STRONG,
                ),
                _candidate(
                    "histogram_analysis",
                    "continuous_outcome_histogram",
                    "Histogram summarizes shape and spread of a numeric outcome.",
                    evidence,
                    ReasonStrength.MODERATE,
                ),
                _candidate(
                    "qq_plot_analysis",
                    "continuous_outcome_qq",
                    "Normal Q-Q coordinates support visual normality assessment.",
                    evidence,
                    ReasonStrength.MODERATE,
                ),
                _candidate(
                    "skewness_analysis",
                    "continuous_outcome_skewness",
                    "Skewness diagnostics inform transform and test choice.",
                    evidence,
                    ReasonStrength.MODERATE,
                ),
                _candidate(
                    "tail_analysis",
                    "continuous_outcome_tails",
                    "Tail behavior affects robustness of mean-based inference.",
                    evidence,
                    ReasonStrength.WEAK,
                ),
            ]
        )
    elif outcome == OutcomeRole.COUNT:
        candidates.extend(
            [
                _candidate(
                    "overdispersion_detection",
                    "count_outcome_overdispersion",
                    "Count outcome may be overdispersed relative to Poisson.",
                    evidence,
                    ReasonStrength.MODERATE,
                ),
                _candidate(
                    "zero_inflation_detection",
                    "count_outcome_zero_inflation",
                    "Excess zeros are common in count data and affect model choice.",
                    evidence,
                    ReasonStrength.MODERATE,
                ),
            ]
        )

    return tuple(candidates)


def _candidate(
    name: str,
    rule_id: str,
    rationale: str,
    evidence: Mapping[str, object],
    strength: ReasonStrength,
) -> AnalysisCandidate:
    return AnalysisCandidate(
        kind=CandidateKind.DISTRIBUTION_ANALYSIS,
        algorithm_name=name,
        rule_id=rule_id,
        rationale=rationale,
        required_inputs=registry_required_inputs(name),
        detected_evidence=evidence,
        assumptions=(
            "Numeric sample input.",
            "Does not select a hypothesis test.",
        ),
        reason_strength=strength,
    )