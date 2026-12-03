"""Rules for descriptive and exploratory analysis candidates."""

from __future__ import annotations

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


def select_analyses(context: DecisionContext) -> tuple[AnalysisCandidate, ...]:
    """Suggest non-inferential algorithms that summarize the stated target."""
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
        if semantic in ("continuous", "discrete", "count"):
            outcome = OutcomeRole.CONTINUOUS
        elif semantic == "binary":
            outcome = OutcomeRole.BINARY
        elif semantic in ("nominal_categorical", "ordinal_categorical"):
            outcome = OutcomeRole.CATEGORICAL

    evidence = {"target_column": context.target_column, "outcome_role": outcome.value}
    candidates: list[AnalysisCandidate] = []

    if outcome in (OutcomeRole.CONTINUOUS, OutcomeRole.DISCRETE, OutcomeRole.COUNT):
        candidates.append(
            AnalysisCandidate(
                kind=CandidateKind.ANALYSIS,
                algorithm_name="summary_statistics",
                rule_id="numeric_target_summarize",
                rationale=(
                    "Numeric target should be summarized "
                    "before hypothesis testing."
                ),
                required_inputs=registry_required_inputs("summary_statistics"),
                detected_evidence=evidence,
                assumptions=("One-dimensional numeric sample.",),
                reason_strength=ReasonStrength.STRONG,
            )
        )
    elif outcome in (OutcomeRole.BINARY, OutcomeRole.CATEGORICAL, OutcomeRole.ORDINAL):
        candidates.append(
            AnalysisCandidate(
                kind=CandidateKind.ANALYSIS,
                algorithm_name="frequency_table",
                rule_id="categorical_target_summarize",
                rationale="Categorical target warrants a frequency table.",
                required_inputs=registry_required_inputs("frequency_table"),
                detected_evidence=evidence,
                assumptions=("One-dimensional categorical sample.",),
                reason_strength=ReasonStrength.STRONG,
            )
        )
        if context.grouping_column:
            candidates.append(
                AnalysisCandidate(
                    kind=CandidateKind.ANALYSIS,
                    algorithm_name="contingency_table",
                    rule_id="target_by_group_profile",
                    rationale="Target and grouping column justify a contingency table.",
                    required_inputs=registry_required_inputs("contingency_table"),
                    detected_evidence={
                        **evidence,
                        "grouping_column": context.grouping_column,
                    },
                    assumptions=("Two aligned categorical sequences.",),
                    reason_strength=ReasonStrength.MODERATE,
                )
            )

    if context.grouping_column and outcome in (
        OutcomeRole.CONTINUOUS,
        OutcomeRole.DISCRETE,
    ):
        candidates.append(
            AnalysisCandidate(
                kind=CandidateKind.ANALYSIS,
                algorithm_name="summary_statistics",
                rule_id="explore_groups_before_test",
                rationale=(
                    "Group-wise summaries (per group, externally) are "
                    "recommended before two-sample or ANOVA tests."
                ),
                required_inputs=registry_required_inputs("summary_statistics"),
                detected_evidence={
                    **evidence,
                    "grouping_column": context.grouping_column,
                    "note": "Run once per group slice.",
                },
                reason_strength=ReasonStrength.MODERATE,
            )
        )

    return tuple(candidates)