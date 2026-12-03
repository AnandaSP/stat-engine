"""Rules for supervised and unsupervised model candidates."""

from __future__ import annotations

from stat_engine.decision_engine._context import (
    AnalysisCandidate,
    CandidateKind,
    DecisionContext,
    OutcomeRole,
    ReasonStrength,
    likely_semantic_type,
)
from stat_engine.decision_engine._rules import (
    registry_assumptions,
    registry_required_inputs,
)
from stat_engine.decision_engine.assumption_checker import assumption_flags


def select_models(context: DecisionContext) -> tuple[AnalysisCandidate, ...]:
    """List ML estimators when the question or roles imply prediction."""
    if not _wants_prediction(context):
        if _wants_clustering(context):
            return (
                AnalysisCandidate(
                    kind=CandidateKind.MODEL,
                    algorithm_name="kmeans",
                    rule_id="unsupervised_clustering_request",
                    rationale=(
                        "User question mentions clustering "
                        "without a named target."
                    ),
                    required_inputs=registry_required_inputs("kmeans"),
                    detected_evidence={"user_question": context.user_question},
                    assumptions=("Numeric predictors.", "K must be chosen externally."),
                    reason_strength=ReasonStrength.MODERATE,
                ),
            )
        return ()

    flags = assumption_flags(context)
    outcome_raw = flags.get("outcome_role")
    try:
        outcome = OutcomeRole(str(outcome_raw)) if outcome_raw else OutcomeRole.UNKNOWN
    except ValueError:
        outcome = OutcomeRole.UNKNOWN
    if outcome == OutcomeRole.UNKNOWN and context.target_column:
        semantic = likely_semantic_type(context.dataset_profile, context.target_column)
        if semantic == "binary":
            outcome = OutcomeRole.BINARY
        elif semantic in ("continuous", "discrete", "count"):
            outcome = OutcomeRole.CONTINUOUS

    evidence = {
        "target_column": context.target_column,
        "outcome_role": outcome.value,
        "user_question": context.user_question,
    }
    candidates: list[AnalysisCandidate] = []

    if outcome == OutcomeRole.BINARY:
        candidates.append(
            AnalysisCandidate(
                kind=CandidateKind.MODEL,
                algorithm_name="logistic_regression_ml",
                rule_id="predict_binary_target",
                rationale=(
                    "Binary target with a prediction-style question "
                    "suggests logistic regression."
                ),
                assumptions=registry_assumptions("logistic_regression_ml"),
                required_inputs=registry_required_inputs("logistic_regression_ml"),
                detected_evidence=evidence,
                warnings=(
                    "Inferential GLM lives under regression; "
                    "this is the ML layer.",
                ),
                reason_strength=ReasonStrength.MODERATE,
            )
        )
    elif outcome in (OutcomeRole.CONTINUOUS, OutcomeRole.COUNT, OutcomeRole.DISCRETE):
        candidates.append(
            AnalysisCandidate(
                kind=CandidateKind.MODEL,
                algorithm_name="linear_regression",
                rule_id="predict_continuous_target",
                rationale=(
                    "Numeric target and a prediction question "
                    "suggest linear regression."
                ),
                assumptions=registry_assumptions("linear_regression"),
                required_inputs=registry_required_inputs("linear_regression"),
                detected_evidence=evidence,
                warnings=(
                    "Linear regression assumes numeric features "
                    "and residual structure.",
                ),
                reason_strength=ReasonStrength.MODERATE,
            )
        )

    return tuple(candidates)


def _wants_prediction(context: DecisionContext) -> bool:
    if not context.user_question:
        return False
    lowered = context.user_question.lower()
    return any(
        word in lowered
        for word in (
            "predict",
            "forecast",
            "classify",
            "classification",
            "regression model",
        )
    )


def _wants_clustering(context: DecisionContext) -> bool:
    if not context.user_question:
        return False
    lowered = context.user_question.lower()
    return any(word in lowered for word in ("cluster", "segment", "group similar"))