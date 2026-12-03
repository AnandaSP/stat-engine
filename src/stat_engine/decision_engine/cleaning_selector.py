"""Rules for data-quality diagnosis and cautious transform candidates."""

from __future__ import annotations

from collections.abc import Mapping

from stat_engine.decision_engine._context import (
    AnalysisCandidate,
    CandidateKind,
    DecisionContext,
    ReasonStrength,
    missing_count,
    profile_columns,
)
from stat_engine.decision_engine._rules import (
    registry_assumptions,
    registry_required_inputs,
)
from stat_engine.decision_engine.assumption_checker import assumption_flags


def select_cleaning(context: DecisionContext) -> tuple[AnalysisCandidate, ...]:
    """Suggest cleaning steps only when profile or flags justify them."""
    candidates: list[AnalysisCandidate] = []
    warnings: list[str] = []

    total_missing = 0
    columns_with_gaps: list[str] = []
    for document in profile_columns(context.dataset_profile):
        meta = document.get("metadata")
        if not isinstance(meta, Mapping):
            continue
        name = meta.get("column")
        if not isinstance(name, str):
            continue
        gaps = missing_count(context.dataset_profile, name)
        if gaps:
            total_missing += gaps
            columns_with_gaps.append(name)

    if total_missing > 0:
        candidates.append(
            AnalysisCandidate(
                kind=CandidateKind.CLEANING,
                algorithm_name="missing_count",
                rule_id="any_missing_cells",
                rationale=(
                    f"{total_missing} missing cell(s) were counted "
                    "in the profile."
                ),
                assumptions=registry_assumptions("missing_count"),
                required_inputs=registry_required_inputs("missing_count"),
                detected_evidence={
                    "missing_cell_total": total_missing,
                    "columns_with_gaps": columns_with_gaps,
                },
                reason_strength=ReasonStrength.STRONG,
            )
        )
        if len(columns_with_gaps) >= 2:
            candidates.append(
                AnalysisCandidate(
                    kind=CandidateKind.CLEANING,
                    algorithm_name="missing_pattern",
                    rule_id="multiple_columns_with_gaps",
                    rationale=(
                        "Multiple columns contain missing values; pattern analysis "
                        "may reveal structured missingness."
                    ),
                    assumptions=registry_assumptions("missing_pattern"),
                    required_inputs=registry_required_inputs("missing_pattern"),
                    detected_evidence={"columns_with_gaps": columns_with_gaps},
                    reason_strength=ReasonStrength.MODERATE,
                )
            )
            candidates.append(
                AnalysisCandidate(
                    kind=CandidateKind.CLEANING,
                    algorithm_name="mcar_test",
                    rule_id="screen_missingness_mechanism",
                    rationale=(
                        "Welch mean screening on missingness indicators is a "
                        "diagnostic only; it does not prove MCAR, MAR, or MNAR."
                    ),
                    assumptions=registry_assumptions("mcar_test"),
                    required_inputs=registry_required_inputs("mcar_test"),
                    detected_evidence={"columns_with_gaps": columns_with_gaps},
                    warnings=(
                        "Do not choose an imputation method from this screen alone.",
                    ),
                    reason_strength=ReasonStrength.EXPLORATORY,
                )
            )

    flags = assumption_flags(context)
    if flags.get("strong_non_normality") and context.target_column:
        if missing_count(context.dataset_profile, context.target_column) > 0:
            candidates.append(
                AnalysisCandidate(
                    kind=CandidateKind.CLEANING,
                    algorithm_name="median_imputation",
                    rule_id="skewed_target_with_missing",
                    rationale=(
                        "Target column has missing values and strong skew or "
                        "non-normality; median imputation is less mean-sensitive."
                    ),
                    assumptions=registry_assumptions("median_imputation"),
                    required_inputs=registry_required_inputs("median_imputation"),
                    detected_evidence={
                        "target_column": context.target_column,
                        "strong_non_normality": True,
                    },
                    warnings=(
                        *warnings,
                        "Imputation changes the data; prefer diagnosis first.",
                        "Median imputation is one option, not a default.",
                    ),
                    reason_strength=ReasonStrength.WEAK,
                )
            )
            candidates.append(
                AnalysisCandidate(
                    kind=CandidateKind.CLEANING,
                    algorithm_name="mean_imputation",
                    rule_id="target_with_missing_parametric_option",
                    rationale=(
                        "Mean imputation is listed only when a symmetric target "
                        "is expected after cleaning."
                    ),
                    assumptions=registry_assumptions("mean_imputation"),
                    required_inputs=registry_required_inputs("mean_imputation"),
                    detected_evidence={"target_column": context.target_column},
                    warnings=(
                        "Strong non-normality was detected; "
                        "mean imputation may be inappropriate.",
                    ),
                    reason_strength=ReasonStrength.WEAK,
                )
            )
    elif context.target_column and missing_count(
        context.dataset_profile, context.target_column
    ) > 0:
        candidates.append(
            AnalysisCandidate(
                kind=CandidateKind.CLEANING,
                algorithm_name="mean_imputation",
                rule_id="numeric_target_missing_default_option",
                rationale=("Target column has missing values; mean imputation is "
                    "one registered option."
                ),
                assumptions=registry_assumptions("mean_imputation"),
                required_inputs=registry_required_inputs("mean_imputation"),
                detected_evidence={"target_column": context.target_column},
                warnings=("Confirm normality or use another imputation if skewed.",),
                reason_strength=ReasonStrength.WEAK,
            )
        )

    return tuple(candidates)