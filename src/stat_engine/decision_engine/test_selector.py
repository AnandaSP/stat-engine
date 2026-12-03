"""Explicit rules mapping study design to hypothesis-test candidates."""

from __future__ import annotations

from collections.abc import Mapping

from stat_engine.decision_engine._context import (
    AnalysisCandidate,
    CandidateKind,
    DecisionContext,
    OutcomeRole,
    ReasonStrength,
    SampleDesignHint,
    mapping_get_bool,
)
from stat_engine.decision_engine._rules import (
    registry_assumptions,
    registry_required_inputs,
)
from stat_engine.decision_engine.assumption_checker import assumption_flags


def select_tests(context: DecisionContext) -> tuple[AnalysisCandidate, ...]:
    """Return all hypothesis tests that explicit rules justify.

    Multiple parametric and nonparametric options may appear; none is chosen
    for the caller.
    """
    flags = assumption_flags(context)
    candidates: list[AnalysisCandidate] = []

    outcome = _outcome_role(flags)
    group_count = flags.get("group_count")
    design = _design(flags)
    independent = design == SampleDesignHint.INDEPENDENT

    if outcome in (OutcomeRole.CONTINUOUS, OutcomeRole.DISCRETE, OutcomeRole.COUNT):
        if isinstance(group_count, int) and group_count == 2 and independent:
            candidates.extend(_two_group_continuous(flags, context))
        elif isinstance(group_count, int) and group_count >= 3 and independent:
            candidates.extend(_k_group_continuous(flags, context))
        elif design == SampleDesignHint.PAIRED and isinstance(group_count, int):
            candidates.extend(_paired_continuous(flags, context))
    elif outcome == OutcomeRole.BINARY:
        if isinstance(group_count, int) and group_count == 2 and independent:
            candidates.extend(_two_group_binary(flags, context))
    elif outcome in (OutcomeRole.CATEGORICAL, OutcomeRole.ORDINAL):
        if isinstance(group_count, int) and group_count >= 2 and independent:
            candidates.append(_chi_square_independence(flags, context))

    if _question_mentions_correlation(context):
        candidates.extend(_correlation_tests(flags, context))

    return tuple(_dedupe_by_name(candidates))


def _outcome_role(flags: Mapping[str, object]) -> OutcomeRole:
    raw = flags.get("outcome_role")
    if isinstance(raw, str):
        try:
            return OutcomeRole(raw)
        except ValueError:
            pass
    return OutcomeRole.UNKNOWN


def _design(flags: Mapping[str, object]) -> SampleDesignHint:
    raw = flags.get("sample_design")
    if isinstance(raw, str):
        try:
            return SampleDesignHint(raw)
        except ValueError:
            pass
    return SampleDesignHint.INDEPENDENT


def _two_group_continuous(
    flags: Mapping[str, object],
    context: DecisionContext,
) -> list[AnalysisCandidate]:
    unequal = mapping_get_bool(flags, "unequal_variance") is True
    strong_non_normal = mapping_get_bool(flags, "strong_non_normality") is True
    moderate_non_normal = mapping_get_bool(flags, "moderate_non_normality") is True
    evidence = {
        "outcome_role": flags.get("outcome_role"),
        "group_count": 2,
        "sample_design": flags.get("sample_design"),
        "unequal_variance": unequal,
        "strong_non_normality": strong_non_normal,
        "moderate_non_normality": moderate_non_normal,
        "target_column": context.target_column,
        "grouping_column": context.grouping_column,
    }
    results: list[AnalysisCandidate] = []

    if unequal:
        results.append(
            AnalysisCandidate(
                kind=CandidateKind.HYPOTHESIS_TEST,
                algorithm_name="welch_t_test",
                rule_id="continuous_two_groups_independent_unequal_variance",
                rationale=(
                    "Continuous outcome, two independent groups, and unequal "
                    "variance were detected; Welch's t-test does not assume "
                    "equal variances."
                ),
                assumptions=registry_assumptions("welch_t_test"),
                required_inputs=registry_required_inputs("welch_t_test"),
                detected_evidence=evidence,
                reason_strength=ReasonStrength.STRONG,
            )
        )

    if strong_non_normal:
        results.append(
            AnalysisCandidate(
                kind=CandidateKind.HYPOTHESIS_TEST,
                algorithm_name="mann_whitney_u",
                rule_id="continuous_two_groups_independent_strong_non_normality",
                rationale=(
                    "Continuous outcome, two independent groups, and strong "
                    "departure from normality were detected; Mann-Whitney U is "
                    "a distribution-free location test."
                ),
                assumptions=registry_assumptions("mann_whitney_u"),
                required_inputs=registry_required_inputs("mann_whitney_u"),
                detected_evidence=evidence,
                reason_strength=ReasonStrength.STRONG,
            )
        )
        results.append(
            AnalysisCandidate(
                kind=CandidateKind.HYPOTHESIS_TEST,
                algorithm_name="welch_t_test",
                rule_id="continuous_two_groups_independent_non_normal_parametric_alt",
                rationale=(
                    "Parametric comparison remains a documented alternative when "
                    "non-normality is present; large samples may justify it."
                ),
                assumptions=registry_assumptions("welch_t_test"),
                required_inputs=registry_required_inputs("welch_t_test"),
                detected_evidence=evidence,
                warnings=(
                    "Strong non-normality was detected; "
                    "interpret the t-test with caution.",
                ),
                reason_strength=ReasonStrength.MODERATE,
            )
        )
    elif not unequal and not moderate_non_normal:
        results.append(
            AnalysisCandidate(
                kind=CandidateKind.HYPOTHESIS_TEST,
                algorithm_name="welch_t_test",
                rule_id="continuous_two_groups_independent_default",
                rationale=(
                    "Continuous outcome with two independent groups; Welch's "
                    "t-test is registered and does not require equal variances."
                ),
                assumptions=registry_assumptions("welch_t_test"),
                required_inputs=registry_required_inputs("welch_t_test"),
                detected_evidence=evidence,
                reason_strength=ReasonStrength.MODERATE,
            )
        )
        results.append(
            AnalysisCandidate(
                kind=CandidateKind.HYPOTHESIS_TEST,
                algorithm_name="mann_whitney_u",
                rule_id="continuous_two_groups_independent_nonparametric_option",
                rationale=(
                    "Nonparametric two-sample comparison is a standard alternative "
                    "when normality is uncertain."
                ),
                assumptions=registry_assumptions("mann_whitney_u"),
                required_inputs=registry_required_inputs("mann_whitney_u"),
                detected_evidence=evidence,
                reason_strength=ReasonStrength.WEAK,
            )
        )
    elif moderate_non_normal and not strong_non_normal:
        results.append(
            AnalysisCandidate(
                kind=CandidateKind.HYPOTHESIS_TEST,
                algorithm_name="mann_whitney_u",
                rule_id="continuous_two_groups_moderate_non_normality",
                rationale=(
                    "Moderate departure from normality was detected; a "
                    "rank-based test is a reasonable candidate."
                ),
                assumptions=registry_assumptions("mann_whitney_u"),
                required_inputs=registry_required_inputs("mann_whitney_u"),
                detected_evidence=evidence,
                reason_strength=ReasonStrength.MODERATE,
            )
        )
        results.append(
            AnalysisCandidate(
                kind=CandidateKind.HYPOTHESIS_TEST,
                algorithm_name="welch_t_test",
                rule_id="continuous_two_groups_moderate_non_normality_parametric",
                rationale=(
                    "Two-group mean comparison when only "
                    "moderate non-normality is flagged."
                ),
                assumptions=registry_assumptions("welch_t_test"),
                required_inputs=registry_required_inputs("welch_t_test"),
                detected_evidence=evidence,
                warnings=("Moderate non-normality was detected.",),
                reason_strength=ReasonStrength.MODERATE,
            )
        )

    if unequal and not strong_non_normal and not any(
        item.algorithm_name == "welch_t_test" for item in results
    ):
        results.append(
            AnalysisCandidate(
                kind=CandidateKind.HYPOTHESIS_TEST,
                algorithm_name="welch_t_test",
                rule_id="continuous_two_groups_independent_unequal_variance",
                rationale="Welch's t-test for unequal variances.",
                assumptions=registry_assumptions("welch_t_test"),
                required_inputs=registry_required_inputs("welch_t_test"),
                detected_evidence=evidence,
                reason_strength=ReasonStrength.STRONG,
            )
        )

    return results


def _k_group_continuous(
    flags: Mapping[str, object],
    context: DecisionContext,
) -> list[AnalysisCandidate]:
    unequal = mapping_get_bool(flags, "unequal_variance") is True
    strong_non_normal = mapping_get_bool(flags, "strong_non_normality") is True
    evidence = {
        "outcome_role": flags.get("outcome_role"),
        "group_count": flags.get("group_count"),
        "unequal_variance": unequal,
        "strong_non_normality": strong_non_normal,
        "target_column": context.target_column,
        "grouping_column": context.grouping_column,
    }
    results: list[AnalysisCandidate] = []
    if unequal:
        results.append(
            AnalysisCandidate(
                kind=CandidateKind.HYPOTHESIS_TEST,
                algorithm_name="welch_anova",
                rule_id="continuous_k_groups_unequal_variance",
                rationale=(
                    "K independent groups with unequal variances "
                    "suggest Welch ANOVA."
                ),
                assumptions=registry_assumptions("welch_anova"),
                required_inputs=registry_required_inputs("welch_anova"),
                detected_evidence=evidence,
                reason_strength=ReasonStrength.STRONG,
            )
        )
    if strong_non_normal:
        results.append(
            AnalysisCandidate(
                kind=CandidateKind.HYPOTHESIS_TEST,
                algorithm_name="kruskal_wallis",
                rule_id="continuous_k_groups_strong_non_normality",
                rationale=(
                    "K independent groups with strong non-normality "
                    "suggest Kruskal-Wallis."
                ),
                assumptions=registry_assumptions("kruskal_wallis"),
                required_inputs=registry_required_inputs("kruskal_wallis"),
                detected_evidence=evidence,
                reason_strength=ReasonStrength.STRONG,
            )
        )
    if not results:
        results.append(
            AnalysisCandidate(
                kind=CandidateKind.HYPOTHESIS_TEST,
                algorithm_name="one_way_anova",
                rule_id="continuous_k_groups_default",
                rationale=("K independent numeric groups; one-way ANOVA is "
                    "a parametric omnibus test."
                ),
                assumptions=registry_assumptions("one_way_anova"),
                required_inputs=registry_required_inputs("one_way_anova"),
                detected_evidence=evidence,
                warnings=(
                    "Homogeneous variances are assumed "
                    "unless Welch ANOVA is used.",
                ),
                reason_strength=ReasonStrength.MODERATE,
            )
        )
        results.append(
            AnalysisCandidate(
                kind=CandidateKind.HYPOTHESIS_TEST,
                algorithm_name="kruskal_wallis",
                rule_id="continuous_k_groups_nonparametric_option",
                rationale="Nonparametric omnibus alternative for k groups.",
                assumptions=registry_assumptions("kruskal_wallis"),
                required_inputs=registry_required_inputs("kruskal_wallis"),
                detected_evidence=evidence,
                reason_strength=ReasonStrength.WEAK,
            )
        )
    return results


def _paired_continuous(
    flags: Mapping[str, object],
    context: DecisionContext,
) -> list[AnalysisCandidate]:
    strong_non_normal = mapping_get_bool(flags, "strong_non_normality") is True
    evidence = {
        "sample_design": "paired",
        "strong_non_normality": strong_non_normal,
        "target_column": context.target_column,
    }
    if strong_non_normal:
        return [
            AnalysisCandidate(
                kind=CandidateKind.HYPOTHESIS_TEST,
                algorithm_name="wilcoxon_signed_rank",
                rule_id="paired_continuous_strong_non_normality",
                rationale=(
                    "Paired differences with strong non-normality "
                    "suggest Wilcoxon signed-rank."
                ),
                assumptions=registry_assumptions("wilcoxon_signed_rank"),
                required_inputs=registry_required_inputs("wilcoxon_signed_rank"),
                detected_evidence=evidence,
                reason_strength=ReasonStrength.STRONG,
            ),
            AnalysisCandidate(
                kind=CandidateKind.HYPOTHESIS_TEST,
                algorithm_name="sign_test",
                rule_id="paired_continuous_nonparametric_alt",
                rationale=(
                    "Sign test is a weaker paired alternative "
                    "when normality fails."
                ),
                assumptions=registry_assumptions("sign_test"),
                required_inputs=registry_required_inputs("sign_test"),
                detected_evidence=evidence,
                reason_strength=ReasonStrength.WEAK,
            ),
        ]
    return [
        AnalysisCandidate(
            kind=CandidateKind.HYPOTHESIS_TEST,
            algorithm_name="wilcoxon_signed_rank",
            rule_id="paired_continuous_default_nonparametric",
            rationale=("Paired numeric outcome; Wilcoxon signed-rank does not require "
                "normality."
            ),
            assumptions=registry_assumptions("wilcoxon_signed_rank"),
            required_inputs=registry_required_inputs("wilcoxon_signed_rank"),
            detected_evidence=evidence,
            reason_strength=ReasonStrength.MODERATE,
        ),
    ]


def _two_group_binary(
    flags: Mapping[str, object],
    context: DecisionContext,
) -> list[AnalysisCandidate]:
    evidence = {
        "outcome_role": "binary",
        "group_count": 2,
        "target_column": context.target_column,
        "grouping_column": context.grouping_column,
    }
    return [
        AnalysisCandidate(
            kind=CandidateKind.HYPOTHESIS_TEST,
            algorithm_name="chi_square_independence",
            rule_id="binary_two_groups_independence",
            rationale=(
                "Binary outcome cross-classified by two groups "
                "fits a chi-square test of independence."
            ),
            assumptions=registry_assumptions("chi_square_independence"),
            required_inputs=registry_required_inputs("chi_square_independence"),
            detected_evidence=evidence,
            warnings=("Use Fisher's exact test when expected counts are small.",),
            reason_strength=ReasonStrength.MODERATE,
        ),
        AnalysisCandidate(
            kind=CandidateKind.HYPOTHESIS_TEST,
            algorithm_name="fisher_exact_test",
            rule_id="binary_two_groups_small_counts",
            rationale=(
                "Fisher's exact test is listed for 2×2 tables "
                "with sparse counts."
            ),
            assumptions=registry_assumptions("fisher_exact_test"),
            required_inputs=registry_required_inputs("fisher_exact_test"),
            detected_evidence=evidence,
            reason_strength=ReasonStrength.WEAK,
        ),
    ]


def _chi_square_independence(
    flags: Mapping[str, object],
    context: DecisionContext,
) -> AnalysisCandidate:
    return AnalysisCandidate(
        kind=CandidateKind.HYPOTHESIS_TEST,
        algorithm_name="chi_square_independence",
        rule_id="categorical_groups_independence",
        rationale=("Categorical outcome with a grouping factor suggests a test of "
            "independence."
        ),
        assumptions=registry_assumptions("chi_square_independence"),
        required_inputs=registry_required_inputs("chi_square_independence"),
        detected_evidence={
            "outcome_role": flags.get("outcome_role"),
            "group_count": flags.get("group_count"),
            "target_column": context.target_column,
            "grouping_column": context.grouping_column,
        },
        reason_strength=ReasonStrength.MODERATE,
    )


def _correlation_tests(
    flags: Mapping[str, object],
    context: DecisionContext,
) -> list[AnalysisCandidate]:
    strong_non_normal = mapping_get_bool(flags, "strong_non_normality") is True
    evidence = {"strong_non_normality": strong_non_normal}
    if strong_non_normal:
        return [
            AnalysisCandidate(
                kind=CandidateKind.HYPOTHESIS_TEST,
                algorithm_name="spearman_correlation_test",
                rule_id="correlation_strong_non_normality",
                rationale=(
                    "Association question with non-normality "
                    "suggests Spearman's rank test."
                ),
                assumptions=registry_assumptions("spearman_correlation_test"),
                required_inputs=registry_required_inputs("spearman_correlation_test"),
                detected_evidence=evidence,
                reason_strength=ReasonStrength.STRONG,
            ),
            AnalysisCandidate(
                kind=CandidateKind.HYPOTHESIS_TEST,
                algorithm_name="pearson_correlation_test",
                rule_id="correlation_parametric_alt",
                rationale=(
                    "Pearson remains a candidate for large samples "
                    "or mild violations."
                ),
                assumptions=registry_assumptions("pearson_correlation_test"),
                required_inputs=registry_required_inputs("pearson_correlation_test"),
                detected_evidence=evidence,
                warnings=("Strong non-normality was detected.",),
                reason_strength=ReasonStrength.WEAK,
            ),
        ]
    return [
        AnalysisCandidate(
            kind=CandidateKind.HYPOTHESIS_TEST,
            algorithm_name="pearson_correlation_test",
            rule_id="correlation_default_parametric",
            rationale=("User question suggests association; Pearson is the registered "
                "parametric test."
            ),
            assumptions=registry_assumptions("pearson_correlation_test"),
            required_inputs=registry_required_inputs("pearson_correlation_test"),
            detected_evidence=evidence,
            reason_strength=ReasonStrength.MODERATE,
        ),
        AnalysisCandidate(
            kind=CandidateKind.HYPOTHESIS_TEST,
            algorithm_name="spearman_correlation_test",
            rule_id="correlation_rank_alt",
            rationale=(
                "Rank-based correlation is an alternative "
                "when normality is uncertain."
            ),
            assumptions=registry_assumptions("spearman_correlation_test"),
            required_inputs=registry_required_inputs("spearman_correlation_test"),
            detected_evidence=evidence,
            reason_strength=ReasonStrength.WEAK,
        ),
    ]


def _question_mentions_correlation(context: DecisionContext) -> bool:
    if not context.user_question:
        return False
    lowered = context.user_question.lower()
    tokens = ("correlat", "association", "related", "linear relationship")
    return any(token in lowered for token in tokens)


def _dedupe_by_name(
    candidates: list[AnalysisCandidate],
) -> list[AnalysisCandidate]:
    seen: set[tuple[str, str]] = set()
    unique: list[AnalysisCandidate] = []
    for item in candidates:
        key = (item.algorithm_name, item.rule_id)
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique