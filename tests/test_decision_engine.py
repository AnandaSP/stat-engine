"""Tests for the rule-based decision engine."""

from __future__ import annotations

from stat_engine.decision_engine import (
    DecisionContext,
    RecommendationEngine,
    select_tests,
)
from stat_engine.decision_engine.assumption_checker import check_assumptions


def _column_doc(
    name: str,
    *,
    semantic: str,
    unique_count: int,
    missing: int = 0,
) -> dict[str, object]:
    return {
        "algorithm_name": "column_profile",
        "metadata": {
            "column": name,
            "missing_count": missing,
            "likely_semantic_type": semantic,
            "evidence": {
                "signals": {
                    "cardinality_detector": {
                        "confidence": 0.9,
                        "evidence": {
                            "unique_count": unique_count,
                            "cardinality_ratio": unique_count / 10,
                        },
                    },
                },
            },
        },
    }


def _profile(*columns: dict[str, object]) -> dict[str, object]:
    return {"evidence": {"columns": columns}}


def test_welch_candidate_when_unequal_variance() -> None:
    profile = _profile(
        _column_doc("score", semantic="continuous", unique_count=50),
        _column_doc("arm", semantic="nominal_categorical", unique_count=2),
    )
    context = DecisionContext(
        dataset_profile=profile,
        target_column="score",
        grouping_column="arm",
        data_characteristics={
            "outcome_role": "continuous",
            "group_count": 2,
            "sample_design": "independent",
            "unequal_variance": True,
        },
    )
    tests = select_tests(context)
    names = {item.algorithm_name for item in tests}
    assert "welch_t_test" in names
    welch = next(item for item in tests if item.algorithm_name == "welch_t_test")
    assert welch.rule_id == "continuous_two_groups_independent_unequal_variance"
    assert welch.reason_strength.value == "strong"
    assert welch.detected_evidence["unequal_variance"] is True


def test_mann_whitney_when_strong_non_normality() -> None:
    profile = _profile(
        _column_doc("score", semantic="continuous", unique_count=50),
        _column_doc("arm", semantic="nominal_categorical", unique_count=2),
    )
    context = DecisionContext(
        dataset_profile=profile,
        target_column="score",
        grouping_column="arm",
        data_characteristics={
            "outcome_role": "continuous",
            "group_count": 2,
            "sample_design": "independent",
            "distribution_evidence": {
                "score": {
                    "jarque_bera": {"p_value": 0.001, "statistic": 12.0},
                    "qq_correlation": 0.88,
                },
            },
        },
    )
    findings = check_assumptions(context)
    assert findings["flags"]["strong_non_normality"] is True

    tests = select_tests(
        DecisionContext(
            dataset_profile=profile,
            target_column="score",
            grouping_column="arm",
            data_characteristics=context.data_characteristics,
            assumption_findings=findings,
        )
    )
    names = [item.algorithm_name for item in tests]
    assert "mann_whitney_u" in names
    assert "welch_t_test" in names
    assert names.count("welch_t_test") >= 1
    assert len(tests) >= 2


def test_engine_returns_multiple_buckets() -> None:
    profile = _profile(
        _column_doc("y", semantic="continuous", unique_count=40, missing=2),
        _column_doc("g", semantic="nominal_categorical", unique_count=2),
    )
    bundle = RecommendationEngine().recommend(
        DecisionContext(
            dataset_profile=profile,
            target_column="y",
            grouping_column="g",
            data_characteristics={
                "group_count": 2,
                "unequal_variance": True,
            },
        )
    )
    assert bundle.tests
    assert bundle.distribution_analyses
    assert bundle.analyses
    assert bundle.cleaning
    assert len(bundle.tests) >= 1
    assert bundle.to_dict()["tests"][0]["rule_id"]


def test_candidate_documents_rule_and_evidence() -> None:
    profile = _profile(_column_doc("x", semantic="continuous", unique_count=30))
    context = DecisionContext(
        dataset_profile=profile,
        target_column="x",
        grouping_column="g",
        data_characteristics={"unequal_variance": True, "group_count": 2},
    )
    item = select_tests(context)[0]
    payload = item.to_dict()
    assert payload["algorithm_name"]
    assert payload["rationale"]
    assert payload["rule_id"]
    assert "assumptions" in payload
    assert "detected_evidence" in payload
    assert "reason_strength" in payload
    assert "confidence" in payload