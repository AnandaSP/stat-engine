"""Data-quality detection and transformation tests."""

from collections.abc import Mapping
from typing import Any, cast

import pandas as pd
import pytest

from stat_engine.core import ValidationError
from stat_engine.data_quality import (
    AllowedValuesCheck,
    CategoryCasePolicy,
    CategoryNormalizer,
    DatetimeValidation,
    DuplicateKeys,
    ExactDuplicates,
    IQRMethod,
    ModifiedZScore,
    NumericStringParser,
    PercentileMethod,
    RangeCheck,
    RareCategoryDetector,
    RegexValidation,
    TargetLeakageDetector,
    TemporalLeakageDetector,
    ZScoreMethod,
)


def test_outliers_flag_without_mutating_frame() -> None:
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0, 100.0]})
    original = frame.copy(deep=True)
    result = IQRMethod("x").run(frame)

    pd.testing.assert_frame_equal(frame, original)
    assert result.metadata["modifies_dataset"] is False
    assert result.metadata["removes_rows"] is False
    assert "deleted" in " ".join(_limitations(result)).lower()
    evidence = _evidence(result)
    flagged = evidence["flagged_observations"]
    assert isinstance(flagged, tuple)
    assert len(flagged) == 1
    assert flagged[0]["row_index"] == 3


def test_outlier_methods_agree_on_extreme_value() -> None:
    frame = pd.DataFrame({"score": [1.0, 2.0, 3.0, 50.0]})
    z = ZScoreMethod("score", threshold=1.0).run(frame)
    modified = ModifiedZScore("score", threshold=1.0).run(frame)
    percentile = PercentileMethod(
        "score",
        lower_probability=0.0,
        upper_probability=0.75,
    ).run(frame)

    assert len(_evidence(z)["flagged_observations"]) >= 1
    assert len(_evidence(modified)["flagged_observations"]) >= 1
    assert len(_evidence(percentile)["flagged_observations"]) >= 1


def test_duplicates_report_groups() -> None:
    frame = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    exact = ExactDuplicates().run(frame)
    keys = DuplicateKeys(["a"]).run(frame)

    assert _evidence(exact)["duplicate_group_count"] == 1
    assert _evidence(keys)["duplicate_group_count"] == 1
    assert all(item.metadata["modifies_dataset"] is False for item in (exact, keys))


def test_validity_checks() -> None:
    frame = pd.DataFrame(
        {
            "age": [10, 200, None],
            "status": ["ok", "bad", "ok"],
            "code": ["AB12", "ZZ", "AB12"],
            "day": ["2020-01-01", "not-a-date", "2020-02-01"],
        }
    )
    age = RangeCheck("age", minimum=0, maximum=120).run(frame)
    status = AllowedValuesCheck("status", ["ok"]).run(frame)
    code = RegexValidation("code", r"[A-Z]{2}\d{2}").run(frame)
    day = DatetimeValidation("day").run(frame)

    assert _evidence(age)["violation_count"] == 1
    assert _evidence(status)["violation_count"] == 1
    assert _evidence(code)["violation_count"] == 1
    assert _evidence(day)["violation_count"] == 1


def test_category_normalizer_returns_new_frame() -> None:
    frame = pd.DataFrame({"city": [" Rome ", "OSLO", 1]})
    original = frame.copy(deep=True)
    result = CategoryNormalizer(case=CategoryCasePolicy.STRIP_AND_LOWER).run(frame)

    pd.testing.assert_frame_equal(frame, original)
    assert result.metadata["modifies_dataset"] is True
    assert result.metadata["number_changed"] == 2
    assert result.dataset_values[0] == ("rome", "oslo", 1)
    provenance = cast(Mapping[str, Any], _evidence(result)["provenance"])
    assert provenance["operation"] == "category_normalizer"


def test_numeric_string_parser() -> None:
    frame = pd.DataFrame({"amount": ["10", "3.5", "n/a", 4]})
    original = frame.copy(deep=True)
    result = NumericStringParser(columns=("amount",)).run(frame)

    pd.testing.assert_frame_equal(frame, original)
    assert result.dataset_values[0] == (10, 3.5, "n/a", 4)
    assert result.metadata["number_changed"] == 2


def test_rare_category_detector() -> None:
    frame = pd.DataFrame({"color": ["red"] * 10 + ["gold"]})
    result = RareCategoryDetector("color", minimum_count=5).run(frame)
    rare = _evidence(result)["rare_levels"]
    assert isinstance(rare, tuple)
    assert len(rare) == 1
    assert rare[0]["level"] == "gold"


def test_target_leakage_is_cautious() -> None:
    frame = pd.DataFrame(
        {
            "target": [0, 1, 0, 1],
            "leak": [0, 1, 0, 1],
            "feature": [0.1, 0.2, 0.3, 0.4],
        }
    )
    result = TargetLeakageDetector("target").run(frame)
    findings = _evidence(result)["potential_leakage"]
    assert isinstance(findings, tuple)
    assert any(item["signal"] == "high_value_overlap_with_target" for item in findings)
    assert "potential leakage" in " ".join(_limitations(result)).lower()


def test_temporal_leakage_shift_screen() -> None:
    frame = pd.DataFrame(
        {
            "t": [1, 2, 3, 4],
            "target": [10, 20, 30, 40],
            "lookahead": [20, 30, 40, 40],
        }
    )
    result = TemporalLeakageDetector("t", "target").run(frame)
    findings = _evidence(result)["potential_leakage"]
    assert isinstance(findings, tuple)
    assert any(
        item["column"] == "lookahead"
        and item["signal"] == "feature_aligns_with_next_row_target"
        for item in findings
    )


def test_invalid_settings_are_rejected() -> None:
    frame = pd.DataFrame({"x": [1.0]})
    with pytest.raises(ValidationError, match="lower_probability"):
        PercentileMethod("x", lower_probability=0.5, upper_probability=0.4).run(frame)
    with pytest.raises(ValidationError, match="minimum or maximum"):
        RangeCheck("x").run(frame)


def _evidence(result: object) -> Mapping[str, Any]:
    metadata = result.metadata  # type: ignore[attr-defined]
    evidence = metadata["evidence"]
    assert isinstance(evidence, Mapping)
    return evidence


def _limitations(result: object) -> tuple[str, ...]:
    metadata = result.metadata  # type: ignore[attr-defined]
    limitations = metadata["limitations"]
    assert isinstance(limitations, tuple)
    return limitations
