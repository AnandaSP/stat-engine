"""Hypothesis-testing framework and reference test."""

from __future__ import annotations

import math

import pytest

from stat_engine.core import ValidationError
from stat_engine.hypothesis_testing import (
    Alternative,
    BinomialProportionTest,
    WelchTTest,
    hypothesis_test_result,
)
from stat_engine.hypothesis_testing._hypothesis import exact_binomial_p_value


def _require_scipy_stats() -> object:
    try:
        from scipy import stats  # noqa: PLC0415

        return stats
    except ImportError as exc:
        pytest.skip(f"scipy.stats unavailable: {exc}")


def test_binomial_proportion_test_two_sided() -> None:
    data = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]
    result = BinomialProportionTest(0.5).run(data)

    assert result.test_name == "binomial_proportion_test"
    assert result.null_hypothesis == "p = 0.5"
    assert result.alternative_hypothesis is not None
    assert result.p_value == pytest.approx(
        exact_binomial_p_value(7, 10, 0.5, alternative=Alternative.TWO_SIDED)
    )
    assert result.statistic == pytest.approx(0.7)
    assert result.sample_size == 10
    assert result.degrees_of_freedom == ()
    assert result.confidence_interval is None
    assert isinstance(result.metadata["rejected_null"], bool)
    assert result.diagnostics["successes"] == 7


def test_one_sided_and_alpha_validation() -> None:
    result = BinomialProportionTest(
        0.2,
        alpha=0.1,
        alternative=Alternative.GREATER,
    ).run([1, 1, 0, 1, 0])
    assert result.p_value == pytest.approx(
        exact_binomial_p_value(3, 5, 0.2, alternative=Alternative.GREATER)
    )
    with pytest.raises(ValidationError, match="alpha"):
        BinomialProportionTest(0.5, alpha=1.0)


def test_hypothesis_test_result_builder_sets_interpretation() -> None:
    built = hypothesis_test_result(
        "example_test",
        null_hypothesis="mu = 0",
        alternative=Alternative.TWO_SIDED,
        alpha=0.05,
        p_value=0.5,
        statistic=0.1,
        sample_size=20,
    )
    assert "do not reject" in (built.interpretation or "").lower()
    document = built.to_dict()
    assert document["test_name"] == "example_test"
    assert document["null_hypothesis"] == "mu = 0"
    assert document["diagnostics"] == {}


def test_bernoulli_input_is_required() -> None:
    with pytest.raises(ValidationError, match="Bernoulli"):
        BinomialProportionTest(0.5).run([0.5, 1.0])


def test_welch_hand_calculated_example() -> None:
    first = [6, 8, 7, 9]
    second = [5, 6, 4, 5]
    result = WelchTTest().run((first, second))

    mean_one = sum(first) / len(first)
    mean_two = sum(second) / len(second)
    var_one = sum((value - mean_one) ** 2 for value in first) / (len(first) - 1)
    var_two = sum((value - mean_two) ** 2 for value in second) / (len(second) - 1)
    std_error = math.sqrt(var_one / len(first) + var_two / len(second))
    t_expected = (mean_one - mean_two) / std_error
    component_one = var_one / len(first)
    component_two = var_two / len(second)
    df_expected = (component_one + component_two) ** 2 / (
        component_one**2 / (len(first) - 1) + component_two**2 / (len(second) - 1)
    )

    assert result.test_name == "welch_t_test"
    assert result.statistic == pytest.approx(t_expected)
    assert result.p_value == pytest.approx(0.021679307749166155)
    assert result.degrees_of_freedom == (pytest.approx(df_expected),)
    assert result.sample_size == 8
    assert result.confidence_interval is not None
    assert result.confidence_interval.level == pytest.approx(0.95)


def test_welch_equal_means() -> None:
    data = ([10.0, 11.0, 12.0], [10.0, 11.0, 12.0])
    result = WelchTTest().run(data)
    assert result.statistic == pytest.approx(0.0)
    assert result.p_value == pytest.approx(1.0)
    assert result.diagnostics["mean_difference"] == pytest.approx(0.0)


def test_welch_clearly_different_means() -> None:
    result = WelchTTest().run(([1.0, 1.5, 2.0], [8.0, 9.0, 10.0]))
    assert result.p_value is not None and result.p_value < 0.05


def test_welch_unequal_variances_and_sample_sizes() -> None:
    small_low = [1.0, 2.0]
    large_noisy = [10.0, -5.0, 20.0, 0.0, 15.0, -10.0, 25.0, 5.0]
    result = WelchTTest().run((small_low, large_noisy))
    assert result.diagnostics["sample_size_first"] == 2
    assert result.diagnostics["sample_size_second"] == 8
    assert result.warnings  # small sample warning


def test_welch_very_small_samples_warn() -> None:
    result = WelchTTest().run(([1.0, 2.0], [3.0, 4.0]))
    assert any("five" in warning.lower() for warning in result.warnings)


def test_welch_nan_values_are_omitted() -> None:
    first = [1.0, float("nan"), 3.0, 4.0]
    second = [2.0, 3.0, float("nan"), 5.0]
    result = WelchTTest().run((first, second))
    assert result.diagnostics["sample_size_first"] == 3
    assert result.diagnostics["sample_size_second"] == 3
    assert any("missing" in warning.lower() for warning in result.warnings)


def test_welch_identical_constant_groups() -> None:
    result = WelchTTest().run(([5.0, 5.0, 5.0], [5.0, 5.0, 5.0]))
    assert result.statistic == pytest.approx(0.0)
    assert result.p_value == pytest.approx(1.0)
    assert any("constant" in warning.lower() for warning in result.warnings)


def test_welch_zero_variance_different_means() -> None:
    result = WelchTTest().run(([1.0, 1.0, 1.0], [4.0, 4.0, 4.0]))
    assert result.statistic is None
    assert result.p_value is None
    assert result.metadata["rejected_null"] is None
    assert any("undefined" in warning.lower() for warning in result.warnings)


def test_welch_extreme_t_matches_scipy_without_cancellation() -> None:
    stats = _require_scipy_stats()
    first = [100.0 + 0.01 * i for i in range(40)]
    second = [0.0 + 0.01 * i for i in range(40)]
    ours = WelchTTest().run((first, second))
    reference = stats.ttest_ind(first, second, equal_var=False)
    assert ours.p_value is not None
    assert ours.p_value > 0.0
    assert ours.p_value == pytest.approx(float(reference.pvalue), rel=1e-6)


def test_welch_one_sided_and_alpha() -> None:
    greater = WelchTTest(alternative=Alternative.GREATER, alpha=0.1).run(
        ([10.0, 11.0, 12.0], [1.0, 2.0, 3.0])
    )
    assert greater.confidence_interval is None
    assert greater.p_value is not None and greater.p_value < 0.1
    less = WelchTTest(alternative=Alternative.LESS).run(
        ([10.0, 11.0, 12.0], [1.0, 2.0, 3.0])
    )
    assert less.p_value is not None and less.p_value > 0.99


def test_welch_invalid_inputs() -> None:
    with pytest.raises(ValidationError, match="pair"):
        WelchTTest().run([1.0, 2.0, 3.0])
    with pytest.raises(ValidationError, match="at least 2"):
        WelchTTest().run(([1.0], [2.0, 3.0]))
    with pytest.raises(ValidationError, match="alpha"):
        WelchTTest(alpha=1.5)


def test_welch_matches_scipy_unequal_var() -> None:
    stats = _require_scipy_stats()
    first = [6, 8, 7, 9, 11, 5]
    second = [5, 6, 4, 5, 3, 7, 2]
    ours = WelchTTest().run((first, second))
    reference = stats.ttest_ind(first, second, equal_var=False)
    assert ours.statistic == pytest.approx(float(reference.statistic))
    assert ours.p_value == pytest.approx(float(reference.pvalue))
    assert ours.degrees_of_freedom[0] == pytest.approx(float(reference.df))