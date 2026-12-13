"""Nonparametric hypothesis tests vs SciPy reference implementations."""

from __future__ import annotations

import pytest

from stat_engine.core import ValidationError
from stat_engine.hypothesis_testing import (
    Alternative,
    FriedmanTest,
    KruskalWallisTest,
    MannWhitneyUTest,
    SignTest,
    WilcoxonSignedRankTest,
)


def _require_scipy_stats() -> object:
    try:
        from scipy import stats  # noqa: PLC0415

        return stats
    except ImportError as exc:
        pytest.skip(f"scipy.stats unavailable: {exc}")


def test_mann_whitney_exact_matches_scipy() -> None:
    stats = _require_scipy_stats()
    males = [19, 22, 16, 29, 24]
    females = [20, 11, 17, 12]
    ours = MannWhitneyUTest().run((males, females))
    reference = stats.mannwhitneyu(males, females, method="auto")
    assert ours.statistic == pytest.approx(float(reference.statistic))
    assert ours.p_value == pytest.approx(float(reference.pvalue))


def test_mann_whitney_asymptotic_with_ties() -> None:
    stats = _require_scipy_stats()
    first = [1, 1, 2, 3]
    second = [1, 4, 5, 6]
    ours = MannWhitneyUTest().run((first, second))
    reference = stats.mannwhitneyu(first, second, method="auto")
    assert ours.statistic == pytest.approx(float(reference.statistic))
    assert ours.p_value == pytest.approx(float(reference.pvalue))
    assert any("tie" in message.lower() for message in ours.warnings)


def test_mann_whitney_alternatives() -> None:
    stats = _require_scipy_stats()
    first = [10, 11, 12, 13]
    second = [1, 2, 3, 4]
    greater = MannWhitneyUTest(alternative=Alternative.GREATER).run((first, second))
    ref_greater = stats.mannwhitneyu(
        first,
        second,
        alternative="greater",
        method="auto",
    )
    assert greater.p_value == pytest.approx(float(ref_greater.pvalue))


def test_wilcoxon_exact_matches_scipy() -> None:
    stats = _require_scipy_stats()
    differences = [6, 8, 14, 16, 23, 24, 28, 29, 41, -48, 49, 56, 60, -67, 75]
    ours = WilcoxonSignedRankTest().run(differences)
    reference = stats.wilcoxon(differences, method="auto")
    assert ours.statistic == pytest.approx(float(reference.statistic))
    assert ours.p_value == pytest.approx(float(reference.pvalue))


def test_wilcoxon_paired_input() -> None:
    stats = _require_scipy_stats()
    first = [0.5, 0.825, 0.375, 0.5]
    second = [0.525, 0.775, 0.325, 0.55]
    ours = WilcoxonSignedRankTest(alternative=Alternative.GREATER).run((first, second))
    reference = stats.wilcoxon(first, second, alternative="greater", method="auto")
    assert ours.statistic == pytest.approx(float(reference.statistic))
    assert ours.p_value == pytest.approx(float(reference.pvalue))


def test_wilcoxon_asymptotic_with_ties() -> None:
    stats = _require_scipy_stats()
    differences = [1.0, 1.0, 2.0, 3.0, -2.0]
    ours = WilcoxonSignedRankTest().run(differences)
    reference = stats.wilcoxon(differences, method="asymptotic", correction=False)
    assert ours.p_value == pytest.approx(float(reference.pvalue), rel=1e-9)


def test_kruskal_wallis_matches_scipy() -> None:
    stats = _require_scipy_stats()
    groups = ([1, 3, 5], [2, 4, 6], [2, 3, 4])
    ours = KruskalWallisTest().run(groups)
    reference = stats.kruskal(*groups)
    assert ours.statistic == pytest.approx(float(reference.statistic))
    assert ours.p_value == pytest.approx(float(reference.pvalue))


def test_kruskal_rejects_identical_values() -> None:
    with pytest.raises(ValidationError, match="identical"):
        KruskalWallisTest().run(([5.0, 5.0], [5.0, 5.0, 5.0]))


def test_friedman_matches_scipy() -> None:
    stats = _require_scipy_stats()
    treatments = ([1, 2, 3], [1, 3, 2], [2, 2, 3])
    ours = FriedmanTest().run(treatments)
    reference = stats.friedmanchisquare(*treatments)
    assert ours.statistic == pytest.approx(float(reference.statistic))
    assert ours.p_value == pytest.approx(float(reference.pvalue))


def test_friedman_requires_three_treatments() -> None:
    with pytest.raises(ValidationError, match="at least 3"):
        FriedmanTest().validate(([1, 2], [2, 3]))


def test_sign_test_matches_binomtest() -> None:
    stats = _require_scipy_stats()
    first = [0.5, 0.825, 0.375, 0.5]
    second = [0.525, 0.775, 0.325, 0.55]
    ours = SignTest(alternative=Alternative.GREATER).run((first, second))
    differences = [a - b for a, b in zip(first, second, strict=True)]
    positives = sum(1 for value in differences if value > 0)
    trials = sum(1 for value in differences if value != 0)
    reference = stats.binomtest(positives, trials, 0.5, alternative="greater")
    assert ours.statistic == pytest.approx(float(positives))
    assert ours.p_value == pytest.approx(float(reference.pvalue))


def test_sign_test_excludes_zeros() -> None:
    result = SignTest().run([1.0, 0.0, -1.0, 2.0, -3.0])
    assert result.diagnostics["zero_differences"] == 1
    assert result.diagnostics["nonzero_trials"] == 4


def test_sign_test_requires_nonzero_after_zeros() -> None:
    with pytest.raises(ValidationError, match="non-zero"):
        SignTest().run([0.0, 0.0])


def test_nan_values_omitted_in_mann_whitney() -> None:
    result = MannWhitneyUTest().run(([1.0, float("nan"), 3.0], [2.0, 4.0]))
    assert result.diagnostics["sample_size_first"] == 2
    assert any("missing" in warning.lower() for warning in result.warnings)


def test_average_rank_hand_example() -> None:
    from stat_engine.hypothesis_testing.nonparametric._ranks import average_ranks

    values = [1.0, 2.0, 3.0, 2.0]
    ranks, sizes = average_ranks(values)
    assert ranks == pytest.approx([1.0, 2.5, 4.0, 2.5])
    assert sizes == [2]


def test_mann_whitney_invalid_input() -> None:
    with pytest.raises(ValidationError, match="pair"):
        MannWhitneyUTest().run([1.0, 2.0])


def test_mann_whitney_unbalanced_sizes_uses_asymptotic() -> None:
    stats = _require_scipy_stats()
    first = [1.0, 2.0, 3.0, 4.0, 5.0]
    second = [10.0 + float(i) for i in range(30)]
    ours = MannWhitneyUTest().run((first, second))
    reference = stats.mannwhitneyu(first, second, method="asymptotic")
    assert ours.diagnostics["p_value_method"] == "asymptotic"
    assert ours.statistic == pytest.approx(float(reference.statistic))
    assert ours.p_value == pytest.approx(float(reference.pvalue), rel=1e-6)

    large_second = [100.0 + float(i) for i in range(500)]
    large = MannWhitneyUTest().run((first, large_second))
    assert large.diagnostics["p_value_method"] == "asymptotic"
    assert large.p_value is not None and large.p_value > 0.0