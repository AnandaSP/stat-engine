"""Categorical hypothesis tests vs SciPy where available."""

from __future__ import annotations

import pytest

from stat_engine.core import ValidationError
from stat_engine.hypothesis_testing import (
    Alternative,
    ChiSquareGoodnessOfFitTest,
    ChiSquareIndependenceTest,
    CochranQTest,
    FisherExactTest,
    McNemarTest,
)


def _require_scipy_stats() -> object:
    try:
        from scipy import stats  # noqa: PLC0415

        return stats
    except ImportError as exc:
        pytest.skip(f"scipy.stats unavailable: {exc}")


def test_chi_square_independence_matches_scipy() -> None:
    stats = _require_scipy_stats()
    table = [[10, 20], [30, 40]]
    ours = ChiSquareIndependenceTest().run(table)
    reference = stats.chi2_contingency(table)
    assert ours.statistic == pytest.approx(float(reference.statistic))
    assert ours.p_value == pytest.approx(float(reference.pvalue))
    assert ours.degrees_of_freedom == (pytest.approx(float(reference.dof)),)


def test_chi_square_independence_yates() -> None:
    stats = _require_scipy_stats()
    table = [[12, 3], [17, 16]]
    ours = ChiSquareIndependenceTest(correction=True).run(table)
    reference = stats.chi2_contingency(table, correction=True)
    assert ours.p_value == pytest.approx(float(reference.pvalue))


def test_chi_square_goodness_of_fit_matches_scipy() -> None:
    stats = _require_scipy_stats()
    observed = [16, 18, 16, 14, 12, 12]
    expected = [sum(observed) / len(observed)] * len(observed)
    ours = ChiSquareGoodnessOfFitTest().run((observed, expected))
    reference = stats.chisquare(observed, f_exp=expected)
    assert ours.statistic == pytest.approx(float(reference.statistic))
    assert ours.p_value == pytest.approx(float(reference.pvalue))


def test_chi_square_goodness_uniform_default() -> None:
    observed = [10, 10, 10, 10]
    result = ChiSquareGoodnessOfFitTest().run(observed)
    assert result.p_value == pytest.approx(1.0)


def test_fisher_exact_matches_scipy() -> None:
    stats = _require_scipy_stats()
    table = [[8, 2], [1, 5]]
    ours = FisherExactTest().run(table)
    reference = stats.fisher_exact(table)
    assert ours.statistic == pytest.approx(float(reference.statistic))
    assert ours.p_value == pytest.approx(float(reference.pvalue))


def test_fisher_one_sided_alternative() -> None:
    stats = _require_scipy_stats()
    table = [[6, 2], [1, 4]]
    ours = FisherExactTest(alternative=Alternative.LESS).run(table)
    reference = stats.fisher_exact(table, alternative="less")
    assert ours.p_value == pytest.approx(float(reference.pvalue))


def test_mcnemar_chi_square_correlation() -> None:
    result = McNemarTest(exact=False, correction=True).run([[59, 6], [9, 100]])
    assert result.statistic == pytest.approx(0.26666666666666666)
    assert result.p_value == pytest.approx(0.6055766163353462)


def test_mcnemar_exact_binomial() -> None:
    stats = _require_scipy_stats()
    table = [[10, 3], [4, 20]]
    ours = McNemarTest(exact=True).run(table)
    discordant = int(table[0][1] + table[1][0])
    positives = min(int(table[0][1]), int(table[1][0]))
    reference = stats.binomtest(positives, discordant, 0.5, alternative="two-sided")
    assert ours.p_value == pytest.approx(float(reference.pvalue))


def test_mcnemar_equal_discordant_counts_with_continuity_correction() -> None:
    table = [[10, 20], [20, 30]]
    for exact in (True, False):
        result = McNemarTest(exact=exact, correction=True).run(table)
        assert result.statistic == pytest.approx(0.0)
        assert result.p_value == pytest.approx(1.0)


def test_cochran_q_formula() -> None:
    stats = _require_scipy_stats()
    matrix = [
        [1, 1, 1, 1],
        [0, 0, 0, 0],
        [1, 0, 1, 0],
        [1, 1, 0, 1],
    ]
    ours = CochranQTest().run(matrix)
    import numpy as np

    data = np.asarray(matrix)
    blocks, treatments = data.shape
    column_totals = data.sum(axis=0)
    row_totals = data.sum(axis=1)
    total = column_totals.sum()
    statistic = (
        treatments
        * (treatments - 1)
        * np.sum(column_totals**2)
        - (treatments - 1) * total**2
    ) / (treatments * total - np.sum(row_totals**2))
    expected_p = float(stats.chi2.sf(statistic, treatments - 1))
    assert ours.statistic == pytest.approx(float(statistic))
    assert ours.p_value == pytest.approx(expected_p)


def test_invalid_tables_rejected() -> None:
    with pytest.raises(ValidationError, match="2 by 2"):
        FisherExactTest().run([[1, 2, 3], [4, 5, 6]])
    with pytest.raises(ValidationError, match="three"):
        CochranQTest().validate([[1, 0], [0, 1]])
    with pytest.raises(ValidationError, match="totals"):
        ChiSquareGoodnessOfFitTest().run(([10, 10], [5, 5]))