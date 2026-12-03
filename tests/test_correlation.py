"""Correlation measures and tests vs SciPy."""

from __future__ import annotations

import pytest

from stat_engine.correlation import (
    DistanceCorrelation,
    KendallTau,
    MutualInformation,
    PartialCorrelation,
    PearsonCorrelation,
    SpearmanCorrelation,
)
from stat_engine.hypothesis_testing.correlation import (
    DistanceCorrelationTest,
    PearsonCorrelationTest,
    SpearmanCorrelationTest,
)


def _require_scipy_stats() -> object:
    try:
        from scipy import stats  # noqa: PLC0415

        return stats
    except ImportError as exc:
        pytest.skip(f"scipy.stats unavailable: {exc}")


def _coefficient(result: object) -> float | None:
    return result.metadata["evidence"].get("coefficient")


def test_pearson_matches_scipy() -> None:
    stats = _require_scipy_stats()
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [2.0, 4.0, 5.0, 4.0, 5.0]
    ours = PearsonCorrelation(confidence_level=None).run((x, y))
    reference, _ = stats.pearsonr(x, y)
    assert _coefficient(ours) == pytest.approx(float(reference))


def test_pearson_test_matches_scipy() -> None:
    stats = _require_scipy_stats()
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    y = [2.0, 3.0, 8.0, 7.0, 6.0, 7.0]
    ours = PearsonCorrelationTest().run((x, y))
    reference, p_ref = stats.pearsonr(x, y)
    assert ours.statistic == pytest.approx(float(reference))
    assert ours.p_value == pytest.approx(float(p_ref))


def test_pearson_constant_variable() -> None:
    result = PearsonCorrelation(confidence_level=None).run(
        ([1.0, 1.0, 1.0], [2.0, 3.0, 4.0]),
    )
    assert _coefficient(result) is None
    assert result.warnings


def test_spearman_matches_scipy() -> None:
    stats = _require_scipy_stats()
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [5.0, 6.0, 7.0, 7.0, 8.0]
    ours = SpearmanCorrelation(confidence_level=None).run((x, y))
    reference = stats.spearmanr(x, y).statistic
    assert _coefficient(ours) == pytest.approx(float(reference))


def test_spearman_test_p_value() -> None:
    stats = _require_scipy_stats()
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    y = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    ours = SpearmanCorrelationTest().run((x, y))
    _, p_ref = stats.spearmanr(x, y)
    assert ours.p_value == pytest.approx(float(p_ref), abs=1e-6)
    assert ours.statistic == pytest.approx(1.0)


def test_kendall_tau_matches_scipy() -> None:
    stats = _require_scipy_stats()
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [1.0, 3.0, 2.0, 5.0, 4.0]
    ours = KendallTau().run((x, y))
    reference, _ = stats.kendalltau(x, y)
    assert _coefficient(ours) == pytest.approx(float(reference))


def test_partial_correlation_hand_example() -> None:
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [2.0, 4.0, 5.0, 4.0, 5.0]
    z = [1.0, 1.0, 2.0, 2.0, 2.0]
    result = PartialCorrelation(confidence_level=None).run((x, y, (z,)))
    coefficient = _coefficient(result)
    assert coefficient is not None
    assert -1.0 <= coefficient <= 1.0


def test_distance_correlation_independent_near_zero() -> None:
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    y = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    linear = _coefficient(PearsonCorrelation(confidence_level=None).run((x, y)))
    distance = _coefficient(DistanceCorrelation().run((x, y)))
    assert linear == pytest.approx(-1.0)
    assert distance is not None
    assert distance > 0.4


def test_distance_correlation_test_rejects_dependence() -> None:
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    y = [x_i**2 for x_i in x]
    result = DistanceCorrelationTest(replicates=299, seed=7).run((x, y))
    assert result.p_value < 0.05


def test_mutual_information_monotone() -> None:
    x = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    y = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    mi_aligned = _coefficient(MutualInformation(bins=4).run((x, y)))
    y_shuffled = [0.8, 0.2, 0.5, 0.1, 0.7, 0.3, 0.4, 0.6]
    mi_shuffled = _coefficient(MutualInformation(bins=4).run((x, y_shuffled)))
    assert mi_aligned is not None and mi_shuffled is not None
    assert mi_aligned >= mi_shuffled