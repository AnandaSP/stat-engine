"""Effect size algorithms vs hand calculations and SciPy where available."""

from __future__ import annotations

import math

import pytest

from stat_engine.effect_size import (
    CohensD,
    EtaSquared,
    GlassDelta,
    HedgesG,
    OddsRatio,
    OmegaSquared,
    RankBiserial,
    RiskRatio,
)
from stat_engine.hypothesis_testing.categorical._fisher import fisher_odds_ratio


def _effect_value(result: object) -> float | None:
    evidence = result.metadata["evidence"]
    effect = evidence.get("effect_size")
    if effect is None:
        return None
    return float(effect["value"])


def test_cohens_d_hand_example() -> None:
    first = [2.0, 4.0, 6.0, 8.0]
    second = [1.0, 3.0, 5.0, 7.0]
    expected = 1.0 / math.sqrt(20.0 / 3.0)
    result = CohensD(confidence_level=None).run((first, second))
    assert _effect_value(result) == pytest.approx(expected)
    assert result.metadata["evidence"].get("confidence_interval") is None


def test_hedges_g_matches_bias_correction() -> None:
    first = [2.0, 4.0, 6.0, 8.0]
    second = [1.0, 3.0, 5.0, 7.0]
    d = CohensD(confidence_level=None).run((first, second))
    d_value = _effect_value(d)
    correction = 1.0 - 3.0 / (4.0 * 6.0 - 1.0)
    result = HedgesG(confidence_level=None).run((first, second))
    assert _effect_value(result) == pytest.approx(d_value * correction)


def test_glass_delta_uses_control_sd() -> None:
    first = [2.0, 4.0, 6.0, 8.0]
    second = [1.0, 3.0, 5.0, 7.0]
    result = GlassDelta(control=1, confidence_level=None).run((first, second))
    expected = 1.0 / math.sqrt(20.0 / 3.0)
    assert _effect_value(result) == pytest.approx(expected)


def test_cohens_d_zero_variance_same_means() -> None:
    groups = ([5.0, 5.0, 5.0], [5.0, 5.0, 5.0])
    result = CohensD().run(groups)
    assert _effect_value(result) == pytest.approx(0.0)


def test_cohens_d_zero_variance_different_means() -> None:
    groups = ([1.0, 1.0], [2.0, 2.0])
    result = CohensD(confidence_level=None).run(groups)
    assert _effect_value(result) is None
    assert result.warnings


def test_eta_and_omega_squared() -> None:
    groups = ([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [10.0, 11.0, 12.0])
    eta = _effect_value(EtaSquared().run(groups))
    omega = _effect_value(OmegaSquared().run(groups))
    assert eta == pytest.approx(0.9545454545454546, rel=1e-4)
    assert omega is not None
    assert omega < eta


def test_odds_ratio_matches_fisher_helper() -> None:
    table = [[8.0, 2.0], [1.0, 5.0]]
    result = OddsRatio(confidence_level=None).run(table)
    assert _effect_value(result) == pytest.approx(fisher_odds_ratio(table))
    with_ci = OddsRatio().run(table)
    ci = with_ci.metadata["evidence"]["confidence_interval"]
    assert ci["lower"] < _effect_value(with_ci) < ci["upper"]


def test_risk_ratio_point_estimate() -> None:
    table = [[80.0, 20.0], [10.0, 90.0]]
    result = RiskRatio(confidence_level=None).run(table)
    expected = (80.0 / 100.0) / (10.0 / 100.0)
    assert _effect_value(result) == pytest.approx(expected)


def test_rank_biserial_perfect_separation() -> None:
    first = [3.0, 4.0, 5.0]
    second = [1.0, 2.0]
    result = RankBiserial(confidence_level=None).run((first, second))
    assert _effect_value(result) == pytest.approx(1.0)


def test_odds_ratio_zero_cell_warning() -> None:
    table = [[5.0, 0.0], [0.0, 5.0]]
    result = OddsRatio().run(table)
    assert result.warnings