"""Multi-group ANOVA tests vs SciPy where available."""

from __future__ import annotations

import pytest

from stat_engine.hypothesis_testing import (
    OneWayAnova,
    PostHocTests,
    RepeatedMeasuresAnova,
    TwoWayAnova,
    WelchAnova,
)


def _require_scipy_stats() -> object:
    try:
        from scipy import stats  # noqa: PLC0415

        return stats
    except ImportError as exc:
        pytest.skip(f"scipy.stats unavailable: {exc}")


def test_one_way_anova_matches_scipy() -> None:
    stats = _require_scipy_stats()
    groups = (
        [24.5, 23.5, 26.0, 25.5],
        [28.0, 29.0, 27.5, 28.5],
        [31.0, 30.0, 32.0, 30.5],
    )
    ours = OneWayAnova().run(groups)
    reference = stats.f_oneway(*groups)
    assert ours.statistic == pytest.approx(float(reference.statistic))
    assert ours.p_value == pytest.approx(float(reference.pvalue))
    assert ours.degrees_of_freedom == (
        pytest.approx(2.0),
        pytest.approx(9.0),
    )


def test_welch_anova_unequal_variances() -> None:
    groups = ([1.0, 2.0, 3.0], [10.0, 20.0, 30.0], [5.0, 6.0, 7.0])
    result = WelchAnova().run(groups)
    assert result.statistic == pytest.approx(13.329788, rel=1e-5)
    assert result.p_value == pytest.approx(0.022115, abs=1e-4)


def test_repeated_measures_anova_balanced() -> None:
    condition_a = [8.2, 9.4, 7.1, 8.9]
    condition_b = [10.5, 11.1, 9.0, 10.8]
    condition_c = [12.3, 13.2, 11.5, 12.0]
    result = RepeatedMeasuresAnova().run((condition_a, condition_b, condition_c))
    assert result.statistic is not None
    assert result.statistic > 5.0
    assert result.p_value < 0.05


def test_two_way_balanced_factor_a() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
    factor_a = ["low"] * 3 + ["low"] * 3 + ["high"] * 3 + ["high"] * 3
    factor_b = ["x"] * 3 + ["y"] * 3 + ["x"] * 3 + ["y"] * 3
    result = TwoWayAnova(primary_factor="a").run((values, factor_a, factor_b))
    assert result.p_value < 0.05
    assert result.statistic > 1.0
    interaction = TwoWayAnova(primary_factor="interaction").run(
        (values, factor_a, factor_b),
    )
    assert interaction.p_value == pytest.approx(1.0, abs=1e-9)


def test_tukey_hsd_roughly_matches_scipy() -> None:
    stats = _require_scipy_stats()
    groups = ([4.0, 5.0, 6.0, 7.0], [8.0, 9.0, 10.0, 11.0], [4.5, 5.5, 6.5, 7.5])
    ours = PostHocTests(monte_carlo_replicates=40_000).run(groups)
    reference = stats.tukey_hsd(*groups)
    ref_q = float(reference.statistic.max())
    ref_p = float(reference.pvalue.min())
    assert ours.statistic == pytest.approx(ref_q, rel=0.2)
    assert ours.p_value is None
    assert ours.diagnostics["min_pairwise_p_value"] == pytest.approx(ref_p, abs=0.06)
    assert isinstance(ours.diagnostics["pairwise"], tuple)
    assert len(ours.diagnostics["pairwise"]) == 6


def test_one_way_constant_groups() -> None:
    groups = ([5.0, 5.0, 5.0], [5.0, 5.0, 5.0])
    result = OneWayAnova().run(groups)
    assert result.statistic is None
    assert result.p_value == pytest.approx(1.0)