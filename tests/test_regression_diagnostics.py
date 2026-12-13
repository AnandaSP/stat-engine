"""Regression diagnostics: numeric checks and optional statsmodels comparison."""

from __future__ import annotations

import math

import numpy as np
import pytest

from stat_engine.core import ValidationError
from stat_engine.diagnostics import (
    BreuschPaganTest,
    CooksDistance,
    Dfbetas,
    DurbinWatsonTest,
    InfluenceAnalysis,
    Leverage,
    LjungBoxTest,
    ResidualAnalysis,
    Vif,
    WhiteTest,
    compute_cooks_distance,
    compute_leverage_values,
    durbin_watson_statistic,
    ljung_box_statistic,
    ols_diagnostic_context,
)
from stat_engine.regression.linear._ols import fit_ols


def _fixture_fit() -> object:
    y = [2.1, 3.9, 6.2, 8.0, 9.8, 11.5]
    x1 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    x2 = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    return fit_ols(y, [x1, x2], include_intercept=True)


def test_leverage_hand_computation() -> None:
    fit = _fixture_fit()
    context = ols_diagnostic_context(fit)
    hat = compute_leverage_values(context)
    design = np.asarray(fit.design_matrix)
    gram = design.T @ design
    expected = np.diag(design @ np.linalg.inv(gram) @ design.T)
    assert hat == pytest.approx(expected)


def test_cooks_distance_reference_values() -> None:
    fit = _fixture_fit()
    context = ols_diagnostic_context(fit)
    expected = [0.37856, 0.18144, 0.2, 0.288, 0.10976, 0.504]
    assert compute_cooks_distance(context) == pytest.approx(expected, rel=1e-4)


def test_durbin_watson_hand_formula() -> None:
    residuals = np.array([0.5, -0.2, 0.1, -0.3])
    diffs = np.diff(residuals)
    expected = float(np.dot(diffs, diffs) / np.dot(residuals, residuals))
    assert durbin_watson_statistic(residuals) == pytest.approx(expected)


def test_ljung_box_matches_statsmodels_on_fixture() -> None:
    fit = _fixture_fit()
    residuals = np.asarray(fit.residuals)
    statistic, p_value = ljung_box_statistic(residuals, lags=3)
    assert statistic == pytest.approx(7.758383, rel=1e-5)
    assert p_value == pytest.approx(0.051278, rel=1e-4)


def test_vif_independent_of_primary_refit() -> None:
    y = [2.1, 3.9, 6.2, 8.0, 9.8, 11.5]
    x1 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    x2 = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    fit = fit_ols(y, [x1, x2], include_intercept=True)
    coefficients_before = fit.coefficients
    result = Vif().run(fit)
    assert fit.coefficients == coefficients_before
    vifs = result.metadata["evidence"]["variance_inflation_factors"]
    assert vifs[1] == pytest.approx(1.09375, rel=1e-4)
    assert vifs[2] == pytest.approx(1.09375, rel=1e-4)


def test_breusch_pagan_and_white_optional_statsmodels() -> None:
    try:
        import statsmodels.api as sm  # noqa: PLC0415
    except ImportError:
        pytest.skip("statsmodels unavailable")
    fit = _fixture_fit()
    y = [2.1, 3.9, 6.2, 8.0, 9.8, 11.5]
    x1 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    x2 = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    design = sm.add_constant(list(zip(x1, x2, strict=True)))
    full = sm.OLS(y, design).fit()
    bp = BreuschPaganTest().run(fit)
    white = WhiteTest().run(fit)
    ref_bp = sm.stats.diagnostic.het_breuschpagan(full.resid, design)
    ref_white = sm.stats.diagnostic.het_white(full.resid, design)
    assert bp.metadata["evidence"]["statistic"] == pytest.approx(
        float(ref_bp[0]), rel=1e-6
    )
    assert white.metadata["evidence"]["statistic"] == pytest.approx(
        float(ref_white[0]), rel=1e-6
    )
    assert white.metadata["evidence"]["p_value"] == pytest.approx(
        float(ref_white[1]), rel=1e-4
    )


def test_diagnostics_structured_results_and_limitations() -> None:
    fit = _fixture_fit()
    result = InfluenceAnalysis().run(fit)
    meta = result.metadata
    assert meta["modifies_dataset"] is False
    assert meta["identifies_issue"] is False
    assert "limitations" in meta
    assert "evidence" in meta
    assert result.warnings  # fixture has elevated cooks


def test_residual_analysis_studentized_scale() -> None:
    fit = _fixture_fit()
    context = ols_diagnostic_context(fit)
    result = ResidualAnalysis().run(fit)
    studentized = result.metadata["evidence"]["studentized_residuals"]
    mse = context.mean_squared_error
    raw = context.residuals
    hat = context.hat_diagonal
    expected0 = raw[0] / math.sqrt(mse * (1.0 - hat[0]))
    assert studentized[0] == pytest.approx(expected0)


def test_algorithms_reject_non_fit() -> None:
    with pytest.raises(ValidationError):
        Leverage().run((1, 2, 3))


def test_durbin_watson_and_ljung_algorithms() -> None:
    fit = _fixture_fit()
    dw = DurbinWatsonTest().run(fit)
    lb = LjungBoxTest(lags=3).run(fit)
    assert dw.metadata["evidence"]["statistic"] == pytest.approx(1.265333, rel=1e-5)
    assert lb.metadata["evidence"]["statistic"] == pytest.approx(7.758383, rel=1e-5)


def test_dfbetas_one_step_formula() -> None:
    fit = _fixture_fit()
    context = ols_diagnostic_context(fit)
    from stat_engine.diagnostics._influence import dfbetas

    values = dfbetas(context)
    design = context.design
    precision = context.precision
    for index, residual in enumerate(context.residuals):
        expected = (
            residual
            / (1.0 - context.hat_diagonal[index])
            * (design[index] @ precision)
            / (
                context.coefficient_standard_errors
                * math.sqrt(1.0 - context.hat_diagonal[index])
            )
        )
        assert values[index] == pytest.approx(expected, rel=1e-9)


def test_cooks_distance_algorithm_matches_kernel() -> None:
    fit = _fixture_fit()
    context = ols_diagnostic_context(fit)
    algo = CooksDistance().run(fit).metadata["evidence"]["cooks_distance"]
    assert algo == pytest.approx(compute_cooks_distance(context).tolist(), rel=1e-12)


def test_dfbetas_algorithm_wraps_kernel() -> None:
    fit = _fixture_fit()
    from stat_engine.diagnostics._influence import dfbetas

    context = ols_diagnostic_context(fit)
    wrapped = Dfbetas().run(fit).metadata["evidence"]["dfbetas"]
    kernel = dfbetas(context)
    assert wrapped[0] == pytest.approx(kernel[0].tolist(), rel=1e-12)


def test_diagnostic_tests_return_statistical_test_result() -> None:
    from stat_engine.core import StatisticalTestResult  # noqa: PLC0415

    fit = _fixture_fit()
    bp = BreuschPaganTest().run(fit)
    white = WhiteTest().run(fit)
    dw = DurbinWatsonTest().run(fit)
    lb = LjungBoxTest(lags=3).run(fit)

    for res in (bp, white, dw, lb):
        assert isinstance(res, StatisticalTestResult)
        assert res.metadata["identifies_issue"] is False
        assert res.statistic == pytest.approx(res.metadata["evidence"]["statistic"])

    for res in (bp, white, lb):
        assert res.p_value == pytest.approx(res.metadata["evidence"]["p_value"])
        assert len(res.degrees_of_freedom) == 1

    assert dw.p_value is None