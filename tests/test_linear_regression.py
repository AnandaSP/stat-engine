"""OLS linear regression vs statsmodels."""

from __future__ import annotations

import pytest

from stat_engine.core import ValidationError
from stat_engine.regression import MultipleLinearRegression, SimpleLinearRegression
from stat_engine.regression.linear import fit_ols, ols_diagnostics, ols_inference


def _require_statsmodels() -> object:
    try:
        import statsmodels.api as sm  # noqa: PLC0415

        return sm
    except ImportError as exc:
        pytest.skip(f"statsmodels unavailable: {exc}")


def _fitting(result: object) -> dict[str, object]:
    return result.metadata["evidence"]["fitting"]


def _inference(result: object) -> dict[str, object]:
    return result.metadata["evidence"]["inference"]


def test_simple_ols_matches_statsmodels() -> None:
    sm = _require_statsmodels()
    y = [2.1, 3.9, 6.2, 8.0, 9.8]
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    ours = SimpleLinearRegression().run((y, x))
    reference = sm.OLS(y, sm.add_constant(x)).fit()
    fit = _fitting(ours)
    inf = _inference(ours)
    assert fit["coefficients"] == pytest.approx(list(reference.params), rel=1e-10)
    assert fit["r_squared"] == pytest.approx(float(reference.rsquared))
    assert fit["adjusted_r_squared"] == pytest.approx(float(reference.rsquared_adj))
    assert fit["sse"] == pytest.approx(float(reference.ssr))
    assert inf["standard_errors"] == pytest.approx(list(reference.bse), rel=1e-8)
    assert inf["t_statistics"] == pytest.approx(list(reference.tvalues), rel=1e-8)
    assert inf["p_values"] == pytest.approx(list(reference.pvalues), rel=1e-8)
    lowers = [item["lower"] for item in inf["confidence_intervals"]]
    uppers = [item["upper"] for item in inf["confidence_intervals"]]
    conf = reference.conf_int(alpha=0.05)
    if hasattr(conf, "iloc"):
        reference_lowers = conf.iloc[:, 0].tolist()
        reference_uppers = conf.iloc[:, 1].tolist()
    else:
        reference_lowers = conf[:, 0].tolist()
        reference_uppers = conf[:, 1].tolist()
    assert lowers == pytest.approx(reference_lowers, rel=1e-8)
    assert uppers == pytest.approx(reference_uppers, rel=1e-8)


def test_multiple_ols_matches_statsmodels() -> None:
    sm = _require_statsmodels()
    y = [12.0, 14.0, 17.0, 19.0, 23.0, 26.0]
    x1 = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]
    x2 = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    ours = MultipleLinearRegression().run((y, (x1, x2)))
    design = sm.add_constant(list(zip(x1, x2, strict=True)))
    reference = sm.OLS(y, design).fit()
    fit = _fitting(ours)
    inf = _inference(ours)
    assert fit["coefficients"] == pytest.approx(list(reference.params), rel=1e-9)
    assert fit["residuals"] == pytest.approx(list(reference.resid), rel=1e-9)
    assert inf["mean_squared_error"] == pytest.approx(float(reference.mse_resid))
    assert inf["p_values"] == pytest.approx(list(reference.pvalues), rel=1e-7)


def test_fitting_inference_diagnostics_split() -> None:
    y = [1.0, 2.0, 3.0, 5.0, 8.0]
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    fit = fit_ols(y, [x], include_intercept=True)
    inference = ols_inference(fit)
    diagnostics = ols_diagnostics(fit)
    assert diagnostics["ssr_plus_sse_equals_sst"]
    assert len(inference["confidence_intervals"]) == fit.n_parameters
    assert diagnostics["max_leverage"] <= 1.0


def test_rank_deficient_design_rejected() -> None:
    y = [1.0, 2.0, 3.0, 4.0]
    x1 = [1.0, 1.0, 2.0, 2.0]
    x2 = [2.0, 2.0, 4.0, 4.0]
    with pytest.raises(ValidationError):
        MultipleLinearRegression().run((y, (x1, x2)))