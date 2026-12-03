"""GLM regression vs statsmodels."""

from __future__ import annotations

import pytest

from stat_engine.core import ValidationError
from stat_engine.regression import (
    LogisticRegression,
    NegativeBinomialRegression,
    PoissonRegression,
)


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


def test_logistic_matches_statsmodels() -> None:
    sm = _require_statsmodels()
    rng = pytest.importorskip("numpy").random.default_rng(0)
    n = 200
    x1 = rng.uniform(0, 2, n).tolist()
    x2 = rng.uniform(-1, 1, n).tolist()
    eta = [0.5 + 0.8 * a - 0.3 * b for a, b in zip(x1, x2, strict=True)]
    import math

    y = [
        1 if rng.random() < 1 / (1 + math.exp(-value)) else 0 for value in eta
    ]
    ours = LogisticRegression().run((y, (x1, x2)))
    design = sm.add_constant(list(zip(x1, x2, strict=True)))
    reference = sm.GLM(y, design, family=sm.families.Binomial()).fit()
    fit = _fitting(ours)
    inf = _inference(ours)
    assert fit["coefficients"] == pytest.approx(list(reference.params), rel=1e-6)
    assert inf["standard_errors"] == pytest.approx(list(reference.bse), rel=1e-5)
    assert inf["p_values"] == pytest.approx(list(reference.pvalues), rel=1e-5)


def test_poisson_matches_statsmodels() -> None:
    sm = _require_statsmodels()
    rng = pytest.importorskip("numpy").random.default_rng(1)
    n = 200
    x1 = rng.uniform(0, 2, n).tolist()
    x2 = rng.uniform(-1, 1, n).tolist()
    import math

    rates = [math.exp(0.3 + 0.5 * a + 0.2 * b) for a, b in zip(x1, x2, strict=True)]
    y = [int(rng.poisson(rate)) for rate in rates]
    ours = PoissonRegression().run((y, (x1, x2)))
    design = sm.add_constant(list(zip(x1, x2, strict=True)))
    reference = sm.GLM(y, design, family=sm.families.Poisson()).fit()
    fit = _fitting(ours)
    inf = _inference(ours)
    assert fit["coefficients"] == pytest.approx(list(reference.params), rel=1e-6)
    assert inf["standard_errors"] == pytest.approx(list(reference.bse), rel=1e-5)
    assert fit["deviance"] == pytest.approx(float(reference.deviance), rel=1e-5)


def test_negative_binomial_fixed_alpha_matches_statsmodels() -> None:
    sm = _require_statsmodels()
    rng = pytest.importorskip("numpy").random.default_rng(2)
    n = 200
    x1 = rng.uniform(0, 2, n).tolist()
    x2 = rng.uniform(-1, 1, n).tolist()
    import math

    alpha = 0.5
    means = [math.exp(0.2 + 0.4 * a + 0.1 * b) for a, b in zip(x1, x2, strict=True)]
    y = [
        int(
            rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mean))
        )
        for mean in means
    ]
    ours = NegativeBinomialRegression(dispersion_alpha=alpha).run((y, (x1, x2)))
    design = sm.add_constant(list(zip(x1, x2, strict=True)))
    reference = sm.GLM(
        y,
        design,
        family=sm.families.NegativeBinomial(alpha=alpha),
    ).fit()
    fit = _fitting(ours)
    inf = _inference(ours)
    assert fit["coefficients"] == pytest.approx(list(reference.params), rel=1e-5)
    assert inf["standard_errors"] == pytest.approx(list(reference.bse), rel=1e-4)


def test_glm_fitting_inference_diagnostics_split() -> None:
    y = [0, 0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1]
    x = [0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 1.0, 3.0, 0.0, 2.0, 1.0, 2.0]
    result = LogisticRegression().run((y, (x,)))
    evidence = result.metadata["evidence"]
    assert "fitting" in evidence
    assert "inference" in evidence
    assert "diagnostics" in evidence
    assert len(evidence["inference"]["confidence_intervals"]) == len(
        evidence["fitting"]["coefficients"]
    )
    assert evidence["diagnostics"]["iterations"] >= 1


def test_logistic_rejects_non_binary_response() -> None:
    with pytest.raises(ValidationError):
        LogisticRegression().run(([0, 2, 1], ([1.0, 2.0, 3.0],)))