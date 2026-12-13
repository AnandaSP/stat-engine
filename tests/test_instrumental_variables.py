"""Instrumental variables: 2SLS and diagnostics on synthetic data."""

from __future__ import annotations

import random

import pytest

from stat_engine.causal import CausalEvidenceKind
from stat_engine.causal.instrumental_variables import (
    InstrumentalVariableData,
    IvDiagnostics,
    TwoStageLeastSquares,
)
from stat_engine.causal.instrumental_variables._iv import wald_iv_binary


def _synthetic_iv(
    *,
    n: int,
    beta: float,
    pi: float,
    seed: int,
) -> InstrumentalVariableData:
    rng = random.Random(seed)
    z = [1 if rng.random() < 0.5 else 0 for _ in range(n)]
    w = [rng.gauss(0.0, 1.0) for _ in range(n)]
    endogenous: list[float] = []
    outcome: list[float] = []
    for zi, wi in zip(z, w, strict=True):
        u = rng.gauss(0.0, 0.5)
        d = 0.3 + pi * zi + 0.4 * wi + u
        eps = rng.gauss(0.0, 0.5)
        y = 1.0 + beta * d + 0.2 * wi + eps + 0.9 * u
        endogenous.append(d)
        outcome.append(y)
    return InstrumentalVariableData(
        outcome=tuple(outcome),
        endogenous=tuple(endogenous),
        instruments=(tuple(float(value) for value in z),),
        controls=(tuple(w),),
    )


def _iv_coef(result: object) -> float:
    evidence = result.metadata["evidence"]
    return float(evidence[CausalEvidenceKind.CAUSAL_ESTIMAND.value]["value"])


def test_twosls_recovers_structural_coefficient() -> None:
    true_beta = 2.0
    data = _synthetic_iv(n=400, beta=true_beta, pi=1.5, seed=3)
    result = TwoStageLeastSquares().run(data)
    assert _iv_coef(result) == pytest.approx(true_beta, abs=0.2)
    assert result.metadata["identifies_causal_effect"] is False
    assert "exclusion" in result.interpretation.lower()


def test_diagnostics_relevance_when_instruments_strong() -> None:
    data = _synthetic_iv(n=300, beta=2.0, pi=1.8, seed=5)
    diag = IvDiagnostics(run_two_stage=True).run(data)
    rel = diag.metadata["evidence"]["relevance"]
    assert rel["relevance_supported"] is True
    assert float(rel["first_stage_f_statistic"]) >= 10.0
    exclusion = diag.metadata["evidence"]["exclusion_restriction"]
    assert exclusion["validated_by_this_module"] is False


def test_weak_instrument_warning() -> None:
    data = _synthetic_iv(n=300, beta=2.0, pi=0.02, seed=9)
    diag = IvDiagnostics(run_two_stage=False).run(data)
    strength = diag.metadata["evidence"]["instrument_strength"]
    assert strength["classification"] == "weak"
    assert any("weak" in warning.lower() for warning in diag.warnings)


def test_ols_differs_from_iv_under_endogeneity() -> None:
    data = _synthetic_iv(n=350, beta=2.0, pi=1.2, seed=7)
    result = TwoStageLeastSquares().run(data)
    ols = result.metadata["evidence"][CausalEvidenceKind.OBSERVED_ASSOCIATION.value][
        "value"
    ]
    iv = _iv_coef(result)
    assert ols is not None
    assert float(ols) != pytest.approx(iv, abs=0.05)


def test_wald_binary_matches_twosls_approx() -> None:
    rng = random.Random(1)
    n = 600
    z: list[int] = []
    d: list[int] = []
    y: list[float] = []
    for _ in range(n):
        instrument = 1 if rng.random() < 0.4 else 0
        complier = instrument == 1
        treated = 1 if complier or (not instrument and rng.random() < 0.05) else 0
        effect = 3.0 if treated else 0.0
        outcome = 1.0 + effect + rng.gauss(0.0, 0.2)
        z.append(instrument)
        d.append(treated)
        y.append(outcome)
    wald = wald_iv_binary(y, d, z)
    assert wald is not None
    assert wald == pytest.approx(3.0, abs=0.5)
    data = InstrumentalVariableData(
        outcome=tuple(y),
        endogenous=tuple(float(v) for v in d),
        instruments=(tuple(float(v) for v in z),),
    )
    iv = _iv_coef(TwoStageLeastSquares().run(data))
    assert iv == pytest.approx(wald, abs=0.35)


def test_assumptions_listed_in_metadata() -> None:
    data = _synthetic_iv(n=200, beta=1.0, pi=1.0, seed=2)
    result = TwoStageLeastSquares().run(data)
    assumptions = result.metadata["evidence"][
        CausalEvidenceKind.IDENTIFYING_ASSUMPTION.value
    ]
    text = " ".join(assumptions).lower()
    assert "exclusion" in text
    assert "relevance" in text


def test_twosls_standard_error_matches_structural_residual_and_statsmodels() -> None:
    import numpy as np  # noqa: PLC0415

    from stat_engine.causal.instrumental_variables._iv import (  # noqa: PLC0415
        fit_two_stage_least_squares,
    )

    data = _synthetic_iv(n=500, beta=2.0, pi=1.5, seed=42)
    fit = fit_two_stage_least_squares(data)
    result = TwoStageLeastSquares().run(data)

    # Independent hand calculation using structural residuals y - X @ beta.
    y = np.asarray(data.outcome, dtype=float)
    d = np.asarray(data.endogenous, dtype=float)
    z = np.asarray(data.instruments[0], dtype=float)
    w = np.asarray(data.controls[0], dtype=float)
    ones = np.ones_like(y)
    x_actual = np.column_stack([ones, d, w])
    z_mat = np.column_stack([ones, z, w])
    pz = z_mat @ np.linalg.inv(z_mat.T @ z_mat) @ z_mat.T
    x_pz_x = x_actual.T @ pz @ x_actual
    beta_ref = np.linalg.solve(x_pz_x, x_actual.T @ pz @ y)
    structural_resid = y - x_actual @ beta_ref
    sigma2 = float(np.dot(structural_resid, structural_resid) / (len(y) - 3))
    se_ref = float(np.sqrt(sigma2 * np.linalg.inv(x_pz_x)[1, 1]))

    assert fit.endogenous_coefficient == pytest.approx(float(beta_ref[1]), rel=1e-12)
    assert fit.endogenous_standard_error == pytest.approx(se_ref, rel=1e-12)
    assert fit.t_statistic == pytest.approx(float(beta_ref[1]) / se_ref, rel=1e-12)
    assert result.p_value is not None
    assert result.p_value > 0.0  # StudentT.sf avoids 1 - cdf cancellation to 0.0

    try:
        from statsmodels.sandbox.regression.gmm import IV2SLS  # noqa: PLC0415
    except ImportError:
        return
    sm_fit = IV2SLS(y, x_actual, z_mat).fit()
    assert fit.endogenous_coefficient == pytest.approx(
        float(sm_fit.params[1]), rel=1e-10
    )
    assert fit.endogenous_standard_error == pytest.approx(
        float(sm_fit.bse[1]), rel=1e-10
    )