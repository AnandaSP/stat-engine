"""Regression discontinuity on synthetic forcing-variable designs."""

from __future__ import annotations

import random

import pytest

from stat_engine.causal import CausalEvidenceKind
from stat_engine.causal.regression_discontinuity import (
    PlaceboCutoffRdd,
    PlaceboCutoffRequest,
    RegressionDiscontinuity,
    RegressionDiscontinuityData,
    RegressionDiscontinuityDiagnostics,
)
from stat_engine.core.errors import ValidationError


def _synthetic_sharp_rdd(
    *,
    n: int,
    tau: float,
    cutoff: float,
    seed: int,
    bandwidth: float = 2.0,
) -> RegressionDiscontinuityData:
    rng = random.Random(seed)
    running: list[float] = []
    outcome: list[float] = []
    for _ in range(n):
        x = cutoff + rng.uniform(-3.0, 3.0)
        treat = 1 if x >= cutoff else 0
        smooth = 0.5 * x + rng.gauss(0.0, 0.2)
        jump = tau if treat else 0.0
        y = 2.0 + smooth + jump
        running.append(x)
        outcome.append(y)
    return RegressionDiscontinuityData(
        running=tuple(running),
        outcome=tuple(outcome),
    )


def _local_effect(result: object) -> float:
    evidence = result.metadata["evidence"]
    return float(evidence[CausalEvidenceKind.CAUSAL_ESTIMAND.value]["value"])


def test_rdd_recovers_true_jump() -> None:
    tau = 2.5
    cutoff = 0.0
    data = _synthetic_sharp_rdd(n=600, tau=tau, cutoff=cutoff, seed=4)
    result = RegressionDiscontinuity(cutoff=cutoff, bandwidth=1.5).run(data)
    assert _local_effect(result) == pytest.approx(tau, abs=0.35)
    assert result.metadata["identifies_causal_effect"] is False
    assert "continuity" in result.interpretation.lower()


def test_diagnostics_report_discontinuity() -> None:
    data = _synthetic_sharp_rdd(n=500, tau=1.5, cutoff=0.0, seed=2)
    diag = RegressionDiscontinuityDiagnostics(
        cutoff=0.0,
        bandwidth=1.5,
    ).run(data)
    disc = diag.metadata["evidence"]["discontinuity"]
    assert disc["local_linear_effect"] is not None
    assert abs(float(disc["local_linear_effect"]) - 1.5) < 0.4
    assumptions = " ".join(
        diag.metadata["evidence"][CausalEvidenceKind.IDENTIFYING_ASSUMPTION.value]
    ).lower()
    assert "manipulation" in assumptions


def test_placebo_cutoff_near_zero_effect() -> None:
    cutoff = 0.0
    data = _synthetic_sharp_rdd(n=700, tau=3.0, cutoff=cutoff, seed=11)
    placebo = PlaceboCutoffRdd().run(
        PlaceboCutoffRequest(
            data=data,
            cutoff=cutoff,
            placebo_cutoff=-1.5,
            bandwidth=1.2,
        ),
    )
    placebo_block = placebo.metadata["evidence"]["placebo_falsification"]
    effect = float(placebo_block["local_effect"])
    assert effect == pytest.approx(0.0, abs=0.5)
    assert float(placebo.metadata["true_cutoff_effect"]) == pytest.approx(3.0, abs=0.5)


def test_no_jump_when_outcome_continuous_under_synthetic_null() -> None:
    rng = random.Random(8)
    cutoff = 0.0
    running: list[float] = []
    outcome: list[float] = []
    for _ in range(500):
        x = rng.uniform(-2.5, 2.5)
        y = 1.0 + 0.7 * x + rng.gauss(0.0, 0.15)
        running.append(x)
        outcome.append(y)
    data = RegressionDiscontinuityData(
        running=tuple(running),
        outcome=tuple(outcome),
    )
    result = RegressionDiscontinuity(cutoff=cutoff, bandwidth=1.0).run(data)
    assert abs(_local_effect(result)) < 0.35


def test_sharp_assignment_validation() -> None:
    data = RegressionDiscontinuityData(
        running=(0.0, 1.0, 2.0, 3.0),
        outcome=(1.0, 2.0, 3.0, 4.0),
        treatment=(0, 0, 1, 0),
    )
    with pytest.raises(ValidationError):
        RegressionDiscontinuity(cutoff=1.5).validate(data)


def test_rdd_hc1_robust_se_matches_statsmodels_and_documents_estimator() -> None:
    try:
        import numpy as np  # noqa: PLC0415
        import statsmodels.api as sm  # noqa: PLC0415
    except ImportError:
        pytest.skip("statsmodels unavailable")

    rng = random.Random(29)
    running: list[float] = []
    outcome: list[float] = []
    for _ in range(300):
        x = rng.uniform(-2.0, 2.0)
        treat = 1 if x >= 0.0 else 0
        # Deliberately heteroskedastic noise across the cutoff.
        sigma = 0.8 if treat else 0.15
        y = 1.0 + 0.5 * x + 1.2 * treat + rng.gauss(0.0, sigma)
        running.append(x)
        outcome.append(y)
    data = RegressionDiscontinuityData(running=tuple(running), outcome=tuple(outcome))
    bandwidth = 1.0
    result = RegressionDiscontinuity(cutoff=0.0, bandwidth=bandwidth).run(data)
    estimator = result.metadata["evidence"]["estimator"]
    assert estimator["kernel"] == "rectangular_uniform"
    assert estimator["standard_error_type"] == "hc1_heteroskedasticity_robust"
    assert "bandwidth_rule" in estimator

    local_idx = [i for i, x in enumerate(running) if abs(x) <= bandwidth + 1e-12]
    xs = np.array([running[i] for i in local_idx], dtype=float)
    ys = np.array([outcome[i] for i in local_idx], dtype=float)
    ts = np.array([1.0 if x >= 0.0 else 0.0 for x in xs], dtype=float)
    design = np.column_stack([np.ones_like(xs), xs, ts, ts * xs])
    sm_fit = sm.OLS(ys, design).fit(cov_type="HC1", use_t=True)

    assert _local_effect(result) == pytest.approx(float(sm_fit.params[2]), rel=1e-10)
    assert result.statistic == pytest.approx(float(sm_fit.tvalues[2]), rel=1e-10)
    assert result.p_value == pytest.approx(float(sm_fit.pvalues[2]), rel=1e-10)
    ci = result.confidence_interval
    assert ci is not None
    ci_ref = sm_fit.conf_int()[2]
    assert ci.lower == pytest.approx(float(ci_ref[0]), rel=1e-8)
    assert ci.upper == pytest.approx(float(ci_ref[1]), rel=1e-8)