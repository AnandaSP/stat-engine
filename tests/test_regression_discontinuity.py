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