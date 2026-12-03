"""Propensity-based adjustment on synthetic data with known ATE."""

from __future__ import annotations

import math
import random

import pytest

from stat_engine.causal import CausalEvidenceKind
from stat_engine.causal.propensity import (
    CausalEstimandTarget,
    DoublyRobustEstimator,
    InverseProbabilityWeighting,
    PropensityCausalData,
    PropensityMatching,
    PropensityScore,
    PropensityStratification,
)


def _expit(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _synthetic_confounded_sample(
    *,
    n: int = 500,
    tau: float = 2.0,
    seed: int = 42,
) -> tuple[PropensityCausalData, float]:
    rng = random.Random(seed)
    x1 = [rng.gauss(0.0, 1.0) for _ in range(n)]
    x2 = [rng.gauss(0.0, 1.0) for _ in range(n)]
    treatment: list[int] = []
    outcome: list[float] = []
    for a, b in zip(x1, x2, strict=True):
        propensity = _expit(-0.2 + 0.9 * a + 0.4 * b)
        treated = 1 if rng.random() < propensity else 0
        noise = rng.gauss(0.0, 0.25)
        y = 1.0 + 0.6 * a - 0.3 * b + tau * treated + noise
        treatment.append(treated)
        outcome.append(y)
    data = PropensityCausalData(
        treatment=tuple(treatment),
        outcome=tuple(outcome),
        covariates=(tuple(x1), tuple(x2)),
    )
    return data, tau


def _estimand(result: object) -> float | None:
    evidence = result.metadata["evidence"]
    block = evidence[CausalEvidenceKind.CAUSAL_ESTIMAND.value]
    value = block.get("value")
    return None if value is None else float(value)


def _assumptions_contain_unmeasured(result: object) -> bool:
    evidence = result.metadata["evidence"]
    assumptions = evidence[CausalEvidenceKind.IDENTIFYING_ASSUMPTION.value]
    return any("Unmeasured" in text or "unmeasured" in text for text in assumptions)


def test_propensity_score_overlap_and_fields() -> None:
    data, _tau = _synthetic_confounded_sample()
    result = PropensityScore().run(data)
    evidence = result.metadata["evidence"]
    assert len(evidence["propensity_scores"]) == len(data.treatment)
    overlap = evidence["overlap_diagnostics"]
    assert "min_score_treated" in overlap
    assert evidence[CausalEvidenceKind.ESTIMATOR.value]["implemented"] is True
    assert _assumptions_contain_unmeasured(result)


@pytest.mark.parametrize(
    "estimator",
    [
        DoublyRobustEstimator(),
        InverseProbabilityWeighting(),
        PropensityStratification(n_strata=4),
    ],
)
def test_ate_estimators_near_truth(estimator: object) -> None:
    data, true_ate = _synthetic_confounded_sample(n=800, seed=7)
    result = estimator.run(data)  # type: ignore[attr-defined]
    estimate = _estimand(result)
    assert estimate is not None
    assert estimate == pytest.approx(true_ate, rel=0.25, abs=0.35)
    assoc_key = CausalEvidenceKind.OBSERVED_ASSOCIATION.value
    association = result.metadata["evidence"][assoc_key]
    assert association["value"] is not None
    assert abs(float(association["value"]) - true_ate) > 0.2


def test_ipw_att_and_matching() -> None:
    data, true_ate = _synthetic_confounded_sample(n=600, seed=11)
    ipw_att = InverseProbabilityWeighting(target=CausalEstimandTarget.ATT).run(data)
    att = _estimand(ipw_att)
    assert att is not None
    assert att == pytest.approx(true_ate, rel=0.3, abs=0.5)
    matched = PropensityMatching(use_default_caliper=False).run(data)
    att_match = _estimand(matched)
    assert att_match is not None
    assert att_match == pytest.approx(true_ate, rel=0.35, abs=0.6)
    diag = matched.metadata["evidence"]["estimator_diagnostics"]
    assert diag["n_matched"] > 0


def test_observed_association_differs_from_adjusted_ipw() -> None:
    data, true_ate = _synthetic_confounded_sample()
    crude = data.outcome
    treated = [y for t, y in zip(data.treatment, crude, strict=True) if t == 1]
    control = [y for t, y in zip(data.treatment, crude, strict=True) if t == 0]
    naive = sum(treated) / len(treated) - sum(control) / len(control)
    ipw = InverseProbabilityWeighting().run(data)
    adjusted = _estimand(ipw)
    assert adjusted is not None
    assert naive != pytest.approx(true_ate, abs=0.15)
    assert adjusted == pytest.approx(true_ate, rel=0.25, abs=0.35)


def test_doubly_robust_reports_outcome_diagnostics() -> None:
    data, _ = _synthetic_confounded_sample()
    result = DoublyRobustEstimator().run(data)
    diagnostics = result.metadata["evidence"]["estimator_diagnostics"]
    assert "outcome_model_treated_r_squared" in diagnostics
    assert diagnostics["outcome_model_treated_r_squared"] >= 0.0