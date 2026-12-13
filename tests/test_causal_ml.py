"""Causal ML on synthetic data with known heterogeneous treatment effects."""

from __future__ import annotations

import math
import random

import pytest

from stat_engine.causal import CausalEvidenceKind
from stat_engine.causal.propensity import PropensityCausalData
from stat_engine.causal_ml import (
    CausalForest,
    CausalMlMethod,
    DRLearner,
    SLearner,
    TLearner,
    TreatmentEffectEstimator,
    UpliftModel,
    XLearner,
)


def _expit(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _heterogeneous_sample(
    *,
    n: int = 800,
    seed: int = 7,
) -> tuple[PropensityCausalData, float, tuple[float, ...]]:
    """tau(x) = 1.0 + 0.8 * x1; ATE is mean tau."""
    rng = random.Random(seed)
    x1 = [rng.gauss(0.0, 1.0) for _ in range(n)]
    x2 = [rng.gauss(0.0, 1.0) for _ in range(n)]
    treatment: list[int] = []
    outcome: list[float] = []
    true_tau: list[float] = []
    for a, b in zip(x1, x2, strict=True):
        tau = 1.0 + 0.8 * a
        true_tau.append(tau)
        propensity = _expit(-0.1 + 0.7 * a + 0.3 * b)
        treated = 1 if rng.random() < propensity else 0
        noise = rng.gauss(0.0, 0.2)
        y = 0.5 + 0.4 * a - 0.2 * b + tau * treated + noise
        treatment.append(treated)
        outcome.append(y)
    data = PropensityCausalData(
        treatment=tuple(treatment),
        outcome=tuple(outcome),
        covariates=(tuple(x1), tuple(x2)),
    )
    ate = sum(true_tau) / len(true_tau)
    return data, ate, tuple(true_tau)


def _ate(result: object) -> float:
    evidence = result.metadata["evidence"]
    block = evidence[CausalEvidenceKind.CAUSAL_ESTIMAND.value]
    return float(block["ate"])


def _has_stages(result: object) -> bool:
    stages = result.metadata["evidence"]["estimation_stages"]
    required = (
        "base_ml_model",
        "treatment_assignment",
        "outcome_estimation",
        "treatment_effect_estimation",
    )
    return all(key in stages for key in required)


def _does_not_claim_identification(result: object) -> bool:
    return result.metadata.get("identifies_causal_effect") is False


@pytest.mark.parametrize(
    "estimator",
    [
        SLearner(),
        TLearner(),
        XLearner(),
        DRLearner(),
        UpliftModel(),
        CausalForest(n_trees=30, seed=1),
    ],
)
def test_causal_ml_ate_near_truth(estimator: object) -> None:
    data, true_ate, _ = _heterogeneous_sample()
    result = estimator.run(data)
    estimate = _ate(result)
    assert abs(estimate - true_ate) < 0.35
    assert _has_stages(result)
    assert _does_not_claim_identification(result)
    overlap = result.metadata["evidence"]["overlap_diagnostics"]
    assert "common_support_overlaps" in overlap
    cate = result.metadata["evidence"]["cate"]["individual_predictions"]
    assert len(cate) == len(data.treatment)


def test_treatment_effect_estimator_facade() -> None:
    data, true_ate, _ = _heterogeneous_sample()
    result = TreatmentEffectEstimator(CausalMlMethod.T_LEARNER).run(data)
    assert result.metadata["evidence"]["selected_method"] == "t_learner"
    assert abs(_ate(result) - true_ate) < 0.35


def test_assumptions_and_treatment_definition() -> None:
    data, _, true_tau = _heterogeneous_sample(n=400)
    result = TLearner().run(data)
    evidence = result.metadata["evidence"]
    assert "Binary treatment" in evidence["treatment_definition"]
    assumptions = evidence[CausalEvidenceKind.IDENTIFYING_ASSUMPTION.value]
    assert any("Unmeasured" in text for text in assumptions)
    assert any("do not establish causal identification" in text for text in assumptions)
    ite = evidence["cate"]["individual_predictions"]
    assert len(ite) == len(true_tau)


def test_bootstrap_uncertainty_optional() -> None:
    data, true_ate, _ = _heterogeneous_sample(n=500)
    result = TLearner(bootstrap_replicates=80, seed=3).run(data)
    ci = result.metadata["evidence"]["uncertainty"]["ate_confidence_interval"]
    assert ci is not None
    assert ci["level"] == 0.95
    assert ci["lower"] <= _ate(result) <= ci["upper"]
    assert abs(_ate(result) - true_ate) < 0.4


def test_causal_forest_single_arm_leaf_returns_none() -> None:
    from stat_engine.causal_ml._causal_ml import _leaf_tau  # noqa: PLC0415

    assert _leaf_tau([1, 1, 1], [1.0, 2.0, 3.0], [0, 1, 2]) is None
    assert _leaf_tau([0, 0, 0], [1.0, 2.0, 3.0], [0, 1, 2]) is None
    assert _leaf_tau([1, 0], [5.0, 2.0], [0, 1]) == pytest.approx(3.0)


def test_causal_forest_honest_splitting_and_no_ite_claim() -> None:
    import numpy as np  # noqa: PLC0415

    from stat_engine.causal_ml._causal_ml import (  # noqa: PLC0415
        _build_honest_tree,
        _populate_honest_leaves,
        _predict_tree,
    )

    data, _, _ = _heterogeneous_sample(n=200, seed=11)
    result = CausalForest(n_trees=20, seed=5).run(data)
    evidence = result.metadata["evidence"]
    assert evidence["cate"]["supports_ite"] is False
    assert evidence["cate"]["supports_cate"] is True
    assert evidence["forest"]["honest_splitting"] is True
    assert "ITE" not in evidence["also_supports"]

    # Verify leaf estimates come solely from the held-out estimation sample.
    features = np.array([[0.0], [0.0], [1.0], [1.0], [0.0], [0.0], [1.0], [1.0]])
    treatment = [1, 0, 1, 0, 1, 0, 1, 0]
    # Split sample has effects +10 / -10; estimation sample has effects +2 / +4.
    outcome = [10.0, 0.0, 0.0, 10.0, 2.0, 0.0, 4.0, 0.0]
    tree = _build_honest_tree(
        treatment,
        outcome,
        features,
        [0, 1, 2, 3],
        max_depth=2,
        min_leaf=2,
        rng=random.Random(0),
        feature_subset=[0],
    )
    assert _predict_tree(tree, features, 0) is None
    _populate_honest_leaves(tree, treatment, outcome, features, [4, 5, 6, 7])
    assert _predict_tree(tree, features, 0) == pytest.approx(2.0)
    assert _predict_tree(tree, features, 2) == pytest.approx(4.0)