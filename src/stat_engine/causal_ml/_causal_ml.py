"""Shared causal ML types, base models, stages, and result builders."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from stat_engine.causal._causal import (
    CONSISTENCY,
    POSITIVITY,
    SUTVA,
    UNCONFOUNDEDNESS,
    CausalEvidenceKind,
)
from stat_engine.causal.propensity._propensity import (
    UNMEASURED_CONFOUNDING,
    PropensityCausalData,
    PropensityModelResult,
    covariate_columns,
    fit_group_outcome_models,
    fit_propensity_model,
    parse_propensity_causal_data,
    predict_ols_column,
)
from stat_engine.core._rng import resolve_generator
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult, ConfidenceInterval
from stat_engine.regression.linear._ols import OlsFit, build_design_matrix, fit_ols

_DEFAULT_CLIP = (1e-3, 1.0 - 1e-3)
_MIN_GROUP = 3
_MIN_LEAF = 8


IDENTIFICATION_NOTE = (
    "Machine learning adjusts for observed covariates only. Point estimates "
    "do not establish causal identification without study design and "
    "substantive support for the listed assumptions."
)


class CausalMlEstimand(str, Enum):
    """Population or unit-level effect summarised in the result."""

    ATE = "ate"
    CATE = "cate"
    ITE = "ite"


class BaseMlModel(str, Enum):
    """Outcome / effect surface model used inside a meta-learner."""

    OLS = "ols"
    TREE_ENSEMBLE = "honest_tree_ensemble"


@dataclass(frozen=True)
class CausalMlFitBundle:
    """Fitted nuisance and effect models with per-unit CATE predictions."""

    propensity: PropensityModelResult
    individual_effects: tuple[float, ...]
    ate: float
    mu0: tuple[float, ...] | None = None
    mu1: tuple[float, ...] | None = None
    extra: Mapping[str, object] | None = None


def standard_causal_ml_assumptions() -> tuple[str, ...]:
    return (
        SUTVA,
        CONSISTENCY,
        POSITIVITY,
        UNCONFOUNDEDNESS,
        UNMEASURED_CONFOUNDING,
        IDENTIFICATION_NOTE,
    )


def _covariate_matrix(data: PropensityCausalData) -> list[list[float]]:
    return covariate_columns(data)


def fit_treatment_assignment(
    data: PropensityCausalData,
    *,
    include_intercept: bool = True,
    max_iter: int = 50,
    clip_bounds: tuple[float, float] = _DEFAULT_CLIP,
) -> PropensityModelResult:
    return fit_propensity_model(
        data,
        include_intercept=include_intercept,
        max_iter=max_iter,
        clip_bounds=clip_bounds,
    )


def fit_s_learner_outcome(
    data: PropensityCausalData,
) -> OlsFit:
    predictors = _covariate_matrix(data)
    treatment_column = [float(value) for value in data.treatment]
    combined = predictors + [treatment_column]
    return fit_ols(list(data.outcome), combined, include_intercept=True)


def predict_s_learner(
    fit: OlsFit,
    data: PropensityCausalData,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    predictors = _covariate_matrix(data)
    zeros = [0.0] * len(data.treatment)
    ones = [1.0] * len(data.treatment)
    mu0 = predict_ols_with_treatment(fit, predictors, zeros)
    mu1 = predict_ols_with_treatment(fit, predictors, ones)
    return tuple(mu0), tuple(mu1)


def predict_ols_with_treatment(
    fit: OlsFit,
    predictor_columns: list[list[float]],
    treatment: list[float],
) -> list[float]:
    include = bool(fit.coefficient_names) and fit.coefficient_names[0] == "intercept"
    combined = predictor_columns + [treatment]
    design = build_design_matrix(combined, include_intercept=include)
    beta = np.asarray(fit.coefficients, dtype=float)
    return [float(value) for value in (design @ beta)]


def fit_t_learner_outcomes(data: PropensityCausalData) -> tuple[OlsFit, OlsFit]:
    return fit_group_outcome_models(data)


def predict_t_learner(
    mu1_fit: OlsFit,
    mu0_fit: OlsFit,
    data: PropensityCausalData,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    predictors = _covariate_matrix(data)
    mu1 = predict_ols_column(mu1_fit, predictors)
    mu0 = predict_ols_column(mu0_fit, predictors)
    return tuple(mu0), tuple(mu1)


def cate_from_mu(mu0: Sequence[float], mu1: Sequence[float]) -> tuple[float, ...]:
    return tuple(b - a for a, b in zip(mu0, mu1, strict=True))


def ate_from_cate(cate: Sequence[float]) -> float:
    return sum(cate) / len(cate)


def fit_x_learner(
    data: PropensityCausalData,
    propensity: PropensityModelResult,
) -> tuple[OlsFit | None, OlsFit | None, tuple[float, ...]]:
    predictors = _covariate_matrix(data)
    mu1_fit, mu0_fit = fit_t_learner_outcomes(data)
    mu1 = predict_ols_column(mu1_fit, predictors)
    mu0 = predict_ols_column(mu0_fit, predictors)
    treated_x: list[list[float]] = [[] for _ in predictors]
    control_x: list[list[float]] = [[] for _ in predictors]
    treated_target: list[float] = []
    control_target: list[float] = []
    scores = propensity.propensity_scores
    for index, treated in enumerate(data.treatment):
        if treated == 1:
            treated_target.append(data.outcome[index] - mu0[index])
            for col, column in enumerate(predictors):
                treated_x[col].append(column[index])
        else:
            control_target.append(mu1[index] - data.outcome[index])
            for col, column in enumerate(predictors):
                control_x[col].append(column[index])
    tau1_fit: OlsFit | None = None
    tau0_fit: OlsFit | None = None
    if len(treated_target) >= _MIN_GROUP:
        tau1_fit = fit_ols(treated_target, treated_x, include_intercept=True)
    if len(control_target) >= _MIN_GROUP:
        tau0_fit = fit_ols(control_target, control_x, include_intercept=True)
    effects: list[float] = []
    for index, _treated in enumerate(data.treatment):
        score = scores[index]
        tau1 = (
            predict_ols_column(tau1_fit, predictors)[index]
            if tau1_fit is not None
            else (mu1[index] - mu0[index])
        )
        tau0 = (
            predict_ols_column(tau0_fit, predictors)[index]
            if tau0_fit is not None
            else (mu1[index] - mu0[index])
        )
        effects.append(score * tau1 + (1.0 - score) * tau0)
    return tau1_fit, tau0_fit, tuple(effects)


def dr_pseudo_outcomes(
    data: PropensityCausalData,
    propensity: PropensityModelResult,
    mu0: Sequence[float],
    mu1: Sequence[float],
) -> tuple[float, ...]:
    psi: list[float] = []
    for t, y, e, m0, m1 in zip(
        data.treatment,
        data.outcome,
        propensity.propensity_scores,
        mu0,
        mu1,
        strict=True,
    ):
        term = m1 - m0
        if t == 1:
            term += (y - m1) / e
        else:
            term -= (y - m0) / (1.0 - e)
        psi.append(term)
    return tuple(psi)


def fit_dr_learner(
    data: PropensityCausalData,
    propensity: PropensityModelResult,
) -> tuple[OlsFit | None, tuple[float, ...], float]:
    predictors = _covariate_matrix(data)
    mu1_fit, mu0_fit = fit_t_learner_outcomes(data)
    mu1 = predict_ols_column(mu1_fit, predictors)
    mu0 = predict_ols_column(mu0_fit, predictors)
    psi = dr_pseudo_outcomes(data, propensity, mu0, mu1)
    ate_dr = sum(psi) / len(psi)
    tau_fit: OlsFit | None = None
    try:
        tau_fit = fit_ols(list(psi), predictors, include_intercept=True)
        cate = tuple(predict_ols_column(tau_fit, predictors))
    except ValidationError:
        cate = psi
    return tau_fit, cate, ate_dr


@dataclass
class _CausalTreeNode:
    indices: list[int]
    left: _CausalTreeNode | None = None
    right: _CausalTreeNode | None = None
    split_feature: int | None = None
    split_value: float | None = None
    tau: float | None = None


def _leaf_tau(
    treatment: Sequence[int],
    outcome: Sequence[float],
    indices: Sequence[int],
) -> float | None:
    treated = [outcome[i] for i in indices if treatment[i] == 1]
    control = [outcome[i] for i in indices if treatment[i] == 0]
    if len(treated) < 1 or len(control) < 1:
        return None
    return sum(treated) / len(treated) - sum(control) / len(control)


def _build_honest_tree(
    treatment: Sequence[int],
    outcome: Sequence[float],
    features: np.ndarray,
    indices: list[int],
    *,
    max_depth: int,
    min_leaf: int,
    rng: random.Random,
    feature_subset: Sequence[int],
) -> _CausalTreeNode:
    """Build tree partition from ``indices`` without populating leaf estimates."""
    node = _CausalTreeNode(indices=list(indices))
    if max_depth <= 0 or len(indices) < 2 * min_leaf:
        return node
    best_score = -1.0
    best: tuple[int, float, list[int], list[int]] | None = None
    for feature in feature_subset:
        values = [features[i, feature] for i in indices]
        if len({*values}) < 2:
            continue
        split = float(np.median(values))
        left = [i for i in indices if features[i, feature] <= split]
        right = [i for i in indices if features[i, feature] > split]
        if len(left) < min_leaf or len(right) < min_leaf:
            continue
        tau_l = _leaf_tau(treatment, outcome, left)
        tau_r = _leaf_tau(treatment, outcome, right)
        if tau_l is None or tau_r is None:
            continue
        score = abs(tau_l - tau_r)
        if score > best_score:
            best_score = score
            best = (feature, split, left, right)
    if best is None:
        return node
    feature, split, left, right = best
    node.split_feature = feature
    node.split_value = split
    node.left = _build_honest_tree(
        treatment,
        outcome,
        features,
        left,
        max_depth=max_depth - 1,
        min_leaf=min_leaf,
        rng=rng,
        feature_subset=feature_subset,
    )
    node.right = _build_honest_tree(
        treatment,
        outcome,
        features,
        right,
        max_depth=max_depth - 1,
        min_leaf=min_leaf,
        rng=rng,
        feature_subset=feature_subset,
    )
    return node


def _route_leaf(
    node: _CausalTreeNode,
    features: np.ndarray,
    index: int,
) -> _CausalTreeNode:
    current = node
    while (
        current.split_feature is not None
        and current.split_value is not None
        and current.left is not None
        and current.right is not None
    ):
        left = current.left
        right = current.right
        if features[index, current.split_feature] <= current.split_value:
            current = left
        else:
            current = right
    return current


def _populate_honest_leaves(
    root: _CausalTreeNode,
    treatment: Sequence[int],
    outcome: Sequence[float],
    features: np.ndarray,
    estimation_indices: Sequence[int],
) -> None:
    """Estimate leaf treatment effects solely from the held-out estimation sample."""
    buckets: dict[int, tuple[_CausalTreeNode, list[int]]] = {}
    for index in estimation_indices:
        leaf = _route_leaf(root, features, index)
        key = id(leaf)
        if key not in buckets:
            buckets[key] = (leaf, [])
        buckets[key][1].append(index)
    for leaf, leaf_indices in buckets.values():
        leaf.tau = _leaf_tau(treatment, outcome, leaf_indices)


def _predict_tree(
    node: _CausalTreeNode,
    features: np.ndarray,
    index: int,
) -> float | None:
    leaf = _route_leaf(node, features, index)
    return leaf.tau


def fit_causal_forest_predictions(
    data: PropensityCausalData,
    *,
    n_trees: int = 25,
    max_depth: int = 4,
    min_leaf: int = _MIN_LEAF,
    max_features: int | None = None,
    seed: int | None = None,
    generator: random.Random | None = None,
) -> tuple[tuple[float, ...], dict[str, object]]:
    rng, seeded, used_seed = resolve_generator(generator=generator, seed=seed)
    predictors = _covariate_matrix(data)
    n_obs = len(data.treatment)
    n_features = len(predictors)
    array = np.column_stack([np.asarray(column, dtype=float) for column in predictors])
    if max_features is None:
        max_features = max(1, int(math.sqrt(n_features)))
    prediction_sums = np.zeros(n_obs, dtype=float)
    prediction_counts = np.zeros(n_obs, dtype=int)
    skipped_single_arm = 0
    half = n_obs // 2
    for _ in range(n_trees):
        perm = rng.sample(range(n_obs), n_obs)
        split_indices = perm[:half]
        estimation_indices = perm[half:]
        subset = rng.sample(range(n_features), min(max_features, n_features))
        tree = _build_honest_tree(
            data.treatment,
            data.outcome,
            array,
            split_indices,
            max_depth=max_depth,
            min_leaf=min_leaf,
            rng=rng,
            feature_subset=subset,
        )
        _populate_honest_leaves(
            tree,
            data.treatment,
            data.outcome,
            array,
            estimation_indices,
        )
        for index in range(n_obs):
            estimate = _predict_tree(tree, array, index)
            if estimate is None:
                skipped_single_arm += 1
            else:
                prediction_sums[index] += estimate
                prediction_counts[index] += 1
    valid_mask = prediction_counts > 0
    if np.any(valid_mask):
        fallback = float(
            np.mean(prediction_sums[valid_mask] / prediction_counts[valid_mask])
        )
    else:
        overall = _leaf_tau(data.treatment, data.outcome, range(n_obs))
        fallback = 0.0 if overall is None else overall
    predictions = np.where(
        valid_mask,
        np.divide(
            prediction_sums,
            prediction_counts,
            out=np.zeros_like(prediction_sums),
            where=valid_mask,
        ),
        fallback,
    )
    meta: dict[str, object] = {
        "n_trees": n_trees,
        "max_depth": max_depth,
        "min_leaf_size": min_leaf,
        "max_features_per_split": max_features,
        "honest_splitting": True,
        "single_arm_leaf_predictions_skipped": skipped_single_arm,
        "seeded": seeded,
        "seed": used_seed,
    }
    return tuple(float(value) for value in predictions), meta


def uplift_scores_from_t_learner(
    data: PropensityCausalData,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    mu1_fit, mu0_fit = fit_t_learner_outcomes(data)
    mu0, mu1 = predict_t_learner(mu1_fit, mu0_fit, data)
    uplift = cate_from_mu(mu0, mu1)
    return mu0, mu1, uplift


def bootstrap_ate_ci(
    data: PropensityCausalData,
    *,
    cate_fn: object,
    n_bootstrap: int = 200,
    level: float = 0.95,
    seed: int | None = None,
    generator: random.Random | None = None,
) -> ConfidenceInterval | None:
    """Percentile bootstrap interval for the mean CATE (ATE)."""
    if n_bootstrap < 20:
        return None
    rng, _, _ = resolve_generator(generator=generator, seed=seed)
    n = len(data.treatment)
    estimates: list[float] = []
    for _ in range(n_bootstrap):
        indices = [rng.randrange(n) for _ in range(n)]
        boot = PropensityCausalData(
            treatment=tuple(data.treatment[i] for i in indices),
            outcome=tuple(data.outcome[i] for i in indices),
            covariates=tuple(
                tuple(column[i] for i in indices) for column in data.covariates
            ),
        )
        try:
            cate = cate_fn(boot)  # type: ignore[operator]
            estimates.append(sum(cate) / len(cate))
        except ValidationError:
            continue
    if len(estimates) < n_bootstrap // 2:
        return None
    alpha = (1.0 - level) / 2.0
    sorted_est = sorted(estimates)
    lower_index = int(alpha * len(sorted_est))
    upper_index = int((1.0 - alpha) * len(sorted_est)) - 1
    lower_index = max(0, min(lower_index, len(sorted_est) - 1))
    upper_index = max(0, min(upper_index, len(sorted_est) - 1))
    return ConfidenceInterval(
        lower=sorted_est[lower_index],
        upper=sorted_est[upper_index],
        level=level,
    )


def estimation_stages(
    *,
    method: str,
    base_ml: BaseMlModel,
    treatment_model: str,
    outcome_stage: str,
    effect_stage: str,
) -> dict[str, object]:
    return {
        "base_ml_model": {
            "name": base_ml.value,
            "role": "Flexible outcome or pseudo-outcome regression.",
        },
        "treatment_assignment": {
            "name": treatment_model,
            "role": "Estimate propensity e(X) = P(T=1|X).",
        },
        "outcome_estimation": {
            "description": outcome_stage,
        },
        "treatment_effect_estimation": {
            "method": method,
            "description": effect_stage,
        },
    }


def causal_ml_result(
    algorithm_name: str,
    *,
    bundle: CausalMlFitBundle,
    estimand: CausalMlEstimand,
    observed_association: Mapping[str, object],
    method_description: str,
    stages: Mapping[str, object],
    warnings: Sequence[str] = (),
    confidence_interval: ConfidenceInterval | None = None,
    extra_evidence: Mapping[str, object] | None = None,
) -> AnalysisResult:
    overlap = bundle.propensity.overlap
    evidence: dict[str, object] = {
        "treatment_definition": "Binary treatment indicator in {0, 1}.",
        "estimand_name": estimand.value.upper(),
        CausalEvidenceKind.CAUSAL_ESTIMAND.value: {
            "name": estimand.value.upper(),
            "ate": bundle.ate,
            "mean_individual_effect": bundle.ate,
        },
        "cate": {
            "individual_predictions": bundle.individual_effects,
            "supports_cate": True,
            "supports_ite": False,
        },
        CausalEvidenceKind.OBSERVED_ASSOCIATION.value: dict(observed_association),
        CausalEvidenceKind.IDENTIFYING_ASSUMPTION.value: (
            standard_causal_ml_assumptions()
        ),
        CausalEvidenceKind.ESTIMATOR.value: {
            "implemented": True,
            "name": algorithm_name,
            "description": method_description,
        },
        "overlap_diagnostics": overlap,
        "propensity_scores": bundle.propensity.propensity_scores,
        "propensity_model_converged": bundle.propensity.propensity_fit.converged,
        "estimation_stages": dict(stages),
        "uncertainty": {
            "ate_confidence_interval": (
                confidence_interval.to_dict() if confidence_interval else None
            ),
        },
        "n_observations": bundle.propensity.n_observations,
    }
    if bundle.mu0 is not None and bundle.mu1 is not None:
        evidence["outcome_predictions"] = {
            "mu0": bundle.mu0,
            "mu1": bundle.mu1,
        }
    if bundle.extra:
        evidence["model_diagnostics"] = dict(bundle.extra)
    if extra_evidence:
        evidence.update(dict(extra_evidence))
    return AnalysisResult(
        algorithm_name=algorithm_name,
        interpretation=None,
        warnings=tuple(warnings),
        metadata={
            "evidence": evidence,
            "identifies_causal_effect": False,
        },
    )


def run_cate_function_t_learner(data: PropensityCausalData) -> tuple[float, ...]:
    mu1_fit, mu0_fit = fit_t_learner_outcomes(data)
    mu0, mu1 = predict_t_learner(mu1_fit, mu0_fit, data)
    return cate_from_mu(mu0, mu1)


__all__ = (
    "BaseMlModel",
    "CausalMlEstimand",
    "CausalMlFitBundle",
    "IDENTIFICATION_NOTE",
    "bootstrap_ate_ci",
    "causal_ml_result",
    "cate_from_mu",
    "dr_pseudo_outcomes",
    "estimation_stages",
    "fit_causal_forest_predictions",
    "fit_dr_learner",
    "fit_s_learner_outcome",
    "fit_t_learner_outcomes",
    "fit_treatment_assignment",
    "fit_x_learner",
    "parse_propensity_causal_data",
    "predict_s_learner",
    "predict_t_learner",
    "PropensityCausalData",
    "run_cate_function_t_learner",
    "standard_causal_ml_assumptions",
    "uplift_scores_from_t_learner",
)