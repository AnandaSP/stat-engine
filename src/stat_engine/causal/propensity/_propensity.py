"""Shared types, propensity fitting, overlap checks, and result builders."""

from __future__ import annotations

import math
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
    align_lengths,
    require_binary_treatment,
    require_outcome_reals,
)
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.regression.glm._irls import GlmFamily, GlmFit, fit_glm_irls
from stat_engine.regression.linear._ols import OlsFit, build_design_matrix, fit_ols

_DEFAULT_CLIP = (1e-3, 1.0 - 1e-3)
_MIN_GROUP_SIZE = 3


UNMEASURED_CONFOUNDING = (
    "Adjustment uses observed covariates only. Unmeasured confounders are "
    "not removed by propensity-based methods."
)


class CausalEstimandTarget(str, Enum):
    """Population estimand targeted by a propensity estimator."""

    ATE = "ate"
    ATT = "att"


@dataclass(frozen=True)
class PropensityCausalData:
    """Observational sample with binary treatment, outcome, and covariates.

    ``covariates`` is a tuple of column vectors (one sequence per covariate),
    each aligned with ``treatment`` and ``outcome``.
    """

    treatment: tuple[int, ...]
    outcome: tuple[float, ...]
    covariates: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class PropensityModelResult:
    """Fitted propensity scores and estimation metadata."""

    propensity_scores: tuple[float, ...]
    propensity_fit: GlmFit
    overlap: dict[str, object]
    clip_bounds: tuple[float, float]
    n_observations: int
    n_treated: int
    n_control: int


def parse_propensity_causal_data(data: object) -> PropensityCausalData:
    if not isinstance(data, PropensityCausalData):
        raise ValidationError(
            "data must be PropensityCausalData",
            field="data",
        )
    treatment = require_binary_treatment(data.treatment, field="treatment")
    outcome = require_outcome_reals(data.outcome, field="outcome")
    align_lengths(treatment, outcome, field="data")
    if not data.covariates:
        raise ValidationError(
            "covariates must contain at least one column",
            field="covariates",
        )
    columns: list[tuple[float, ...]] = []
    for index, column in enumerate(data.covariates):
        values = require_outcome_reals(column, field=f"covariates[{index}]")
        if len(values) != len(treatment):
            raise ValidationError(
                "every covariate column must match treatment length",
                field=f"covariates[{index}]",
            )
        columns.append(values)
    n_treated = sum(treatment)
    n_control = len(treatment) - n_treated
    if n_treated < _MIN_GROUP_SIZE or n_control < _MIN_GROUP_SIZE:
        raise ValidationError(
            "need at least three treated and three control units",
            field="treatment",
        )
    return PropensityCausalData(
        treatment=treatment,
        outcome=outcome,
        covariates=tuple(columns),
    )


def covariate_columns(data: PropensityCausalData) -> list[list[float]]:
    return [list(column) for column in data.covariates]


def fit_propensity_model(
    data: PropensityCausalData,
    *,
    include_intercept: bool = True,
    max_iter: int = 50,
    clip_bounds: tuple[float, float] = _DEFAULT_CLIP,
) -> PropensityModelResult:
    """Estimate ``e(X) = P(T=1|X)`` with binomial logistic regression."""
    treatment = [float(value) for value in data.treatment]
    predictors = covariate_columns(data)
    fit = fit_glm_irls(
        treatment,
        predictors,
        family=GlmFamily.BINOMIAL,
        include_intercept=include_intercept,
        max_iter=max_iter,
    )
    scores = clip_propensity_scores(fit.fitted_values, bounds=clip_bounds)
    overlap = overlap_diagnostics(data.treatment, scores, clip_bounds=clip_bounds)
    return PropensityModelResult(
        propensity_scores=scores,
        propensity_fit=fit,
        overlap=overlap,
        clip_bounds=clip_bounds,
        n_observations=len(data.treatment),
        n_treated=sum(data.treatment),
        n_control=len(data.treatment) - sum(data.treatment),
    )


def clip_propensity_scores(
    scores: Sequence[float],
    *,
    bounds: tuple[float, float] = _DEFAULT_CLIP,
) -> tuple[float, ...]:
    low, high = bounds
    if low <= 0.0 or high >= 1.0 or low >= high:
        raise ValidationError("invalid propensity clip bounds", field="clip_bounds")
    return tuple(min(max(float(value), low), high) for value in scores)


def overlap_diagnostics(
    treatment: Sequence[int],
    scores: Sequence[float],
    *,
    clip_bounds: tuple[float, float] = _DEFAULT_CLIP,
    overlap_threshold: float = 0.1,
) -> dict[str, object]:
    """Summarize positivity and common support on the propensity scale."""
    if len(treatment) != len(scores):
        raise ValidationError(
            "treatment and propensity scores must align",
            field="scores",
        )
    treated_scores = [
        score for t, score in zip(treatment, scores, strict=True) if t == 1
    ]
    control_scores = [
        score for t, score in zip(treatment, scores, strict=True) if t == 0
    ]
    low, high = clip_bounds
    positivity_ok = (
        min(treated_scores) > low and max(control_scores) < high
    ) if (treated_scores and control_scores) else False
    overlap_region = (
        max(min(treated_scores), min(control_scores)),
        min(max(treated_scores), max(control_scores)),
    )
    common_support = (
        overlap_region[0] < overlap_region[1]
        and overlap_region[0] < 1.0 - overlap_threshold
        and overlap_region[1] > overlap_threshold
    )
    narrow = sum(
        1
        for score in scores
        if score <= low + 1e-12 or score >= high - 1e-12
    )
    return {
        "positivity_appears_adequate": positivity_ok,
        "common_support_overlaps": common_support,
        "overlap_region": overlap_region,
        "min_score_treated": min(treated_scores) if treated_scores else None,
        "max_score_treated": max(treated_scores) if treated_scores else None,
        "min_score_control": min(control_scores) if control_scores else None,
        "max_score_control": max(control_scores) if control_scores else None,
        "n_clipped_scores": narrow,
        "clip_bounds": clip_bounds,
        "overlap_threshold": overlap_threshold,
    }


def predict_ols_column(
    fit: OlsFit,
    predictor_columns: list[list[float]],
) -> list[float]:
    include = bool(fit.coefficient_names) and fit.coefficient_names[0] == "intercept"
    design = build_design_matrix(
        predictor_columns,
        include_intercept=include,
    )
    beta = np.asarray(fit.coefficients, dtype=float)
    return [float(value) for value in (design @ beta)]


def fit_group_outcome_models(data: PropensityCausalData) -> tuple[OlsFit, OlsFit]:
    predictors = covariate_columns(data)
    treated_y: list[float] = []
    control_y: list[float] = []
    treated_cols: list[list[float]] = [[] for _ in predictors]
    control_cols: list[list[float]] = [[] for _ in predictors]
    for index, treated in enumerate(data.treatment):
        if treated == 1:
            treated_y.append(data.outcome[index])
            for col, column in enumerate(predictors):
                treated_cols[col].append(column[index])
        else:
            control_y.append(data.outcome[index])
            for col, column in enumerate(predictors):
                control_cols[col].append(column[index])
    if len(treated_y) < _MIN_GROUP_SIZE or len(control_y) < _MIN_GROUP_SIZE:
        raise ValidationError(
            "outcome models need at least three units per treatment group",
            field="treatment",
        )
    return (
        fit_ols(treated_y, treated_cols, include_intercept=True),
        fit_ols(control_y, control_cols, include_intercept=True),
    )


def ipw_ate_estimate(
    treatment: Sequence[int],
    outcome: Sequence[float],
    scores: Sequence[float],
) -> float:
    terms = [
        (t * y / e) - ((1 - t) * y / (1.0 - e))
        for t, y, e in zip(treatment, outcome, scores, strict=True)
    ]
    return sum(terms) / len(terms)


def ipw_att_estimate(
    treatment: Sequence[int],
    outcome: Sequence[float],
    scores: Sequence[float],
) -> float:
    treated = [
        (y, e)
        for t, y, e in zip(treatment, outcome, scores, strict=True)
        if t == 1
    ]
    weighted_controls = [
        (y, e / (1.0 - e))
        for t, y, e in zip(treatment, outcome, scores, strict=True)
        if t == 0
    ]
    if not treated or not weighted_controls:
        return float("nan")
    mean_treated = sum(y for y, _e in treated) / len(treated)
    weight_sum = sum(weight for _y, weight in weighted_controls)
    if weight_sum <= 0.0:
        return float("nan")
    mean_control = sum(y * weight for y, weight in weighted_controls) / weight_sum
    return mean_treated - mean_control


def doubly_robust_ate(
    data: PropensityCausalData,
    *,
    scores: Sequence[float],
    mu1: Sequence[float],
    mu0: Sequence[float],
) -> float:
    influence: list[float] = []
    for t, y, e, m1, m0 in zip(
        data.treatment,
        data.outcome,
        scores,
        mu1,
        mu0,
        strict=True,
    ):
        term = m1 - m0
        if t == 1:
            term += (y - m1) / e
        else:
            term -= (y - m0) / (1.0 - e)
        influence.append(term)
    return sum(influence) / len(influence)


def propensity_strata(
    scores: Sequence[float],
    *,
    n_strata: int,
) -> list[int]:
    if n_strata < 2:
        raise ValidationError("n_strata must be at least 2", field="n_strata")
    array = np.asarray(scores, dtype=float)
    quantiles = np.linspace(0.0, 1.0, n_strata + 1)[1:-1]
    cuts = [float(value) for value in np.quantile(array, quantiles)]
    labels: list[int] = []
    for score in scores:
        label = 0
        while label < len(cuts) and score > cuts[label]:
            label += 1
        labels.append(label)
    return labels


def stratified_ate(
    treatment: Sequence[int],
    outcome: Sequence[float],
    strata: Sequence[int],
) -> float | None:
    if len({*strata}) < 1:
        return None
    total_n = len(treatment)
    estimate = 0.0
    weight_sum = 0.0
    for stratum in sorted({*strata}):
        indices = [i for i, s in enumerate(strata) if s == stratum]
        sub_t = [treatment[i] for i in indices]
        sub_y = [outcome[i] for i in indices]
        treated = [y for t, y in zip(sub_t, sub_y, strict=True) if t == 1]
        control = [y for t, y in zip(sub_t, sub_y, strict=True) if t == 0]
        if not treated or not control:
            continue
        diff = sum(treated) / len(treated) - sum(control) / len(control)
        weight = len(indices) / total_n
        estimate += weight * diff
        weight_sum += weight
    if weight_sum <= 0.0:
        return None
    return estimate / weight_sum


def match_on_propensity(
    treatment: Sequence[int],
    scores: Sequence[float],
    *,
    caliper: float | None = None,
) -> dict[int, int]:
    """Greedy 1:1 nearest-neighbor matches (ATT): treated index -> control index."""
    treated_idx = [i for i, t in enumerate(treatment) if t == 1]
    control_idx = [i for i, t in enumerate(treatment) if t == 0]
    used_controls: set[int] = set()
    matches: dict[int, int] = {}
    for t_index in treated_idx:
        best: tuple[float, int] | None = None
        for c_index in control_idx:
            if c_index in used_controls:
                continue
            distance = abs(scores[t_index] - scores[c_index])
            if caliper is not None and distance > caliper:
                continue
            if best is None or distance < best[0]:
                best = (distance, c_index)
        if best is not None:
            matches[t_index] = best[1]
            used_controls.add(best[1])
    return matches


def matching_att(
    treatment: Sequence[int],
    outcome: Sequence[float],
    scores: Sequence[float],
    *,
    caliper: float | None = None,
) -> tuple[float | None, dict[str, object]]:
    pairs = match_on_propensity(treatment, scores, caliper=caliper)
    if not pairs:
        return None, {"n_matched": 0, "matches": {}}
    treated_values = [outcome[i] for i in pairs]
    control_values = [outcome[pairs[i]] for i in pairs]
    effect = sum(treated_values) / len(treated_values) - sum(control_values) / len(
        control_values
    )
    diagnostics = {
        "n_matched": len(pairs),
        "n_treated_total": sum(treatment),
        "match_fraction": len(pairs) / max(sum(treatment), 1),
        "pairs": {str(k): v for k, v in pairs.items()},
    }
    return effect, diagnostics


def standard_propensity_assumptions() -> tuple[str, ...]:
    return (
        SUTVA,
        CONSISTENCY,
        POSITIVITY,
        UNCONFOUNDEDNESS,
        UNMEASURED_CONFOUNDING,
    )


def propensity_estimator_result(
    algorithm_name: str,
    *,
    target: CausalEstimandTarget,
    point_estimate: float | None,
    propensity: PropensityModelResult,
    observed_association: Mapping[str, object],
    estimator_description: str,
    diagnostics: Mapping[str, object] | None = None,
    warnings: Sequence[str] = (),
    extra_evidence: Mapping[str, object] | None = None,
) -> AnalysisResult:
    evidence: dict[str, object] = {
        "treatment": "binary indicator in {0, 1}",
        "outcome": "observed factual outcome",
        "covariates": "columns used to estimate propensity score e(X)",
        "estimand_name": target.value.upper(),
        CausalEvidenceKind.CAUSAL_ESTIMAND.value: {
            "name": target.value.upper(),
            "value": point_estimate,
        },
        CausalEvidenceKind.OBSERVED_ASSOCIATION.value: dict(observed_association),
        CausalEvidenceKind.IDENTIFYING_ASSUMPTION.value: (
            standard_propensity_assumptions()
        ),
        CausalEvidenceKind.ESTIMATOR.value: {
            "implemented": True,
            "name": algorithm_name,
            "description": estimator_description,
        },
        "propensity_scores": propensity.propensity_scores,
        "overlap_diagnostics": propensity.overlap,
        "propensity_model_converged": propensity.propensity_fit.converged,
        "n_observations": propensity.n_observations,
        "n_treated": propensity.n_treated,
        "n_control": propensity.n_control,
    }
    if diagnostics:
        evidence["estimator_diagnostics"] = dict(diagnostics)
    if extra_evidence:
        evidence.update(dict(extra_evidence))
    return AnalysisResult(
        algorithm_name=algorithm_name,
        interpretation=None,
        warnings=tuple(warnings),
        metadata={"evidence": evidence},
    )


def propensity_score_only_result(
    algorithm_name: str,
    propensity: PropensityModelResult,
    *,
    warnings: Sequence[str] = (),
) -> AnalysisResult:
    evidence: dict[str, object] = {
        "treatment": "binary indicator in {0, 1}",
        "covariates": "predictors in logistic propensity model",
        CausalEvidenceKind.IDENTIFYING_ASSUMPTION.value: (
            UNCONFOUNDEDNESS,
            POSITIVITY,
            UNMEASURED_CONFOUNDING,
        ),
        CausalEvidenceKind.ESTIMATOR.value: {
            "implemented": True,
            "name": algorithm_name,
            "description": "Binomial GLM propensity scores; no causal effect estimate.",
        },
        "propensity_scores": propensity.propensity_scores,
        "overlap_diagnostics": propensity.overlap,
        "propensity_model_converged": propensity.propensity_fit.converged,
    }
    return AnalysisResult(
        algorithm_name=algorithm_name,
        interpretation=None,
        warnings=tuple(warnings),
        metadata={"evidence": evidence},
    )


def default_caliper(scores: Sequence[float]) -> float:
    logits = [
        math.log(e / (1.0 - e))
        for e in scores
        if 0.0 < e < 1.0
    ]
    if len(logits) < 2:
        return 0.2
    mean = sum(logits) / len(logits)
    variance = sum((value - mean) ** 2 for value in logits) / (len(logits) - 1)
    return 0.2 * math.sqrt(variance)


def collect_overlap_warnings(overlap: Mapping[str, object]) -> list[str]:
    warnings: list[str] = []
    if not overlap.get("positivity_appears_adequate"):
        warnings.append(
            "Propensity scores are extreme in at least one group; overlap may be "
            "poor and estimates unstable."
        )
    if not overlap.get("common_support_overlaps"):
        warnings.append(
            "Treated and control propensity distributions show weak overlap."
        )
    clipped = overlap.get("n_clipped_scores")
    if isinstance(clipped, int) and clipped > 0:
        warnings.append(
            f"{clipped} propensity score(s) were clipped for numerical stability."
        )
    return warnings