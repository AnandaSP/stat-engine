"""Shared types and estimation for two-group difference-in-differences."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from stat_engine.causal._causal import (
    CONSISTENCY,
    SUTVA,
    CausalEvidenceKind,
    require_binary_treatment,
    require_outcome_reals,
)
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import (
    ConfidenceInterval,
    EffectSize,
    StatisticalTestResult,
)
from stat_engine.distributions.continuous.student_t import StudentT
from stat_engine.regression.linear._inference import ols_inference
from stat_engine.regression.linear._ols import OlsFit, fit_ols


@dataclass(frozen=True)
class DidInference:
    att_estimate: float
    standard_error: float
    t_statistic: float
    p_value: float
    confidence_interval: ConfidenceInterval
    degrees_of_freedom: float
    inference_kind: str
    coefficient_names: tuple[str, ...]
    cell_means: dict[str, float]
    n_observations: int
    n_clusters: int | None = None

PARALLEL_TRENDS = (
    "Parallel trends (counterfactual stability): absent treatment, treated and "
    "control units would have evolved with the same mean change over time."
)
NO_ANTICIPATION = (
    "No anticipation: treatment does not affect outcomes in pre-treatment periods."
)
DID_SUTVA = (
    "SUTVA within cohort-period cells: no spillovers between groups or periods."
)
SIGNIFICANCE_NOT_CAUSALITY = (
    "A statistically significant DiD coefficient does not by itself establish "
    "a causal effect. Identification requires substantive support for the "
    "parallel-trends assumption and a valid research design."
)


@dataclass(frozen=True)
class DidPanelData:
    """Long-format panel: one row per unit-period observation.

    ``treatment_group`` is 1 for treated units and 0 for controls.
    ``post_period`` is 1 after policy onset and 0 in pre-treatment periods.
    ``time_index`` optionally orders calendar time for parallel-trend tests.
    ``unit_id`` identifies units for cluster-robust inference when supplied.
    """

    treatment_group: tuple[int, ...]
    post_period: tuple[int, ...]
    outcome: tuple[float, ...]
    unit_id: tuple[int, ...] | None = None
    time_index: tuple[int, ...] | None = None


_MIN_CELL = 2


def parse_did_panel(data: DidPanelData) -> DidPanelData:
    if not isinstance(data, DidPanelData):
        raise ValidationError("data must be DidPanelData", field="data")
    treat = require_binary_treatment(data.treatment_group, field="treatment_group")
    post = require_binary_treatment(data.post_period, field="post_period")
    outcome = require_outcome_reals(data.outcome, field="outcome")
    if len(treat) != len(outcome) or len(post) != len(outcome):
        raise ValidationError(
            "treatment_group, post_period, and outcome must align",
            field="data",
        )
    unit_id: tuple[int, ...] | None = None
    if data.unit_id is not None:
        if len(data.unit_id) != len(outcome):
            raise ValidationError("unit_id length must match outcome", field="unit_id")
        unit_id = tuple(int(value) for value in data.unit_id)
    time_index: tuple[int, ...] | None = None
    if data.time_index is not None:
        time_index = _require_time_index(data.time_index, field="time_index")
        if len(time_index) != len(outcome):
            raise ValidationError(
                "time_index length must match outcome",
                field="time_index",
            )
    _require_four_cells(treat, post)
    if unit_id is not None:
        _check_unit_group_consistency(treat, unit_id)
    return DidPanelData(
        treatment_group=treat,
        post_period=post,
        outcome=outcome,
        unit_id=unit_id,
        time_index=time_index,
    )


def _require_time_index(values: object, *, field: str) -> tuple[int, ...]:
    if not isinstance(values, (list, tuple)):
        raise ValidationError(f"{field} must be a sequence", field=field)
    out: list[int] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValidationError(f"{field}[{index}] must be an integer", field=field)
        out.append(value)
    return tuple(out)


def _require_four_cells(treat: Sequence[int], post: Sequence[int]) -> None:
    counts = {(1, 1): 0, (1, 0): 0, (0, 1): 0, (0, 0): 0}
    for t, p in zip(treat, post, strict=True):
        counts[t, p] += 1
    for label, count in counts.items():
        if count < _MIN_CELL:
            raise ValidationError(
                f"cell treated={label[0]}, post={label[1]} needs at least "
                f"{_MIN_CELL} observations (has {count})",
                field="data",
            )


def _check_unit_group_consistency(treat: Sequence[int], unit_id: Sequence[int]) -> None:
    groups: dict[int, set[int]] = {}
    for t, unit in zip(treat, unit_id, strict=True):
        groups.setdefault(unit, set()).add(t)
    for unit, values in groups.items():
        if len(values) > 1:
            raise ValidationError(
                f"unit_id {unit} appears in multiple treatment groups",
                field="unit_id",
            )


def cell_means(data: DidPanelData) -> dict[str, float]:
    buckets: dict[str, list[float]] = {
        "treated_pre": [],
        "treated_post": [],
        "control_pre": [],
        "control_post": [],
    }
    keys = {
        (1, 0): "treated_pre",
        (1, 1): "treated_post",
        (0, 0): "control_pre",
        (0, 1): "control_post",
    }
    for t, p, y in zip(
        data.treatment_group,
        data.post_period,
        data.outcome,
        strict=True,
    ):
        buckets[keys[t, p]].append(y)
    return {name: sum(values) / len(values) for name, values in buckets.items()}


def did_att_from_cells(means: Mapping[str, float]) -> float:
    """2x2 DiD contrast: differential change in the treated group (ATT)."""
    return (means["treated_post"] - means["treated_pre"]) - (
        means["control_post"] - means["control_pre"]
    )


def build_interaction_column(
    treatment_group: Sequence[int],
    post_period: Sequence[int],
) -> list[float]:
    return [float(t * p) for t, p in zip(treatment_group, post_period, strict=True)]


def fit_did_ols(data: DidPanelData) -> OlsFit:
    interaction = build_interaction_column(data.treatment_group, data.post_period)
    predictors = [
        [float(t) for t in data.treatment_group],
        [float(p) for p in data.post_period],
        interaction,
    ]
    response = list(data.outcome)
    return fit_ols(response, predictors, include_intercept=True)


def _interaction_index(fit: OlsFit) -> int:
    for index, name in enumerate(fit.coefficient_names):
        if name == "x3":
            return index
    return len(fit.coefficient_names) - 1


def cluster_robust_covariance(
    design: np.ndarray,
    residuals: np.ndarray,
    clusters: np.ndarray,
) -> np.ndarray:
    gram = design.T @ design
    bread = np.linalg.inv(gram)
    meat = np.zeros((design.shape[1], design.shape[1]))
    for cluster_id in np.unique(clusters):
        mask = clusters == cluster_id
        score = design[mask].T @ residuals[mask]
        meat += np.outer(score, score)
    n, k = design.shape[0], design.shape[1]
    g = len(np.unique(clusters))
    if g <= 1:
        raise ValidationError(
            "cluster-robust inference requires at least two clusters",
            field="unit_id",
        )
    adjustment = (g / (g - 1)) * ((n - 1) / max(n - k, 1))
    return cast_covariance(adjustment * bread @ meat @ bread)


def cast_covariance(matrix: np.ndarray) -> np.ndarray:
    return np.asarray(matrix, dtype=float)


def _float_list(value: object, *, field: str) -> list[float]:
    if not isinstance(value, list):
        raise ValidationError(f"{field} must be a list", field=field)
    return [float(item) for item in value]


def _float_field(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{field} must be numeric", field=field)
    return float(value)


def did_coefficient_inference(
    data: DidPanelData,
    *,
    confidence_level: float = 0.95,
    cluster_by_unit: bool = True,
) -> DidInference:
    fit = fit_did_ols(data)
    index = _interaction_index(fit)
    design = np.asarray(fit.design_matrix, dtype=float)
    residuals = np.asarray(fit.residuals, dtype=float)
    n_clusters: int | None = None
    if data.unit_id is not None and cluster_by_unit:
        clusters = np.asarray(data.unit_id, dtype=int)
        covariance = cluster_robust_covariance(design, residuals, clusters)
        n_clusters = len(np.unique(clusters))
        df = float(n_clusters - 1)
        inference_kind = "cluster_robust_by_unit"
    else:
        classic = ols_inference(fit, confidence_level=confidence_level)
        se_list = _float_list(classic["standard_errors"], field="standard_errors")
        covariance = np.diag([value**2 for value in se_list])
        df = _float_field(
            classic["residual_degrees_of_freedom"],
            field="residual_degrees_of_freedom",
        )
        inference_kind = "homoskedastic_ols"
    coefficient = float(fit.coefficients[index])
    standard_error = math.sqrt(float(covariance[index, index]))
    if standard_error <= 0.0:
        raise ValidationError(
            "DiD interaction standard error is undefined",
            field="data",
        )
    t_stat = coefficient / standard_error
    distribution = StudentT(df)
    p_value = 2.0 * distribution.sf(abs(t_stat))
    p_value = max(0.0, min(1.0, p_value))
    critical = distribution.ppf(0.5 + confidence_level / 2.0)
    margin = critical * standard_error
    interval = ConfidenceInterval(
        lower=coefficient - margin,
        upper=coefficient + margin,
        level=confidence_level,
    )
    return DidInference(
        att_estimate=coefficient,
        standard_error=standard_error,
        t_statistic=t_stat,
        p_value=p_value,
        confidence_interval=interval,
        degrees_of_freedom=df,
        inference_kind=inference_kind,
        coefficient_names=fit.coefficient_names,
        cell_means=cell_means(data),
        n_observations=fit.n_observations,
        n_clusters=n_clusters,
    )


def standard_did_assumptions() -> tuple[str, ...]:
    return (
        SUTVA,
        CONSISTENCY,
        PARALLEL_TRENDS,
        NO_ANTICIPATION,
        SIGNIFICANCE_NOT_CAUSALITY,
    )


def crude_post_difference(data: DidPanelData) -> dict[str, object]:
    """Naive treated-minus-control contrast in the post period only."""
    treated = [
        y
        for t, p, y in zip(
            data.treatment_group,
            data.post_period,
            data.outcome,
            strict=True,
        )
        if t == 1 and p == 1
    ]
    control = [
        y
        for t, p, y in zip(
            data.treatment_group,
            data.post_period,
            data.outcome,
            strict=True,
        )
        if t == 0 and p == 1
    ]
    if not treated or not control:
        return {"value": None}
    mean_t = sum(treated) / len(treated)
    mean_c = sum(control) / len(control)
    return {
        "value": mean_t - mean_c,
        "treated_mean_post": mean_t,
        "control_mean_post": mean_c,
        "note": "Not adjusted for pre-period level differences.",
    }


def did_statistical_result(
    algorithm_name: str,
    *,
    inference: DidInference,
    alpha: float,
    warnings: Sequence[str] = (),
    diagnostics: Mapping[str, object] | None = None,
) -> StatisticalTestResult:
    att = inference.att_estimate
    p_value = inference.p_value
    interval = inference.confidence_interval
    df = inference.degrees_of_freedom
    assumptions = standard_did_assumptions()
    rejects = p_value < alpha
    interpretation = (
        f"DiD interaction estimate = {att:.6g} (ATT under parallel trends). "
        f"At alpha={alpha}, {'reject' if rejects else 'do not reject'} "
        f"H0: no differential change (p_value={p_value:.6g}). "
        f"{SIGNIFICANCE_NOT_CAUSALITY}"
    )
    evidence = {
        "estimand_name": "ATT",
        CausalEvidenceKind.CAUSAL_ESTIMAND.value: {
            "name": "ATT",
            "value": att,
        },
        CausalEvidenceKind.OBSERVED_ASSOCIATION.value: (
            crude_post_difference_from_cell_means(inference.cell_means)
        ),
        CausalEvidenceKind.IDENTIFYING_ASSUMPTION.value: assumptions,
        CausalEvidenceKind.ESTIMATOR.value: {
            "implemented": True,
            "name": algorithm_name,
            "description": (
                "Two-way fixed-effects style regression Y ~ treat + post + treat*post."
            ),
            "inference": {
                "standard_error": inference.standard_error,
                "inference_kind": inference.inference_kind,
            },
        },
        "treatment_group": "1=treated cohort, 0=control cohort",
        "pre_period": "post_period == 0",
        "post_period": "post_period == 1",
        "cell_means": inference.cell_means,
    }
    meta = {"evidence": evidence, "identifies_causal_effect": False}
    if diagnostics:
        meta["diagnostics"] = dict(diagnostics)
    all_warnings = list(warnings)
    if inference.n_clusters is not None and inference.n_clusters < 20:
        all_warnings.append(
            f"Cluster-robust inference with {inference.n_clusters} clusters "
            "may have distorted finite-sample size and interval coverage."
        )
    if inference.t_statistic != 0.0 and p_value == 0.0:
        all_warnings.append(
            "Student-t tail probability underflowed below float64 precision; "
            "reported p_value is 0.0."
        )
    return StatisticalTestResult(
        algorithm_name=algorithm_name,
        statistic=inference.t_statistic,
        p_value=p_value,
        degrees_of_freedom=(df,),
        effect_size=EffectSize(name="did_att", value=att),
        confidence_interval=interval,
        sample_size=inference.n_observations,
        assumptions=assumptions,
        null_hypothesis=(
            "No differential post-versus-pre change (DiD interaction is zero)."
        ),
        alternative_hypothesis=(
            "Treated units experience a different post-versus-pre change."
        ),
        diagnostics={} if diagnostics is None else dict(diagnostics),
        warnings=tuple(all_warnings),
        interpretation=interpretation,
        metadata=meta,
    )


def crude_post_difference_from_cell_means(
    means: Mapping[str, float],
) -> dict[str, object]:
    if "treated_post" not in means or "control_post" not in means:
        return {"value": None}
    return {
        "value": means["treated_post"] - means["control_post"],
        "treated_mean_post": means["treated_post"],
        "control_mean_post": means["control_post"],
        "note": "Not adjusted for pre-period level differences.",
    }


def pre_period_rows(data: DidPanelData) -> DidPanelData | None:
    indices = [i for i, p in enumerate(data.post_period) if p == 0]
    if not indices:
        return None
    return DidPanelData(
        treatment_group=tuple(data.treatment_group[i] for i in indices),
        post_period=tuple(data.post_period[i] for i in indices),
        outcome=tuple(data.outcome[i] for i in indices),
        unit_id=(
            tuple(data.unit_id[i] for i in indices)
            if data.unit_id is not None
            else None
        ),
        time_index=(
            tuple(data.time_index[i] for i in indices)
            if data.time_index is not None
            else None
        ),
    )


def center_time_index(values: Sequence[int]) -> list[float]:
    mean = sum(values) / len(values)
    return [float(value - mean) for value in values]


def unique_sorted_times(values: Sequence[int]) -> tuple[int, ...]:
    return tuple(sorted({*values}))