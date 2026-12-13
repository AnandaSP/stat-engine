"""Regression discontinuity design (sharp RDD) helpers and assumptions."""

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
    AnalysisResult,
    ConfidenceInterval,
    StatisticalTestResult,
)
from stat_engine.distributions.continuous.student_t import StudentT
from stat_engine.regression.linear._ols import OlsFit, fit_ols

_MIN_LOCAL = 8
_DEFAULT_BANDWIDTH_FACTOR = 1.84


CONTINUITY = (
    "Continuity of conditional expectation: absent treatment, the outcome would "
    "be continuous at the cutoff (local randomization)."
)
NO_MANIPULATION = (
    "No precise manipulation of the running variable around the cutoff. "
    "Bunching near the cutoff undermines the design."
)
SHARP_ASSIGNMENT = (
    "Sharp RDD: treatment is a deterministic function of the running variable "
    "on the observed support."
)
LOCAL_EFFECT = (
    "The estimand is a local average treatment effect for units in a "
    "neighborhood of the cutoff, not a global average."
)
RDD_SIGNIFICANCE_NOT_CAUSALITY = (
    "A significant jump at the cutoff does not establish causality without "
    "substantive support for continuity and no manipulation."
)


@dataclass(frozen=True)
class RegressionDiscontinuityData:
    """Cross-sectional sharp RDD sample.

    ``running`` is the forcing/running variable.
    ``treatment`` may be supplied or derived as 1 if ``running >= cutoff``.
    """

    running: tuple[float, ...]
    outcome: tuple[float, ...]
    treatment: tuple[int, ...] | None = None


@dataclass(frozen=True)
class LocalRegressionDiscontinuityFit:
    local_effect: float
    standard_error: float
    t_statistic: float
    p_value: float
    confidence_interval: ConfidenceInterval
    degrees_of_freedom: float
    bandwidth: float
    cutoff: float
    n_local: int
    n_below: int
    n_above: int
    naive_jump: float | None
    placebo_cutoff: float | None = None


def require_running(values: object, *, field: str) -> tuple[float, ...]:
    return require_outcome_reals(values, field=field)


def parse_rdd_data(
    data: RegressionDiscontinuityData,
    *,
    cutoff: float,
) -> RegressionDiscontinuityData:
    if not isinstance(data, RegressionDiscontinuityData):
        raise ValidationError(
            "data must be RegressionDiscontinuityData",
            field="data",
        )
    running = require_running(data.running, field="running")
    outcome = require_outcome_reals(data.outcome, field="outcome")
    if len(running) != len(outcome):
        raise ValidationError(
            "running and outcome must have equal length",
            field="data",
        )
    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)):
        raise ValidationError("cutoff must be a real number", field="cutoff")
    if not math.isfinite(float(cutoff)):
        raise ValidationError("cutoff must be finite", field="cutoff")
    treatment: tuple[int, ...]
    if data.treatment is None:
        treatment = tuple(1 if value >= cutoff else 0 for value in running)
    else:
        treatment = require_binary_treatment(data.treatment, field="treatment")
        if len(treatment) != len(running):
            raise ValidationError(
                "treatment must match running length",
                field="treatment",
            )
        expected = tuple(1 if value >= cutoff else 0 for value in running)
        mismatches = sum(1 for a, b in zip(treatment, expected, strict=True) if a != b)
        if mismatches:
            raise ValidationError(
                "sharp assignment: treatment must equal 1[running >= cutoff]",
                field="treatment",
            )
    if len(running) < _MIN_LOCAL:
        raise ValidationError(
            f"need at least {_MIN_LOCAL} observations for RDD",
            field="running",
        )
    return RegressionDiscontinuityData(
        running=running,
        outcome=outcome,
        treatment=treatment,
    )


def default_bandwidth(
    running: Sequence[float],
    cutoff: float,
    *,
    n: int | None = None,
) -> float:
    centered = [abs(value - cutoff) for value in running]
    if not centered:
        return 1.0
    mean_c = sum(centered) / len(centered)
    variance = sum((value - mean_c) ** 2 for value in centered) / len(centered)
    sigma = math.sqrt(variance)
    sample_n = n if n is not None else len(running)
    scale = _DEFAULT_BANDWIDTH_FACTOR * sigma * (sample_n ** (-0.25))
    return float(max(scale, 1e-6))


def _float_list(value: object, *, field: str) -> list[float]:
    if not isinstance(value, list):
        raise ValidationError(f"{field} must be a list", field=field)
    return [float(item) for item in value]


def _float_field(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{field} must be numeric", field=field)
    return float(value)


def _select_local(
    running: Sequence[float],
    outcome: Sequence[float],
    treatment: Sequence[int],
    *,
    cutoff: float,
    bandwidth: float,
) -> tuple[list[float], list[float], list[int], list[float]]:
    if bandwidth <= 0.0:
        raise ValidationError("bandwidth must be positive", field="bandwidth")
    xs: list[float] = []
    ys: list[float] = []
    ts: list[int] = []
    cs: list[float] = []
    for r, y, t in zip(running, outcome, treatment, strict=True):
        centered = r - cutoff
        if abs(centered) <= bandwidth + 1e-12:
            xs.append(centered)
            ys.append(y)
            ts.append(t)
            cs.append(centered)
    return xs, ys, ts, cs


def naive_outcome_jump(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    bandwidth: float,
) -> float | None:
    below = [y for x, y in zip(xs, ys, strict=True) if x < 0.0]
    above = [y for x, y in zip(xs, ys, strict=True) if x > 0.0]
    if not below or not above:
        return None
    return sum(above) / len(above) - sum(below) / len(below)


def _treatment_index(fit: OlsFit) -> int:
    for index, name in enumerate(fit.coefficient_names):
        if name == "x2":
            return index
    raise ValidationError(
        "treatment jump coefficient not found in local RDD design",
        field="data",
    )


def _hc1_covariance(design: np.ndarray, residuals: np.ndarray) -> np.ndarray:
    n, k = design.shape
    df = n - k
    if df <= 0:
        raise ValidationError(
            "insufficient degrees of freedom for local RDD inference",
            field="bandwidth",
        )
    bread = np.linalg.inv(design.T @ design)
    weighted = design * (residuals[:, None] ** 2)
    meat = weighted.T @ design
    return np.asarray((n / df) * (bread @ meat @ bread), dtype=float)


def fit_local_polynomial_rdd(
    data: RegressionDiscontinuityData,
    *,
    cutoff: float,
    bandwidth: float,
    confidence_level: float = 0.95,
    placebo_cutoff: float | None = None,
) -> LocalRegressionDiscontinuityFit:
    sample = parse_rdd_data(data, cutoff=cutoff)
    effective_cutoff = placebo_cutoff if placebo_cutoff is not None else cutoff
    if placebo_cutoff is not None:
        assignment = tuple(
            1 if r >= placebo_cutoff else 0 for r in sample.running
        )
    else:
        if sample.treatment is None:
            raise ValidationError("treatment missing after parse", field="treatment")
        assignment = sample.treatment
    xs, ys, ts, _centered = _select_local(
        sample.running,
        sample.outcome,
        assignment,
        cutoff=effective_cutoff,
        bandwidth=bandwidth,
    )
    if len(xs) < _MIN_LOCAL:
        raise ValidationError(
            "not enough observations inside the bandwidth",
            field="bandwidth",
        )
    interaction = [float(t * x) for t, x in zip(ts, xs, strict=True)]
    fit = fit_ols(
        ys,
        [xs, [float(t) for t in ts], interaction],
        include_intercept=True,
    )
    treat_index = _treatment_index(fit)
    design = np.asarray(fit.design_matrix, dtype=float)
    residuals = np.asarray(fit.residuals, dtype=float)
    n_local, n_params = design.shape
    df = float(n_local - n_params)
    hc1_cov = _hc1_covariance(design, residuals)
    coef = float(fit.coefficients[treat_index])
    se = math.sqrt(max(float(hc1_cov[treat_index, treat_index]), 0.0))
    if se <= 0.0:
        t_stat = 0.0
        p_value = 1.0
    else:
        t_stat = coef / se
        dist = StudentT(df)
        p_value = max(0.0, min(1.0, 2.0 * dist.sf(abs(t_stat))))
    critical = StudentT(df).ppf(0.5 + confidence_level / 2.0)
    margin = critical * se
    interval = ConfidenceInterval(
        lower=coef - margin,
        upper=coef + margin,
        level=confidence_level,
    )
    below = sum(1 for x in xs if x < 0.0)
    above = sum(1 for x in xs if x > 0.0)
    return LocalRegressionDiscontinuityFit(
        local_effect=coef,
        standard_error=se,
        t_statistic=t_stat,
        p_value=p_value,
        confidence_interval=interval,
        degrees_of_freedom=df,
        bandwidth=bandwidth,
        cutoff=cutoff,
        n_local=len(xs),
        n_below=below,
        n_above=above,
        naive_jump=naive_outcome_jump(xs, ys, bandwidth=bandwidth),
        placebo_cutoff=placebo_cutoff,
    )


def standard_rdd_assumptions() -> tuple[str, ...]:
    return (
        SUTVA,
        CONSISTENCY,
        SHARP_ASSIGNMENT,
        CONTINUITY,
        NO_MANIPULATION,
        LOCAL_EFFECT,
        RDD_SIGNIFICANCE_NOT_CAUSALITY,
    )


def rdd_evidence(
    fit: LocalRegressionDiscontinuityFit,
    *,
    running_assessment: Mapping[str, object] | None = None,
) -> dict[str, object]:
    crude_jump = fit.naive_jump
    return {
        "estimand_name": "LATE_at_cutoff",
        CausalEvidenceKind.CAUSAL_ESTIMAND.value: {
            "name": "Local RDD effect at cutoff",
            "value": fit.local_effect,
            "description": LOCAL_EFFECT,
        },
        CausalEvidenceKind.OBSERVED_ASSOCIATION.value: {
            "value": crude_jump,
            "estimator": "naive_mean_jump",
            "note": "Unadjusted mean difference across cutoff in window.",
        },
        CausalEvidenceKind.IDENTIFYING_ASSUMPTION.value: standard_rdd_assumptions(),
        CausalEvidenceKind.ESTIMATOR.value: {
            "implemented": True,
            "name": "local_linear_sharp_rdd",
            "description": (
                "Local linear regression with rectangular (uniform) kernel, "
                "treatment-by-running interaction, and HC1 robust standard errors."
            ),
            "kernel": "rectangular_uniform",
            "bandwidth_rule": "heuristic_1.84_sd_abs_centered_n_minus_quarter",
            "standard_error_type": "hc1_heteroskedasticity_robust",
            "bandwidth": fit.bandwidth,
            "cutoff": fit.cutoff,
        },
        "running_variable": "running",
        "treatment_assignment": "1[running >= cutoff] unless overridden",
        "local_sample": {
            "n_local": fit.n_local,
            "n_below_cutoff": fit.n_below,
            "n_above_cutoff": fit.n_above,
        },
        "running_diagnostics": running_assessment or {},
    }


def rdd_statistical_result(
    algorithm_name: str,
    *,
    fit: LocalRegressionDiscontinuityFit,
    alpha: float,
    warnings: Sequence[str] = (),
    diagnostics: Mapping[str, object] | None = None,
) -> StatisticalTestResult:
    assumptions = standard_rdd_assumptions()
    rejects = fit.p_value < alpha
    interpretation = (
        f"Local RDD effect at cutoff = {fit.local_effect:.6g} "
        f"(bandwidth={fit.bandwidth:.6g}, SE={fit.standard_error:.6g}). "
        f"At alpha={alpha}, {'reject' if rejects else 'do not reject'} "
        f"H0: no jump (p_value={fit.p_value:.6g}). "
        f"{RDD_SIGNIFICANCE_NOT_CAUSALITY}"
    )
    running_diag = diagnostics or {}
    evidence = rdd_evidence(fit, running_assessment=running_diag)
    all_warnings = list(warnings)
    if fit.t_statistic != 0.0 and fit.p_value == 0.0:
        all_warnings.append(
            "Student-t tail probability underflowed below float64 precision; "
            "reported p_value is 0.0."
        )
    return StatisticalTestResult(
        algorithm_name=algorithm_name,
        statistic=fit.t_statistic,
        p_value=fit.p_value,
        degrees_of_freedom=(fit.degrees_of_freedom,),
        confidence_interval=fit.confidence_interval,
        sample_size=fit.n_local,
        assumptions=assumptions,
        null_hypothesis="No outcome discontinuity at the cutoff.",
        alternative_hypothesis="Outcome jumps at the cutoff in the local window.",
        diagnostics=dict(running_diag),
        warnings=tuple(all_warnings),
        interpretation=interpretation,
        metadata={
            "evidence": evidence,
            "identifies_causal_effect": False,
        },
    )


def density_bunching_screen(
    running: Sequence[float],
    cutoff: float,
    *,
    bandwidth: float,
) -> dict[str, object]:
    """Coarse McCrary-style screen: counts below vs above near the cutoff."""
    below = sum(
        1
        for value in running
        if cutoff - bandwidth <= value < cutoff
    )
    above = sum(
        1
        for value in running
        if cutoff < value <= cutoff + bandwidth
    )
    total = below + above
    share_below = below / total if total else None
    suspicious = (
        total >= 10
        and share_below is not None
        and (share_below < 0.25 or share_below > 0.75)
    )
    return {
        "counts_below_cutoff": below,
        "counts_above_cutoff": above,
        "share_below": share_below,
        "manipulation_suspected": suspicious,
        "note": "Heuristic only; formal density tests are not implemented.",
    }


def rdd_diagnostics_payload(
    data: RegressionDiscontinuityData,
    *,
    cutoff: float,
    bandwidth: float,
    fit: LocalRegressionDiscontinuityFit | None = None,
) -> dict[str, object]:
    sample = parse_rdd_data(data, cutoff=cutoff)
    bunching = density_bunching_screen(sample.running, cutoff, bandwidth=bandwidth)
    discontinuity = {
        "local_linear_effect": fit.local_effect if fit else None,
        "naive_jump": fit.naive_jump if fit else None,
        "bandwidth": bandwidth,
        "cutoff": cutoff,
    }
    return {
        "density_bunching": bunching,
        "discontinuity": discontinuity,
        "assumptions_not_tested": (
            CONTINUITY,
            NO_MANIPULATION,
        ),
    }


def rdd_diagnostics_analysis(
    algorithm_name: str,
    *,
    data: RegressionDiscontinuityData,
    cutoff: float,
    bandwidth: float,
    fit: LocalRegressionDiscontinuityFit | None,
    placebo_fit: LocalRegressionDiscontinuityFit | None,
) -> AnalysisResult:
    payload = rdd_diagnostics_payload(
        data,
        cutoff=cutoff,
        bandwidth=bandwidth,
        fit=fit,
    )
    warnings: list[str] = [CONTINUITY, NO_MANIPULATION]
    bunching = payload["density_bunching"]
    if isinstance(bunching, dict) and bunching.get("manipulation_suspected"):
        warnings.append(
            "Running-variable counts are imbalanced at the cutoff; check for "
            "manipulation or bandwidth choice."
        )
    placebo = {
        "implemented": placebo_fit is not None,
        "description": (
            "Placebo cutoff away from the policy kink; expect near-zero effect "
            "if continuity holds."
        ),
        "local_effect": placebo_fit.local_effect if placebo_fit else None,
        "p_value": placebo_fit.p_value if placebo_fit else None,
    }
    if placebo_fit and abs(placebo_fit.local_effect) > 2 * placebo_fit.standard_error:
        warnings.append(
            "Placebo cutoff shows a statistically noticeable discontinuity; "
            "specification may be flawed."
        )
    evidence = {
        **payload,
        "placebo_falsification": placebo,
        CausalEvidenceKind.IDENTIFYING_ASSUMPTION.value: standard_rdd_assumptions(),
    }
    return AnalysisResult(
        algorithm_name=algorithm_name,
        interpretation=None,
        warnings=tuple(warnings),
        metadata={"evidence": evidence},
    )