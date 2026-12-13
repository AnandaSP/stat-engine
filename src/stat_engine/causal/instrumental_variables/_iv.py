"""Instrumental-variable data, 2SLS estimation, and stated assumptions."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from stat_engine.causal._causal import (
    CONSISTENCY,
    SUTVA,
    CausalEvidenceKind,
    require_outcome_reals,
)
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import (
    AnalysisResult,
    ConfidenceInterval,
    StatisticalTestResult,
)
from stat_engine.distributions.continuous.student_t import StudentT
from stat_engine.regression.linear._ols import (
    OlsFit,
    build_design_matrix,
    fit_ols,
)

_MIN_OBS = 5
_WEAK_F_THRESHOLD = 10.0


RELEVANCE = (
    "Relevance (first stage): instruments are correlated with the endogenous "
    "treatment after conditioning on controls. This is testable from the "
    "first-stage regression."
)
EXCLUSION_RESTRICTION = (
    "Exclusion restriction: instruments affect the outcome only through the "
    "endogenous treatment. This assumption is not implied by the data and "
    "cannot be verified by these algorithms alone."
)
EXOGENEITY = (
    "Instrument exogeneity: instruments are uncorrelated with structural "
    "outcome errors conditional on controls (informally, instruments are "
    "as-if randomly assigned)."
)
MONOTONICITY_LATE = (
    "For binary instruments and binary treatment, the IV/Wald estimand is "
    "often interpreted as a local average treatment effect (LATE) for "
    "compliers when monotonicity and exclusion also hold."
)
HOMOGENEOUS_LINEAR = (
    "With a continuous treatment, 2SLS identifies a causal slope only under "
    "linearity and constant marginal effects in the structural equation."
)
IV_SIGNIFICANCE_NOT_CAUSALITY = (
    "Statistical significance of the 2SLS coefficient does not establish "
    "causal identification without substantive support for relevance and, "
    "especially, the exclusion restriction."
)


@dataclass(frozen=True)
class InstrumentalVariableData:
    """Single-equation IV setup.

    ``endogenous`` is the endogenous regressor (treatment intensity).
    ``instruments`` are one or more instrument columns.
    ``controls`` are exogenous covariates in both stages (optional).
    """

    outcome: tuple[float, ...]
    endogenous: tuple[float, ...]
    instruments: tuple[tuple[float, ...], ...]
    controls: tuple[tuple[float, ...], ...] | None = None


@dataclass(frozen=True)
class FirstStageDiagnostics:
    r_squared: float
    adjusted_r_squared: float
    f_statistic: float
    f_denominator_df: float
    instrument_names: tuple[str, ...]
    weak_instrument_warning: bool
    n_observations: int


@dataclass(frozen=True)
class TwoStageLeastSquaresFit:
    endogenous_coefficient: float
    endogenous_standard_error: float
    t_statistic: float
    p_value: float
    confidence_interval: ConfidenceInterval
    degrees_of_freedom: float
    coefficients: tuple[float, ...]
    coefficient_names: tuple[str, ...]
    first_stage: FirstStageDiagnostics
    ols_endogenous_coefficient: float | None
    n_observations: int


def parse_iv_data(data: InstrumentalVariableData) -> InstrumentalVariableData:
    if not isinstance(data, InstrumentalVariableData):
        raise ValidationError(
            "data must be InstrumentalVariableData",
            field="data",
        )
    outcome = require_outcome_reals(data.outcome, field="outcome")
    endog = require_outcome_reals(data.endogenous, field="endogenous")
    if len(endog) != len(outcome):
        raise ValidationError(
            "endogenous must match outcome length",
            field="endogenous",
        )
    if not data.instruments:
        raise ValidationError(
            "at least one instrument column is required",
            field="instruments",
        )
    z_cols: list[tuple[float, ...]] = []
    for index, column in enumerate(data.instruments):
        col = require_outcome_reals(column, field=f"instruments[{index}]")
        if len(col) != len(outcome):
            raise ValidationError(
                "each instrument column must match outcome length",
                field=f"instruments[{index}]",
            )
        z_cols.append(col)
    controls: tuple[tuple[float, ...], ...] | None = None
    if data.controls is not None:
        if len(data.controls) == 0:
            controls = ()
        else:
            c_cols: list[tuple[float, ...]] = []
            for index, column in enumerate(data.controls):
                col = require_outcome_reals(column, field=f"controls[{index}]")
                if len(col) != len(outcome):
                    raise ValidationError(
                        "each control column must match outcome length",
                        field=f"controls[{index}]",
                    )
                c_cols.append(col)
            controls = tuple(c_cols)
    if len(outcome) < _MIN_OBS:
        raise ValidationError(
            f"need at least {_MIN_OBS} observations for IV",
            field="outcome",
        )
    return InstrumentalVariableData(
        outcome=outcome,
        endogenous=endog,
        instruments=tuple(z_cols),
        controls=controls,
    )


def _list_controls(data: InstrumentalVariableData) -> list[list[float]]:
    if not data.controls:
        return []
    return [list(column) for column in data.controls]


def _instrument_predictors(data: InstrumentalVariableData) -> list[list[float]]:
    return [list(column) for column in data.instruments] + _list_controls(data)


def _instrument_names(data: InstrumentalVariableData) -> tuple[str, ...]:
    names = tuple(f"instrument_{index + 1}" for index in range(len(data.instruments)))
    if data.controls:
        names = names + tuple(
            f"control_{index + 1}" for index in range(len(data.controls))
        )
    return names


def first_stage_diagnostics(data: InstrumentalVariableData) -> FirstStageDiagnostics:
    sample = parse_iv_data(data)
    fit = fit_ols(
        list(sample.endogenous),
        _instrument_predictors(sample),
        include_intercept=True,
    )
    if sample.controls:
        restricted = fit_ols(
            list(sample.endogenous),
            _list_controls(sample),
            include_intercept=True,
        )
    else:
        y = np.asarray(sample.endogenous, dtype=float)
        mean = float(np.mean(y))
        residuals = y - mean
        restricted = OlsFit(
            coefficient_names=("intercept",),
            coefficients=(mean,),
            fitted_values=tuple(mean for _ in y),
            residuals=tuple(float(value) for value in residuals),
            sse=float(np.dot(residuals, residuals)),
            sst=fit.sst,
            ssr=fit.sst - float(np.dot(residuals, residuals)),
            r_squared=0.0,
            adjusted_r_squared=0.0,
            n_observations=fit.n_observations,
            n_parameters=1,
            response_mean=mean,
            design_matrix=tuple((float(value),) for value in np.ones(len(y))),
        )
    q = len(sample.instruments)
    df_num = q
    df_den = fit.n_observations - fit.n_parameters
    if df_den <= 0.0 or restricted.sse <= 0.0:
        f_stat = 0.0
    else:
        f_stat = ((restricted.sse - fit.sse) / df_num) / (fit.sse / df_den)
        f_stat = max(f_stat, 0.0)
    return FirstStageDiagnostics(
        r_squared=fit.r_squared,
        adjusted_r_squared=fit.adjusted_r_squared,
        f_statistic=f_stat,
        f_denominator_df=df_den,
        instrument_names=tuple(
            f"instrument_{index + 1}"
            for index in range(len(sample.instruments))
        ),
        weak_instrument_warning=f_stat < _WEAK_F_THRESHOLD,
        n_observations=fit.n_observations,
    )


def fit_two_stage_least_squares(
    data: InstrumentalVariableData,
    *,
    confidence_level: float = 0.95,
) -> TwoStageLeastSquaresFit:
    sample = parse_iv_data(data)
    first_stage = fit_ols(
        list(sample.endogenous),
        _instrument_predictors(sample),
        include_intercept=True,
    )
    d_hat = list(first_stage.fitted_values)
    structural_predictors = [d_hat] + _list_controls(sample)
    names = ["endogenous_fitted"] + [
        f"control_{index + 1}" for index in range(len(_list_controls(sample)))
    ]
    ols_bench = fit_ols(
        list(sample.outcome),
        [list(sample.endogenous)] + _list_controls(sample),
        include_intercept=True,
    )
    y = np.asarray(sample.outcome, dtype=float)
    x_actual = build_design_matrix(
        [list(sample.endogenous)] + _list_controls(sample),
        include_intercept=True,
    )
    x_hat = build_design_matrix(structural_predictors, include_intercept=True)
    xz = x_hat.T @ x_hat
    xzy = x_hat.T @ y
    coefficients = np.linalg.solve(xz, xzy)
    fitted_structural = x_actual @ coefficients
    residuals = y - fitted_structural
    n, k = x_actual.shape
    df = n - k
    if df <= 0:
        raise ValidationError(
            "insufficient degrees of freedom for 2SLS",
            field="data",
        )
    sigma2 = float(np.dot(residuals, residuals) / df)
    covariance = sigma2 * np.linalg.inv(xz)
    endog_index = 1
    se = math.sqrt(max(float(covariance[endog_index, endog_index]), 0.0))
    coef = float(coefficients[endog_index])
    if se <= 0.0:
        t_stat = 0.0
        p_value = 1.0
    else:
        t_stat = coef / se
        dist = StudentT(float(df))
        p_value = 2.0 * dist.sf(abs(t_stat))
        p_value = max(0.0, min(1.0, p_value))
    critical = StudentT(float(df)).ppf(0.5 + confidence_level / 2.0)
    interval = ConfidenceInterval(
        lower=coef - critical * se,
        upper=coef + critical * se,
        level=confidence_level,
    )
    ols_coef = None
    for index, name in enumerate(ols_bench.coefficient_names):
        if index == 1 and name != "intercept":
            ols_coef = float(ols_bench.coefficients[index])
            break
    if ols_coef is None and len(ols_bench.coefficients) > 1:
        ols_coef = float(ols_bench.coefficients[1])
    fs = first_stage_diagnostics(sample)
    return TwoStageLeastSquaresFit(
        endogenous_coefficient=coef,
        endogenous_standard_error=se,
        t_statistic=t_stat,
        p_value=p_value,
        confidence_interval=interval,
        degrees_of_freedom=df,
        coefficients=tuple(float(value) for value in coefficients),
        coefficient_names=("intercept", *names),
        first_stage=fs,
        ols_endogenous_coefficient=ols_coef,
        n_observations=n,
    )


def standard_iv_assumptions() -> tuple[str, ...]:
    return (
        SUTVA,
        CONSISTENCY,
        EXOGENEITY,
        RELEVANCE,
        EXCLUSION_RESTRICTION,
        HOMOGENEOUS_LINEAR,
        MONOTONICITY_LATE,
        IV_SIGNIFICANCE_NOT_CAUSALITY,
    )


def iv_estimand_description(*, binary_wald: bool = False) -> str:
    if binary_wald:
        return (
            "Wald/IV ratio estimand for a binary instrument and binary "
            "endogenous treatment (complier LATE under standard conditions)."
        )
    return (
        "2SLS estimand: causal effect of a one-unit change in the "
        "endogenous treatment in the linear structural model."
    )


def iv_analysis_evidence(
    fit: TwoStageLeastSquaresFit,
    *,
    estimand_description: str,
    first_stage: FirstStageDiagnostics,
) -> dict[str, object]:
    return {
        "estimand_name": "IV_structural_endogenous",
        CausalEvidenceKind.CAUSAL_ESTIMAND.value: {
            "name": "IV endogenous effect",
            "value": fit.endogenous_coefficient,
            "description": estimand_description,
        },
        CausalEvidenceKind.OBSERVED_ASSOCIATION.value: {
            "value": fit.ols_endogenous_coefficient,
            "estimator": "ols_naive",
            "note": "OLS treats endogenous treatment as exogenous.",
        },
        CausalEvidenceKind.IDENTIFYING_ASSUMPTION.value: standard_iv_assumptions(),
        CausalEvidenceKind.ESTIMATOR.value: {
            "implemented": True,
            "name": "two_stage_least_squares",
            "description": (
                "Linear 2SLS with homoskedastic standard errors."
            ),
        },
        "exclusion_restricted_validated": False,
        "relevance_diagnostics": {
            "first_stage_f": first_stage.f_statistic,
            "first_stage_r_squared": first_stage.r_squared,
            "weak_instrument_rule_f10": _WEAK_F_THRESHOLD,
            "weak_instrument_flag": first_stage.weak_instrument_warning,
        },
    }


def iv_statistical_result(
    algorithm_name: str,
    *,
    fit: TwoStageLeastSquaresFit,
    estimand_description: str,
    alpha: float,
    warnings: Sequence[str] = (),
    extra_diagnostics: Mapping[str, object] | None = None,
) -> StatisticalTestResult:
    assumptions = standard_iv_assumptions()
    rejects = fit.p_value < alpha
    interpretation = (
        f"2SLS endogenous coefficient = {fit.endogenous_coefficient:.6g} "
        f"(SE = {fit.endogenous_standard_error:.6g}). "
        f"At alpha={alpha}, {'reject' if rejects else 'do not reject'} "
        f"H0: no structural effect (p_value={fit.p_value:.6g}). "
        f"{IV_SIGNIFICANCE_NOT_CAUSALITY} "
        f"{EXCLUSION_RESTRICTION}"
    )
    diagnostics = dict(extra_diagnostics or {})
    diagnostics.update(
        {
            "first_stage_f": fit.first_stage.f_statistic,
            "first_stage_r_squared": fit.first_stage.r_squared,
            "weak_instrument": fit.first_stage.weak_instrument_warning,
        }
    )
    evidence = iv_analysis_evidence(
        fit,
        estimand_description=estimand_description,
        first_stage=fit.first_stage,
    )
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
        sample_size=fit.n_observations,
        assumptions=assumptions,
        null_hypothesis="Structural coefficient on the endogenous regressor is zero.",
        alternative_hypothesis="Non-zero causal slope on the endogenous regressor.",
        diagnostics=diagnostics,
        warnings=tuple(all_warnings),
        interpretation=interpretation,
        metadata={
            "evidence": evidence,
            "identifies_causal_effect": False,
        },
    )


def iv_diagnostics_result(
    algorithm_name: str,
    *,
    data: InstrumentalVariableData,
    fit: TwoStageLeastSquaresFit | None = None,
) -> AnalysisResult:
    first = first_stage_diagnostics(data)
    warnings: list[str] = []
    if first.weak_instrument_warning:
        warnings.append(
            f"First-stage F = {first.f_statistic:.3g} is below the rule-of-thumb "
            f"threshold {_WEAK_F_THRESHOLD}; instruments may be weak."
        )
    warnings.append(EXCLUSION_RESTRICTION)
    relevance = {
        "first_stage_f_statistic": first.f_statistic,
        "first_stage_r_squared": first.r_squared,
        "adjusted_r_squared": first.adjusted_r_squared,
        "f_denominator_df": first.f_denominator_df,
        "instruments_tested": first.instrument_names,
        "relevance_supported": not first.weak_instrument_warning,
        "interpretation": (
            "Large first-stage F supports relevance; small F suggests weak "
            "instruments and unstable IV estimates."
        ),
    }
    exclusion = {
        "validated_by_this_module": False,
        "requirement": EXCLUSION_RESTRICTION,
        "overidentification_note": (
            "Sargan/Hansen J tests for overidentifying restrictions are not "
            "implemented in this release."
        ),
    }
    strength = {
        "rule_of_thumb_f_greater_than": _WEAK_F_THRESHOLD,
        "observed_f": first.f_statistic,
        "classification": (
            "weak" if first.weak_instrument_warning else "not_weak_by_f_rule"
        ),
    }
    estimand = {
        "description": iv_estimand_description(),
        "ols_vs_iv": (
            None
            if fit is None
            else {
                "ols_coefficient": fit.ols_endogenous_coefficient,
                "iv_coefficient": fit.endogenous_coefficient,
                "note": (
                    "Divergence suggests endogeneity; IV relies on exclusions."
                ),
            }
        ),
    }
    evidence: dict[str, object] = {
        "relevance": relevance,
        "exclusion_restriction": exclusion,
        "instrument_strength": strength,
        "estimand_interpretation": estimand,
        CausalEvidenceKind.IDENTIFYING_ASSUMPTION.value: standard_iv_assumptions(),
    }
    return AnalysisResult(
        algorithm_name=algorithm_name,
        interpretation=None,
        warnings=tuple(warnings),
        metadata={"evidence": evidence, "n_observations": first.n_observations},
    )


def wald_iv_binary(
    outcome: Sequence[float],
    endogenous: Sequence[int],
    instrument: Sequence[int],
) -> float | None:
    """Wald ratio for one binary Z and one binary D."""
    def means(z_val: int) -> tuple[float, float] | None:
        ys = [
            y
            for z, d, y in zip(instrument, endogenous, outcome, strict=True)
            if z == z_val
        ]
        ds = [
            d
            for z, d in zip(instrument, endogenous, strict=True)
            if z == z_val
        ]
        if not ys:
            return None
        return sum(ys) / len(ys), sum(ds) / len(ds)
    z1 = means(1)
    z0 = means(0)
    if z1 is None or z0 is None:
        return None
    delta_y = z1[0] - z0[0]
    delta_d = z1[1] - z0[1]
    if abs(delta_d) < 1e-12:
        return None
    return delta_y / delta_d