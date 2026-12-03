"""Average treatment effect on the controls (ATC) estimand."""

from __future__ import annotations

from stat_engine.causal._causal import (
    CONSISTENCY,
    POSITIVITY,
    SUTVA,
    ObservedCausalSample,
    causal_estimand_result,
    parse_observed_causal_sample,
)
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult


def _mean_ite_on_controls(
    treatment: tuple[int, ...],
    y0: tuple[float, ...],
    y1: tuple[float, ...],
) -> float | None:
    effects = [
        b - a
        for t, a, b in zip(treatment, y0, y1, strict=True)
        if t == 0
    ]
    if not effects:
        return None
    return sum(effects) / len(effects)


def _observed_control_vs_treated_mean(
    treatment: tuple[int, ...],
    outcome: tuple[float, ...],
) -> dict[str, object]:
    treated = [y for t, y in zip(treatment, outcome, strict=True) if t == 1]
    control = [y for t, y in zip(treatment, outcome, strict=True) if t == 0]
    if not control:
        return {"value": None, "control_mean": None, "n_control": 0}
    mean_c = sum(control) / len(control)
    mean_t = sum(treated) / len(treated) if treated else None
    return {
        "value": mean_t - mean_c if mean_t is not None else -mean_c,
        "control_mean": mean_c,
        "treated_mean": mean_t,
        "n_control": len(control),
        "n_treated": len(treated),
        "note": "Treated mean is not a counterfactual for the controls.",
    }


class ATCEstimand(Algorithm[ObservedCausalSample, AnalysisResult]):
    """Define ``E[Y(1) - Y(0) | T = 0]``."""

    name = "atc_estimand"

    def validate(self, data: ObservedCausalSample) -> None:
        parse_observed_causal_sample(data)

    def execute(self, data: ObservedCausalSample) -> AnalysisResult:
        sample = parse_observed_causal_sample(data)
        association = _observed_control_vs_treated_mean(
            sample.treatment,
            sample.outcome,
        )
        estimand: float | None = None
        warnings: list[str] = []
        if (
            sample.potential_outcome_0 is not None
            and sample.potential_outcome_1 is not None
        ):
            estimand = _mean_ite_on_controls(
                sample.treatment,
                sample.potential_outcome_0,
                sample.potential_outcome_1,
            )
        else:
            warnings.append(
                "ATC is not point-identified from factual outcomes alone "
                "without a control-specific identification strategy."
            )
        control_count = sum(1 for t in sample.treatment if t == 0)
        if control_count == 0:
            warnings.append("No control units; ATC is undefined on this sample.")
        assumptions = [
            SUTVA,
            CONSISTENCY,
            POSITIVITY,
            "Weak unconfoundedness for the controls: Y(1) ⟂ T | covariates.",
        ]
        return causal_estimand_result(
            self.name,
            estimand_name="ATC",
            estimand_value=estimand,
            observed_association=association,
            identifying_assumptions=assumptions,
            estimator_note=(
                "Control-group weighting or imputation estimators belong in a "
                "later module."
            ),
            warnings=warnings,
            extra_evidence={"population_parameter": "E[Y(1) - Y(0) | T = 0]"},
        )