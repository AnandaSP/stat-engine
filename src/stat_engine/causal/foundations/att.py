"""Average treatment effect on the treated (ATT) estimand."""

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


def _mean_ite_on_treated(
    treatment: tuple[int, ...],
    y0: tuple[float, ...],
    y1: tuple[float, ...],
) -> float | None:
    effects = [
        b - a
        for t, a, b in zip(treatment, y0, y1, strict=True)
        if t == 1
    ]
    if not effects:
        return None
    return sum(effects) / len(effects)


def _observed_treated_vs_control_mean(
    treatment: tuple[int, ...],
    outcome: tuple[float, ...],
) -> dict[str, object]:
    treated = [y for t, y in zip(treatment, outcome, strict=True) if t == 1]
    control = [y for t, y in zip(treatment, outcome, strict=True) if t == 0]
    if not treated:
        return {"value": None, "treated_mean": None, "n_treated": 0}
    mean_t = sum(treated) / len(treated)
    mean_c = sum(control) / len(control) if control else None
    return {
        "value": mean_t - mean_c if mean_c is not None else mean_t,
        "treated_mean": mean_t,
        "control_mean": mean_c,
        "n_treated": len(treated),
        "n_control": len(control),
        "note": "Untreated mean is not a counterfactual for the treated.",
    }


class ATTEstimand(Algorithm[ObservedCausalSample, AnalysisResult]):
    """Define ``E[Y(1) - Y(0) | T = 1]``.

    Oracle evaluation requires both potential outcomes. The naive comparison of
    treated factual outcomes to control factual outcomes is reported separately
    as observed association.
    """

    name = "att_estimand"

    def validate(self, data: ObservedCausalSample) -> None:
        parse_observed_causal_sample(data)

    def execute(self, data: ObservedCausalSample) -> AnalysisResult:
        sample = parse_observed_causal_sample(data)
        association = _observed_treated_vs_control_mean(
            sample.treatment,
            sample.outcome,
        )
        estimand: float | None = None
        warnings: list[str] = []
        if (
            sample.potential_outcome_0 is not None
            and sample.potential_outcome_1 is not None
        ):
            estimand = _mean_ite_on_treated(
                sample.treatment,
                sample.potential_outcome_0,
                sample.potential_outcome_1,
            )
        else:
            warnings.append(
                "ATT is not point-identified from factual outcomes alone "
                "without a treated-specific identification strategy."
            )
        treated_count = sum(1 for t in sample.treatment if t == 1)
        if treated_count == 0:
            warnings.append("No treated units; ATT is undefined on this sample.")
        assumptions = [
            SUTVA,
            CONSISTENCY,
            POSITIVITY,
            "Weak unconfoundedness for the treated: Y(0) ⟂ T | covariates.",
        ]
        return causal_estimand_result(
            self.name,
            estimand_name="ATT",
            estimand_value=estimand,
            observed_association=association,
            identifying_assumptions=assumptions,
            estimator_note=(
                "IPW or regression on the treated requires an estimator "
                "module; not implemented here."
            ),
            warnings=warnings,
            extra_evidence={"population_parameter": "E[Y(1) - Y(0) | T = 1]"},
        )