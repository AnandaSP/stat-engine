"""Average treatment effect (ATE) estimand."""

from __future__ import annotations

from stat_engine.causal._causal import (
    CONSISTENCY,
    POSITIVITY,
    SUTVA,
    UNCONFOUNDEDNESS,
    ObservedCausalSample,
    causal_estimand_result,
    mean_potential_difference,
    observed_mean_difference,
    parse_observed_causal_sample,
)
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult


class ATEEstimand(Algorithm[ObservedCausalSample, AnalysisResult]):
    """Define and optionally evaluate ``E[Y(1) - Y(0)]``.

    When potential outcomes are supplied (synthetic complete data), the
  causal estimand is computed exactly. Otherwise only the factual association
    ``E[Y|T=1] - E[Y|T=0]`` is reported under
    :class:`~stat_engine.causal._causal.CausalEvidenceKind.OBSERVED_ASSOCIATION`.
    No propensity-score or regression estimator is implemented here.
    """

    name = "ate_estimand"

    def validate(self, data: ObservedCausalSample) -> None:
        parse_observed_causal_sample(data)

    def execute(self, data: ObservedCausalSample) -> AnalysisResult:
        sample = parse_observed_causal_sample(data)
        association = observed_mean_difference(sample.treatment, sample.outcome)
        estimand: float | None = None
        warnings: list[str] = []
        if (
            sample.potential_outcome_0 is not None
            and sample.potential_outcome_1 is not None
        ):
            estimand = mean_potential_difference(
                sample.potential_outcome_0,
                sample.potential_outcome_1,
            )
        else:
            warnings.append(
                "Potential outcomes are latent; reported mean difference is "
                "observed association, not identified as ATE without further "
                "assumptions."
            )
        if association["value"] is not None and estimand is not None:
            if association["value"] != estimand:
                warnings.append(
                    "Observed treatment-control mean difference differs from "
                    "the ATE; confounding or selection may explain the gap."
                )
        assumptions = [SUTVA, CONSISTENCY, POSITIVITY, UNCONFOUNDEDNESS]
        return causal_estimand_result(
            self.name,
            estimand_name="ATE",
            estimand_value=estimand,
            observed_association=association,
            identifying_assumptions=assumptions,
            estimator_note=(
                "Adjust for a valid backdoor set or use an experimental "
                "estimator; not implemented in this module."
            ),
            warnings=warnings,
            extra_evidence={"population_parameter": "E[Y(1) - Y(0)]"},
        )