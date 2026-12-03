"""Conditional average treatment effect (CATE) estimand."""

from __future__ import annotations

from dataclasses import dataclass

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
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult


@dataclass(frozen=True)
class ConditionalCausalSample:
    """Factual data with a discrete covariate level for conditioning."""

    treatment: tuple[int, ...]
    outcome: tuple[float, ...]
    covariate: tuple[str, ...]
    condition_value: str
    potential_outcome_0: tuple[float, ...] | None = None
    potential_outcome_1: tuple[float, ...] | None = None


def parse_conditional_sample(data: ConditionalCausalSample) -> ConditionalCausalSample:
    if not isinstance(data, ConditionalCausalSample):
        raise ValidationError(
            "data must be ConditionalCausalSample",
            field="data",
        )
    if not isinstance(data.condition_value, str) or not data.condition_value.strip():
        raise ValidationError(
            "condition_value must be a non-empty string",
            field="condition_value",
        )
    treatment = require_binary_treatment(data.treatment, field="treatment")
    outcome = require_outcome_reals(data.outcome, field="outcome")
    if not isinstance(data.covariate, (list, tuple)) or len(data.covariate) != len(
        treatment
    ):
        raise ValidationError(
            "covariate must align with treatment length",
            field="covariate",
        )
    align_lengths(treatment, outcome, field="data")
    cov = tuple(str(value) for value in data.covariate)
    y0 = None
    y1 = None
    if data.potential_outcome_0 is not None:
        y0 = require_outcome_reals(
            data.potential_outcome_0,
            field="potential_outcome_0",
        )
        if len(y0) != len(treatment):
            raise ValidationError(
                "potential_outcome_0 length must match treatment",
                field="potential_outcome_0",
            )
    if data.potential_outcome_1 is not None:
        y1 = require_outcome_reals(
            data.potential_outcome_1,
            field="potential_outcome_1",
        )
        if len(y1) != len(treatment):
            raise ValidationError(
                "potential_outcome_1 length must match treatment",
                field="potential_outcome_1",
            )
    if (y0 is None) ^ (y1 is None):
        raise ValidationError(
            "supply both potential outcomes or neither",
            field="potential_outcomes",
        )
    return ConditionalCausalSample(
        treatment=treatment,
        outcome=outcome,
        potential_outcome_0=y0,
        potential_outcome_1=y1,
        covariate=cov,
        condition_value=data.condition_value.strip(),
    )


def _subset_indices(covariate: tuple[str, ...], value: str) -> list[int]:
    return [index for index, level in enumerate(covariate) if level == value]


class CATEEstimand(Algorithm[ConditionalCausalSample, AnalysisResult]):
    """Define ``E[Y(1) - Y(0) | X = x]`` for a discrete level ``x``."""

    name = "cate_estimand"

    def validate(self, data: ConditionalCausalSample) -> None:
        parse_conditional_sample(data)

    def execute(self, data: ConditionalCausalSample) -> AnalysisResult:
        sample = parse_conditional_sample(data)
        indices = _subset_indices(sample.covariate, sample.condition_value)
        warnings: list[str] = []
        if not indices:
            warnings.append(
                f"No units with covariate level {sample.condition_value!r}."
            )
        sub_t = tuple(sample.treatment[i] for i in indices)
        sub_y = tuple(sample.outcome[i] for i in indices)
        treated = [y for t, y in zip(sub_t, sub_y, strict=True) if t == 1]
        control = [y for t, y in zip(sub_t, sub_y, strict=True) if t == 0]
        association_value: float | None = None
        if treated and control:
            mean_t = sum(treated) / len(treated)
            mean_c = sum(control) / len(control)
            association_value = mean_t - mean_c
        association = {
            "value": association_value,
            "condition": sample.condition_value,
            "n_stratum": len(indices),
            "n_treated": len(treated),
            "n_control": len(control),
        }
        estimand: float | None = None
        if (
            sample.potential_outcome_0 is not None
            and sample.potential_outcome_1 is not None
            and indices
        ):
            effects = [
                sample.potential_outcome_1[i] - sample.potential_outcome_0[i]
                for i in indices
            ]
            estimand = sum(effects) / len(effects)
        else:
            warnings.append(
                "CATE is not identified from stratum-specific factual means "
                "without conditional unconfoundedness and a designed estimator."
            )
        assumptions = [
            SUTVA,
            CONSISTENCY,
            POSITIVITY,
            UNCONFOUNDEDNESS + " within the stated covariate stratum.",
        ]
        evidence = {
            "estimand_name": "CATE",
            CausalEvidenceKind.CAUSAL_ESTIMAND.value: {
                "name": "CATE",
                "value": estimand,
                "condition": sample.condition_value,
            },
            CausalEvidenceKind.OBSERVED_ASSOCIATION.value: association,
            CausalEvidenceKind.IDENTIFYING_ASSUMPTION.value: tuple(assumptions),
            CausalEvidenceKind.ESTIMATOR.value: {
                "implemented": False,
                "description": (
                    "Causal forests or outcome regression by subgroup are "
                    "not implemented in this module."
                ),
            },
            "population_parameter": f"E[Y(1) - Y(0) | X = {sample.condition_value!r}]",
        }
        return AnalysisResult(
            algorithm_name=self.name,
            interpretation=None,
            warnings=tuple(warnings),
            metadata={"evidence": evidence},
        )