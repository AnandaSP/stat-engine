"""Potential-outcomes notation and unit-level effects."""

from __future__ import annotations

from dataclasses import dataclass

from stat_engine.causal._causal import (
    CONSISTENCY,
    SUTVA,
    CausalEvidenceKind,
    align_lengths,
    require_binary_treatment,
    require_outcome_reals,
)
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult


@dataclass(frozen=True)
class PotentialOutcomesUnit:
    """One unit with factual treatment and optional potential outcomes."""

    treatment: int
    outcome: float
    potential_outcome_0: float | None = None
    potential_outcome_1: float | None = None


@dataclass(frozen=True)
class PotentialOutcomesPopulation:
    """Finite population of units in the potential-outcomes framework."""

    units: tuple[PotentialOutcomesUnit, ...]


def factual_outcome(unit: PotentialOutcomesUnit) -> float:
    return unit.outcome


def counterfactual_outcome(
    unit: PotentialOutcomesUnit,
    *,
    treatment: int,
) -> float | None:
    if treatment == 0:
        return unit.potential_outcome_0
    if treatment == 1:
        return unit.potential_outcome_1
    raise ValidationError("treatment must be 0 or 1", field="treatment")


def individual_treatment_effect(unit: PotentialOutcomesUnit) -> float | None:
    if unit.potential_outcome_0 is None or unit.potential_outcome_1 is None:
        return None
    return unit.potential_outcome_1 - unit.potential_outcome_0


def population_from_observed(
    treatment: tuple[int, ...],
    outcome: tuple[float, ...],
    *,
    y0: tuple[float, ...] | None = None,
    y1: tuple[float, ...] | None = None,
) -> PotentialOutcomesPopulation:
    units: list[PotentialOutcomesUnit] = []
    for index, (t, y) in enumerate(zip(treatment, outcome, strict=True)):
        u0 = y0[index] if y0 is not None else None
        u1 = y1[index] if y1 is not None else None
        units.append(
            PotentialOutcomesUnit(
                treatment=t,
                outcome=y,
                potential_outcome_0=u0,
                potential_outcome_1=u1,
            )
        )
    return PotentialOutcomesPopulation(units=tuple(units))


class PotentialOutcomesSummary(Algorithm[PotentialOutcomesPopulation, AnalysisResult]):
    """Summarize a finite population under the potential-outcomes model.

    Returns unit-level individual effects when both potentials are known.
    This is a structural summary, not an estimator from partially observed data.
    """

    name = "potential_outcomes_summary"

    def validate(self, data: PotentialOutcomesPopulation) -> None:
        if not isinstance(data, PotentialOutcomesPopulation):
            raise ValidationError(
                "data must be PotentialOutcomesPopulation",
                field="data",
            )
        if not data.units:
            raise ValidationError("population must be non-empty", field="units")
        for index, unit in enumerate(data.units):
            if unit.treatment not in (0, 1):
                raise ValidationError(
                    f"units[{index}].treatment must be 0 or 1",
                    field=f"units[{index}].treatment",
                )

    def execute(self, data: PotentialOutcomesPopulation) -> AnalysisResult:
        ite_values: list[float] = []
        consistency_holds = True
        for unit in data.units:
            ite = individual_treatment_effect(unit)
            if ite is not None:
                ite_values.append(ite)
                expected = counterfactual_outcome(unit, treatment=unit.treatment)
                if expected is not None and expected != unit.outcome:
                    consistency_holds = False
        evidence: dict[str, object] = {
            CausalEvidenceKind.CAUSAL_ESTIMAND.value: {
                "individual_effects_known": bool(ite_values),
                "mean_individual_effect": (
                    sum(ite_values) / len(ite_values) if ite_values else None
                ),
            },
            CausalEvidenceKind.IDENTIFYING_ASSUMPTION.value: (
                SUTVA,
                CONSISTENCY,
            ),
            "n_units": len(data.units),
            "consistency_with_potentials": consistency_holds,
        }
        warnings: list[str] = []
        if not ite_values:
            warnings.append(
                "Potential outcomes are not fully observed; individual effects "
                "are not identified from this input alone."
            )
        return AnalysisResult(
            algorithm_name=self.name,
            interpretation=None,
            warnings=tuple(warnings),
            metadata={"evidence": evidence},
        )


def summarize_from_tuples(
    treatment: object,
    outcome: object,
    *,
    y0: object | None = None,
    y1: object | None = None,
) -> AnalysisResult:
    """Convenience wrapper building a population from parallel sequences."""
    t = require_binary_treatment(treatment, field="treatment")
    y = require_outcome_reals(outcome, field="outcome")
    align_lengths(t, y, field="data")
    py0 = require_outcome_reals(y0, field="potential_outcome_0") if y0 else None
    py1 = require_outcome_reals(y1, field="potential_outcome_1") if y1 else None
    population = population_from_observed(t, y, y0=py0, y1=py1)
    return PotentialOutcomesSummary().run(population)