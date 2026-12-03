"""Shared causal-inference types and result builders.

This layer separates what is observed in data from what is targeted
causally, which assumptions identify that target, and which estimators
could estimate it (estimators live in later phases).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult


class CausalEvidenceKind(str, Enum):
    """Role of a quantity in a causal analysis."""

    OBSERVED_ASSOCIATION = "observed_association"
    CAUSAL_ESTIMAND = "causal_estimand"
    IDENTIFYING_ASSUMPTION = "identifying_assumption"
    ESTIMATOR = "estimator"


# Standard assumptions named in metadata; not all apply to every estimand.
SUTVA = (
    "Stable unit treatment value assumption (SUTVA): no interference between "
    "units and one version of each treatment level."
)
CONSISTENCY = (
    "Consistency: observed outcome equals the potential outcome at the "
    "received treatment level."
)
POSITIVITY = (
    "Positivity: each unit has positive probability of every treatment "
    "level under consideration."
)
UNCONFOUNDEDNESS = (
    "Conditional unconfoundedness: treatment is independent of potential "
    "outcomes given observed covariates."
)
RANDOMIZATION = "Random assignment of treatment (implies unconfoundedness)."
IGNORABILITY = (
    "Treatment assignment is ignorable given the adjustment set (no "
    "unblocked backdoor paths after conditioning)."
)


def require_binary_treatment(values: object, *, field: str) -> tuple[int, ...]:
    """Return a non-empty tuple of treatment indicators in {0, 1}."""
    if not isinstance(values, (list, tuple)):
        raise ValidationError(f"{field} must be a sequence", field=field)
    if len(values) == 0:
        raise ValidationError(f"{field} must be non-empty", field=field)
    out: list[int] = []
    for index, value in enumerate(values):
        if value not in (0, 1):
            raise ValidationError(
                f"{field}[{index}] must be 0 or 1",
                field=f"{field}[{index}]",
            )
        out.append(int(value))
    return tuple(out)


def require_outcome_reals(values: object, *, field: str) -> tuple[float, ...]:
    """Return a non-empty tuple of finite outcome values."""
    if not isinstance(values, (list, tuple)):
        raise ValidationError(f"{field} must be a sequence", field=field)
    if len(values) == 0:
        raise ValidationError(f"{field} must be non-empty", field=field)
    out: list[float] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValidationError(
                f"{field}[{index}] must be a real number",
                field=f"{field}[{index}]",
            )
        number = float(value)
        if not number == number or number in (float("inf"), float("-inf")):
            raise ValidationError(
                f"{field}[{index}] must be finite",
                field=f"{field}[{index}]",
            )
        out.append(number)
    return tuple(out)


def align_lengths(
    treatment: Sequence[int],
    outcome: Sequence[float],
    *,
    field: str,
) -> None:
    if len(treatment) != len(outcome):
        raise ValidationError(
            "treatment and outcome must have equal length",
            field=field,
        )


def observed_mean_difference(
    treatment: Sequence[int],
    outcome: Sequence[float],
) -> dict[str, object]:
    """Crude association ``E[Y | T=1] - E[Y | T=0]`` from factual data only."""
    treated = [y for t, y in zip(treatment, outcome, strict=True) if t == 1]
    control = [y for t, y in zip(treatment, outcome, strict=True) if t == 0]
    if not treated or not control:
        return {
            "value": None,
            "treated_mean": None,
            "control_mean": None,
            "n_treated": len(treated),
            "n_control": len(control),
        }
    mean_t = sum(treated) / len(treated)
    mean_c = sum(control) / len(control)
    return {
        "value": mean_t - mean_c,
        "treated_mean": mean_t,
        "control_mean": mean_c,
        "n_treated": len(treated),
        "n_control": len(control),
    }


def mean_potential_difference(
    y0: Sequence[float],
    y1: Sequence[float],
) -> float:
    """Population mean ``E[Y(1) - Y(0)]`` when both potentials are observed."""
    if len(y0) != len(y1):
        raise ValidationError(
            "potential_outcome_0 and potential_outcome_1 must match in length",
            field="potential_outcomes",
        )
    if len(y0) == 0:
        raise ValidationError("potential outcomes must be non-empty", field="y0")
    return sum(b - a for a, b in zip(y0, y1, strict=True)) / len(y0)


@dataclass(frozen=True)
class ObservedCausalSample:
    """Factual treatment and outcome for one finite sample."""

    treatment: tuple[int, ...]
    outcome: tuple[float, ...]
    potential_outcome_0: tuple[float, ...] | None = None
    potential_outcome_1: tuple[float, ...] | None = None


def parse_observed_causal_sample(data: object) -> ObservedCausalSample:
    """Parse algorithm input into an :class:`ObservedCausalSample`."""
    if not isinstance(data, ObservedCausalSample):
        raise ValidationError(
            "data must be ObservedCausalSample",
            field="data",
        )
    treatment = require_binary_treatment(data.treatment, field="treatment")
    outcome = require_outcome_reals(data.outcome, field="outcome")
    align_lengths(treatment, outcome, field="data")
    y0: tuple[float, ...] | None = None
    y1: tuple[float, ...] | None = None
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
    return ObservedCausalSample(
        treatment=treatment,
        outcome=outcome,
        potential_outcome_0=y0,
        potential_outcome_1=y1,
    )


def causal_estimand_result(
    algorithm_name: str,
    *,
    estimand_name: str,
    estimand_value: float | None,
    observed_association: Mapping[str, object],
    identifying_assumptions: Sequence[str],
    estimator_note: str,
    warnings: Sequence[str] = (),
    extra_evidence: Mapping[str, object] | None = None,
) -> AnalysisResult:
    """Build a result that separates association, estimand, assumptions, estimator."""
    evidence: dict[str, object] = {
        "estimand_name": estimand_name,
        CausalEvidenceKind.CAUSAL_ESTIMAND.value: {
            "name": estimand_name,
            "value": estimand_value,
        },
        CausalEvidenceKind.OBSERVED_ASSOCIATION.value: dict(observed_association),
        CausalEvidenceKind.IDENTIFYING_ASSUMPTION.value: tuple(identifying_assumptions),
        CausalEvidenceKind.ESTIMATOR.value: {
            "implemented": False,
            "description": estimator_note,
        },
    }
    if extra_evidence:
        evidence.update(dict(extra_evidence))
    return AnalysisResult(
        algorithm_name=algorithm_name,
        interpretation=None,
        warnings=tuple(warnings),
        metadata={"evidence": evidence},
    )