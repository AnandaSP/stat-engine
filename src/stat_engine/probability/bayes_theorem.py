"""Bayes' theorem for one hypothesis and one piece of evidence.

The definition used here is

    P(H | E) = P(E | H) P(H) / P(E)

``P(E)`` may be supplied directly. It may also be recovered from the
complement by the law of total probability:

    P(E) = P(E | H) P(H) + P(E | not H) P(not H)

When both are supplied they must agree within an absolute tolerance of
``1e-12``.

Assumptions: the prior, the likelihood, and any complement likelihood are
finite probabilities. The evidence, once known, must be positive and must
lie between ``P(E | H) P(H)`` and ``P(E | H) P(H) + P(not H)``, up to that
same tolerance. A value inside the tolerance band is moved onto that
interval before the division, so the posterior stays in ``[0, 1]``.

This is one application of the theorem. It does not update a belief
repeatedly, sample a posterior, or fit a Bayesian regression.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import StatEngineError, ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.probability._probability import (
    PROBABILITY_TOLERANCE,
    exceeds,
    falls_short,
    require_probability,
)


@dataclass(frozen=True)
class BayesData:
    """Inputs for one application of Bayes' theorem.

    ``prior`` is ``P(H)`` and ``likelihood`` is ``P(E | H)``. Supply
    ``evidence`` as ``P(E)``, or ``likelihood_complement`` as
    ``P(E | not H)``, or both when they describe the same evidence.
    """

    prior: object
    likelihood: object
    evidence: object = None
    likelihood_complement: object = None


class BayesTheorem(Algorithm[BayesData, AnalysisResult]):
    """Posterior probability of one hypothesis given evidence.

    ``metadata["posterior"]`` is ``P(H | E)``. ``metadata["evidence_source"]``
    is ``"given"`` when ``P(E)`` was supplied and ``"total_probability"``
    when it was computed from the complement only.
    """

    name = "bayes_theorem"

    def validate(self, data: BayesData) -> None:
        """Raise ``ValidationError`` when Bayes' theorem cannot be applied."""
        resolve_bayes(data)

    def execute(self, data: BayesData) -> AnalysisResult:
        """Return ``P(H | E)`` for input that has already been validated."""
        resolved = resolve_bayes(data)
        metadata: dict[str, object] = {
            "posterior": resolved.posterior,
            "prior": resolved.prior,
            "likelihood": resolved.likelihood,
            "evidence": resolved.evidence,
            "evidence_source": resolved.evidence_source,
        }
        if resolved.likelihood_complement is not None:
            metadata["likelihood_complement"] = resolved.likelihood_complement
        return AnalysisResult(algorithm_name=self.name, metadata=metadata)


@dataclass(frozen=True)
class _ResolvedBayes:
    posterior: float
    prior: float
    likelihood: float
    evidence: float
    evidence_source: str
    likelihood_complement: float | None


def resolve_bayes(data: object) -> _ResolvedBayes:
    """Apply Bayes' theorem and return the posterior and the terms used."""
    if not isinstance(data, BayesData):
        raise ValidationError("data must be a BayesData", field="data")
    prior = require_probability(data.prior, field="prior")
    likelihood = require_probability(data.likelihood, field="likelihood")
    evidence = _optional_probability(data.evidence, field="evidence")
    complement = _optional_probability(
        data.likelihood_complement,
        field="likelihood_complement",
    )
    if evidence is None and complement is None:
        raise ValidationError(
            "evidence or a complement likelihood is required",
            field="evidence",
        )

    joint = likelihood * prior
    computed = None
    if complement is not None:
        computed = math.fsum((joint, complement * (1.0 - prior)))
    if evidence is not None and computed is not None:
        if abs(evidence - computed) > PROBABILITY_TOLERANCE:
            raise ValidationError(
                "evidence does not match the law of total probability",
                field="evidence",
            )

    if evidence is not None:
        evidence_value = _project_evidence(evidence, joint=joint, prior=prior)
        source = "given"
    else:
        if computed is None:
            raise StatEngineError("Bayes evidence was not computed")
        evidence_value = computed
        source = "total_probability"
    if not math.isfinite(evidence_value) or evidence_value <= 0.0:
        raise ValidationError(
            "Bayes theorem is undefined when the evidence has probability 0",
            field="evidence",
        )
    posterior = joint / evidence_value
    if not math.isfinite(posterior) or posterior < 0.0 or posterior > 1.0:
        raise StatEngineError("posterior probability is outside the unit interval")
    return _ResolvedBayes(
        posterior=float(posterior),
        prior=prior,
        likelihood=likelihood,
        evidence=float(evidence_value),
        evidence_source=source,
        likelihood_complement=complement,
    )


def _optional_probability(value: object, *, field: str) -> float | None:
    if value is None:
        return None
    return require_probability(value, field=field)


def _project_evidence(evidence: float, *, joint: float, prior: float) -> float:
    """Move evidence onto the interval implied by the likelihood and prior."""
    if evidence <= 0.0:
        raise ValidationError(
            "Bayes theorem is undefined when the evidence has probability 0",
            field="evidence",
        )
    upper = joint + (1.0 - prior)
    if falls_short(evidence, joint):
        raise ValidationError(
            "evidence is smaller than the joint of the hypothesis and evidence",
            field="evidence",
        )
    if exceeds(evidence, upper):
        raise ValidationError(
            "evidence is larger than the likelihood and the prior allow",
            field="evidence",
        )
    if evidence < joint:
        return joint
    if evidence > upper:
        return upper
    return evidence
