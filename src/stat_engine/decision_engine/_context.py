"""Shared types for the rule-based recommendation engine."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import cast

from stat_engine.core._json import JSONValue, freeze_mapping, thaw_json
from stat_engine.core.errors import require_text


class CandidateKind(str, Enum):
    """What kind of capability is being suggested."""

    HYPOTHESIS_TEST = "hypothesis_test"
    ANALYSIS = "analysis"
    CLEANING = "cleaning"
    DISTRIBUTION_ANALYSIS = "distribution_analysis"
    MODEL = "model"


class ReasonStrength(str, Enum):
    """How strongly the explicit rule supports this candidate."""

    STRONG = "strong"
    MODERATE = "moderate"
    WEAK = "weak"
    EXPLORATORY = "exploratory"


class OutcomeRole(str, Enum):
    """Simplified outcome type for inference rules."""

    CONTINUOUS = "continuous"
    DISCRETE = "discrete"
    COUNT = "count"
    BINARY = "binary"
    CATEGORICAL = "categorical"
    ORDINAL = "ordinal"
    UNKNOWN = "unknown"


class SampleDesignHint(str, Enum):
    INDEPENDENT = "independent"
    PAIRED = "paired"
    REPEATED_MEASURES = "repeated_measures"
    UNKNOWN = "unknown"


_STRENGTH_CONFIDENCE: dict[ReasonStrength, float] = {
    ReasonStrength.STRONG: 0.85,
    ReasonStrength.MODERATE: 0.65,
    ReasonStrength.WEAK: 0.45,
    ReasonStrength.EXPLORATORY: 0.3,
}

_CONTINUOUS_TYPES = frozenset({"continuous", "discrete"})
_COUNT_TYPES = frozenset({"count", "discrete"})
_BINARY_TYPES = frozenset({"binary"})
_CATEGORICAL_TYPES = frozenset(
    {"nominal_categorical", "ordinal_categorical", "categorical"}
)


@dataclass(frozen=True)
class AnalysisCandidate:
    """One algorithm suggested by an explicit rule, with traceable evidence."""

    kind: CandidateKind
    algorithm_name: str
    rationale: str
    rule_id: str
    assumptions: tuple[str, ...] = ()
    detected_evidence: Mapping[str, object] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    required_inputs: tuple[str, ...] = ()
    reason_strength: ReasonStrength = ReasonStrength.MODERATE
    confidence: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "algorithm_name",
            require_text(self.algorithm_name, field="algorithm_name"),
        )
        object.__setattr__(
            self,
            "rationale",
            require_text(self.rationale, field="rationale"),
        )
        object.__setattr__(
            self,
            "rule_id",
            require_text(self.rule_id, field="rule_id"),
        )
        object.__setattr__(
            self,
            "detected_evidence",
            freeze_mapping(self.detected_evidence, field="detected_evidence"),
        )
        if self.confidence is None:
            object.__setattr__(
                self,
                "confidence",
                _STRENGTH_CONFIDENCE[self.reason_strength],
            )
        else:
            confidence = float(self.confidence)
            if not 0.0 <= confidence <= 1.0:
                raise ValueError("confidence must be between 0 and 1")
            object.__setattr__(self, "confidence", confidence)

    def to_dict(self) -> dict[str, JSONValue]:
        from stat_engine.core._json import FrozenJSON

        evidence = self.detected_evidence
        return {
            "kind": self.kind.value,
            "algorithm_name": self.algorithm_name,
            "rationale": self.rationale,
            "rule_id": self.rule_id,
            "assumptions": list(self.assumptions),
            "detected_evidence": {
                key: thaw_json(cast(FrozenJSON, value))
                for key, value in evidence.items()
            },
            "warnings": list(self.warnings),
            "required_inputs": list(self.required_inputs),
            "reason_strength": self.reason_strength.value,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class DecisionContext:
    """Inputs consumed by selectors. No implicit inference beyond supplied data."""

    dataset_profile: Mapping[str, object]
    target_column: str | None = None
    grouping_column: str | None = None
    user_question: str | None = None
    data_characteristics: Mapping[str, object] = field(default_factory=dict)
    assumption_findings: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class RecommendationBundle:
    """All candidate lists from the engine; nothing is auto-selected."""

    tests: tuple[AnalysisCandidate, ...] = ()
    analyses: tuple[AnalysisCandidate, ...] = ()
    cleaning: tuple[AnalysisCandidate, ...] = ()
    distribution_analyses: tuple[AnalysisCandidate, ...] = ()
    models: tuple[AnalysisCandidate, ...] = ()
    assumption_findings: Mapping[str, object] = field(default_factory=dict)
    engine_warnings: tuple[str, ...] = ()

    def all_candidates(self) -> tuple[AnalysisCandidate, ...]:
        return (
            self.tests
            + self.analyses
            + self.cleaning
            + self.distribution_analyses
            + self.models
        )

    def to_dict(self) -> dict[str, JSONValue]:
        from stat_engine.core._json import FrozenJSON

        findings = self.assumption_findings
        return {
            "tests": [item.to_dict() for item in self.tests],
            "analyses": [item.to_dict() for item in self.analyses],
            "cleaning": [item.to_dict() for item in self.cleaning],
            "distribution_analyses": [
                item.to_dict() for item in self.distribution_analyses
            ],
            "models": [item.to_dict() for item in self.models],
            "assumption_findings": {
                key: thaw_json(cast(FrozenJSON, value))
                for key, value in findings.items()
            },
            "engine_warnings": list(self.engine_warnings),
        }


def profile_columns(profile: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
    """Read column profile documents from a dataset profile metadata dict."""
    evidence = profile.get("evidence")
    if isinstance(evidence, Mapping):
        columns = evidence.get("columns")
        if isinstance(columns, Sequence) and not isinstance(columns, (str, bytes)):
            out: list[Mapping[str, object]] = []
            for item in columns:
                if isinstance(item, Mapping):
                    out.append(item)
            return tuple(out)
    return ()


def column_metadata(
    profile: Mapping[str, object], column_name: str
) -> Mapping[str, object] | None:
    for document in profile_columns(profile):
        meta = document.get("metadata")
        if isinstance(meta, Mapping) and meta.get("column") == column_name:
            return meta
    return None


def likely_semantic_type(
    profile: Mapping[str, object], column_name: str
) -> str | None:
    meta = column_metadata(profile, column_name)
    if meta is None:
        return None
    value = meta.get("likely_semantic_type")
    return value if isinstance(value, str) else None


def unique_count(profile: Mapping[str, object], column_name: str) -> int | None:
    meta = column_metadata(profile, column_name)
    if meta is None:
        return None
    evidence = meta.get("evidence")
    if not isinstance(evidence, Mapping):
        return None
    nested = evidence.get("signals")
    signals = nested if isinstance(nested, Mapping) else evidence
    card = signals.get("cardinality_detector")
    if not isinstance(card, Mapping):
        return None
    card_evidence = card.get("evidence")
    if not isinstance(card_evidence, Mapping):
        return None
    count = card_evidence.get("unique_count")
    return int(count) if isinstance(count, int) else None


def missing_count(profile: Mapping[str, object], column_name: str) -> int:
    meta = column_metadata(profile, column_name)
    if meta is None:
        return 0
    count = meta.get("missing_count")
    return int(count) if isinstance(count, int) else 0


def outcome_role_from_semantic(semantic: str | None) -> OutcomeRole:
    if semantic is None:
        return OutcomeRole.UNKNOWN
    if semantic in _BINARY_TYPES:
        return OutcomeRole.BINARY
    if semantic == "continuous":
        return OutcomeRole.CONTINUOUS
    if semantic == "count":
        return OutcomeRole.COUNT
    if semantic in _COUNT_TYPES:
        return OutcomeRole.DISCRETE
    if semantic == "ordinal_categorical":
        return OutcomeRole.ORDINAL
    if semantic in _CATEGORICAL_TYPES:
        return OutcomeRole.CATEGORICAL
    return OutcomeRole.UNKNOWN


def mapping_get_bool(mapping: Mapping[str, object], key: str) -> bool | None:
    value = mapping.get(key)
    if isinstance(value, bool):
        return value
    return None


def mapping_get_mapping(
    mapping: Mapping[str, object], key: str
) -> Mapping[str, object] | None:
    value = mapping.get(key)
    if isinstance(value, Mapping):
        return value
    return None