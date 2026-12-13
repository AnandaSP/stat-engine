"""Immutable results returned by algorithms."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import cast

from stat_engine.core._json import FrozenJSON, JSONValue, freeze_mapping, thaw_json
from stat_engine.core.errors import ValidationError, require_text, require_texts


@dataclass(frozen=True)
class EffectSize:
    """A named effect size.

    ``name`` identifies the measure, such as ``"cohen_d"`` or ``"odds_ratio"``.
    ``value`` is the computed magnitude and may be negative.
    """

    name: str
    value: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "name",
            require_text(self.name, field="effect_size.name"),
        )
        object.__setattr__(
            self,
            "value",
            _require_real(self.value, field="effect_size.value"),
        )

    def to_dict(self) -> dict[str, JSONValue]:
        """Return a JSON-compatible representation."""
        return {"name": self.name, "value": self.value}


@dataclass(frozen=True)
class ConfidenceInterval:
    """A two-sided confidence interval.

    ``level`` is the confidence level, such as ``0.95``, not a percentage.
    """

    lower: float
    upper: float
    level: float

    def __post_init__(self) -> None:
        lower = _require_real(self.lower, field="confidence_interval.lower")
        upper = _require_real(self.upper, field="confidence_interval.upper")
        level = _require_real(self.level, field="confidence_interval.level")
        if lower > upper:
            raise ValidationError(
                "confidence_interval lower must be less than or equal to upper",
                field="confidence_interval",
            )
        if not 0.0 < level < 1.0:
            raise ValidationError(
                "confidence_interval level must be between 0 and 1",
                field="confidence_interval.level",
            )
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        object.__setattr__(self, "level", level)

    def to_dict(self) -> dict[str, JSONValue]:
        """Return a JSON-compatible representation."""
        return {"lower": self.lower, "upper": self.upper, "level": self.level}


@dataclass(frozen=True)
class AnalysisResult:
    """Result returned by an algorithm that is not necessarily a hypothesis test.

    ``metadata`` holds JSON-compatible extras and is checked when the result
    is built. Nested sequences are stored as tuples so the result cannot be
    changed after construction. Use :meth:`to_dict` for a JSON document.
    """

    algorithm_name: str
    warnings: Sequence[str] = ()
    interpretation: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "algorithm_name",
            require_text(self.algorithm_name, field="algorithm_name"),
        )
        object.__setattr__(
            self,
            "warnings",
            require_texts(self.warnings, field="warnings"),
        )
        object.__setattr__(
            self,
            "interpretation",
            _optional_text(self.interpretation, field="interpretation"),
        )
        object.__setattr__(
            self,
            "metadata",
            freeze_mapping(self.metadata, field="metadata"),
        )

    def to_dict(self) -> dict[str, JSONValue]:
        """Return a JSON-compatible representation."""
        metadata = cast(Mapping[str, FrozenJSON], self.metadata)
        return {
            "algorithm_name": self.algorithm_name,
            "warnings": list(self.warnings),
            "interpretation": self.interpretation,
            "metadata": {key: thaw_json(value) for key, value in metadata.items()},
        }


@dataclass(frozen=True)
class StatisticalTestResult(AnalysisResult):
    """Result of a hypothesis test or another inferential procedure.

    Every inferential field is optional. A permutation test may set
    ``p_value`` and leave ``degrees_of_freedom`` empty. A confidence
    interval procedure may set ``confidence_interval`` and leave ``p_value``
    unset. Algorithms that do not perform inference should return
    :class:`AnalysisResult` instead.

    Hypothesis tests may also set ``null_hypothesis``, ``alternative_hypothesis``,
    and ``diagnostics``. ``test_name`` in :meth:`to_dict` mirrors
    ``algorithm_name``.
    """

    statistic: float | None = None
    p_value: float | None = None
    degrees_of_freedom: Sequence[float] = ()
    effect_size: EffectSize | None = None
    confidence_interval: ConfidenceInterval | None = None
    sample_size: int | None = None
    assumptions: Sequence[str] = ()
    null_hypothesis: str | None = None
    alternative_hypothesis: str | None = None
    diagnostics: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self,
            "statistic",
            _optional_real(self.statistic, field="statistic"),
        )
        object.__setattr__(self, "p_value", _optional_probability(self.p_value))
        object.__setattr__(
            self,
            "degrees_of_freedom",
            _degrees_of_freedom(self.degrees_of_freedom),
        )
        if self.effect_size is not None and not isinstance(
            self.effect_size, EffectSize
        ):
            raise ValidationError(
                "effect_size must be an EffectSize",
                field="effect_size",
            )
        if self.confidence_interval is not None and not isinstance(
            self.confidence_interval, ConfidenceInterval
        ):
            raise ValidationError(
                "confidence_interval must be a ConfidenceInterval",
                field="confidence_interval",
            )
        object.__setattr__(
            self,
            "sample_size",
            _optional_sample_size(self.sample_size),
        )
        object.__setattr__(
            self,
            "assumptions",
            require_texts(self.assumptions, field="assumptions"),
        )
        object.__setattr__(
            self,
            "null_hypothesis",
            _optional_text(self.null_hypothesis, field="null_hypothesis"),
        )
        object.__setattr__(
            self,
            "alternative_hypothesis",
            _optional_text(
                self.alternative_hypothesis,
                field="alternative_hypothesis",
            ),
        )
        object.__setattr__(
            self,
            "diagnostics",
            freeze_mapping(self.diagnostics, field="diagnostics"),
        )

    @property
    def test_name(self) -> str:
        """Return the registered name of the procedure that produced this result."""
        return self.algorithm_name

    def to_dict(self) -> dict[str, JSONValue]:
        """Return a JSON-compatible representation."""
        base = super().to_dict()
        effect_size = None
        if self.effect_size is not None:
            effect_size = self.effect_size.to_dict()
        interval = None
        if self.confidence_interval is not None:
            interval = self.confidence_interval.to_dict()
        diagnostics = cast(Mapping[str, FrozenJSON], self.diagnostics)
        return {
            "algorithm_name": base["algorithm_name"],
            "test_name": self.test_name,
            "null_hypothesis": self.null_hypothesis,
            "alternative_hypothesis": self.alternative_hypothesis,
            "statistic": self.statistic,
            "p_value": self.p_value,
            "degrees_of_freedom": list(self.degrees_of_freedom),
            "effect_size": effect_size,
            "confidence_interval": interval,
            "sample_size": self.sample_size,
            "assumptions": list(self.assumptions),
            "diagnostics": {
                key: thaw_json(value) for key, value in diagnostics.items()
            },
            "warnings": base["warnings"],
            "interpretation": base["interpretation"],
            "metadata": base["metadata"],
        }


def _optional_text(value: object, *, field: str) -> str | None:
    if value is None:
        return None
    return require_text(value, field=field)


def _require_real(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{field} must be a real number", field=field)
    if not math.isfinite(value):
        raise ValidationError(f"{field} must be finite", field=field)
    return float(value)


def _optional_real(value: object, *, field: str) -> float | None:
    if value is None:
        return None
    return _require_real(value, field=field)


def _optional_probability(value: object) -> float | None:
    if value is None:
        return None
    probability = _require_real(value, field="p_value")
    if not 0.0 <= probability <= 1.0:
        raise ValidationError("p_value must be between 0 and 1", field="p_value")
    return probability


def _optional_sample_size(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError("sample_size must be an integer", field="sample_size")
    if value < 1:
        raise ValidationError("sample_size must be at least 1", field="sample_size")
    return value


def _degrees_of_freedom(values: object) -> tuple[float, ...]:
    if isinstance(values, str) or not isinstance(values, Sequence):
        raise ValidationError(
            "degrees_of_freedom must be a sequence of numbers",
            field="degrees_of_freedom",
        )
    converted: list[float] = []
    for index, value in enumerate(values):
        number = _require_real(value, field=f"degrees_of_freedom[{index}]")
        if number < 0:
            raise ValidationError(
                "degrees_of_freedom must be non-negative",
                field=f"degrees_of_freedom[{index}]",
            )
        converted.append(number)
    return tuple(converted)
