"""Confidence level validation for correlation intervals."""

from __future__ import annotations

from stat_engine.core.errors import ValidationError


def require_confidence_level(level: object) -> float:
    if isinstance(level, bool) or not isinstance(level, (int, float)):
        raise ValidationError("level must be a real number", field="level")
    value = float(level)
    if not 0.0 < value < 1.0:
        raise ValidationError("level must be between 0 and 1", field="level")
    return value