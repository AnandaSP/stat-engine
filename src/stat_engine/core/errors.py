"""Errors raised when an input or contract is invalid."""

from __future__ import annotations


class StatEngineError(Exception):
    """Base class for errors raised by stat_engine."""


class ValidationError(StatEngineError):
    """Raised when an input or result field violates its contract.

    ``field`` names the offending input when one field is responsible.
    It is ``None`` when the failure is not tied to a single field.
    """

    def __init__(self, message: str, *, field: str | None = None) -> None:
        super().__init__(message)
        self.field = field

    def to_dict(self) -> dict[str, str | None]:
        """Return a JSON-compatible description of this error."""
        return {"type": "ValidationError", "message": str(self), "field": self.field}


def require_text(value: object, *, field: str) -> str:
    """Return ``value`` when it is a non-blank string."""
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field} must be a non-empty string", field=field)
    if value != value.strip():
        raise ValidationError(
            f"{field} must not have surrounding whitespace",
            field=field,
        )
    return value


def require_texts(values: object, *, field: str) -> tuple[str, ...]:
    """Return ``values`` as a tuple of non-blank strings."""
    if isinstance(values, str) or not isinstance(values, (tuple, list)):
        raise ValidationError(f"{field} must be a sequence of strings", field=field)
    texts: list[str] = []
    for index, value in enumerate(values):
        texts.append(require_text(value, field=f"{field}[{index}]"))
    return tuple(texts)
