"""A suggested algorithm, separate from the code that chooses it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import cast

from stat_engine.core._json import FrozenJSON, JSONValue, freeze_mapping, thaw_json
from stat_engine.core.errors import require_text, require_texts


@dataclass(frozen=True)
class Recommendation:
    """An algorithm suggested for a later analysis step.

    ``algorithm_name`` refers to an algorithm by name. It does not point at
    an algorithm class, and it does not require a target column.
    ``parameters`` holds JSON-compatible suggested settings. ``rationale``
    says why this algorithm was suggested.
    """

    algorithm_name: str
    rationale: str
    parameters: Mapping[str, object] = field(default_factory=dict)
    warnings: Sequence[str] = ()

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
            "parameters",
            freeze_mapping(self.parameters, field="parameters"),
        )
        object.__setattr__(
            self,
            "warnings",
            require_texts(self.warnings, field="warnings"),
        )

    def to_dict(self) -> dict[str, JSONValue]:
        """Return a JSON-compatible representation."""
        parameters = cast(Mapping[str, FrozenJSON], self.parameters)
        return {
            "algorithm_name": self.algorithm_name,
            "rationale": self.rationale,
            "parameters": {key: thaw_json(value) for key, value in parameters.items()},
            "warnings": list(self.warnings),
        }
