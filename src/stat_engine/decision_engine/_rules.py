"""Registry lookup helpers for selectors (metadata only, no execution)."""

from __future__ import annotations

from stat_engine.core.errors import ValidationError
from stat_engine.registry import lookup
from stat_engine.registry._metadata import AlgorithmMetadata, StatisticalTestMetadata


def registry_assumptions(algorithm_name: str) -> tuple[str, ...]:
    try:
        meta = lookup(algorithm_name)
    except ValidationError:
        return ()
    if isinstance(meta, StatisticalTestMetadata):
        return meta.assumptions
    if isinstance(meta, AlgorithmMetadata) and hasattr(meta, "assumptions"):
        assumptions = getattr(meta, "assumptions", ())
        if isinstance(assumptions, tuple):
            return assumptions
    return ()


def registry_required_inputs(algorithm_name: str) -> tuple[str, ...]:
    try:
        meta = lookup(algorithm_name)
    except ValidationError:
        return ()
    if isinstance(meta, AlgorithmMetadata):
        return meta.required_inputs
    return ()