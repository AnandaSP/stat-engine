"""Population indexing for sampling algorithms."""

from __future__ import annotations

from collections.abc import Sequence

from stat_engine.core.errors import ValidationError


def require_population(population: object) -> tuple[tuple[object, ...], int]:
    """Return a copied population tuple and its size ``N``."""
    if population is None:
        raise ValidationError("population is required", field="population")
    if isinstance(population, (str, bytes, bytearray)):
        raise ValidationError(
            "population must be a sequence of units, not text",
            field="population",
        )
    if not isinstance(population, Sequence):
        raise ValidationError("population must be a sequence", field="population")
    if len(population) == 0:
        raise ValidationError(
            "population must contain at least one unit",
            field="population",
        )
    return tuple(population), len(population)


def require_labels(labels: object, *, population_size: int) -> tuple[object, ...]:
    if labels is None:
        raise ValidationError("labels are required", field="labels")
    if isinstance(labels, (str, bytes, bytearray)) or not isinstance(labels, Sequence):
        raise ValidationError("labels must be a sequence", field="labels")
    if len(labels) != population_size:
        raise ValidationError(
            "labels must have the same length as the population",
            field="labels",
        )
    return tuple(labels)


def selected_values(
    population: tuple[object, ...],
    indices: Sequence[int],
) -> tuple[object, ...]:
    return tuple(population[index] for index in indices)
