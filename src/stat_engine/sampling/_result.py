"""Sampling result metadata."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from stat_engine.core.results import AnalysisResult

POPULATION_NOTE = (
    "The population is the finite list supplied by the caller. "
    "The sample is a subset of its indices."
)


def sampling_result(
    algorithm_name: str,
    *,
    population_size: int,
    sample_size: int,
    selected_indices: Sequence[int],
    seeded: bool,
    seed: int | None,
    method: str,
    assumptions: Sequence[str] = (),
    warnings: Sequence[str] = (),
    evidence: Mapping[str, object] | None = None,
) -> AnalysisResult:
    """Build a sampling result with population versus sample fields."""
    details: dict[str, object] = {
        "population_size": population_size,
        "sample_size": sample_size,
        "sampling_fraction": sample_size / population_size,
        "selected_indices": tuple(selected_indices),
        "seeded": seeded,
        "seed": seed,
        "method": method,
        "assumptions": tuple(assumptions),
    }
    if evidence is not None:
        details.update(evidence)
    limitation = (POPULATION_NOTE,)
    return AnalysisResult(
        algorithm_name=algorithm_name,
        warnings=tuple(warnings),
        metadata={
            "limitations": limitation,
            "evidence": details,
        },
    )
