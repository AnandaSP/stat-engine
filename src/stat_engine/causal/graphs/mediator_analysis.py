"""Mediator and direct-path structure on a DAG."""

from __future__ import annotations

from dataclasses import dataclass

from stat_engine.causal._causal import CausalEvidenceKind
from stat_engine.causal.graphs._graph import directed_paths, mediators_on_directed_paths
from stat_engine.causal.graphs.dag import DAG
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult


@dataclass(frozen=True)
class MediatorRequest:
    """Describe how treatment reaches outcome on a DAG."""

    dag: DAG
    treatment: str
    outcome: str


class MediatorAnalysis(Algorithm[MediatorRequest, AnalysisResult]):
    """Enumerate directed paths, mediators, and whether a direct edge exists.

    Reports graph-level indirect and direct routes, not natural effects estimated
    from data.
    """

    name = "mediator_analysis"

    def validate(self, data: MediatorRequest) -> None:
        if not isinstance(data, MediatorRequest):
            raise ValidationError("data must be MediatorRequest", field="data")
        for name, node in (("treatment", data.treatment), ("outcome", data.outcome)):
            if node not in data.dag.nodes:
                raise ValidationError(f"{name} must be a DAG node", field=name)

    def execute(self, data: MediatorRequest) -> AnalysisResult:
        paths = directed_paths(data.dag, data.treatment, data.outcome)
        mediators = mediators_on_directed_paths(
            data.dag,
            data.treatment,
            data.outcome,
        )
        direct_edge = data.dag.has_edge(data.treatment, data.outcome)
        indirect_only = bool(paths) and all(len(path) > 2 for path in paths)
        evidence: dict[str, object] = {
            CausalEvidenceKind.CAUSAL_ESTIMAND.value: {
                "natural_direct_path_exists": direct_edge,
                "indirect_paths_exist": any(len(path) > 2 for path in paths),
            },
            "directed_paths": tuple({"nodes": path} for path in paths),
            "mediator_nodes": tuple(sorted(mediators)),
            "identifies_mediation_effects": False,
            "estimator_note": (
                "Path-specific mediation formulas require additional estimators."
            ),
        }
        warnings: list[str] = []
        if not paths and not direct_edge:
            warnings.append("No directed causal route from treatment to outcome.")
        if indirect_only and not direct_edge:
            warnings.append(
                "All routes are mediated; total effect may operate only through "
                "listed mediators."
            )
        return AnalysisResult(
            algorithm_name=self.name,
            interpretation=None,
            warnings=tuple(warnings),
            metadata={"evidence": evidence},
        )