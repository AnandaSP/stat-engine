"""Collider structure detection in a DAG."""

from __future__ import annotations

from dataclasses import dataclass

from stat_engine.causal.graphs._graph import colliders_in_dag, simple_paths
from stat_engine.causal.graphs.dag import DAG
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult


@dataclass(frozen=True)
class ColliderPathRequest:
    """Inspect colliders on paths between two nodes."""

    dag: DAG
    start: str
    end: str


class ColliderDetection(Algorithm[DAG | ColliderPathRequest, AnalysisResult]):
    """List collider nodes and colliders encountered on paths.

    Conditioning on a collider can induce spurious association (selection bias).
    This module reports graph structure only.
    """

    name = "collider_detection"

    def validate(self, data: DAG | ColliderPathRequest) -> None:
        if isinstance(data, ColliderPathRequest):
            if data.start not in data.dag.nodes or data.end not in data.dag.nodes:
                raise ValidationError("path endpoints must be DAG nodes", field="start")
        elif not isinstance(data, DAG):
            raise ValidationError(
                "data must be DAG or ColliderPathRequest",
                field="data",
            )

    def execute(self, data: DAG | ColliderPathRequest) -> AnalysisResult:
        dag = data.dag if isinstance(data, ColliderPathRequest) else data
        global_colliders = colliders_in_dag(dag)
        path_colliders: list[dict[str, object]] = []
        if isinstance(data, ColliderPathRequest):
            for path in simple_paths(dag, data.start, data.end):
                for index in range(1, len(path) - 1):
                    center = path[index]
                    left, right = path[index - 1], path[index + 1]
                    if dag.has_edge(left, center) and dag.has_edge(right, center):
                        path_colliders.append(
                            {"path": path, "collider": center},
                        )
        evidence = {
            "collider_nodes": tuple(global_colliders),
            "path_colliders": tuple(path_colliders),
            "observed_association_note": (
                "Marginal association along paths through unconditioned colliders "
                "is not causal."
            ),
        }
        warnings: list[str] = []
        if global_colliders:
            warnings.append(
                "Graph contains at least one collider; conditioning may open "
                "non-causal paths."
            )
        return AnalysisResult(
            algorithm_name=self.name,
            interpretation=None,
            warnings=tuple(warnings),
            metadata={"evidence": evidence, "n_colliders": len(global_colliders)},
        )