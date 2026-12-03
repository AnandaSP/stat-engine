"""Directed acyclic graphs for causal structure."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from stat_engine.core.errors import ValidationError


def _require_node_name(name: object) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValidationError("node names must be non-empty strings", field="node")
    return name.strip()


@dataclass(frozen=True)
class DirectedEdge:
    """A single directed causal edge ``parent -> child``."""

    parent: str
    child: str


class DAG:
    """Mutable directed acyclic graph with explicit parent/child sets.

    Edges represent direct causal parents. Cycles are rejected on insert.
    """

    def __init__(self) -> None:
        self._parents: dict[str, set[str]] = {}
        self._children: dict[str, set[str]] = {}

    @classmethod
    def from_edges(cls, edges: Iterable[tuple[str, str] | DirectedEdge]) -> DAG:
        """Build a DAG from ``(parent, child)`` pairs."""
        graph = cls()
        for edge in edges:
            if isinstance(edge, DirectedEdge):
                graph.add_edge(edge.parent, edge.child)
            else:
                graph.add_edge(edge[0], edge[1])
        return graph

    @property
    def nodes(self) -> frozenset[str]:
        return frozenset(self._parents.keys())

    def add_node(self, node: str) -> None:
        name = _require_node_name(node)
        self._parents.setdefault(name, set())
        self._children.setdefault(name, set())

    def add_edge(self, parent: str, child: str) -> None:
        parent_name = _require_node_name(parent)
        child_name = _require_node_name(child)
        if parent_name == child_name:
            raise ValidationError("self-loops are not allowed", field="edge")
        self.add_node(parent_name)
        self.add_node(child_name)
        if self._would_create_cycle(parent_name, child_name):
            raise ValidationError(
                f"edge {parent_name!r} -> {child_name!r} would create a cycle",
                field="edge",
            )
        self._children[parent_name].add(child_name)
        self._parents[child_name].add(parent_name)

    def has_edge(self, parent: str, child: str) -> bool:
        return child in self._children.get(parent, set())

    def adjacent(self, first: str, second: str) -> bool:
        return self.has_edge(first, second) or self.has_edge(second, first)

    def parents(self, node: str) -> frozenset[str]:
        return frozenset(self._parents.get(node, set()))

    def children(self, node: str) -> frozenset[str]:
        return frozenset(self._children.get(node, set()))

    def edges(self) -> tuple[DirectedEdge, ...]:
        out: list[DirectedEdge] = []
        for parent in sorted(self._parents):
            for child in sorted(self._children.get(parent, set())):
                out.append(DirectedEdge(parent, child))
        return tuple(out)

    def descendants(self, node: str) -> frozenset[str]:
        if node not in self._parents:
            return frozenset()
        found: set[str] = set()
        stack = list(self._children.get(node, set()))
        while stack:
            current = stack.pop()
            if current in found:
                continue
            found.add(current)
            stack.extend(self._children.get(current, set()))
        return frozenset(found)

    def ancestors(self, node: str) -> frozenset[str]:
        if node not in self._parents:
            return frozenset()
        found: set[str] = set()
        stack = list(self._parents.get(node, set()))
        while stack:
            current = stack.pop()
            if current in found:
                continue
            found.add(current)
            stack.extend(self._parents.get(current, set()))
        return frozenset(found)

    def topological_order(self) -> tuple[str, ...]:
        """Return one valid topological order (raises if cyclic)."""
        in_degree = {node: len(self._parents[node]) for node in self._parents}
        ready = sorted(node for node, degree in in_degree.items() if degree == 0)
        order: list[str] = []
        children_map = {n: set(self._children[n]) for n in self._parents}
        while ready:
            node = ready.pop(0)
            order.append(node)
            for child in sorted(children_map.get(node, set())):
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    ready.append(child)
            ready.sort()
        if len(order) != len(self._parents):
            raise ValidationError("graph contains a cycle", field="dag")
        return tuple(order)

    def to_dict(self) -> dict[str, object]:
        return {
            "nodes": tuple(sorted(self.nodes)),
            "edges": tuple(
                {"parent": edge.parent, "child": edge.child} for edge in self.edges()
            ),
        }

    def _would_create_cycle(self, parent: str, child: str) -> bool:
        return parent in self.descendants(child)