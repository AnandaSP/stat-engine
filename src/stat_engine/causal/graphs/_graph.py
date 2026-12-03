"""Graph utilities for DAG reasoning (paths, blocking, d-separation pieces)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from stat_engine.causal.graphs.dag import DAG


def neighbors_undirected(dag: DAG, node: str) -> set[str]:
    """Adjacent nodes treating edges as undirected."""
    return set(dag.parents(node) | dag.children(node))


def simple_paths(
    dag: DAG,
    start: str,
    end: str,
    *,
    max_paths: int = 256,
) -> list[tuple[str, ...]]:
    """Enumerate simple paths between ``start`` and ``end`` (undirected)."""
    if start not in dag.nodes or end not in dag.nodes:
        return []
    if start == end:
        return [(start,)]
    paths: list[tuple[str, ...]] = []
    stack: list[tuple[str, ...]] = [(start,)]

    while stack and len(paths) < max_paths:
        path = stack.pop()
        tip = path[-1]
        for nxt in sorted(neighbors_undirected(dag, tip)):
            if nxt in path:
                continue
            extended = path + (nxt,)
            if nxt == end:
                paths.append(extended)
            else:
                stack.append(extended)
    return paths


def edge_on_path(
    dag: DAG,
    path: Sequence[str],
    index: int,
) -> tuple[str, str] | tuple[None, None]:
    """Directed edge traversed from ``path[index]`` to ``path[index + 1]``, if any."""
    if index + 1 >= len(path):
        return None, None
    a, b = path[index], path[index + 1]
    if dag.has_edge(a, b):
        return a, b
    if dag.has_edge(b, a):
        return b, a
    return None, None


def path_is_blocked(
    dag: DAG,
    path: Sequence[str],
    conditioning: set[str],
) -> bool:
    """Pearl blocking: chains/forks conditioned; colliders open via descendants."""
    if len(path) < 3:
        return False
    for index in range(1, len(path) - 1):
        center = path[index]
        left = path[index - 1]
        right = path[index + 1]
        is_collider = dag.has_edge(left, center) and dag.has_edge(right, center)
        if is_collider:
            open_nodes = dag.descendants(center) | {center}
            if not (conditioning & open_nodes):
                return True
        elif center in conditioning:
            return True
    return False


def backdoor_paths(
    dag: DAG,
    treatment: str,
    outcome: str,
) -> list[tuple[str, ...]]:
    """Paths between treatment and outcome that start with an arrow into treatment."""
    paths = simple_paths(dag, treatment, outcome)
    backdoor: list[tuple[str, ...]] = []
    for path in paths:
        if len(path) < 2:
            continue
        first_neighbor = path[1]
        if dag.has_edge(first_neighbor, treatment):
            backdoor.append(path)
    return backdoor


def blocked_all_backdoor_paths(
    dag: DAG,
    treatment: str,
    outcome: str,
    adjustment: set[str],
) -> bool:
    for path in backdoor_paths(dag, treatment, outcome):
        if not path_is_blocked(dag, path, adjustment):
            return False
    return True


def directed_paths(
    dag: DAG,
    start: str,
    end: str,
    *,
    max_paths: int = 256,
) -> list[tuple[str, ...]]:
    """Simple directed paths from ``start`` to ``end``."""
    if start not in dag.nodes or end not in dag.nodes:
        return []
    if start == end:
        return [(start,)]
    paths: list[tuple[str, ...]] = []
    stack: list[tuple[str, ...]] = [(start,)]
    while stack and len(paths) < max_paths:
        path = stack.pop()
        tip = path[-1]
        for child in sorted(dag.children(tip)):
            if child in path:
                continue
            extended = path + (child,)
            if child == end:
                paths.append(extended)
            else:
                stack.append(extended)
    return paths


def intercepts_all_directed_paths(
    dag: DAG,
    start: str,
    end: str,
    mediators: set[str],
) -> bool:
    paths = directed_paths(dag, start, end)
    if not paths:
        return start == end and not mediators
    for path in paths:
        internal = set(path[1:-1])
        if not internal & mediators:
            return False
    return True


def colliders_in_dag(dag: DAG) -> list[str]:
    """Nodes with two or more parents that are not adjacent (non-spurious)."""
    found: list[str] = []
    for node in sorted(dag.nodes):
        parents = dag.parents(node)
        if len(parents) < 2:
            continue
        parent_list = sorted(parents)
        non_adjacent = False
        for index, left in enumerate(parent_list):
            for right in parent_list[index + 1 :]:
                if not dag.adjacent(left, right):
                    non_adjacent = True
                    break
            if non_adjacent:
                break
        if non_adjacent:
            found.append(node)
    return found


def mediators_on_directed_paths(
    dag: DAG,
    treatment: str,
    outcome: str,
) -> set[str]:
    mediators: set[str] = set()
    for path in directed_paths(dag, treatment, outcome):
        mediators.update(path[1:-1])
    return mediators


def normalize_node_set(values: Iterable[str]) -> frozenset[str]:
    return frozenset(values)