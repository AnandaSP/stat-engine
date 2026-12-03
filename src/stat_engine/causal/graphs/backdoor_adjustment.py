"""Backdoor criterion and adjustment sets."""

from __future__ import annotations

from dataclasses import dataclass

from stat_engine.causal._causal import IGNORABILITY, CausalEvidenceKind
from stat_engine.causal.graphs._graph import (
    backdoor_paths,
    blocked_all_backdoor_paths,
    normalize_node_set,
)
from stat_engine.causal.graphs.dag import DAG
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult


@dataclass(frozen=True)
class BackdoorRequest:
    """Check whether ``adjustment`` satisfies the backdoor criterion."""

    dag: DAG
    treatment: str
    outcome: str
    adjustment: frozenset[str]


def _parse_request(data: BackdoorRequest) -> BackdoorRequest:
    if not isinstance(data, BackdoorRequest):
        raise ValidationError("data must be BackdoorRequest", field="data")
    if data.treatment not in data.dag.nodes:
        raise ValidationError("treatment must be a DAG node", field="treatment")
    if data.outcome not in data.dag.nodes:
        raise ValidationError("outcome must be a DAG node", field="outcome")
    return data


def satisfies_backdoor_criterion(
    dag: DAG,
    treatment: str,
    outcome: str,
    adjustment: frozenset[str],
) -> tuple[bool, list[str]]:
    """Return whether ``adjustment`` meets Pearl's backdoor criterion and notes."""
    reasons: list[str] = []
    descendants = dag.descendants(treatment)
    illegal = adjustment & (descendants | {treatment})
    if illegal:
        reasons.append(
            f"Adjustment must not contain treatment or its descendants; "
            f"found {sorted(illegal)!r}."
        )
    paths = backdoor_paths(dag, treatment, outcome)
    if not paths:
        reasons.append("No backdoor paths between treatment and outcome.")
    blocked = blocked_all_backdoor_paths(dag, treatment, outcome, set(adjustment))
    if paths and not blocked:
        reasons.append("At least one backdoor path remains unblocked.")
    ok = not illegal and blocked
    if ok:
        reasons.append(
            "Adjustment blocks all backdoor paths and includes no forbidden nodes."
        )
    return ok, reasons


def valid_backdoor_sets(
    dag: DAG,
    treatment: str,
    outcome: str,
    *,
    candidates: frozenset[str] | None = None,
) -> tuple[frozenset[str], ...]:
    """Enumerate minimal valid adjustment sets among ``candidates``."""
    pool = candidates if candidates is not None else dag.nodes - {treatment, outcome}
    valid: list[frozenset[str]] = []
    nodes = sorted(pool)
    for mask in range(1 << len(nodes)):
        subset = frozenset(nodes[i] for i in range(len(nodes)) if mask & (1 << i))
        ok, _ = satisfies_backdoor_criterion(dag, treatment, outcome, subset)
        if ok:
            valid.append(subset)
    valid.sort(key=lambda s: (len(s), sorted(s)))
    return tuple(valid)


class BackdoorCriterion(Algorithm[BackdoorRequest, AnalysisResult]):
    """Test whether a set identifies the causal effect via the backdoor criterion.

    Graph reasoning only: no outcome-model estimator is applied.
    """

    name = "backdoor_criterion"

    def validate(self, data: BackdoorRequest) -> None:
        _parse_request(data)

    def execute(self, data: BackdoorRequest) -> AnalysisResult:
        request = _parse_request(data)
        ok, reasons = satisfies_backdoor_criterion(
            request.dag,
            request.treatment,
            request.outcome,
            request.adjustment,
        )
        paths = [
            {"nodes": path}
            for path in backdoor_paths(
                request.dag,
                request.treatment,
                request.outcome,
            )
        ]
        evidence: dict[str, object] = {
            CausalEvidenceKind.CAUSAL_ESTIMAND.value: {
                "target": f"P({request.outcome} | do({request.treatment}))",
                "identified_via_backdoor": ok,
            },
            CausalEvidenceKind.IDENTIFYING_ASSUMPTION.value: (
                IGNORABILITY,
                "Backdoor criterion on the supplied DAG.",
            ),
            CausalEvidenceKind.ESTIMATOR.value: {
                "implemented": False,
                "description": (
                    "Stratification or outcome regression on the adjustment "
                    "set is not implemented here."
                ),
            },
            "adjustment_set": tuple(sorted(request.adjustment)),
            "backdoor_paths": paths,
            "reasons": tuple(reasons),
        }
        return AnalysisResult(
            algorithm_name=self.name,
            interpretation=None,
            warnings=() if ok else ("Backdoor criterion not satisfied.",),
            metadata={"evidence": evidence, "satisfied": ok},
        )


def backdoor_adjustment_set(
    dag: DAG,
    treatment: str,
    outcome: str,
    variables: object,
) -> BackdoorRequest:
    """Build a :class:`BackdoorRequest` from iterable node names."""
    if not isinstance(variables, (list, tuple, frozenset, set)):
        raise ValidationError(
            "adjustment variables must be a set of node names",
            field="adjustment",
        )
    return BackdoorRequest(
        dag=dag,
        treatment=treatment,
        outcome=outcome,
        adjustment=normalize_node_set(str(v) for v in variables),
    )