"""Front-door criterion for identification through mediators."""

from __future__ import annotations

from dataclasses import dataclass

from stat_engine.causal._causal import CausalEvidenceKind
from stat_engine.causal.graphs._graph import (
    backdoor_paths,
    intercepts_all_directed_paths,
    normalize_node_set,
    path_is_blocked,
)
from stat_engine.causal.graphs.dag import DAG
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult


@dataclass(frozen=True)
class FrontdoorRequest:
    """Check the front-door criterion for mediator set ``mediators``."""

    dag: DAG
    treatment: str
    outcome: str
    mediators: frozenset[str]


def _parse_frontdoor(data: FrontdoorRequest) -> FrontdoorRequest:
    if not isinstance(data, FrontdoorRequest):
        raise ValidationError("data must be FrontdoorRequest", field="data")
    for field_name, node in (
        ("treatment", data.treatment),
        ("outcome", data.outcome),
    ):
        if node not in data.dag.nodes:
            raise ValidationError(f"{field_name} must be a DAG node", field=field_name)
    if data.mediators & {data.treatment, data.outcome}:
        raise ValidationError(
            "mediators cannot include treatment or outcome",
            field="mediators",
        )
    return data


def satisfies_frontdoor_criterion(
    dag: DAG,
    treatment: str,
    outcome: str,
    mediators: frozenset[str],
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not intercepts_all_directed_paths(dag, treatment, outcome, set(mediators)):
        reasons.append(
            "Mediators do not intercept every directed path from treatment to outcome."
        )
    # No unblocked backdoor path from X to M (for any M in mediators - typically one M)
    for mediator in mediators:
        paths = backdoor_paths(dag, treatment, mediator)
        for path in paths:
            if not path_is_blocked(dag, path, set()):
                reasons.append(
                    f"Unblocked backdoor path from {treatment!r} to {mediator!r}."
                )
                break
    # All backdoor paths from M to Y blocked by X
    for mediator in mediators:
        paths = backdoor_paths(dag, mediator, outcome)
        blocked = all(
            path_is_blocked(dag, path, {treatment}) for path in paths
        )
        if paths and not blocked:
            reasons.append(
                f"Backdoor path from {mediator!r} to {outcome!r} not blocked by "
                f"{treatment!r}."
            )
    structural_ok = intercepts_all_directed_paths(
        dag,
        treatment,
        outcome,
        set(mediators),
    )
    no_xm_backdoor = True
    for mediator in mediators:
        for path in backdoor_paths(dag, treatment, mediator):
            if not path_is_blocked(dag, path, set()):
                no_xm_backdoor = False
                break
    my_blocked = True
    for mediator in mediators:
        paths = backdoor_paths(dag, mediator, outcome)
        if paths and not all(path_is_blocked(dag, path, {treatment}) for path in paths):
            my_blocked = False
            break
    ok = structural_ok and no_xm_backdoor and my_blocked
    if ok:
        reasons.append("Front-door criterion satisfied on the supplied DAG.")
    return ok, reasons


class FrontdoorCriterion(Algorithm[FrontdoorRequest, AnalysisResult]):
    """Test identification via the front-door path through mediators."""

    name = "frontdoor_criterion"

    def validate(self, data: FrontdoorRequest) -> None:
        _parse_frontdoor(data)

    def execute(self, data: FrontdoorRequest) -> AnalysisResult:
        request = _parse_frontdoor(data)
        ok, reasons = satisfies_frontdoor_criterion(
            request.dag,
            request.treatment,
            request.outcome,
            request.mediators,
        )
        evidence: dict[str, object] = {
            CausalEvidenceKind.CAUSAL_ESTIMAND.value: {
                "target": f"P({request.outcome} | do({request.treatment}))",
                "identified_via_frontdoor": ok,
            },
            CausalEvidenceKind.IDENTIFYING_ASSUMPTION.value: (
                "Front-door criterion: mediator blocks confounded paths and "
                "treatment blocks backdoor paths from mediator to outcome.",
            ),
            CausalEvidenceKind.ESTIMATOR.value: {
                "implemented": False,
                "description": (
                    "Two-stage front-door estimation is not implemented here."
                ),
            },
            "mediators": tuple(sorted(request.mediators)),
            "reasons": tuple(reasons),
        }
        return AnalysisResult(
            algorithm_name=self.name,
            interpretation=None,
            warnings=() if ok else ("Front-door criterion not satisfied.",),
            metadata={"evidence": evidence, "satisfied": ok},
        )


def frontdoor_request(
    dag: DAG,
    treatment: str,
    outcome: str,
    mediators: object,
) -> FrontdoorRequest:
    if not isinstance(mediators, (list, tuple, frozenset, set)):
        raise ValidationError(
            "mediators must be a set of node names",
            field="mediators",
        )
    return FrontdoorRequest(
        dag=dag,
        treatment=treatment,
        outcome=outcome,
        mediators=normalize_node_set(str(value) for value in mediators),
    )