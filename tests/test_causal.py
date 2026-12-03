"""Causal foundations: estimands, DAGs, and identification rules."""

from __future__ import annotations

import pytest

from stat_engine.causal import (
    DAG,
    ATCEstimand,
    ATEEstimand,
    ATTEstimand,
    BackdoorCriterion,
    CATEEstimand,
    CausalEvidenceKind,
    ColliderDetection,
    FrontdoorCriterion,
    MediatorAnalysis,
    ObservedCausalSample,
    PotentialOutcomesSummary,
)
from stat_engine.causal.foundations.cate import ConditionalCausalSample
from stat_engine.causal.foundations.potential_outcomes import (
    PotentialOutcomesPopulation,
    PotentialOutcomesUnit,
)
from stat_engine.causal.graphs.backdoor_adjustment import (
    BackdoorRequest,
    valid_backdoor_sets,
)
from stat_engine.causal.graphs.collider_detection import ColliderPathRequest
from stat_engine.causal.graphs.frontdoor_adjustment import FrontdoorRequest
from stat_engine.causal.graphs.mediator_analysis import MediatorRequest
from stat_engine.core.errors import ValidationError


def _estimand_value(result: object) -> float | None:
    evidence = result.metadata["evidence"]
    block = evidence[CausalEvidenceKind.CAUSAL_ESTIMAND.value]
    return block.get("value")


def _association_value(result: object) -> float | None:
    evidence = result.metadata["evidence"]
    block = evidence[CausalEvidenceKind.OBSERVED_ASSOCIATION.value]
    return block.get("value")


def test_dag_cycle_rejected() -> None:
    graph = DAG()
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    with pytest.raises(ValidationError):
        graph.add_edge("C", "A")


def test_confounder_backdoor_z() -> None:
    # Z -> X, Z -> Y, X -> Y  (adjust {Z})
    graph = DAG.from_edges([("Z", "X"), ("Z", "Y"), ("X", "Y")])
    request = BackdoorRequest(
        dag=graph,
        treatment="X",
        outcome="Y",
        adjustment=frozenset({"Z"}),
    )
    result = BackdoorCriterion().run(request)
    assert result.metadata["satisfied"] is True
    sets = valid_backdoor_sets(graph, "X", "Y")
    assert frozenset({"Z"}) in sets


def test_collider_structure_berkson() -> None:
    # A -> C <- B  (C is collider)
    graph = DAG.from_edges([("A", "C"), ("B", "C")])
    detection = ColliderDetection().run(graph)
    assert "C" in detection.metadata["evidence"]["collider_nodes"]
    path = ColliderPathRequest(dag=graph, start="A", end="B")
    path_result = ColliderDetection().run(path)
    colliders = path_result.metadata["evidence"]["path_colliders"]
    assert any(item["collider"] == "C" for item in colliders)


def test_frontdoor_classic() -> None:
    # Unobserved U: U -> X, U -> Y; identified via M: X -> M -> Y
    graph = DAG.from_edges(
        [
            ("U", "X"),
            ("U", "Y"),
            ("X", "M"),
            ("M", "Y"),
        ]
    )
    request = FrontdoorRequest(
        dag=graph,
        treatment="X",
        outcome="Y",
        mediators=frozenset({"M"}),
    )
    result = FrontdoorCriterion().run(request)
    assert result.metadata["satisfied"] is True


def test_mediator_paths() -> None:
    graph = DAG.from_edges([("T", "M"), ("M", "Y"), ("T", "Y")])
    result = MediatorAnalysis().run(
        MediatorRequest(dag=graph, treatment="T", outcome="Y")
    )
    mediators = result.metadata["evidence"]["mediator_nodes"]
    assert "M" in mediators
    estimand = result.metadata["evidence"][CausalEvidenceKind.CAUSAL_ESTIMAND.value]
    assert estimand["natural_direct_path_exists"] is True


def test_ate_oracle_vs_confounded_association() -> None:
    # Two units; treatment correlated with potential outcomes
    sample = ObservedCausalSample(
        treatment=(1, 0),
        outcome=(12.0, 4.0),
        potential_outcome_0=(10.0, 10.0),
        potential_outcome_1=(12.0, 11.0),
    )
    result = ATEEstimand().run(sample)
    assert _estimand_value(result) == pytest.approx(1.5)
    assert _association_value(result) == pytest.approx(8.0)
    assert result.warnings


def test_att_on_treated_subset() -> None:
    sample = ObservedCausalSample(
        treatment=(1, 1, 0),
        outcome=(20.0, 22.0, 5.0),
        potential_outcome_0=(18.0, 19.0, 5.0),
        potential_outcome_1=(20.0, 22.0, 6.0),
    )
    result = ATTEstimand().run(sample)
    # Treated ITEs: 2 and 3, mean 2.5
    assert _estimand_value(result) == pytest.approx(2.5)


def test_atc_on_control_subset() -> None:
    sample = ObservedCausalSample(
        treatment=(0, 0, 1),
        outcome=(3.0, 4.0, 9.0),
        potential_outcome_0=(3.0, 4.0, 7.0),
        potential_outcome_1=(5.0, 6.0, 9.0),
    )
    result = ATCEstimand().run(sample)
    # Control ITEs: 2 and 2
    assert _estimand_value(result) == pytest.approx(2.0)


def test_cate_by_discrete_covariate() -> None:
    data = ConditionalCausalSample(
        treatment=(1, 0, 1, 0),
        outcome=(10.0, 2.0, 20.0, 4.0),
        potential_outcome_0=(8.0, 2.0, 18.0, 4.0),
        potential_outcome_1=(10.0, 3.0, 20.0, 5.0),
        covariate=("A", "A", "B", "B"),
        condition_value="A",
    )
    result = CATEEstimand().run(data)
    # Stratum A: ITEs 2 and 1 -> mean 1.5
    assert _estimand_value(result) == pytest.approx(1.5)


def test_potential_outcomes_summary() -> None:
    population = PotentialOutcomesPopulation(
        units=(
            PotentialOutcomesUnit(
                treatment=1,
                outcome=5.0,
                potential_outcome_0=3.0,
                potential_outcome_1=5.0,
            ),
            PotentialOutcomesUnit(
                treatment=0,
                outcome=2.0,
                potential_outcome_0=2.0,
                potential_outcome_1=4.0,
            ),
        )
    )
    result = PotentialOutcomesSummary().run(population)
    block = result.metadata["evidence"][CausalEvidenceKind.CAUSAL_ESTIMAND.value]
    assert block["mean_individual_effect"] == pytest.approx(2.0)


def test_estimator_not_implemented_flag() -> None:
    sample = ObservedCausalSample(treatment=(1, 0), outcome=(1.0, 0.0))
    result = ATEEstimand().run(sample)
    estimator = result.metadata["evidence"][CausalEvidenceKind.ESTIMATOR.value]
    assert estimator["implemented"] is False