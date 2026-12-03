"""Difference-in-differences with synthetic panels."""

from __future__ import annotations

import random

import pytest

from stat_engine.causal import CausalEvidenceKind
from stat_engine.causal.difference_in_differences import (
    DidPanelData,
    DifferenceInDifferences,
    ParallelTrendsTest,
    PlaceboDidRequest,
    PlaceboDidTest,
)
from stat_engine.core.errors import ValidationError


def _build_balanced_panel(
    *,
    n_units_per_group: int,
    time_points: tuple[int, ...],
    treat_times: tuple[float, ...],
    control_times: tuple[float, ...],
    post_times: set[int],
    effect_by_time: dict[int, float],
    seed: int = 0,
) -> DidPanelData:
    rng = random.Random(seed)
    treatment_group: list[int] = []
    post_period: list[int] = []
    outcome: list[float] = []
    unit_id: list[int] = []
    time_index: list[int] = []
    uid = 0
    for group, times in ((1, treat_times), (0, control_times)):
        for _ in range(n_units_per_group):
            base = rng.gauss(0.0, 0.05)
            for time, slope in zip(time_points, times, strict=True):
                effect = effect_by_time.get(time, 0.0) if group == 1 else 0.0
                y = base + slope * time + effect + rng.gauss(0.0, 0.1)
                treatment_group.append(group)
                post_period.append(1 if time in post_times else 0)
                outcome.append(y)
                unit_id.append(uid)
                time_index.append(time)
            uid += 1
    return DidPanelData(
        treatment_group=tuple(treatment_group),
        post_period=tuple(post_period),
        outcome=tuple(outcome),
        unit_id=tuple(unit_id),
        time_index=tuple(time_index),
    )


def _att(result: object) -> float:
    evidence = result.metadata["evidence"]
    return float(evidence[CausalEvidenceKind.CAUSAL_ESTIMAND.value]["value"])


def test_did_recovers_known_att() -> None:
    tau = 3.0
    data = _build_balanced_panel(
        n_units_per_group=40,
        time_points=(0, 1, 2, 3),
        treat_times=(0.0, 0.0, 0.0, 0.0),
        control_times=(0.0, 0.0, 0.0, 0.0),
        post_times={3},
        effect_by_time={3: tau},
        seed=21,
    )
    result = DifferenceInDifferences(cluster_by_unit=True).run(data)
    assert _att(result) == pytest.approx(tau, abs=0.15)
    assert result.metadata["identifies_causal_effect"] is False
    assert "does not by itself establish" in result.interpretation


def test_parallel_trends_passes_when_slopes_match() -> None:
    data = _build_balanced_panel(
        n_units_per_group=30,
        time_points=(0, 1, 2, 3),
        treat_times=(0.5, 0.5, 0.5, 0.5),
        control_times=(0.5, 0.5, 0.5, 0.5),
        post_times={3},
        effect_by_time={3: 2.0},
        seed=3,
    )
    trend = ParallelTrendsTest().run(data)
    assert trend.p_value is not None
    assert trend.p_value > 0.05
    assert trend.diagnostics["parallel_trends_support"] is True


def test_parallel_trends_fails_when_slopes_diverge() -> None:
    data = _build_balanced_panel(
        n_units_per_group=35,
        time_points=(0, 1, 2, 3),
        treat_times=(2.0, 2.0, 2.0, 2.0),
        control_times=(0.2, 0.2, 0.2, 0.2),
        post_times={3},
        effect_by_time={3: 0.0},
        seed=8,
    )
    trend = ParallelTrendsTest().run(data)
    assert trend.p_value is not None
    assert trend.p_value < 0.05
    assert trend.diagnostics["parallel_trends_support"] is False
    assert trend.warnings


def test_did_biased_when_parallel_trends_fail() -> None:
    tau = 2.0
    data = _build_balanced_panel(
        n_units_per_group=45,
        time_points=(0, 1, 2, 3),
        treat_times=(1.5, 1.5, 1.5, 1.5),
        control_times=(0.0, 0.0, 0.0, 0.0),
        post_times={3},
        effect_by_time={3: tau},
        seed=12,
    )
    result = DifferenceInDifferences().run(data)
    assert _att(result) != pytest.approx(tau, abs=0.5)


def test_placebo_near_zero_under_parallel_trends() -> None:
    data = _build_balanced_panel(
        n_units_per_group=25,
        time_points=(0, 1, 2, 3),
        treat_times=(0.4, 0.4, 0.4, 0.4),
        control_times=(0.4, 0.4, 0.4, 0.4),
        post_times={3},
        effect_by_time={3: 4.0},
        seed=5,
    )
    placebo = PlaceboDidTest().run(
        PlaceboDidRequest(panel=data, placebo_time=2),
    )
    att = _att(placebo)
    assert att == pytest.approx(0.0, abs=0.25)


def test_placebo_flags_violation_before_policy() -> None:
    data = _build_balanced_panel(
        n_units_per_group=30,
        time_points=(0, 1, 2, 3),
        treat_times=(1.2, 1.2, 1.2, 1.2),
        control_times=(0.0, 0.0, 0.0, 0.0),
        post_times={3},
        effect_by_time={3: 0.0},
        seed=6,
    )
    placebo = PlaceboDidTest().run(
        PlaceboDidRequest(panel=data, placebo_time=2),
    )
    assert abs(_att(placebo)) > 0.5
    assert any("parallel trends" in warning.lower() for warning in placebo.warnings)


def test_did_requires_four_cells() -> None:
    data = DidPanelData(
        treatment_group=(1, 1, 0, 0),
        post_period=(0, 1, 0, 1),
        outcome=(1.0, 2.0, 1.0, 2.0),
    )
    with pytest.raises(ValidationError):
        DifferenceInDifferences().validate(data)