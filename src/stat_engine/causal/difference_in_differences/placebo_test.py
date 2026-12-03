"""Placebo difference-in-differences in pre-treatment periods."""

from __future__ import annotations

from dataclasses import dataclass

from stat_engine.causal.difference_in_differences._did import (
    SIGNIFICANCE_NOT_CAUSALITY,
    DidPanelData,
    did_coefficient_inference,
    did_statistical_result,
    parse_did_panel,
    pre_period_rows,
    unique_sorted_times,
)
from stat_engine.causal.difference_in_differences._did import (
    _require_four_cells as require_placebo_cells,
)
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import StatisticalTestResult
from stat_engine.hypothesis_testing._hypothesis import require_significance_level


@dataclass(frozen=True)
class PlaceboDidRequest:
    """Run a fake DiD entirely within pre-treatment periods.

    Observations with ``time_index >= placebo_time`` receive a synthetic
    ``post`` indicator; earlier pre periods are synthetic pre. The true
    policy has not started (all ``post_period`` in the panel remain 0).
    """

    panel: DidPanelData
    placebo_time: int


def build_placebo_panel(request: PlaceboDidRequest) -> DidPanelData:
    if not isinstance(request, PlaceboDidRequest):
        raise ValidationError(
            "data must be PlaceboDidRequest",
            field="data",
        )
    base = parse_did_panel(request.panel)
    pre = pre_period_rows(base)
    if pre is None:
        raise ValidationError(
            "placebo test requires pre-period observations",
            field="post_period",
        )
    if pre.time_index is None:
        raise ValidationError(
            "placebo test requires time_index on the panel",
            field="time_index",
        )
    times = unique_sorted_times(pre.time_index)
    if request.placebo_time not in times:
        raise ValidationError(
            "placebo_time must appear among pre-period time_index values",
            field="placebo_time",
        )
    if request.placebo_time <= min(times):
        raise ValidationError(
            "placebo_time must leave at least one earlier pre period",
            field="placebo_time",
        )
    fake_post = tuple(
        1 if time >= request.placebo_time else 0 for time in pre.time_index
    )
    placebo = DidPanelData(
        treatment_group=pre.treatment_group,
        post_period=fake_post,
        outcome=pre.outcome,
        unit_id=pre.unit_id,
        time_index=pre.time_index,
    )
    require_placebo_cells(placebo.treatment_group, placebo.post_period)
    return placebo


class PlaceboDidTest(Algorithm[PlaceboDidRequest, StatisticalTestResult]):
    """Placebo DiD using a fake post date before true treatment onset.

    A large or significant placebo estimate suggests pre-existing divergence
    or misspecification. Statistical insignificance does not guarantee valid
    parallel trends at the true policy date.
    """

    name = "placebo_did_test"

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        confidence_level: float = 0.95,
        cluster_by_unit: bool = True,
    ) -> None:
        self.alpha = require_significance_level(alpha)
        self.confidence_level = require_significance_level(confidence_level)
        self.cluster_by_unit = cluster_by_unit

    def validate(self, data: PlaceboDidRequest) -> None:
        build_placebo_panel(data)

    def execute(self, data: PlaceboDidRequest) -> StatisticalTestResult:
        placebo_panel = build_placebo_panel(data)
        warnings = [
            SIGNIFICANCE_NOT_CAUSALITY,
            "Placebo DiD tests design in pre-treatment periods only.",
        ]
        inference = did_coefficient_inference(
            placebo_panel,
            confidence_level=self.confidence_level,
            cluster_by_unit=self.cluster_by_unit
            and placebo_panel.unit_id is not None,
        )
        p_value = inference.p_value
        if p_value < self.alpha:
            warnings.append(
                "Placebo DiD rejects no effect; parallel trends may fail at "
                "the true adoption date."
            )
        diagnostics = {
            "placebo_time": data.placebo_time,
            "n_pre_observations": len(placebo_panel.outcome),
            "placebo_att": inference.att_estimate,
        }
        result = did_statistical_result(
            self.name,
            inference=inference,
            alpha=self.alpha,
            warnings=warnings,
            diagnostics=diagnostics,
        )
        meta = dict(result.metadata)
        meta["test_kind"] = "placebo_did"
        meta["identifies_causal_effect"] = False
        return StatisticalTestResult(
            algorithm_name=result.algorithm_name,
            statistic=result.statistic,
            p_value=result.p_value,
            degrees_of_freedom=result.degrees_of_freedom,
            effect_size=result.effect_size,
            confidence_interval=result.confidence_interval,
            sample_size=result.sample_size,
            assumptions=result.assumptions,
            null_hypothesis=(
                "No placebo differential change before true policy (fake DiD is zero)."
            ),
            alternative_hypothesis="Fake pre-period policy shift differs by group.",
            diagnostics=result.diagnostics,
            warnings=result.warnings,
            interpretation=(
                f"Placebo DiD estimate = {inference.att_estimate:.6g} "
                f"(p_value={p_value:.6g}). This is not evidence of causal "
                f"impact at the real post period. {SIGNIFICANCE_NOT_CAUSALITY}"
            ),
            metadata=meta,
        )