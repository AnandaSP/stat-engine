"""A screening comparison against MCAR, not a causal missingness model.

For each column that is only partly missing, the other numeric columns are
split into rows where that column is missing and rows where it is observed.
Each split with two groups of at least two observed numbers is summarized
by a Welch t statistic. Student's t with the Welch degrees of freedom
supplies a two-sided p-value.

A small p-value means the observed numbers differ between those two groups.
It does not establish MCAR, MAR, or MNAR. This is not Little's MCAR test.
The dataset is not changed.
"""

from __future__ import annotations

import math

from stat_engine.core.algorithm import StatisticalAlgorithm
from stat_engine.core.results import StatisticalTestResult
from stat_engine.data_quality.missing_data._result import DIAGNOSIS_LIMITATION
from stat_engine.data_quality.missing_data._table import (
    BlankStringPolicy,
    FrameCopy,
    missing_cells,
    missing_flags,
    numeric_column,
    observed_numbers,
    read_frame,
    require_blank_policy,
)
from stat_engine.descriptive._numeric import arithmetic_mean
from stat_engine.descriptive.variance import VarianceKind, calculate_variance
from stat_engine.distributions.continuous.student_t import StudentT

_ALPHA = 0.05


class MCARTest(StatisticalAlgorithm[object]):
    """Screen numeric columns for mean shifts tied to other columns' gaps.

    ``metadata["evidence"]["alpha"]`` is the screening cutoff, 0.05.
    ``metadata["modifies_dataset"]`` is false.
    """

    name = "mcar_test"

    def __init__(
        self,
        *,
        blanks: BlankStringPolicy = BlankStringPolicy.MISSING,
    ) -> None:
        self.blanks = require_blank_policy(blanks)

    def validate(self, data: object) -> None:
        """Raise ``ValidationError`` when ``data`` is not a usable frame."""
        read_frame(data, blanks=self.blanks)

    def execute(self, data: object) -> StatisticalTestResult:
        """Return Welch screening comparisons for a validated frame."""
        frame = read_frame(data, blanks=self.blanks)
        comparisons = _comparisons(frame)
        flagged = [
            item
            for item in comparisons
            if isinstance(item["p_value"], float) and item["p_value"] < _ALPHA
        ]
        limitations = [
            "This is a pairwise Welch screening test, not Little's MCAR test.",
            "A p-value does not establish MCAR, MAR, or MNAR.",
            "Only numeric columns are compared, and groups smaller than 2 are omitted.",
        ]
        warnings: tuple[str, ...] = ()
        if flagged:
            warnings = (
                "At least one numeric mean differs by missingness group. "
                "This is not a MAR or MNAR finding.",
            )
        if not comparisons:
            limitations.append(
                "No numeric column had two large enough groups to compare."
            )
        original_missing = missing_cells(frame)
        evidence: dict[str, object] = {
            "method": "welch_mean_screening",
            "alpha": _ALPHA,
            "departure_screen": bool(flagged),
            "comparison_count": len(comparisons),
            "comparisons": tuple(comparisons),
        }
        return StatisticalTestResult(
            algorithm_name=self.name,
            statistic=None,
            p_value=None,
            sample_size=frame.row_count if frame.row_count >= 1 else None,
            null_hypothesis=(
                "Observed numeric column means do not differ between missing and "
                "observed rows of other columns."
            ),
            alternative_hypothesis=(
                "At least one numeric column mean differs by another column's "
                "missingness indicator."
            ),
            assumptions=(
                "Pairwise Welch t-test screen across numeric columns (not Little's "
                "MCAR test).",
                "No multiplicity adjustment is applied across pairwise comparisons.",
            ),
            diagnostics=evidence,
            warnings=warnings,
            metadata={
                "modifies_dataset": False,
                "identifies_issue": False,
                "blank_policy": self.blanks.value,
                "number_changed": 0,
                "columns_affected": (),
                "original_missing_count": original_missing,
                "resulting_missing_count": original_missing,
                "limitations": (DIAGNOSIS_LIMITATION, *limitations),
                "evidence": evidence,
            },
        )


def _comparisons(frame: FrameCopy) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    flags = [missing_flags(column) for column in frame.columns]
    for missing_index, missing_name in enumerate(frame.names):
        indicator = flags[missing_index]
        if not any(indicator) or all(indicator):
            continue
        for outcome_index, outcome_name in enumerate(frame.names):
            if outcome_index == missing_index:
                continue
            if not numeric_column(frame.columns[outcome_index]):
                continue
            comparison = _welch(
                frame,
                indicator=indicator,
                outcome_index=outcome_index,
                missing_name=missing_name,
                outcome_name=outcome_name,
            )
            if comparison is not None:
                results.append(comparison)
    return results


def _welch(
    frame: FrameCopy,
    *,
    indicator: tuple[bool, ...],
    outcome_index: int,
    missing_name: str,
    outcome_name: str,
) -> dict[str, object] | None:
    outcome = frame.columns[outcome_index]
    missing_group = observed_numbers(
        tuple(value for value, flag in zip(outcome, indicator, strict=True) if flag)
    )
    observed_group = observed_numbers(
        tuple(
            value for value, flag in zip(outcome, indicator, strict=True) if not flag
        )
    )
    if len(missing_group) < 2 or len(observed_group) < 2:
        return None
    missing_variance, _divisor = calculate_variance(
        missing_group,
        kind=VarianceKind.SAMPLE,
    )
    observed_variance, _divisor = calculate_variance(
        observed_group,
        kind=VarianceKind.SAMPLE,
    )
    missing_mean = arithmetic_mean(missing_group)
    observed_mean = arithmetic_mean(observed_group)
    scale = missing_variance / len(missing_group)
    scale += observed_variance / len(observed_group)
    difference = missing_mean - observed_mean
    if scale == 0.0:
        return {
            "missing_column": missing_name,
            "compared_column": outcome_name,
            "missing_group_size": len(missing_group),
            "observed_group_size": len(observed_group),
            "mean_difference": difference,
            "statistic": None,
            "degrees_of_freedom": None,
            "p_value": None,
        }
    statistic = difference / math.sqrt(scale)
    degrees = _welch_degrees(
        missing_variance,
        observed_variance,
        len(missing_group),
        len(observed_group),
    )
    if degrees is None:
        probability = None
    else:
        tail = StudentT(degrees).sf(abs(statistic))
        probability = min(1.0, max(0.0, 2.0 * tail))
    return {
        "missing_column": missing_name,
        "compared_column": outcome_name,
        "missing_group_size": len(missing_group),
        "observed_group_size": len(observed_group),
        "mean_difference": difference,
        "statistic": statistic,
        "degrees_of_freedom": degrees,
        "p_value": probability,
    }


def _welch_degrees(
    left_variance: float,
    right_variance: float,
    left_count: int,
    right_count: int,
) -> float | None:
    left = left_variance / left_count
    right = right_variance / right_count
    numerator = (left + right) ** 2
    denominator = 0.0
    if left_count > 1:
        denominator += (left**2) / (left_count - 1)
    if right_count > 1:
        denominator += (right**2) / (right_count - 1)
    if denominator == 0.0 or not math.isfinite(numerator / denominator):
        return None
    return numerator / denominator
