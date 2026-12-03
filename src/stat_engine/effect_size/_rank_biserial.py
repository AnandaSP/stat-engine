"""Rank-biserial correlation from two independent samples."""

from __future__ import annotations

from stat_engine.estimation._sample import require_numeric_sample, require_two_samples
from stat_engine.hypothesis_testing.nonparametric._ranks import average_ranks


def rank_biserial_from_samples(
    first: list[float],
    second: list[float],
) -> tuple[float, dict[str, float]]:
    """Return rank-biserial ``r`` using the first group's Mann-Whitney ``U``."""
    n_first = len(first)
    n_second = len(second)
    combined = [(value, 0) for value in first] + [(value, 1) for value in second]
    combined.sort(key=lambda pair: pair[0])
    values = [pair[0] for pair in combined]
    ranks, _tie_sizes = average_ranks(values)
    rank_sum_first = sum(
        rank for rank, pair in zip(ranks, combined, strict=True) if pair[1] == 0
    )
    u_first = rank_sum_first - n_first * (n_first + 1) / 2.0
    denominator = n_first * n_second
    if denominator == 0:
        return 0.0, {"u_first": u_first, "u_second": 0.0}
    r = (2.0 * u_first) / denominator - 1.0
    u_second = denominator - u_first
    return r, {
        "u_first": u_first,
        "u_second": u_second,
        "rank_sum_first": rank_sum_first,
    }


def parse_two_group_input(data: object) -> tuple[list[float], list[float], int]:
    if not isinstance(data, tuple) or len(data) != 2:
        from stat_engine.core.errors import ValidationError

        raise ValidationError(
            "data must be a pair of numeric samples",
            field="data",
        )
    require_two_samples(data[0], data[1], min_size=1)
    first, missing_first = require_numeric_sample(data[0], min_size=1, field="first")
    second, missing_second = require_numeric_sample(
        data[1],
        min_size=1,
        field="second",
    )
    return first, second, missing_first + missing_second