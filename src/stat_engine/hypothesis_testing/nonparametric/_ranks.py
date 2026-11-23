"""Average ranks and tie corrections for nonparametric tests."""

from __future__ import annotations

from collections.abc import Sequence


def average_ranks(values: Sequence[float]) -> tuple[list[float], list[int]]:
    """Return average ranks (1-based) and per-rank tie group sizes.

    Ties receive the mean of the ranks they would occupy with the
    ``average`` method, matching common nonparametric software.
    """
    count = len(values)
    if count == 0:
        return [], []
    order = sorted(range(count), key=lambda index: values[index])
    ranks = [0.0] * count
    tie_sizes: list[int] = []
    position = 0
    while position < count:
        start = position
        value = values[order[position]]
        while position < count and values[order[position]] == value:
            position += 1
        tie_count = position - start
        average = start + 1 + (tie_count - 1) / 2.0
        for offset in range(tie_count):
            ranks[order[start + offset]] = average
        if tie_count > 1:
            tie_sizes.append(tie_count)
    return ranks, tie_sizes


def tie_correction_factor(ranks: Sequence[float]) -> float:
    """Return the tie correction factor used by Kruskal-Wallis and Mann-Whitney."""
    count = len(ranks)
    if count < 2:
        return 1.0
    sorted_ranks = sorted(ranks)
    tie_cubes = 0.0
    index = 0
    while index < count:
        start = index
        while index < count and sorted_ranks[index] == sorted_ranks[start]:
            index += 1
        tie = index - start
        if tie > 1:
            tie_cubes += tie**3 - tie
    denominator = count**3 - count
    if denominator == 0.0:
        return 1.0
    return 1.0 - tie_cubes / denominator


def average_ranks_by_row(rows: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return average ranks within each row of a related-measures matrix."""
    ranked_rows: list[list[float]] = []
    for row in rows:
        ranked_rows.append(average_ranks(row)[0])
    return ranked_rows


def tie_terms_from_rows(rows: Sequence[Sequence[float]]) -> float:
    """Sum ``t^3 - t`` over tie groups in every row (Friedman correction)."""
    total = 0.0
    for row in rows:
        _, sizes = average_ranks(row)
        for size in sizes:
            total += size**3 - size
    return total