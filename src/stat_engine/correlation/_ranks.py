"""Rank helpers used by correlation (avoids importing hypothesis_testing)."""

from __future__ import annotations

from collections.abc import Sequence


def average_ranks(values: Sequence[float]) -> tuple[list[float], list[int]]:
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