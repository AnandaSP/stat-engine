"""Multinomial distribution.

``n`` independent trials with ``m`` category probabilities ``p_1, ..., p_m``
produce a count vector ``(X_1, ..., X_m)``:

    P(X = x) = n! / (x_1! ... x_m!) p_1^x_1 ... p_m^x_m

when the counts are non-negative integers that sum to ``n``. The mean of
category ``i`` is ``n p_i``. The variance is the covariance matrix

    Var(X_i) = n p_i (1 - p_i)
    Cov(X_i, X_j) = -n p_i p_j    for i different from j

The log mass uses ``lgamma``. A category with probability 0 and count 0
contributes 0 to that sum; a positive count on a zero probability is
impossible. Sampling draws the categories as successive binomials, using
the binomial inversion sampler on the conditional probability that remains.

The CDF is the lower orthant ``P(X_1 <= b_1, ..., X_m <= b_m)``. It sums
the log masses of the compositions inside those bounds.

Assumptions: ``n`` is an integer at least 0. The category probabilities
are finite, lie in ``[0, 1]``, and sum to 1 within the shared absolute
tolerance ``1e-12``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from stat_engine.core.errors import ValidationError
from stat_engine.distributions.discrete._discrete import (
    exp_probability,
    floor_point,
    integer_point,
    log_add_exp,
    log_probability,
    parse_real_sequence,
    require_count,
    require_generator,
    require_sample_size,
    unit_interval,
)
from stat_engine.distributions.discrete.binomial import sample_binomial
from stat_engine.probability._probability import (
    require_probabilities,
    require_total_probability,
)


@dataclass(frozen=True)
class CompositionSupport:
    """Non-negative integer vectors of a fixed length that sum to ``n``."""

    n: int
    categories: int


@dataclass(frozen=True)
class Multinomial:
    """Multinomial distribution for ``n`` trials and category probabilities.

    ``mean`` returns one mean per category. ``variance`` returns the
    covariance matrix, row by row. ``pmf``, ``log_pmf``, and ``cdf`` take
    a sequence with one entry per category.
    """

    n: int
    probabilities: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "n", require_count(self.n, field="n", minimum=0))
        probabilities = require_probabilities(
            self.probabilities,
            field="probabilities",
        )
        require_total_probability(probabilities)
        object.__setattr__(self, "probabilities", probabilities)

    def parameters(self) -> dict[str, int | tuple[float, ...]]:
        """Return ``n`` and the category probabilities."""
        return {"n": self.n, "probabilities": self.probabilities}

    def support(self) -> CompositionSupport:
        """Return the trial count and the number of categories."""
        return CompositionSupport(self.n, len(self.probabilities))

    def pmf(self, counts: object) -> float:
        """Return ``P(X = counts)``."""
        parsed = _counts(counts, categories=len(self.probabilities))
        if parsed is None:
            return 0.0
        return multinomial_pmf(self.n, self.probabilities, parsed)

    def log_pmf(self, counts: object) -> float:
        """Return ``log P(X = counts)``, or ``-inf`` for an impossible vector."""
        parsed = _counts(counts, categories=len(self.probabilities))
        if parsed is None:
            return float("-inf")
        return multinomial_log_pmf(self.n, self.probabilities, parsed)

    def cdf(self, bounds: object) -> float:
        """Return ``P(X_1 <= b_1, ..., X_m <= b_m)``."""
        parsed = _bounds(bounds, categories=len(self.probabilities))
        if any(bound < 0 for bound in parsed):
            return 0.0
        if sum(bound for bound in parsed) < self.n:
            return 0.0
        if all(bound >= self.n for bound in parsed):
            return 1.0
        counts = _orthant_counts(parsed, self.n)
        if self.n <= 60:
            total = math.fsum(
                multinomial_pmf(self.n, self.probabilities, vector) for vector in counts
            )
            return unit_interval(total)
        log_total = float("-inf")
        for vector in counts:
            log_total = log_add_exp(
                log_total,
                multinomial_log_pmf(self.n, self.probabilities, vector),
            )
        return unit_interval(exp_probability(log_total))

    def mean(self) -> tuple[float, ...]:
        """Return ``(n p_1, ..., n p_m)``."""
        return tuple(self.n * probability for probability in self.probabilities)

    def variance(self) -> tuple[tuple[float, ...], ...]:
        """Return the covariance matrix of the count vector."""
        rows: list[tuple[float, ...]] = []
        for row_index, row_probability in enumerate(self.probabilities):
            row: list[float] = []
            for column_index, column_probability in enumerate(self.probabilities):
                if row_index == column_index:
                    covariance = self.n * row_probability * (1.0 - row_probability)
                else:
                    covariance = -self.n * row_probability * column_probability
                row.append(covariance)
            rows.append(tuple(row))
        return tuple(rows)

    def sample(
        self,
        size: int = 1,
        *,
        generator: random.Random | None = None,
    ) -> tuple[tuple[int, ...], ...]:
        """Draw ``size`` independent multinomial count vectors."""
        count = require_sample_size(size)
        random_generator = require_generator(generator)
        return tuple(
            _sample_counts(self.n, self.probabilities, random_generator)
            for _ in range(count)
        )


def multinomial_pmf(
    n: int,
    probabilities: tuple[float, ...],
    counts: tuple[int, ...],
) -> float:
    """Return ``P(X = counts)``, using the coefficient when ``n`` is modest."""
    if len(counts) != len(probabilities) or any(count < 0 for count in counts):
        return 0.0
    if sum(counts) != n:
        return 0.0
    if n <= 60:
        coefficient = _coefficient(counts)
        probability = float(coefficient)
        for count, category_probability in zip(counts, probabilities, strict=True):
            probability *= category_probability**count
        if math.isfinite(probability):
            return probability
    return exp_probability(multinomial_log_pmf(n, probabilities, counts))


def _coefficient(counts: tuple[int, ...]) -> int:
    coefficient = 1
    remaining = sum(counts)
    for count in counts[:-1]:
        coefficient *= math.comb(remaining, count)
        remaining -= count
    return coefficient


def multinomial_log_pmf(
    n: int,
    probabilities: tuple[float, ...],
    counts: tuple[int, ...],
) -> float:
    """Return ``log P(X = counts)`` for a multinomial law."""
    if len(counts) != len(probabilities):
        return float("-inf")
    if any(count < 0 for count in counts) or sum(counts) != n:
        return float("-inf")
    log_mass = math.lgamma(n + 1)
    for count, probability in zip(counts, probabilities, strict=True):
        log_mass -= math.lgamma(count + 1)
        if count == 0:
            continue
        if probability == 0.0:
            return float("-inf")
        log_mass += count * log_probability(probability)
    return log_mass


def _counts(values: object, *, categories: int) -> tuple[int, ...] | None:
    """Return integer counts, or ``None`` when the vector is impossible."""
    sequence = parse_real_sequence(values, field="counts")
    if len(sequence) != categories:
        raise ValidationError(
            "counts must have one entry per category",
            field="counts",
        )
    parsed: list[int] = []
    for index, value in enumerate(sequence):
        point = integer_point(value, field=f"counts[{index}]")
        if point is None:
            return None
        parsed.append(point)
    return tuple(parsed)


def _bounds(values: object, *, categories: int) -> tuple[int, ...]:
    sequence = parse_real_sequence(values, field="bounds")
    if len(sequence) != categories:
        raise ValidationError(
            "bounds must have one entry per category",
            field="bounds",
        )
    return tuple(
        floor_point(value, field=f"bounds[{index}]")
        for index, value in enumerate(sequence)
    )


def _orthant_counts(
    bounds: tuple[int, ...],
    n: int,
) -> Sequence[tuple[int, ...]]:
    """Return compositions of ``n`` whose entries stay within ``bounds``."""
    collected: list[tuple[int, ...]] = []
    _walk(bounds, 0, n, (), collected)
    return collected


def _walk(
    bounds: tuple[int, ...],
    index: int,
    remaining: int,
    chosen: tuple[int, ...],
    collected: list[tuple[int, ...]],
) -> None:
    if index == len(bounds) - 1:
        if remaining <= bounds[index]:
            collected.append(chosen + (remaining,))
        return
    limit = min(remaining, bounds[index])
    for take in range(limit + 1):
        _walk(bounds, index + 1, remaining - take, chosen + (take,), collected)


def _sample_counts(
    n: int,
    probabilities: tuple[float, ...],
    generator: random.Random,
) -> tuple[int, ...]:
    remaining = n
    remaining_probability = 1.0
    counts: list[int] = []
    last = len(probabilities) - 1
    for index, probability in enumerate(probabilities):
        if index == last:
            counts.append(remaining)
            break
        if remaining == 0 or remaining_probability == 0.0 or probability == 0.0:
            counts.append(0)
        else:
            conditional = probability / remaining_probability
            if conditional > 1.0:
                conditional = 1.0
            draw = sample_binomial(remaining, conditional, generator)
            counts.append(draw)
            remaining -= draw
        remaining_probability -= probability
        if remaining_probability < 0.0:
            remaining_probability = 0.0
    return tuple(counts)
