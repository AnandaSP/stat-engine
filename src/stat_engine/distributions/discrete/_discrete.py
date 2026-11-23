"""Checks and numeric helpers shared by discrete distributions.

A probability parameter uses the same unit-interval rule as the probability
package. Integer supports, inversion sampling, and log-sum-exp are shared
because every univariate distribution here is a mass function on the
integers. Distribution-specific formulas stay in their own modules.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from stat_engine.core.errors import StatEngineError, ValidationError
from stat_engine.probability._probability import require_probability, require_real


@dataclass(frozen=True)
class IntegerSupport:
    """Inclusive integer bounds of a univariate discrete distribution.

    ``upper`` is ``None`` when every sufficiently large integer is included.
    """

    lower: int
    upper: int | None

    def contains(self, point: int) -> bool:
        """Return whether ``point`` is inside the support."""
        if point < self.lower:
            return False
        return self.upper is None or point <= self.upper


def require_count(value: object, *, field: str, minimum: int) -> int:
    """Return an integer count at least ``minimum``.

    An integer-valued float such as ``5.0`` is accepted and stored as an
    integer. Booleans are rejected.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{field} must be an integer", field=field)
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValidationError(f"{field} must be an integer", field=field)
        try:
            value = int(value)
        except OverflowError as exc:
            raise ValidationError(f"{field} must be finite", field=field) from exc
    if value < minimum:
        raise ValidationError(
            f"{field} must be greater than or equal to {minimum}",
            field=field,
        )
    return int(value)


def require_rate(value: object, *, field: str = "mu") -> float:
    """Return a finite rate at least 0."""
    number = require_real(value, field=field)
    if number < 0.0:
        raise ValidationError(f"{field} must be non-negative", field=field)
    return float(number)


def require_success_probability(value: object, *, field: str = "p") -> float:
    """Return a success probability in ``(0, 1]``.

    Zero is rejected. A geometric or negative binomial law with no chance
    of success does not place probability 1 on the integers.
    """
    probability = require_probability(value, field=field)
    if probability == 0.0:
        raise ValidationError(f"{field} must be greater than 0", field=field)
    return probability


def integer_point(value: object, *, field: str = "x") -> int | None:
    """Return an integer evaluation point.

    A non-integer finite real is outside every integer support, so the
    probability mass there is 0 and this function returns ``None``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{field} must be a real number", field=field)
    if isinstance(value, int):
        return value
    if not math.isfinite(value):
        raise ValidationError(f"{field} must be finite", field=field)
    if not value.is_integer():
        return None
    try:
        return int(value)
    except OverflowError as exc:
        raise ValidationError(f"{field} must be finite", field=field) from exc


def floor_point(value: object, *, field: str = "x") -> int:
    """Return the greatest integer at most ``value`` for a discrete CDF."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{field} must be a real number", field=field)
    if isinstance(value, int):
        return value
    if not math.isfinite(value):
        raise ValidationError(f"{field} must be finite", field=field)
    try:
        return math.floor(value)
    except OverflowError as exc:
        raise ValidationError(f"{field} must be finite", field=field) from exc


def require_generator(generator: object) -> random.Random:
    """Return the generator to draw from, or a new unseeded one."""
    if generator is None:
        return random.Random()
    if isinstance(generator, random.Random):
        return generator
    raise ValidationError(
        "generator must be a random.Random",
        field="generator",
    )


def require_sample_size(size: object) -> int:
    """Return a non-negative sample size."""
    return require_count(size, field="size", minimum=0)


def log_probability(probability: float) -> float:
    """Return ``log(probability)``, with ``log(0) = -inf``."""
    if probability == 0.0:
        return float("-inf")
    if probability == 1.0:
        return 0.0
    return math.log(probability)


def exp_probability(log_value: float) -> float:
    """Return ``exp(log_value)`` for a log probability, or 0 when it underflows."""
    if not math.isfinite(log_value):
        return 0.0
    if log_value == 0.0:
        return 1.0
    try:
        value = math.exp(log_value)
    except OverflowError:
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return float(value)


def unit_interval(probability: float) -> float:
    """Return ``probability`` clipped into ``[0, 1]`` when rounding crosses an end."""
    if 0.0 <= probability <= 1.0:
        return probability
    if -1e-8 <= probability <= 1.0 + 1e-8:
        return min(1.0, max(0.0, probability))
    raise StatEngineError("probability is outside the unit interval")


def finite_moment(value: float, *, name: str) -> float:
    """Return a moment that fits in a finite float."""
    if not math.isfinite(value):
        raise StatEngineError(f"{name} is too large to represent as a finite float")
    return float(value)


def sample_by_inversion(
    *,
    log_mass_at_zero: float,
    log_ratio: Callable[[int], float],
    generator: random.Random,
    upper: int | None,
) -> int:
    """Draw one integer by inverting the CDF from 0 upward.

    ``log_ratio(k)`` is ``log P(X = k) - log P(X = k - 1)`` for ``k >= 1``.
    The walk stops at ``upper`` when the support is finite. A step that no
    longer changes the CDF in floating point ends the draw: the remaining
    outcomes have no mass at this precision.
    """
    uniform = generator.random()
    if uniform == 0.0:
        return 0
    log_uniform = math.log(uniform)
    log_term = log_mass_at_zero
    log_cdf = log_term
    point = 0
    while log_cdf < log_uniform:
        if upper is not None and point >= upper:
            return upper
        point += 1
        log_term += log_ratio(point)
        updated = log_add_exp(log_cdf, log_term)
        if updated == log_cdf:
            return point
        log_cdf = updated
    return point


def running_log_mass(
    log_start: float,
    steps: int,
    log_ratio: Callable[[int], float],
    *,
    first_index: int,
) -> float:
    """Return the log of a sum of ``steps`` consecutive masses after ``log_start``.

    ``steps`` counts terms after the starting term. ``log_ratio`` receives
    the index of each new term, beginning at ``first_index``.
    """
    log_total = log_start
    log_term = log_start
    for offset in range(steps):
        log_term += log_ratio(first_index + offset)
        log_total = log_add_exp(log_total, log_term)
    return log_total


def log_add_exp(left: float, right: float) -> float:
    """Return ``log(exp(left) + exp(right))`` without overflowing the exponentials."""
    if left == float("-inf"):
        return right
    if right == float("-inf"):
        return left
    if left > right:
        return left + math.log1p(math.exp(right - left))
    return right + math.log1p(math.exp(left - right))


def parse_real_sequence(values: object, *, field: str) -> Sequence[object]:
    """Reject strings and other non-sequences before reading entries."""
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise ValidationError(
            f"{field} must be a sequence of real numbers",
            field=field,
        )
    return values
