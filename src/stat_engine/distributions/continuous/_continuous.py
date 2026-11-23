"""Checks and special functions shared by continuous distributions.

The lower regularized gamma and the regularized incomplete beta are the
two integrals several families need: gamma and chi-square use the gamma
function, and beta, F, and Student's t use the beta function. Quantiles
on the positive line share one bracket-and-bisect inversion. Each
distribution still owns its own density and moments.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from stat_engine.core.errors import ValidationError
from stat_engine.distributions.discrete._discrete import (
    require_generator,
    require_sample_size,
)
from stat_engine.probability._probability import require_probability, require_real


@dataclass(frozen=True)
class RealSupport:
    """Endpoints of a univariate continuous distribution.

    Infinite endpoints are allowed. ``lower_closed`` and ``upper_closed``
    say whether a finite endpoint belongs to the support.
    """

    lower: float
    upper: float
    lower_closed: bool = True
    upper_closed: bool = True

    def contains(self, point: float) -> bool:
        """Return whether ``point`` is inside the support."""
        if math.isnan(point) or math.isinf(point):
            return False
        if point < self.lower or point > self.upper:
            return False
        if point == self.lower and not self.lower_closed:
            return False
        if point == self.upper and not self.upper_closed:
            return False
        return True


def require_positive(value: object, *, field: str) -> float:
    """Return a finite number strictly greater than 0."""
    number = require_real(value, field=field)
    if number <= 0.0:
        raise ValidationError(f"{field} must be greater than 0", field=field)
    return float(number)


def require_location(value: object, *, field: str) -> float:
    """Return a finite location parameter."""
    return float(require_real(value, field=field))


def real_point(value: object, *, field: str = "x") -> float:
    """Return an evaluation point, allowing positive and negative infinity.

    NaN is rejected. Infinity is a valid query and has density 0 for every
    distribution in this package.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{field} must be a real number", field=field)
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValidationError(f"{field} must be finite", field=field) from exc
    if math.isnan(number):
        raise ValidationError(f"{field} must not be NaN", field=field)
    return number


def probability_argument(value: object, *, field: str = "probability") -> float:
    """Return a probability in the closed unit interval."""
    return require_probability(value, field=field)


def sample_from_quantile(
    quantile: Callable[[float], float],
    size: object,
    generator: object,
) -> tuple[float, ...]:
    """Draw ``size`` values by applying ``quantile`` to uniform draws.

    A uniform draw of 0 is moved to the next representable positive float
    so a quantile that diverges at 0 stays finite.
    """
    count = require_sample_size(size)
    random_generator = require_generator(generator)
    draws: list[float] = []
    for _ in range(count):
        uniform = random_generator.random()
        if uniform == 0.0:
            uniform = math.nextafter(0.0, 1.0)
        draws.append(quantile(uniform))
    return tuple(draws)


def positive_quantile(
    cdf: Callable[[float], float],
    probability: float,
    *,
    guess: float,
) -> float:
    """Invert an increasing CDF on ``[0, inf)``."""
    if probability == 0.0:
        return 0.0
    if probability == 1.0:
        return float("inf")
    low = 0.0
    high = max(guess, 1e-8)
    for _ in range(160):
        if cdf(high) >= probability:
            break
        low = high
        high *= 2.0
        if high > 1e300:
            return float("inf")
    for _ in range(80):
        mid = 0.5 * (low + high)
        if cdf(mid) < probability:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def unit_quantile(
    cdf: Callable[[float], float],
    probability: float,
) -> float:
    """Invert an increasing CDF on the unit interval."""
    if probability == 0.0:
        return 0.0
    if probability == 1.0:
        return 1.0
    low = 0.0
    high = 1.0
    for _ in range(80):
        mid = 0.5 * (low + high)
        if cdf(mid) < probability:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def lower_regularized_gamma(shape: float, value: float) -> float:
    """Return the lower regularized gamma ``P(shape, value)``.

    The series is used when ``value`` is below ``shape + 1``. Otherwise the
    result is the complement of the continued fraction for the upper tail.
    """
    if value < 0.0:
        raise ValidationError("gamma argument must be non-negative", field="x")
    if value == 0.0:
        return 0.0
    if value < shape + 1.0:
        return _gamma_series(shape, value)
    return _complement(_gamma_continued_fraction(shape, value))


def regularized_beta(value: float, left: float, right: float) -> float:
    """Return the regularized incomplete beta ``I_value(left, right)``."""
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    if value < (left + 1.0) / (left + right + 2.0):
        return _beta_front(value, left, right)
    return _complement(_beta_front(1.0 - value, right, left))


def _complement(probability: float) -> float:
    value = 1.0 - probability
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _gamma_series(shape: float, value: float) -> float:
    log_scale = -value + shape * math.log(value) - math.lgamma(shape)
    if log_scale < -745.0:
        return 0.0
    term = 1.0 / shape
    total = term
    denominator = shape
    for _ in range(500):
        denominator += 1.0
        term *= value / denominator
        total += term
        if abs(term) <= abs(total) * 3e-16:
            break
    return math.exp(log_scale) * total


def _gamma_continued_fraction(shape: float, value: float) -> float:
    """Return the upper regularized gamma ``Q(shape, value)``."""
    tiny = 1e-30
    log_scale = -value + shape * math.log(value) - math.lgamma(shape)
    if log_scale < -745.0:
        return 0.0
    denominator = value + 1.0 - shape
    continued_c = 1.0 / tiny
    continued_d = 1.0 / denominator
    estimate = continued_d
    for index in range(1, 500):
        numerator = -index * (index - shape)
        denominator += 2.0
        continued_d = numerator * continued_d + denominator
        if abs(continued_d) < tiny:
            continued_d = tiny
        continued_c = denominator + numerator / continued_c
        if abs(continued_c) < tiny:
            continued_c = tiny
        continued_d = 1.0 / continued_d
        step = continued_d * continued_c
        estimate *= step
        if abs(step - 1.0) <= 3e-15:
            break
    return math.exp(log_scale) * estimate


def _beta_front(value: float, left: float, right: float) -> float:
    log_base = (
        left * math.log(value)
        + right * math.log(1.0 - value)
        - math.lgamma(left)
        - math.lgamma(right)
        + math.lgamma(left + right)
    )
    if log_base < -745.0:
        return 0.0
    return math.exp(log_base) * _beta_fraction(left, right, value) / left


def _beta_fraction(left: float, right: float, value: float) -> float:
    tiny = 1e-30
    qab = left + right
    qap = left + 1.0
    qam = left - 1.0
    continued_c = 1.0
    continued_d = 1.0 - qab * value / qap
    if abs(continued_d) < tiny:
        continued_d = tiny
    continued_d = 1.0 / continued_d
    estimate = continued_d
    for index in range(1, 301):
        twice = 2 * index
        even = index * (right - index) * value / ((qam + twice) * (left + twice))
        continued_d, continued_c, step = _lentz_update(
            continued_d,
            continued_c,
            even,
        )
        estimate *= step
        odd = (
            -(left + index)
            * (qab + index)
            * value
            / ((left + twice) * (qap + twice))
        )
        continued_d, continued_c, step = _lentz_update(
            continued_d,
            continued_c,
            odd,
        )
        estimate *= step
        if abs(step - 1.0) < 3e-15:
            break
    return estimate


def _lentz_update(
    continued_d: float,
    continued_c: float,
    term: float,
) -> tuple[float, float, float]:
    """Apply one modified-Lentz step and return the new pair and factor."""
    tiny = 1e-30
    continued_d = 1.0 + term * continued_d
    if abs(continued_d) < tiny:
        continued_d = tiny
    continued_c = 1.0 + term / continued_c
    if abs(continued_c) < tiny:
        continued_c = tiny
    continued_d = 1.0 / continued_d
    step = continued_d * continued_c
    return continued_d, continued_c, step
