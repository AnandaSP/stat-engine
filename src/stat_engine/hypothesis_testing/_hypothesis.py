"""Alternative hypotheses and significance levels."""

from __future__ import annotations

from enum import Enum

from stat_engine.core.errors import ValidationError
from stat_engine.distributions.discrete.binomial import Binomial


class Alternative(Enum):
    """Direction of the alternative hypothesis."""

    TWO_SIDED = "two_sided"
    LESS = "less"
    GREATER = "greater"


def require_alternative(alternative: object) -> Alternative:
    if not isinstance(alternative, Alternative):
        raise ValidationError(
            "alternative must be an Alternative",
            field="alternative",
        )
    return alternative


def require_significance_level(alpha: object, *, field: str = "alpha") -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValidationError(f"{field} must be a real number", field=field)
    level = float(alpha)
    if not 0.0 < level < 1.0:
        raise ValidationError(f"{field} must be between 0 and 1", field=field)
    return level


def reject_null(p_value: float, *, alpha: float) -> bool:
    return p_value < alpha


def interpretation_at_alpha(
    *,
    p_value: float,
    alpha: float,
    null_hypothesis: str,
) -> str:
    if reject_null(p_value, alpha=alpha):
        return (
            f"At significance level {alpha}, reject {null_hypothesis} "
            f"(p_value = {p_value:.6g} < {alpha})."
        )
    return (
        f"At significance level {alpha}, do not reject {null_hypothesis} "
        f"(p_value = {p_value:.6g} >= {alpha})."
    )


def exact_binomial_p_value(
    successes: int,
    trials: int,
    null_probability: float,
    *,
    alternative: Alternative,
) -> float:
    """Return an exact p-value under ``Binomial(trials, null_probability)``."""
    if successes < 0 or successes > trials:
        raise ValidationError(
            "successes must be between 0 and trials",
            field="successes",
        )
    distribution = Binomial(trials, null_probability)
    if alternative is Alternative.LESS:
        return distribution.cdf(successes)
    if alternative is Alternative.GREATER:
        if successes == 0:
            return 1.0
        return 1.0 - distribution.cdf(successes - 1)
    observed = distribution.pmf(successes)
    total = 0.0
    for outcome in range(trials + 1):
        probability = distribution.pmf(outcome)
        if probability <= observed + 1e-15:
            total += probability
    return min(total, 1.0)