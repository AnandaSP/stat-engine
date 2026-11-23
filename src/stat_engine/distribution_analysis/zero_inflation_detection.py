"""Zero-frequency evidence for one numeric sample.

The result always reports how many observations are exact zeros. When every
value is a non-negative integer and the sample mean is positive, that
proportion is compared with the Poisson probability ``exp(-mean)``. The
zero frequency is marked elevated when the observed proportion exceeds that
probability by at least ``zero_margin``. The default margin is 0.05.

The comparison uses the sample mean as the Poisson mean. It is a descriptive
cutoff, not a score test, and it does not identify a zero-inflated model.
Data that are not non-negative integers still report the zero proportion.
The Poisson comparison is then omitted.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.descriptive._numeric import (
    MissingValuePolicy,
    arithmetic_mean,
    parse_numeric_sample,
    require_missing_policy,
)
from stat_engine.distribution_analysis._analysis import (
    distribution_result,
    is_nonnegative_integer_sample,
)

_DEFAULT_MARGIN = 0.05
_ELEVATION_RULE = (
    "zero_proportion exceeds the Poisson zero probability by at least zero_margin"
)


class ZeroInflationDetection(Algorithm[Sequence[object], AnalysisResult]):
    """Exact-zero frequency and a Poisson comparison for count-like data.

    ``metadata["evidence"]`` holds the zero proportion and, when applicable,
    the Poisson comparison. ``identifies_distribution`` is false.
    """

    name = "zero_inflation_detection"

    def __init__(
        self,
        *,
        zero_margin: float = _DEFAULT_MARGIN,
        missing: MissingValuePolicy = MissingValuePolicy.ERROR,
    ) -> None:
        self.zero_margin = _require_margin(zero_margin)
        self.missing = require_missing_policy(missing)

    def validate(self, data: Sequence[object]) -> None:
        """Raise ``ValidationError`` when ``data`` is not a numeric sample."""
        parse_numeric_sample(data, missing=self.missing)

    def execute(self, data: Sequence[object]) -> AnalysisResult:
        """Return zero-frequency evidence for a validated sample."""
        values, missing_count = parse_numeric_sample(data, missing=self.missing)
        evidence, limitations = _zero_evidence(values, margin=self.zero_margin)
        return distribution_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            evidence=evidence,
            limitations=limitations,
        )


def _zero_evidence(
    values: Sequence[int | float],
    *,
    margin: float,
) -> tuple[dict[str, object], tuple[str, ...]]:
    count = len(values)
    zero_count = sum(1 for value in values if float(value) == 0.0)
    proportion = zero_count / count
    mean = arithmetic_mean(values)
    count_like = is_nonnegative_integer_sample(values)
    limitations: list[str] = [
        "The elevation flag is a fixed margin, not a hypothesis test."
    ]
    poisson_probability: float | None = None
    excess: float | None = None
    elevated = False
    if not count_like:
        limitations.append(
            "The Poisson zero comparison applies only to non-negative integers."
        )
    elif mean < 0.0:
        limitations.append("A negative mean has no Poisson zero probability.")
    elif mean == 0.0:
        poisson_probability = 1.0
        excess = proportion - 1.0
        limitations.append(
            "The sample mean is 0, so the Poisson zero probability is 1."
        )
    else:
        poisson_probability = math.exp(-mean)
        excess = proportion - poisson_probability
        elevated = excess >= margin
    return (
        {
            "zero_count": zero_count,
            "zero_proportion": proportion,
            "nonnegative_integer": count_like,
            "mean": mean,
            "poisson_zero_probability": poisson_probability,
            "excess_zero_proportion": excess,
            "zero_margin": margin,
            "elevation_rule": _ELEVATION_RULE,
            "elevated_zero_frequency": elevated,
        },
        tuple(limitations),
    )


def _require_margin(margin: object) -> float:
    if isinstance(margin, bool) or not isinstance(margin, (int, float)):
        raise ValidationError("zero_margin must be a real number", field="zero_margin")
    if not math.isfinite(margin) or not 0.0 <= float(margin) <= 1.0:
        raise ValidationError(
            "zero_margin must be between 0 and 1",
            field="zero_margin",
        )
    return float(margin)
