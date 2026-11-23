"""Moment, excess, and adjusted excess kurtosis.

Let m_k be the kth central moment divided by n. The Pearson moment
kurtosis is

    beta_2 = m_4 / m_2^2

A normal distribution has beta_2 = 3. Excess kurtosis subtracts that
reference value:

    g2 = beta_2 - 3

The bias-adjusted excess kurtosis, for n >= 4, follows the k-statistic
formula used by ``scipy.stats.kurtosis(fisher=True, bias=False)``:

    G2 = ((n^2 - 1) * beta_2 - 3 * (n - 1)^2) / ((n - 2) * (n - 3))

Moment and excess kurtosis need at least two observations and a positive
second moment. Adjusted excess kurtosis needs at least four. The default
is excess kurtosis, matching ``scipy.stats.kurtosis`` with ``fisher=True``
and ``bias=True``.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.descriptive._numeric import (
    MissingValuePolicy,
    _finite,
    central_moment,
    numeric_result,
    parse_numeric_sample,
    require_missing_policy,
)


class KurtosisKind(Enum):
    """Which kurtosis coefficient to report."""

    MOMENT = "moment"
    EXCESS = "excess"
    ADJUSTED_EXCESS = "adjusted_excess"


class Kurtosis(Algorithm[Sequence[object], AnalysisResult]):
    """Kurtosis of a one-dimensional numeric sample.

    ``metadata["kurtosis"]`` is the coefficient.
    ``metadata["kurtosis_kind"]`` names the definition.
    """

    name = "kurtosis"

    def __init__(
        self,
        *,
        kind: KurtosisKind = KurtosisKind.EXCESS,
        missing: MissingValuePolicy = MissingValuePolicy.ERROR,
    ) -> None:
        self.kind = _require_kind(kind)
        self.missing = require_missing_policy(missing)

    def validate(self, data: Sequence[object]) -> None:
        """Raise ``ValidationError`` when kurtosis is undefined for ``data``."""
        values, _missing_count = parse_numeric_sample(data, missing=self.missing)
        calculate_kurtosis(values, kind=self.kind)

    def execute(self, data: Sequence[object]) -> AnalysisResult:
        """Return the selected kurtosis of a validated sample."""
        values, missing_count = parse_numeric_sample(data, missing=self.missing)
        value = calculate_kurtosis(values, kind=self.kind)
        return numeric_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            statistics={"kurtosis": value, "kurtosis_kind": self.kind.value},
        )


def calculate_kurtosis(values: Sequence[int | float], *, kind: KurtosisKind) -> float:
    """Return the selected kurtosis of ``values``."""
    count = len(values)
    if kind is KurtosisKind.ADJUSTED_EXCESS and count < 4:
        raise ValidationError(
            "adjusted excess kurtosis requires at least 4 observations",
            field="data",
        )
    if count < 2:
        raise ValidationError(
            "kurtosis requires at least 2 observations",
            field="data",
        )
    second = central_moment(values, 2)
    fourth = central_moment(values, 4)
    if second == 0.0:
        raise ValidationError(
            "kurtosis is undefined when the variance is zero",
            field="data",
        )
    ratio = fourth / (second ** 2)
    if kind is KurtosisKind.MOMENT:
        value = ratio
    elif kind is KurtosisKind.EXCESS:
        value = ratio - 3.0
    else:
        numerator = ((count * count) - 1.0) * ratio - 3.0 * ((count - 1) ** 2)
        value = numerator / ((count - 2) * (count - 3))
    return _finite(value, statistic="kurtosis")


def _require_kind(kind: object) -> KurtosisKind:
    if not isinstance(kind, KurtosisKind):
        raise ValidationError("kind must be a KurtosisKind", field="kind")
    return kind
