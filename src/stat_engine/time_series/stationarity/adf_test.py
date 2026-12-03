"""Augmented Dickey--Fuller unit-root test."""

from __future__ import annotations

import numpy as np

from stat_engine.core.results import StatisticalTestResult
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._hypothesis import Alternative
from stat_engine.hypothesis_testing._result import hypothesis_test_result
from stat_engine.time_series._series import require_time_series
from stat_engine.time_series.stationarity._adf import augmented_dickey_fuller


def _as_float(value: object) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    raise TypeError("expected a numeric ADF result field")


def _as_int(value: object) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise TypeError("expected an integer ADF result field")


class AdfTest(HypothesisTest):
    """ADF test with MacKinnon p-values (constant specification only)."""

    name = "adf_test"

    def __init__(
        self,
        *,
        maxlag: int | None = None,
        autolag: str | None = "aic",
        alpha: float = 0.05,
        alternative: Alternative = Alternative.LESS,
    ) -> None:
        super().__init__(alpha=alpha, alternative=alternative)
        self.maxlag = maxlag
        self.autolag = autolag

    def validate(self, data: object) -> None:
        require_time_series(data, min_size=8)

    def execute(self, data: object) -> StatisticalTestResult:
        series, missing = require_time_series(data, min_size=8)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing values before testing.")
        values = np.asarray(series, dtype=float)
        result = augmented_dickey_fuller(
            values,
            maxlag=self.maxlag,
            autolag=self.autolag,
        )
        if self.alternative is not Alternative.LESS:
            warnings.append(
                "ADF is one-sided with H1: stationary (coefficient < 0); "
                "using the MacKinnon lower-tail p-value."
            )
        return hypothesis_test_result(
            self.name,
            null_hypothesis="The series has a unit root (constant specification).",
            alternative=self.alternative,
            alpha=self.alpha,
            statistic=_as_float(result["statistic"]),
            p_value=_as_float(result["p_value"]),
            sample_size=_as_int(result["nobs"]),
            assumptions=(
                "Augmented Dickey--Fuller regression with optional AIC lag search.",
                "MacKinnon approximate p-values (2010 tables).",
            ),
            diagnostics={
                "used_lags": result["used_lags"],
                "critical_values": result["critical_values"],
                "regression": result["regression"],
            },
            warnings=warnings,
            metadata={"autolag": self.autolag, "maxlag": self.maxlag},
        )