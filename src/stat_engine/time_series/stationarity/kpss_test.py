"""KPSS stationarity test."""

from __future__ import annotations

import numpy as np

from stat_engine.core.results import StatisticalTestResult
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._hypothesis import Alternative
from stat_engine.hypothesis_testing._result import hypothesis_test_result
from stat_engine.time_series._series import require_time_series
from stat_engine.time_series.stationarity._kpss import (
    kwiatkowski_phillips_schmidt_shin,
)
from stat_engine.time_series.stationarity.adf_test import _as_float


class KpssTest(HypothesisTest):
    """KPSS test: H0 is (level) stationarity."""

    name = "kpss_test"

    def __init__(
        self,
        *,
        regression: str = "c",
        nlags: int | str | None = "auto",
        alpha: float = 0.05,
        alternative: Alternative = Alternative.GREATER,
    ) -> None:
        super().__init__(alpha=alpha, alternative=alternative)
        self.regression = regression
        self.nlags = nlags

    def validate(self, data: object) -> None:
        require_time_series(data, min_size=8)

    def execute(self, data: object) -> StatisticalTestResult:
        series, missing = require_time_series(data, min_size=8)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing values before testing.")
        values = np.asarray(series, dtype=float)
        result = kwiatkowski_phillips_schmidt_shin(
            values,
            regression=self.regression,
            nlags=self.nlags,
        )
        if result["p_value"] in (0.01, 0.10):
            warnings.append(
                "KPSS p-values are interpolated from tabulated critical values; "
                "boundary statistics can be approximate."
            )
        return hypothesis_test_result(
            self.name,
            null_hypothesis=(
                "The series is stationary around a constant."
                if self.regression == "c"
                else "The series is trend stationary."
            ),
            alternative=self.alternative,
            alpha=self.alpha,
            statistic=_as_float(result["statistic"]),
            p_value=_as_float(result["p_value"]),
            sample_size=len(values),
            assumptions=(
                "Long-run variance estimated with a Bartlett kernel.",
                "P-values interpolated from Kwiatkowski et al. (1992) critical values.",
            ),
            diagnostics={
                "lags": result["lags"],
                "critical_values": result["critical_values"],
                "regression": result["regression"],
            },
            warnings=warnings,
            metadata={"nlags": self.nlags, "regression": self.regression},
        )