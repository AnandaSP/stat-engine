"""Time-series foundation: independent numerics and optional statsmodels checks."""

from __future__ import annotations

import numpy as np
import pytest

from stat_engine.time_series import (
    Acf,
    AdfTest,
    KpssTest,
    MovingAverage,
    Pacf,
    sample_acf,
)
from stat_engine.time_series.decomposition.moving_average import _moving_average


def test_trailing_moving_average_hand_mean() -> None:
    series = [1.0, 2.0, 3.0, 4.0, 5.0]
    got = _moving_average(series, window=2, center=False)
    assert got == [1.0, 1.5, 2.5, 3.5, 4.5]


def test_acf_lag_one_hand_formula() -> None:
    series = np.array([1.0, 2.0, 3.0, 4.0])
    centered = series - series.mean()
    expected = float(np.dot(centered[1:], centered[:-1]) / np.dot(centered, centered))
    coefficients = sample_acf(series, nlags=1, adjusted=False)
    assert coefficients[1] == pytest.approx(expected)


def test_acf_algorithm_matches_statsmodels() -> None:
    try:
        from statsmodels.tsa.stattools import acf as sm_acf  # noqa: PLC0415
    except ImportError:
        pytest.skip("statsmodels unavailable")
    rng = np.random.default_rng(2)
    y = rng.normal(0, 1, 40)
    ours = Acf(nlags=5).run(y.tolist())
    reference = sm_acf(y, nlags=5, fft=False)
    assert ours.metadata["evidence"]["autocorrelations"] == pytest.approx(
        reference.tolist(),
        rel=1e-9,
    )


def test_pacf_algorithm_matches_statsmodels() -> None:
    try:
        from statsmodels.tsa.stattools import pacf as sm_pacf  # noqa: PLC0415
    except ImportError:
        pytest.skip("statsmodels unavailable")
    rng = np.random.default_rng(3)
    y = rng.normal(0, 1, 40)
    ours = Pacf(nlags=5).run(y.tolist())
    reference = sm_pacf(y, nlags=5)
    assert ours.metadata["evidence"]["partial_autocorrelations"] == pytest.approx(
        reference.tolist(),
        rel=1e-9,
    )


def test_adf_test_matches_statsmodels() -> None:
    try:
        from statsmodels.tsa.stattools import adfuller  # noqa: PLC0415
    except ImportError:
        pytest.skip("statsmodels unavailable")
    rng = np.random.default_rng(0)
    stationary = rng.normal(0, 1, 50)
    result = AdfTest(maxlag=1, autolag=None).run(stationary.tolist())
    reference = adfuller(stationary, maxlag=1, autolag=None)
    assert result.statistic == pytest.approx(reference[0], rel=1e-9)
    assert result.p_value == pytest.approx(reference[1], rel=1e-6)
    assert result.null_hypothesis is not None


def test_kpss_test_matches_statsmodels() -> None:
    try:
        from statsmodels.tsa.stattools import kpss  # noqa: PLC0415
    except ImportError:
        pytest.skip("statsmodels unavailable")
    rng = np.random.default_rng(0)
    walk = np.cumsum(rng.normal(0, 1, 50))
    result = KpssTest().run(walk.tolist())
    reference = kpss(walk)
    assert result.statistic == pytest.approx(float(reference[0]), rel=1e-9)
    assert result.p_value == pytest.approx(float(reference[1]), rel=1e-6)


def test_moving_average_algorithm_structure() -> None:
    result = MovingAverage(window=3).run([1.0, 2.0, 3.0, 4.0, 5.0])
    assert len(result.metadata["evidence"]["smoothed_values"]) == 5
    assert result.metadata["sample_size"] == 5


def test_adf_rejects_constant_series() -> None:
    from stat_engine.core import ValidationError

    with pytest.raises(ValidationError):
        AdfTest().run([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])