"""Numerical transformer tests with edge cases and reference comparisons."""

from __future__ import annotations

import numpy as np
import pytest

from stat_engine.core import ValidationError
from stat_engine.transformations import (
    BoxCoxTransform,
    Log1pTransform,
    LogTransform,
    MinMaxScaler,
    QuantileTransform,
    ReciprocalTransform,
    RobustScaler,
    SqrtTransform,
    StandardScaler,
    YeoJohnsonTransform,
)


def test_fit_transform_does_not_mutate_input() -> None:
    data = np.array([[1.0, 2.0], [3.0, 4.0]])
    original = data.copy()
    scaler = StandardScaler()
    scaler.fit_transform(data)
    np.testing.assert_array_equal(data, original)


def test_transform_requires_fit() -> None:
    with pytest.raises(ValidationError, match="fit must be called"):
        StandardScaler().transform([1.0, 2.0])


def test_one_dimensional_inputs_preserve_shape() -> None:
    vector = [0.0, 1.0, 2.0, 3.0]
    scaled = StandardScaler().fit_transform(vector)
    assert scaled.shape == (4,)
    matrix = StandardScaler().fit_transform([[0.0], [1.0], [2.0]])
    assert matrix.shape == (3, 1)


def test_log_transform_rejects_non_positive_values() -> None:
    with pytest.raises(ValidationError, match="strictly positive"):
        LogTransform().fit([0.0, 1.0])
    with pytest.raises(ValidationError, match="strictly positive"):
        LogTransform().fit([1.0, 2.0]).transform([1.0, -1.0])


def test_log1p_and_sqrt_domain_checks() -> None:
    with pytest.raises(ValidationError, match="greater than -1"):
        Log1pTransform().fit([-1.0, 0.0])
    with pytest.raises(ValidationError, match="non-negative"):
        SqrtTransform().fit([1.0, -0.5])


def test_reciprocal_rejects_zero() -> None:
    with pytest.raises(ValidationError, match="non-zero"):
        ReciprocalTransform().fit([1.0, 0.0])


def test_elementwise_round_trips() -> None:
    data = np.array([[1.0, 2.0], [3.0, 10.0]])
    for transformer in (
        LogTransform(),
        Log1pTransform(),
        SqrtTransform(),
        ReciprocalTransform(),
    ):
        fitted = transformer.fit(data)
        transformed = fitted.transform(data)
        restored = fitted.inverse_transform(transformed)
        np.testing.assert_allclose(restored, data, rtol=1e-12)


def test_standard_scaler_uses_training_mean_and_population_std() -> None:
    data = np.array([[0.0, 10.0], [2.0, 8.0], [4.0, 6.0]])
    expected = (data - np.mean(data, axis=0)) / np.std(data, axis=0, ddof=0)
    np.testing.assert_allclose(StandardScaler().fit_transform(data), expected)


def test_min_max_scaler_affine_map() -> None:
    data = np.array([[0.0, 1.0], [5.0, 3.0], [10.0, 2.0]])
    transformed = MinMaxScaler().fit_transform(data)
    np.testing.assert_allclose(transformed[:, 0], [0.0, 0.5, 1.0])
    np.testing.assert_allclose(transformed[:, 1], [0.0, 1.0, 0.5])


def test_robust_scaler_uses_median_and_iqr() -> None:
    data = np.array([[0.0, 1.0], [5.0, 3.0], [10.0, 2.0], [100.0, 4.0]])
    center = np.median(data, axis=0)
    low = np.percentile(data, 25.0, axis=0, method="linear")
    high = np.percentile(data, 75.0, axis=0, method="linear")
    expected = (data - center) / (high - low)
    np.testing.assert_allclose(RobustScaler().fit_transform(data), expected)


def test_constant_column_standard_scaler_uses_unit_scale() -> None:
    data = np.array([[3.0, 1.0], [3.0, 2.0], [3.0, 3.0]])
    scaler = StandardScaler().fit(data)
    assert scaler.fitted_parameters["scale"][0] == pytest.approx(1.0)
    transformed = scaler.transform(data)
    np.testing.assert_allclose(transformed[:, 0], 0.0)


def test_constant_min_max_maps_to_lower_bound() -> None:
    data = np.array([[5.0], [5.0], [5.0]])
    transformed = MinMaxScaler().fit_transform(data)
    np.testing.assert_allclose(transformed, 0.0)


def test_box_cox_matches_internal_formula_with_fitted_lambda() -> None:
    from stat_engine.transformations._power import _boxcox_column

    data = np.array([[1.5], [2.0], [3.5], [4.0]])
    transformer = BoxCoxTransform().fit(data)
    lambdas = transformer.fitted_parameters["lambdas"]
    shifted = data + transformer.fitted_parameters["shift"]
    expected = _boxcox_column(shifted[:, 0], float(lambdas[0])).reshape(-1, 1)
    np.testing.assert_allclose(transformer.transform(data), expected, rtol=1e-12)


def _require_scipy_stats() -> object:
    try:
        from scipy import stats
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"scipy.stats unavailable: {exc}")
    return stats


def _require_sklearn_preprocessing() -> tuple[object, object, object]:
    try:
        from sklearn.preprocessing import MinMaxScaler as SklearnMinMaxScaler
        from sklearn.preprocessing import RobustScaler as SklearnRobustScaler
        from sklearn.preprocessing import StandardScaler as SklearnStandardScaler
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"sklearn unavailable: {exc}")
    return SklearnStandardScaler, SklearnMinMaxScaler, SklearnRobustScaler


def test_box_cox_matches_scipy_when_available() -> None:
    stats = _require_scipy_stats()
    data = np.array([[1.5], [2.0], [3.5], [4.0]])
    transformer = BoxCoxTransform().fit(data)
    lambdas = transformer.fitted_parameters["lambdas"]
    shifted = data + transformer.fitted_parameters["shift"]
    expected = stats.boxcox(shifted[:, 0], lmbda=float(lambdas[0])).reshape(-1, 1)
    np.testing.assert_allclose(transformer.transform(data), expected, rtol=1e-10)


def test_yeo_johnson_round_trip_with_mixed_signs() -> None:
    data = np.array([[-2.0, 0.5], [0.0, 1.0], [3.0, 4.0]])
    transformer = YeoJohnsonTransform().fit(data)
    round_trip = transformer.inverse_transform(transformer.transform(data))
    np.testing.assert_allclose(round_trip, data, rtol=1e-10, atol=1e-10)


def test_quantile_uniform_round_trip_on_training_data() -> None:
    data = np.array([[1.0, 10.0], [2.0, 8.0], [3.0, 6.0], [4.0, 4.0]])
    transformer = QuantileTransform(n_quantiles=4, output_distribution="uniform")
    transformed = transformer.fit_transform(data)
    restored = transformer.inverse_transform(transformed)
    np.testing.assert_allclose(restored, data, rtol=1e-6, atol=1e-6)


def test_quantile_normal_output_is_monotone() -> None:
    data = np.array([[1.0], [2.0], [3.0], [100.0]])
    transformed = QuantileTransform(
        n_quantiles=4,
        output_distribution="normal",
    ).fit_transform(data)
    assert np.all(np.diff(np.sort(transformed[:, 0])) >= 0.0)


def test_fitted_parameters_snapshot_is_copy() -> None:
    scaler = StandardScaler().fit([[1.0, 2.0], [3.0, 4.0]])
    params = scaler.fitted_parameters
    assert isinstance(params["mean"], np.ndarray)
    params["mean"][0] = 999.0
    assert scaler.fitted_parameters["mean"][0] != 999.0


def test_feature_count_mismatch_is_rejected() -> None:
    scaler = StandardScaler().fit([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValidationError, match="expected 2 features"):
        scaler.transform([[1.0, 2.0, 3.0]])


def test_quantile_transform_reference_is_deterministic() -> None:
    data = np.array([[1.0], [2.0], [3.0]])
    first = QuantileTransform(n_quantiles=3).fit(data)
    second = QuantileTransform(n_quantiles=3).fit(data)
    np.testing.assert_allclose(
        first.fitted_parameters["references"][0],
        second.fitted_parameters["references"][0],
    )


def test_sklearn_scalers_match_when_available() -> None:
    (
        SklearnStandardScaler,
        SklearnMinMaxScaler,
        SklearnRobustScaler,
    ) = _require_sklearn_preprocessing()

    data = np.array([[0.0, 10.0], [2.0, 8.0], [4.0, 6.0]])
    np.testing.assert_allclose(
        StandardScaler().fit_transform(data),
        SklearnStandardScaler().fit_transform(data),
        rtol=1e-12,
        atol=1e-12,
    )
    wide = np.array([[0.0, 1.0], [5.0, 3.0], [10.0, 2.0]])
    np.testing.assert_allclose(
        MinMaxScaler().fit_transform(wide),
        SklearnMinMaxScaler().fit_transform(wide),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        RobustScaler().fit_transform(wide),
        SklearnRobustScaler().fit_transform(wide),
        rtol=1e-12,
        atol=1e-12,
    )
