"""Quantile mapping to a uniform or normal reference."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, cast

import numpy as np

from stat_engine.core.errors import ValidationError
from stat_engine.distributions.continuous.normal import standard_normal_ppf
from stat_engine.transformations._array import FloatArray
from stat_engine.transformations._base import NumericalTransformer

OutputDistribution = Literal["uniform", "normal"]


class QuantileTransform(NumericalTransformer):
    """Map each column toward a reference quantile function.

    ``n_quantiles`` is capped by the training row count. ``output_distribution``
    is either ``uniform`` on ``[0, 1]`` or ``normal`` via the standard normal
    quantile function. Supported inputs are documented in
    :mod:`stat_engine.transformations._array`.
    """

    def __init__(
        self,
        *,
        n_quantiles: int = 1000,
        output_distribution: OutputDistribution = "uniform",
    ) -> None:
        super().__init__()
        if n_quantiles < 1:
            raise ValidationError("n_quantiles must be at least 1", field="n_quantiles")
        if output_distribution not in {"uniform", "normal"}:
            raise ValidationError(
                "output_distribution must be 'uniform' or 'normal'",
                field="output_distribution",
            )
        self._n_quantiles = n_quantiles
        self._output_distribution: OutputDistribution = output_distribution
        self._references: list[FloatArray] = []
        self._n_features: int | None = None

    def _expected_feature_count(self) -> int | None:
        return self._n_features

    def _fit(self, data: FloatArray) -> None:
        self._n_features = data.shape[1]
        count = min(self._n_quantiles, data.shape[0])
        probabilities = np.linspace(0.0, 1.0, count)
        self._references = []
        for column in range(data.shape[1]):
            column_values = np.sort(data[:, column])
            quantiles = np.quantile(column_values, probabilities, method="linear")
            self._references.append(np.asarray(quantiles, dtype=np.float64))

    def _transform(self, data: FloatArray) -> FloatArray:
        result = np.empty_like(data)
        for column in range(data.shape[1]):
            reference = self._references[column]
            ranks = _rank_uniform(data[:, column], reference)
            if self._output_distribution == "uniform":
                result[:, column] = ranks
            else:
                clipped = np.clip(ranks, 1e-7, 1.0 - 1e-7)
                result[:, column] = np.array(
                    [standard_normal_ppf(float(value)) for value in clipped],
                    dtype=np.float64,
                )
        return result

    def _inverse_transform(self, data: FloatArray) -> FloatArray:
        result = np.empty_like(data)
        for column in range(data.shape[1]):
            reference = self._references[column]
            if self._output_distribution == "normal":
                from stat_engine.distributions.continuous.normal import Normal

                normal = Normal(0.0, 1.0)
                ranks = np.array(
                    [normal.cdf(float(value)) for value in data[:, column]],
                    dtype=np.float64,
                )
            else:
                ranks = data[:, column]
            result[:, column] = np.interp(
                ranks,
                np.linspace(0.0, 1.0, reference.shape[0]),
                reference,
            )
        return result

    def _fitted_parameters(self) -> Mapping[str, Any]:
        return {
            "n_quantiles": self._n_quantiles,
            "output_distribution": self._output_distribution,
            "references": [reference.copy() for reference in self._references],
            "n_features": self._n_features,
        }


def _rank_uniform(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    probabilities = np.linspace(0.0, 1.0, reference.shape[0])
    return cast(np.ndarray, np.interp(values, reference, probabilities))
