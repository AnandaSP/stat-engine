"""Supervised learning models."""

from stat_engine.machine_learning.supervised.classification.logistic_regression import (
    LogisticRegression,
    LogisticRegressionFit,
)
from stat_engine.machine_learning.supervised.regression.linear_regression import (
    LinearRegression,
    LinearRegressionFit,
)

__all__ = (
    "LinearRegression",
    "LinearRegressionFit",
    "LogisticRegression",
    "LogisticRegressionFit",
)