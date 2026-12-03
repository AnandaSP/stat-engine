"""Linear regression (OLS foundation)."""

from stat_engine.regression.linear._diagnostics import ols_diagnostics
from stat_engine.regression.linear._inference import ols_inference
from stat_engine.regression.linear._ols import OlsFit, fit_ols
from stat_engine.regression.linear._penalized import (
    PenalizedFit,
    fit_elastic_net_coordinate_descent,
    fit_lasso,
    fit_ridge,
)
from stat_engine.regression.linear.elastic_net import ElasticNet
from stat_engine.regression.linear.lasso_regression import LassoRegression
from stat_engine.regression.linear.multiple_linear_regression import (
    MultipleLinearRegression,
)
from stat_engine.regression.linear.ridge_regression import RidgeRegression
from stat_engine.regression.linear.simple_linear_regression import (
    SimpleLinearRegression,
)

__all__ = [
    "ElasticNet",
    "LassoRegression",
    "MultipleLinearRegression",
    "OlsFit",
    "PenalizedFit",
    "RidgeRegression",
    "SimpleLinearRegression",
    "fit_elastic_net_coordinate_descent",
    "fit_lasso",
    "fit_ols",
    "fit_ridge",
    "ols_diagnostics",
    "ols_inference",
]