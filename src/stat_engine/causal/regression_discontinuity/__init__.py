"""Regression discontinuity designs."""

from stat_engine.causal.regression_discontinuity._rdd import RegressionDiscontinuityData
from stat_engine.causal.regression_discontinuity.rdd import RegressionDiscontinuity
from stat_engine.causal.regression_discontinuity.rdd_diagnostics import (
    PlaceboCutoffRdd,
    PlaceboCutoffRequest,
    RegressionDiscontinuityDiagnostics,
)

__all__ = (
    "PlaceboCutoffRequest",
    "PlaceboCutoffRdd",
    "RegressionDiscontinuity",
    "RegressionDiscontinuityData",
    "RegressionDiscontinuityDiagnostics",
)