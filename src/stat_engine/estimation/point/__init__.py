"""Point estimation procedures."""

from stat_engine.estimation.point.method_of_moments import MethodOfMoments
from stat_engine.estimation.point.mle import MLE

__all__ = ["MLE", "MethodOfMoments"]
