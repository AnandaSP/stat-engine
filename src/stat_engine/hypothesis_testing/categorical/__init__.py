"""Categorical hypothesis tests."""

from stat_engine.hypothesis_testing.categorical.chi_square_goodness_of_fit import (
    ChiSquareGoodnessOfFitTest,
)
from stat_engine.hypothesis_testing.categorical.chi_square_independence import (
    ChiSquareIndependenceTest,
)
from stat_engine.hypothesis_testing.categorical.cochran_q_test import CochranQTest
from stat_engine.hypothesis_testing.categorical.fisher_exact_test import FisherExactTest
from stat_engine.hypothesis_testing.categorical.mcnemar_test import McNemarTest

__all__ = [
    "ChiSquareGoodnessOfFitTest",
    "ChiSquareIndependenceTest",
    "CochranQTest",
    "FisherExactTest",
    "McNemarTest",
]