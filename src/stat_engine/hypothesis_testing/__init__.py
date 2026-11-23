"""Hypothesis tests and shared inferential contracts."""

from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._hypothesis import Alternative
from stat_engine.hypothesis_testing._result import hypothesis_test_result
from stat_engine.hypothesis_testing.categorical import (
    ChiSquareGoodnessOfFitTest,
    ChiSquareIndependenceTest,
    CochranQTest,
    FisherExactTest,
    McNemarTest,
)
from stat_engine.hypothesis_testing.multi_group import (
    OneWayAnova,
    PostHocTests,
    RepeatedMeasuresAnova,
    TwoWayAnova,
    WelchAnova,
)
from stat_engine.hypothesis_testing.nonparametric import (
    FriedmanTest,
    KruskalWallisTest,
    MannWhitneyUTest,
    SignTest,
    WilcoxonSignedRankTest,
)
from stat_engine.hypothesis_testing.one_sample import BinomialProportionTest
from stat_engine.hypothesis_testing.two_sample import WelchTTest

__all__ = [
    "Alternative",
    "BinomialProportionTest",
    "ChiSquareGoodnessOfFitTest",
    "ChiSquareIndependenceTest",
    "CochranQTest",
    "FisherExactTest",
    "FriedmanTest",
    "HypothesisTest",
    "KruskalWallisTest",
    "MannWhitneyUTest",
    "McNemarTest",
    "OneWayAnova",
    "PostHocTests",
    "RepeatedMeasuresAnova",
    "SignTest",
    "TwoWayAnova",
    "WelchAnova",
    "WelchTTest",
    "WilcoxonSignedRankTest",
    "hypothesis_test_result",
]