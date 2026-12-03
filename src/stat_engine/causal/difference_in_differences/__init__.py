"""Difference-in-differences designs."""

from stat_engine.causal.difference_in_differences._did import DidPanelData
from stat_engine.causal.difference_in_differences.did import DifferenceInDifferences
from stat_engine.causal.difference_in_differences.parallel_trends import (
    ParallelTrendsTest,
)
from stat_engine.causal.difference_in_differences.placebo_test import (
    PlaceboDidRequest,
    PlaceboDidTest,
)

__all__ = (
    "DifferenceInDifferences",
    "DidPanelData",
    "ParallelTrendsTest",
    "PlaceboDidRequest",
    "PlaceboDidTest",
)