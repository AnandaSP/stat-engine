"""Distribution evidence for later recommendation.

These algorithms describe a numeric sample. They do not select a
distribution and they do not select a hypothesis test.
"""

from stat_engine.distribution_analysis.ecdf_analysis import ECDFAnalysis
from stat_engine.distribution_analysis.histogram_analysis import HistogramAnalysis
from stat_engine.distribution_analysis.multimodality_detection import (
    MultimodalityDetection,
)
from stat_engine.distribution_analysis.normality_analysis import NormalityAnalysis
from stat_engine.distribution_analysis.overdispersion_detection import (
    OverdispersionDetection,
)
from stat_engine.distribution_analysis.qq_plot_analysis import QQPlotAnalysis
from stat_engine.distribution_analysis.skewness_analysis import SkewnessAnalysis
from stat_engine.distribution_analysis.tail_analysis import TailAnalysis
from stat_engine.distribution_analysis.zero_inflation_detection import (
    ZeroInflationDetection,
)

__all__ = [
    "ECDFAnalysis",
    "HistogramAnalysis",
    "MultimodalityDetection",
    "NormalityAnalysis",
    "OverdispersionDetection",
    "QQPlotAnalysis",
    "SkewnessAnalysis",
    "TailAnalysis",
    "ZeroInflationDetection",
]
