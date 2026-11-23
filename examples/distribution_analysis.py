"""Distribution evidence for one numeric sample.

None of these results names a distribution.
"""

from stat_engine.distribution_analysis import (
    HistogramAnalysis,
    MultimodalityDetection,
    NormalityAnalysis,
    OverdispersionDetection,
    ZeroInflationDetection,
)

sample = [0, 0, 0, 0, 1, 2, 3, 8]
counts = [0, 0, 0, 0, 0, 0, 0, 10]

print("bins", HistogramAnalysis().run(sample).metadata["evidence"]["bin_count"])
print(
    "jarque_bera",
    NormalityAnalysis().run(sample).metadata["evidence"]["jarque_bera"]["statistic"],
)
modes = MultimodalityDetection().run([0, 0, 0, 10, 10, 10])
print("modes", modes.metadata["evidence"]["mode_count"])
print(
    "elevated zeros",
    ZeroInflationDetection().run(counts).metadata["evidence"]["elevated_zero_frequency"],
)
print(
    "dispersion index",
    OverdispersionDetection().run(counts).metadata["evidence"]["dispersion_index"],
)
