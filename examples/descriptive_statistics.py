"""A few descriptive statistics on one numeric sample."""

from stat_engine.descriptive import (
    IQR,
    MAD,
    ContingencyData,
    ContingencyTable,
    FrequencyTable,
    Kurtosis,
    KurtosisKind,
    Median,
    Mode,
    Quantile,
    Skewness,
    SkewnessKind,
    SummaryStatistics,
    Variance,
    VarianceKind,
)
from stat_engine.descriptive.mean import MissingValuePolicy

sample = [1, 2, 2, 3, 4, 6, 9]

print("median", Median().run(sample).metadata["median"])
print("q75", Quantile(0.75).run(sample).metadata["quantile"])
print("iqr", IQR().run(sample).metadata["iqr"])
print("mad", MAD().run(sample).metadata["mad"])
print("sample variance", Variance().run(sample).metadata["variance"])
print(
    "population variance",
    Variance(kind=VarianceKind.POPULATION).run(sample).metadata["variance"],
)
print("moment skewness", Skewness().run(sample).metadata["skewness"])
print(
    "adjusted skewness",
    Skewness(kind=SkewnessKind.ADJUSTED).run(sample).metadata["skewness"],
)
print("excess kurtosis", Kurtosis().run(sample).metadata["kurtosis"])
print(
    "moment kurtosis",
    Kurtosis(kind=KurtosisKind.MOMENT).run(sample).metadata["kurtosis"],
)
print(
    "modes",
    Mode(missing=MissingValuePolicy.OMIT).run(["b", "a", "b", None]).metadata,
)
print(FrequencyTable().run(["red", "blue", "red"]).to_dict())
table = ContingencyTable().run(
    ContingencyData(rows=["a", "a", "b"], columns=["x", "y", "x"])
)
print(table.to_dict()["metadata"]["counts"])
print(SummaryStatistics().run(sample).metadata["sample_variance"])
