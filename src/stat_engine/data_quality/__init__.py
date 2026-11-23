"""Data quality checks.

Missing-data diagnosis and imputation live in
:mod:`stat_engine.data_quality.missing_data`. Other packages report issues
or return explicit transformations without mutating the caller's frame.
"""

from stat_engine.data_quality.categorical import (
    CategoryCasePolicy,
    CategoryNormalizer,
    RareCategoryDetector,
)
from stat_engine.data_quality.duplicates import DuplicateKeys, ExactDuplicates
from stat_engine.data_quality.leakage import (
    TargetLeakageDetector,
    TemporalLeakageDetector,
)
from stat_engine.data_quality.missing_data import BlankStringPolicy
from stat_engine.data_quality.numeric import NumericStringParser
from stat_engine.data_quality.outliers import (
    IQRMethod,
    ModifiedZScore,
    PercentileMethod,
    ZScoreMethod,
)
from stat_engine.data_quality.validity import (
    AllowedValuesCheck,
    DatetimeValidation,
    RangeCheck,
    RegexValidation,
)

__all__ = [
    "AllowedValuesCheck",
    "BlankStringPolicy",
    "CategoryCasePolicy",
    "CategoryNormalizer",
    "DatetimeValidation",
    "DuplicateKeys",
    "ExactDuplicates",
    "IQRMethod",
    "ModifiedZScore",
    "NumericStringParser",
    "PercentileMethod",
    "RareCategoryDetector",
    "RangeCheck",
    "RegexValidation",
    "TargetLeakageDetector",
    "TemporalLeakageDetector",
    "ZScoreMethod",
]
