"""Mutual information from binned continuous data."""

from __future__ import annotations

import math

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.correlation._core import mutual_information_bits
from stat_engine.correlation._result import association_result
from stat_engine.correlation._sample import require_paired_vectors


class MutualInformation(Algorithm[object, AnalysisResult]):
    """Shannon mutual information (bits) from equal-width bin counts.

    Binning turns continuous pairs into an ordinal cross-classification; the
    result is a **general** dependence measure, not a linear correlation.
    """

    name = "mutual_information"

    def __init__(self, *, bins: int | None = None) -> None:
        if bins is not None and bins < 2:
            raise ValidationError("bins must be at least 2", field="bins")
        self.bins = bins

    def validate(self, data: object) -> None:
        require_paired_vectors(data, min_size=4)

    def execute(self, data: object) -> AnalysisResult:
        x, y, missing = require_paired_vectors(data, min_size=4)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing pairs.")
        n = len(x)
        default_bins = max(2, min(10, int(math.sqrt(n))))
        bins = self.bins if self.bins is not None else default_bins
        mi, counts = mutual_information_bits(x, y, bins=bins)
        if min(x) == max(x) or min(y) == max(y):
            warnings.append(
                "A constant variable yields mutual information at or near zero.",
            )
        interpretation = (
            "Mutual information quantifies shared information in bits based on "
            "binned frequencies. Bin count strongly affects the estimate; compare "
            "runs only with identical binning."
        )
        return association_result(
            self.name,
            coefficient_name="mutual_information_bits",
            coefficient=mi,
            interpretation=interpretation,
            association_kind="general_dependence",
            assumptions=(
                "Equal-width bins along each margin.",
                "Discrete approximation to MI for continuous inputs.",
            ),
            warnings=warnings,
            diagnostics={"bins": bins, "binned_counts": counts},
            sample_size=n,
        )