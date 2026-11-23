"""Mode evidence from a Gaussian kernel density estimate.

The bandwidth is Silverman's rule of thumb,

    h = 0.9 * min(s, IQR / 1.34) * n^(-1/5),

where s is the sample standard deviation. The density is evaluated on an
equally spaced grid from the sample minimum to the sample maximum. A mode
is a local maximum of that grid, with consecutive tied maxima collapsed to
one location. The mode count depends on this bandwidth and grid. It is not
a dip test and it does not establish that the sample is a mixture.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.descriptive._numeric import (
    MissingValuePolicy,
    parse_numeric_sample,
    require_missing_policy,
)
from stat_engine.descriptive.quantile import linear_quantile
from stat_engine.descriptive.variance import VarianceKind, calculate_variance
from stat_engine.distribution_analysis._analysis import distribution_result

_SILVERMAN_SCALE = 0.9
_SILVERMAN_IQR = 1.34
_DEFAULT_GRID_SIZE = 256


class MultimodalityDetection(Algorithm[Sequence[object], AnalysisResult]):
    """Kernel-density mode count for a one-dimensional numeric sample.

    ``metadata["evidence"]`` holds the bandwidth, mode count, locations, and
    heights. ``identifies_distribution`` is false.
    """

    name = "multimodality_detection"

    def __init__(
        self,
        *,
        grid_size: int = _DEFAULT_GRID_SIZE,
        missing: MissingValuePolicy = MissingValuePolicy.ERROR,
    ) -> None:
        self.grid_size = _require_grid_size(grid_size)
        self.missing = require_missing_policy(missing)

    def validate(self, data: Sequence[object]) -> None:
        """Raise ``ValidationError`` when ``data`` is not a numeric sample."""
        parse_numeric_sample(data, missing=self.missing)

    def execute(self, data: Sequence[object]) -> AnalysisResult:
        """Return mode evidence for a validated sample."""
        values, missing_count = parse_numeric_sample(data, missing=self.missing)
        evidence, limitations = _modes(values, grid_size=self.grid_size)
        return distribution_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            evidence=evidence,
            limitations=limitations,
        )


def _modes(
    values: Sequence[int | float],
    *,
    grid_size: int,
) -> tuple[dict[str, object], tuple[str, ...]]:
    ordered = sorted(float(value) for value in values)
    limitations = [
        "The mode count depends on Silverman's bandwidth and the evaluation grid.",
        "This is not a hypothesis test for the number of modes.",
    ]
    bandwidth = _silverman_bandwidth(ordered)
    if bandwidth == 0.0:
        limitations.append("The bandwidth is 0 because the sample variance is 0.")
        location = ordered[0]
        return (
            {
                "bandwidth": 0.0,
                "bandwidth_rule": "silverman",
                "grid_size": grid_size,
                "mode_count": 1,
                "mode_locations": (location,),
                "mode_heights": None,
            },
            tuple(limitations),
        )
    grid = _grid(ordered[0], ordered[-1], grid_size)
    heights = _gaussian_density(grid, ordered, bandwidth)
    locations, mode_heights = _local_modes(grid, heights)
    return (
        {
            "bandwidth": bandwidth,
            "bandwidth_rule": "silverman",
            "grid_size": grid_size,
            "mode_count": len(locations),
            "mode_locations": tuple(locations),
            "mode_heights": tuple(mode_heights),
        },
        tuple(limitations),
    )


def _silverman_bandwidth(ordered: Sequence[float]) -> float:
    if len(ordered) < 2:
        return 0.0
    variance, _divisor = calculate_variance(ordered, kind=VarianceKind.SAMPLE)
    if variance == 0.0:
        return 0.0
    deviation = math.sqrt(variance)
    iqr = linear_quantile(ordered, 0.75) - linear_quantile(ordered, 0.25)
    scale = min(deviation, iqr / _SILVERMAN_IQR)
    if scale == 0.0:
        scale = deviation
    return float(_SILVERMAN_SCALE * scale * (len(ordered) ** -0.2))


def _grid(start: float, stop: float, grid_size: int) -> tuple[float, ...]:
    if start == stop:
        return tuple(start for _index in range(grid_size))
    step = (stop - start) / (grid_size - 1)
    return tuple(start + index * step for index in range(grid_size))


def _gaussian_density(
    grid: Sequence[float],
    values: Sequence[float],
    bandwidth: float,
) -> tuple[float, ...]:
    normalizer = len(values) * bandwidth * math.sqrt(2.0 * math.pi)
    densities: list[float] = []
    for point in grid:
        total = 0.0
        for value in values:
            distance = (point - value) / bandwidth
            total += math.exp(-0.5 * distance * distance)
        densities.append(total / normalizer)
    return tuple(densities)


def _local_modes(
    grid: Sequence[float],
    heights: Sequence[float],
) -> tuple[list[float], list[float]]:
    selected: list[int] = []
    last = len(heights) - 1
    for index, height in enumerate(heights):
        left = heights[index - 1] if index else height - 1.0
        right = heights[index + 1] if index < last else height - 1.0
        if height <= 0.0:
            continue
        if index == 0 and height > right:
            selected.append(index)
        elif index == last and height > left:
            selected.append(index)
        elif 0 < index < last and height >= left and height >= right:
            if height > left or height > right:
                selected.append(index)
    groups: list[list[int]] = []
    for index in selected:
        if groups and index == groups[-1][-1] + 1:
            groups[-1].append(index)
        else:
            groups.append([index])
    locations: list[float] = []
    mode_heights: list[float] = []
    for group in groups:
        midpoint = group[len(group) // 2]
        locations.append(grid[midpoint])
        mode_heights.append(heights[midpoint])
    return locations, mode_heights


def _require_grid_size(grid_size: object) -> int:
    if isinstance(grid_size, bool) or not isinstance(grid_size, int):
        raise ValidationError("grid_size must be an integer", field="grid_size")
    if grid_size < 8:
        raise ValidationError("grid_size must be at least 8", field="grid_size")
    return grid_size
