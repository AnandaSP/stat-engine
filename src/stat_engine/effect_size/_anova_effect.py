"""One-way ANOVA sums of squares for eta / omega squared (effect only)."""

from __future__ import annotations

from stat_engine.descriptive._numeric import arithmetic_mean
from stat_engine.hypothesis_testing.nonparametric._sample import require_grouped_samples


def one_way_variance_components(data: object) -> dict[str, float]:
    """Return SS components for a one-way layout (no hypothesis test)."""
    groups, _missing = require_grouped_samples(data, min_groups=2, min_size=1)
    flattened = [value for group in groups for value in group]
    grand = arithmetic_mean(flattened)
    ss_total = sum((value - grand) ** 2 for value in flattened)
    ss_between = sum(
        len(group) * (arithmetic_mean(group) - grand) ** 2 for group in groups
    )
    ss_within = ss_total - ss_between
    k = len(groups)
    n = len(flattened)
    df_between = k - 1
    df_within = n - k
    ms_within = ss_within / df_within if df_within > 0 else float("nan")
    return {
        "ss_between": ss_between,
        "ss_within": ss_within,
        "ss_total": ss_total,
        "df_between": float(df_between),
        "df_within": float(df_within),
        "ms_within": ms_within,
        "sample_size": float(n),
        "n_groups": float(k),
    }


def eta_squared_from_components(components: dict[str, float]) -> float | None:
    ss_total = components["ss_total"]
    if ss_total <= 0.0:
        return 0.0 if components["ss_between"] <= 0.0 else None
    return components["ss_between"] / ss_total


def omega_squared_from_components(components: dict[str, float]) -> float | None:
    """Hay's omega squared for fixed-effects one-way layouts."""
    ss_between = components["ss_between"]
    ss_total = components["ss_total"]
    df_between = components["df_between"]
    ms_within = components["ms_within"]
    if not (ms_within >= 0.0) or ss_total + ms_within == 0.0:
        return None
    adjusted = ss_between - df_between * ms_within
    return adjusted / (ss_total + ms_within)