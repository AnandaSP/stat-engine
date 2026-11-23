"""Shared sums-of-squares helpers for ANOVA-style tests."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Hashable, Sequence

from stat_engine.core.errors import ValidationError
from stat_engine.descriptive._numeric import arithmetic_mean, sum_squared_deviations
from stat_engine.distributions.continuous.f_distribution import FDistribution


def one_way_anova_table(groups: list[list[float]]) -> dict[str, float]:
    """Return one-way ANOVA sums of squares and mean squares (pooled variance)."""
    if len(groups) < 2:
        raise ValidationError("at least two groups are required", field="data")
    flattened = [value for group in groups for value in group]
    total_count = len(flattened)
    if total_count <= len(groups):
        raise ValidationError(
            "total sample size must exceed the number of groups",
            field="data",
        )
    grand_mean = arithmetic_mean(flattened)
    ss_total = sum((value - grand_mean) ** 2 for value in flattened)
    ss_between = sum(
        len(group) * (arithmetic_mean(group) - grand_mean) ** 2 for group in groups
    )
    ss_within = ss_total - ss_between
    df_between = len(groups) - 1
    df_within = total_count - len(groups)
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within if df_within > 0 else float("nan")
    if ms_within == 0.0 or not math.isfinite(ms_within):
        if ss_between > 0:
            f_statistic = float("inf")
            p_value = 0.0
        else:
            f_statistic = float("nan")
            p_value = 1.0
    else:
        f_statistic = ms_between / ms_within
        p_value = _f_upper_tail(f_statistic, df_between, df_within)
    return {
        "f_statistic": f_statistic,
        "p_value": p_value,
        "df_between": float(df_between),
        "df_within": float(df_within),
        "ss_between": ss_between,
        "ss_within": ss_within,
        "ss_total": ss_total,
        "ms_between": ms_between,
        "ms_within": ms_within,
        "grand_mean": grand_mean,
        "sample_size": float(total_count),
    }


def welch_anova_table(groups: list[list[float]]) -> dict[str, float]:
    """Welch one-way ANOVA with adjusted denominator degrees of freedom."""
    if len(groups) < 2:
        raise ValidationError("at least two groups are required", field="data")
    sizes: list[int] = []
    means: list[float] = []
    variances: list[float] = []
    for index, group in enumerate(groups):
        if len(group) < 2:
            raise ValidationError(
                "each group needs at least two observations for Welch ANOVA",
                field=f"data[{index}]",
            )
        sizes.append(len(group))
        means.append(arithmetic_mean(group))
        variances.append(sum_squared_deviations(group) / (len(group) - 1))
    treatments = len(groups)
    weights = [size / variance for size, variance in zip(sizes, variances, strict=True)]
    weight_total = sum(weights)
    weighted_mean = (
        sum(weight * mean for weight, mean in zip(weights, means, strict=True))
        / weight_total
    )
    numerator = sum(
        weight * (mean - weighted_mean) ** 2
        for weight, mean in zip(weights, means, strict=True)
    ) / (treatments - 1)
    lambda_term = sum(
        (1.0 - weight / weight_total) ** 2 / (size - 1)
        for weight, size in zip(weights, sizes, strict=True)
    )
    denominator = 1.0 + (2.0 * (treatments - 2) / (treatments**2 - 1)) * lambda_term
    f_statistic = numerator / denominator
    df_between = float(treatments - 1)
    df_within = 1.0 / (3.0 * lambda_term / (treatments**2 - 1))
    p_value = _f_upper_tail(f_statistic, df_between, df_within)
    return {
        "f_statistic": f_statistic,
        "p_value": p_value,
        "df_between": df_between,
        "df_within": df_within,
        "weighted_mean": weighted_mean,
        "lambda_term": lambda_term,
        "sample_size": float(sum(sizes)),
    }


def repeated_measures_one_way(matrix: list[list[float]]) -> dict[str, float]:
    """One-way repeated-measures ANOVA on a subject-by-condition matrix."""
    if len(matrix) < 2:
        raise ValidationError("at least two subjects are required", field="data")
    conditions = len(matrix[0])
    if conditions < 2:
        raise ValidationError("at least two conditions are required", field="data")
    for row in matrix:
        if len(row) != conditions:
            raise ValidationError(
                "each subject row must have the same length",
                field="data",
            )
    subjects = len(matrix)
    flat = [value for row in matrix for value in row]
    grand = arithmetic_mean(flat)
    row_means = [arithmetic_mean(row) for row in matrix]
    col_means = [
        arithmetic_mean([row[col] for row in matrix]) for col in range(conditions)
    ]
    ss_total = sum((value - grand) ** 2 for value in flat)
    ss_subjects = conditions * sum((mean - grand) ** 2 for mean in row_means)
    ss_conditions = subjects * sum((mean - grand) ** 2 for mean in col_means)
    ss_error = ss_total - ss_subjects - ss_conditions
    if ss_error < 0 and abs(ss_error) < 1e-9:
        ss_error = 0.0
    df_conditions = conditions - 1
    df_error = (conditions - 1) * (subjects - 1)
    ms_conditions = ss_conditions / df_conditions
    ms_error = ss_error / df_error if df_error else float("nan")
    if ms_error == 0.0 or not math.isfinite(ms_error):
        if ss_conditions > ss_error:
            f_statistic = float("inf")
            p_value = 0.0
        else:
            f_statistic = float("nan")
            p_value = 1.0
    else:
        f_statistic = ms_conditions / ms_error
        p_value = _f_upper_tail(f_statistic, df_conditions, df_error)
    return {
        "f_statistic": f_statistic,
        "p_value": p_value,
        "df_conditions": float(df_conditions),
        "df_error": float(df_error),
        "ss_conditions": ss_conditions,
        "ss_subjects": ss_subjects,
        "ss_error": ss_error,
        "ms_conditions": ms_conditions,
        "ms_error": ms_error,
        "sample_size": float(len(flat)),
    }


def two_way_balanced_anova(
    values: Sequence[float],
    factor_a: Sequence[Hashable],
    factor_b: Sequence[Hashable],
) -> dict[str, float]:
    """Balanced two-way ANOVA with interaction (Type I)."""
    if len(values) != len(factor_a) or len(values) != len(factor_b):
        raise ValidationError(
            "values and factor labels must have equal length",
            field="data",
        )
    cells: dict[tuple[Hashable, Hashable], list[float]] = defaultdict(list)
    for value, level_a, level_b in zip(values, factor_a, factor_b, strict=True):
        cells[(level_a, level_b)].append(value)
    if not cells:
        raise ValidationError("no observations", field="data")
    counts = {len(cell) for cell in cells.values()}
    if len(counts) != 1:
        raise ValidationError(
            "two-way ANOVA requires an equal count in every factor cell",
            field="data",
        )
    replication = counts.pop()
    levels_a = sorted({key[0] for key in cells}, key=repr)
    levels_b = sorted({key[1] for key in cells}, key=repr)
    a_count = len(levels_a)
    b_count = len(levels_b)
    grand = arithmetic_mean(values)
    total = len(values)
    ss_total = sum((value - grand) ** 2 for value in values)

    marginal_a: dict[Hashable, float] = {}
    marginal_b: dict[Hashable, float] = {}
    for level in levels_a:
        combined: list[float] = []
        for key, bucket in cells.items():
            if key[0] == level:
                combined.extend(bucket)
        marginal_a[level] = arithmetic_mean(combined)
    for level in levels_b:
        combined: list[float] = []
        for key, bucket in cells.items():
            if key[1] == level:
                combined.extend(bucket)
        marginal_b[level] = arithmetic_mean(combined)
    cell_block = b_count * replication
    ss_a = cell_block * sum((mean - grand) ** 2 for mean in marginal_a.values())
    cell_block_b = a_count * replication
    ss_b = cell_block_b * sum((mean - grand) ** 2 for mean in marginal_b.values())

    ss_ab = 0.0
    for (level_a, level_b), bucket in cells.items():
        cell_mean = arithmetic_mean(bucket)
        ss_ab += replication * (
            cell_mean
            - marginal_a[level_a]
            - marginal_b[level_b]
            + grand
        ) ** 2
    ss_error = ss_total - ss_a - ss_b - ss_ab
    df_a = a_count - 1
    df_b = b_count - 1
    df_ab = (a_count - 1) * (b_count - 1)
    df_error = a_count * b_count * (replication - 1)
    ms_a = ss_a / df_a
    ms_b = ss_b / df_b
    ms_ab = ss_ab / df_ab if df_ab else float("nan")
    ms_error = ss_error / df_error if df_error else float("nan")
    if ms_error <= 0.0 or not math.isfinite(ms_error):
        f_a = f_b = f_ab = float("nan")
        p_a = p_b = p_ab = 1.0
    else:
        f_a = ms_a / ms_error
        f_b = ms_b / ms_error
        f_ab = ms_ab / ms_error
        p_a = _f_upper_tail(f_a, df_a, df_error)
        p_b = _f_upper_tail(f_b, df_b, df_error)
        p_ab = _f_upper_tail(f_ab, df_ab, df_error)
    return {
        "f_factor_a": f_a,
        "p_factor_a": p_a,
        "f_factor_b": f_b,
        "p_factor_b": p_b,
        "f_interaction": f_ab,
        "p_interaction": p_ab,
        "df_factor_a": float(df_a),
        "df_factor_b": float(df_b),
        "df_interaction": float(df_ab),
        "df_error": float(df_error),
        "replication": float(replication),
        "ms_error": ms_error,
        "sample_size": float(total),
    }


def tukey_kramer_tables(
    groups: list[list[float]],
) -> tuple[list[float], list[int], float, float]:
    """Return means, sizes, mean square error, and error df for Tukey HSD."""
    summary = one_way_anova_table(groups)
    sizes = [len(group) for group in groups]
    means = [arithmetic_mean(group) for group in groups]
    mse = summary["ms_within"]
    error_df = summary["df_within"]
    return means, sizes, mse, error_df


def anova_reportable_f(
    f_statistic: float,
    p_value: float,
) -> tuple[float | None, float]:
    """Map non-finite F ratios to ``None`` for :class:`StatisticalTestResult`."""
    if not math.isfinite(f_statistic):
        if f_statistic == float("inf"):
            return None, p_value
        return None, p_value if math.isfinite(p_value) else 1.0
    return f_statistic, p_value


def _f_upper_tail(
    statistic: float,
    df_numerator: float,
    df_denominator: float,
) -> float:
    if not math.isfinite(statistic):
        return float("nan")
    if statistic == float("inf"):
        return 0.0
    survival = 1.0 - FDistribution(df_numerator, df_denominator).cdf(statistic)
    return max(0.0, min(1.0, survival))