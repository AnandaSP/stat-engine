"""Shared association statistics."""

from __future__ import annotations

import math
from collections.abc import Sequence

from stat_engine.correlation._level import require_confidence_level
from stat_engine.correlation._ranks import average_ranks
from stat_engine.distributions.continuous.normal import Normal
from stat_engine.distributions.continuous.student_t import StudentT


def pearson_correlation(x: Sequence[float], y: Sequence[float]) -> float | None:
    n = len(x)
    if n < 2:
        return None
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    sum_xx = sum_yy = sum_xy = 0.0
    for xi, yi in zip(x, y, strict=True):
        dx = xi - mean_x
        dy = yi - mean_y
        sum_xx += dx * dx
        sum_yy += dy * dy
        sum_xy += dx * dy
    if sum_xx == 0.0 or sum_yy == 0.0:
        return None
    return sum_xy / math.sqrt(sum_xx * sum_yy)


def spearman_correlation(x: Sequence[float], y: Sequence[float]) -> float | None:
    return spearman_correlation_parts(x, y)[0]


def spearman_correlation_parts(
    x: Sequence[float],
    y: Sequence[float],
) -> tuple[float | None, list[int], list[int]]:
    x_ranks, x_ties = average_ranks(list(x))
    y_ranks, y_ties = average_ranks(list(y))
    return pearson_correlation(x_ranks, y_ranks), x_ties, y_ties


def fisher_z_interval(
    r: float,
    n: int,
    *,
    level: float,
) -> tuple[float, float] | None:
    level = require_confidence_level(level)
    if n < 4 or not math.isfinite(r) or abs(r) >= 1.0:
        return None
    z = math.atanh(r)
    standard_error = 1.0 / math.sqrt(n - 3.0)
    critical = Normal(0.0, 1.0).ppf(0.5 + level / 2.0)
    lower = math.tanh(z - critical * standard_error)
    upper = math.tanh(z + critical * standard_error)
    return lower, upper


def fisher_z_interval_adjusted_df(
    r: float,
    n: int,
    df: int,
    *,
    level: float,
) -> tuple[float, float] | None:
    level = require_confidence_level(level)
    if df < 2 or not math.isfinite(r) or abs(r) >= 1.0:
        return None
    z = math.atanh(r)
    standard_error = 1.0 / math.sqrt(df)
    critical = Normal(0.0, 1.0).ppf(0.5 + level / 2.0)
    return math.tanh(z - critical * standard_error), math.tanh(
        z + critical * standard_error
    )


def kendall_tau_b(
    x: Sequence[float],
    y: Sequence[float],
) -> tuple[float | None, dict[str, float]]:
    n = len(x)
    if n < 2:
        return None, {}
    concordant = discordant = x_ties = y_ties = xy_ties = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            product = dx * dy
            if product > 0.0:
                concordant += 1
            elif product < 0.0:
                discordant += 1
            else:
                if dx == 0.0 and dy == 0.0:
                    xy_ties += 1
                elif dx == 0.0:
                    x_ties += 1
                elif dy == 0.0:
                    y_ties += 1
    n0 = n * (n - 1) // 2
    pair_diff = concordant - discordant
    denom_left = n0 - x_ties - xy_ties
    denom_right = n0 - y_ties - xy_ties
    if denom_left <= 0 or denom_right <= 0:
        return None, {
            "concordant": float(concordant),
            "discordant": float(discordant),
        }
    tau = pair_diff / math.sqrt(denom_left * denom_right)
    return tau, {
        "concordant": float(concordant),
        "discordant": float(discordant),
        "x_only_ties": float(x_ties),
        "y_only_ties": float(y_ties),
        "xy_ties": float(xy_ties),
    }


def correlation_matrix(vectors: list[list[float]]) -> list[list[float]]:
    count = len(vectors)
    matrix = [[1.0 if i == j else 0.0 for j in range(count)] for i in range(count)]
    for i in range(count):
        for j in range(i + 1, count):
            coefficient = pearson_correlation(vectors[i], vectors[j])
            if coefficient is None:
                coefficient = 0.0
            matrix[i][j] = matrix[j][i] = coefficient
    return matrix


def invert_symmetric(matrix: list[list[float]]) -> list[list[float]]:
    """Invert a small symmetric correlation matrix via Gauss-Jordan."""
    n = len(matrix)
    augmented = [
        row[:]
        + [1.0 if index == col else 0.0 for col in range(n)]
        for index, row in enumerate(matrix)
    ]
    for pivot in range(n):
        diagonal = augmented[pivot][pivot]
        if abs(diagonal) < 1e-12:
            raise ValueError("singular correlation matrix")
        for col in range(2 * n):
            augmented[pivot][col] /= diagonal
        for row in range(n):
            if row == pivot:
                continue
            factor = augmented[row][pivot]
            for col in range(2 * n):
                augmented[row][col] -= factor * augmented[pivot][col]
    return [row[n:] for row in augmented]


def partial_correlation_xy(
    x: Sequence[float],
    y: Sequence[float],
    controls: list[list[float]],
) -> float | None:
    variables = [list(x), list(y)] + controls
    matrix = correlation_matrix(variables)
    try:
        precision = invert_symmetric(matrix)
    except ValueError:
        return None
    partial = -precision[0][1] / math.sqrt(precision[0][0] * precision[1][1])
    return max(-1.0, min(1.0, partial))


def distance_matrix_values(values: Sequence[float]) -> list[list[float]]:
    n = len(values)
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            distance = abs(values[i] - values[j])
            matrix[i][j] = matrix[j][i] = distance
    return matrix


def center_distance_matrix(matrix: list[list[float]]) -> list[list[float]]:
    n = len(matrix)
    row_means = [sum(row) / n for row in matrix]
    col_means = [sum(matrix[row][col] for row in range(n)) / n for col in range(n)]
    grand = sum(row_means) / n
    centered: list[list[float]] = []
    for row in range(n):
        centered.append(
            [
                matrix[row][col] - row_means[row] - col_means[col] + grand
                for col in range(n)
            ]
        )
    return centered


def distance_covariance_squared(
    centered_a: list[list[float]],
    centered_b: list[list[float]],
) -> float:
    n = len(centered_a)
    total = 0.0
    for i in range(n):
        for j in range(n):
            total += centered_a[i][j] * centered_b[i][j]
    return total / (n * n)


def distance_correlation(x: Sequence[float], y: Sequence[float]) -> float | None:
    a = center_distance_matrix(distance_matrix_values(x))
    b = center_distance_matrix(distance_matrix_values(y))
    dcov_xy = distance_covariance_squared(a, b)
    dcov_xx = distance_covariance_squared(a, a)
    dcov_yy = distance_covariance_squared(b, b)
    if dcov_xx <= 0.0 or dcov_yy <= 0.0:
        return None
    denominator = math.sqrt(dcov_xx * dcov_yy)
    if denominator == 0.0:
        return None
    return math.sqrt(dcov_xy / denominator) if dcov_xy >= 0.0 else 0.0


def histogram2d(
    x: Sequence[float],
    y: Sequence[float],
    *,
    bins: int,
) -> list[list[float]]:
    if bins < 1:
        bins = 1
    x_min, x_max = min(x), max(x)
    y_min, y_max = min(y), max(y)
    if x_min == x_max:
        x_max = x_min + 1.0
    if y_min == y_max:
        y_max = y_min + 1.0
    table = [[0.0] * bins for _ in range(bins)]
    width_x = (x_max - x_min) / bins
    width_y = (y_max - y_min) / bins
    for xi, yi in zip(x, y, strict=True):
        x_index = min(bins - 1, int((xi - x_min) / width_x))
        y_index = min(bins - 1, int((yi - y_min) / width_y))
        table[x_index][y_index] += 1.0
    return table


def mutual_information_bits(
    x: Sequence[float],
    y: Sequence[float],
    *,
    bins: int,
) -> tuple[float, list[list[float]]]:
    counts = histogram2d(x, y, bins=bins)
    total = sum(sum(row) for row in counts)
    row_totals = [sum(row) for row in counts]
    col_totals = [sum(counts[row][col] for row in range(bins)) for col in range(bins)]
    mi = 0.0
    for i in range(bins):
        for j in range(bins):
            observed = counts[i][j]
            if observed == 0.0:
                continue
            p_ij = observed / total
            p_i = row_totals[i] / total
            p_j = col_totals[j] / total
            if p_i > 0.0 and p_j > 0.0:
                mi += p_ij * math.log(p_ij / (p_i * p_j), 2)
    return mi, counts


def correlation_t_p_value(r: float, *, df: int) -> float:
    if df <= 0 or not math.isfinite(r):
        return float("nan")
    if abs(r) >= 1.0:
        return 0.0
    statistic = r * math.sqrt(df / (1.0 - r * r))
    survival = 1.0 - StudentT(df).cdf(abs(statistic))
    return max(0.0, min(1.0, 2.0 * survival))

