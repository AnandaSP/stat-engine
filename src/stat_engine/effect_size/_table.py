"""2×2 count tables for categorical effect sizes."""

from __future__ import annotations

import math
from collections.abc import Sequence

from stat_engine.core.errors import ValidationError


def require_two_by_two_table(data: object, *, field: str = "data") -> list[list[float]]:
    if not isinstance(data, Sequence) or isinstance(data, (str, bytes)):
        raise ValidationError(
            f"{field} must be a 2 by 2 table of nonnegative counts",
            field=field,
        )
    rows: list[list[float]] = []
    for row_index, row in enumerate(data):
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
            raise ValidationError(
                f"{field}[{row_index}] must be a row of counts",
                field=f"{field}[{row_index}]",
            )
        converted = [_require_count(value, field=field) for value in row]
        if len(converted) != 2:
            raise ValidationError(f"{field} must be 2 by 2", field=field)
        rows.append(converted)
    if len(rows) != 2:
        raise ValidationError(f"{field} must be 2 by 2", field=field)
    total = sum(sum(row) for row in rows)
    if total <= 0.0:
        raise ValidationError(f"{field} total count must be positive", field=field)
    return rows


def odds_ratio_point(table: list[list[float]]) -> float:
    a, b = table[0][0], table[0][1]
    c, d = table[1][0], table[1][1]
    if b == 0.0 or c == 0.0:
        if a == 0.0 or d == 0.0:
            return float("nan")
        return float("inf") if a * d > 0 else 0.0
    return (a * d) / (b * c)


def risk_ratio_point(table: list[list[float]]) -> tuple[float | None, list[str]]:
    """Risk in row 0 divided by risk in row 1."""
    warnings: list[str] = []
    p0 = table[0][0] / (table[0][0] + table[0][1])
    p1 = table[1][0] / (table[1][0] + table[1][1])
    if table[1][0] + table[1][1] == 0 or table[0][0] + table[0][1] == 0:
        return None, ["Row totals must be positive."]
    if p1 == 0.0:
        if p0 == 0.0:
            return 0.0, warnings
        warnings.append("The reference-row risk is zero; the risk ratio is not finite.")
        return None, warnings
    return p0 / p1, warnings


def haldane_adjusted_table(table: list[list[float]]) -> list[list[float]]:
    if any(cell == 0.0 for row in table for cell in row):
        return [[cell + 0.5 for cell in row] for row in table]
    return table


def log_odds_ratio_interval(
    table: list[list[float]],
    *,
    level: float,
) -> tuple[float, float, float] | None:
    """Return ``(point, lower, upper)`` on the log scale; exponentiate for OR CI."""
    from stat_engine.distributions.continuous.normal import Normal

    adjusted = haldane_adjusted_table(table)
    a, b = adjusted[0][0], adjusted[0][1]
    c, d = adjusted[1][0], adjusted[1][1]
    if min(a, b, c, d) <= 0.0:
        return None
    log_or = math.log((a * d) / (b * c))
    standard_error = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
    z = Normal(0.0, 1.0).ppf(0.5 + level / 2.0)
    return log_or, log_or - z * standard_error, log_or + z * standard_error


def log_risk_ratio_interval(
    table: list[list[float]],
    *,
    level: float,
) -> tuple[float, float, float] | None:
    from stat_engine.distributions.continuous.normal import Normal

    a, b = table[0][0], table[0][1]
    c, d = table[1][0], table[1][1]
    n0 = a + b
    n1 = c + d
    if a <= 0.0 or c <= 0.0 or (b <= 0.0 and d <= 0.0):
        adjusted = haldane_adjusted_table(table)
        a, b = adjusted[0][0], adjusted[0][1]
        c, d = adjusted[1][0], adjusted[1][1]
        n0, n1 = a + b, c + d
    p0 = a / n0
    p1 = c / n1
    if p0 <= 0.0 or p1 <= 0.0:
        return None
    log_rr = math.log(p0 / p1)
    standard_error = math.sqrt(
        (1.0 - p0) / (n0 * p0) + (1.0 - p1) / (n1 * p1)
    )
    z = Normal(0.0, 1.0).ppf(0.5 + level / 2.0)
    return log_rr, log_rr - z * standard_error, log_rr + z * standard_error


def _require_count(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{field} counts must be numbers", field=field)
    count = float(value)
    if count < 0.0 or not math.isfinite(count):
        raise ValidationError(
            f"{field} counts must be finite and nonnegative",
            field=field,
        )
    if abs(count - round(count)) > 1e-9:
        raise ValidationError(f"{field} counts must be whole numbers", field=field)
    return count