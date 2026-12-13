"""Welch's two-sample t-test for unequal variances.

Welch's test compares the means of two **independent** numeric samples without
assuming equal population variances. The null hypothesis is that the two
population means are equal (``mu_1 = mu_2``). The test statistic is

    t = (x_bar_1 - x_bar_2) / sqrt(s_1^2 / n_1 + s_2^2 / n_2)

where ``s^2`` are unbiased sample variances. Under the null, ``t`` is referred
to a Student's t distribution with **Welch–Satterthwaite** degrees of freedom

    df = (s_1^2/n_1 + s_2^2/n_2)^2 /
         ((s_1^2/n_1)^2/(n_1 - 1) + (s_2^2/n_2)^2/(n_2 - 1))

The p-value is obtained from the in-repo
:class:`~stat_engine.distributions.continuous.student_t.StudentT` CDF (not
``scipy.stats``).

Why Welch differs from Student's independent t-test
----------------------------------------------------

Student's (pooled-variance) two-sample t-test assumes **homoscedasticity**:
both populations share a common variance. It pools the samples:

    s_p^2 = ((n_1 - 1) s_1^2 + (n_2 - 1) s_2^2) / (n_1 + n_2 - 2)

and uses ``n_1 + n_2 - 2`` degrees of freedom. When variances differ, that
pooled estimate can be misleading and the test's actual type I error rate may
depart from ``alpha``.

Welch's test keeps separate variance estimates and uses ``df`` from the
Satterthwaite approximation above. It is generally preferred for two
independent groups when equal variances are not justified. Both tests still
assume independent observations within and between groups; normality supports
small-sample calibration of the t reference (as for the pooled test).
"""

from __future__ import annotations

import math

from stat_engine.core.errors import ValidationError
from stat_engine.core.results import ConfidenceInterval, StatisticalTestResult
from stat_engine.descriptive._numeric import arithmetic_mean, sum_squared_deviations
from stat_engine.distributions.continuous.student_t import StudentT
from stat_engine.estimation._sample import require_numeric_sample, require_two_samples
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._hypothesis import Alternative
from stat_engine.hypothesis_testing._result import hypothesis_test_result


class WelchTTest(HypothesisTest):
    """Welch's t-test for ``H0: mu_1 = mu_2`` on two independent samples.

    ``data`` must be a pair ``(first_sample, second_sample)`` of one-dimensional
    numeric sequences. Missing values (``None`` or NaN) are omitted before
    testing. Each sample needs at least two observed values so the unbiased
    variance is defined.
    """

    name = "welch_t_test"

    def validate(self, data: object) -> None:
        if not isinstance(data, tuple) or len(data) != 2:
            raise ValidationError(
                "data must be a pair of numeric samples",
                field="data",
            )
        require_two_samples(data[0], data[1], min_size=2)

    def execute(self, data: object) -> StatisticalTestResult:
        if not isinstance(data, tuple) or len(data) != 2:
            raise ValidationError(
                "data must be a pair of numeric samples",
                field="data",
            )
        first, missing_first = require_numeric_sample(
            data[0],
            min_size=2,
            field="first",
        )
        second, missing_second = require_numeric_sample(
            data[1],
            min_size=2,
            field="second",
        )
        warnings: list[str] = []
        missing_total = missing_first + missing_second
        if missing_total:
            noun = "value" if missing_total == 1 else "values"
            warnings.append(f"Omitted {missing_total} missing {noun} before testing.")

        n_first = len(first)
        n_second = len(second)
        mean_first = arithmetic_mean(first)
        mean_second = arithmetic_mean(second)
        var_first = _unbiased_variance(first, n_first)
        var_second = _unbiased_variance(second, n_second)

        difference = mean_first - mean_second
        std_error = math.sqrt(var_first / n_first + var_second / n_second)
        df = _welch_degrees_of_freedom(
            n_first,
            n_second,
            var_first,
            var_second,
        )

        warnings.extend(
            _numerical_warnings(
                n_first,
                n_second,
                var_first,
                var_second,
                std_error,
                difference,
            )
        )

        t_statistic, p_value = _welch_p_value(
            difference,
            std_error,
            df,
            alternative=self.alternative,
        )
        if t_statistic is not None and t_statistic != 0.0 and p_value == 0.0:
            warnings.append(
                "Student-t tail probability underflowed below float64 precision; "
                "reported p_value is 0.0."
            )

        confidence_interval: ConfidenceInterval | None = None
        if self.alternative is Alternative.TWO_SIDED and std_error > 0.0:
            level = 1.0 - self.alpha
            critical = StudentT(df).ppf(0.5 + level / 2.0)
            margin = critical * std_error
            confidence_interval = ConfidenceInterval(
                lower=difference - margin,
                upper=difference + margin,
                level=level,
            )

        return hypothesis_test_result(
            self.name,
            null_hypothesis="The two population means are equal (mu_1 = mu_2).",
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=p_value,
            statistic=t_statistic,
            degrees_of_freedom=(df,),
            confidence_interval=confidence_interval,
            sample_size=n_first + n_second,
            assumptions=(
                "The two samples are independent.",
                "Each sample is an independent random sample from its population.",
                "The outcome variable is numeric.",
                "Population variances are not assumed equal (Welch's test).",
            ),
            diagnostics={
                "mean_first": mean_first,
                "mean_second": mean_second,
                "mean_difference": difference,
                "variance_first": var_first,
                "variance_second": var_second,
                "standard_error": std_error,
                "sample_size_first": n_first,
                "sample_size_second": n_second,
            },
            warnings=warnings,
            metadata={"method": "welch_two_sample_t_test"},
        )


def _unbiased_variance(values: list[float], count: int) -> float:
    if count < 2:
        raise ValidationError(
            "at least two observations are required for sample variance",
            field="data",
        )
    return sum_squared_deviations(values) / (count - 1)


def _welch_degrees_of_freedom(
    n_first: int,
    n_second: int,
    var_first: float,
    var_second: float,
) -> float:
    v_first = var_first / n_first
    v_second = var_second / n_second
    total = v_first + v_second
    if total == 0.0:
        return float(min(n_first - 1, n_second - 1))
    denominator = (v_first * v_first) / (n_first - 1) + (v_second * v_second) / (
        n_second - 1
    )
    if denominator == 0.0:
        return float(min(n_first - 1, n_second - 1))
    return total * total / denominator


def _welch_p_value(
    difference: float,
    std_error: float,
    df: float,
    *,
    alternative: Alternative,
) -> tuple[float | None, float | None]:
    """Return ``(t_statistic, p_value)`` using :class:`StudentT` tail probabilities."""
    if std_error == 0.0:
        if difference == 0.0:
            return 0.0, 1.0
        return None, None

    t_statistic = difference / std_error
    distribution = StudentT(df)
    if alternative is Alternative.TWO_SIDED:
        tail = distribution.sf(abs(t_statistic))
        return t_statistic, min(1.0, 2.0 * tail)
    if alternative is Alternative.GREATER:
        return t_statistic, distribution.sf(t_statistic)
    return t_statistic, distribution.cdf(t_statistic)


def _numerical_warnings(
    n_first: int,
    n_second: int,
    var_first: float,
    var_second: float,
    std_error: float,
    difference: float,
) -> tuple[str, ...]:
    messages: list[str] = []
    if min(n_first, n_second) < 5:
        messages.append(
            "At least one sample has fewer than five observations; "
            "the t approximation may be coarse.",
        )
    if var_first == 0.0 or var_second == 0.0:
        messages.append(
            "A sample has zero sample variance; results may be unstable.",
        )
    if std_error == 0.0 and difference == 0.0:
        messages.append(
            "Both samples are constant with the same mean; the Welch t "
            "statistic is not informative.",
        )
    elif std_error == 0.0:
        messages.append(
            "Standard error is zero because both samples have zero variance "
            "while their means differ; t statistic and p-value are undefined.",
        )
    return tuple(messages)