"""MacKinnon approximate ADF p-values and critical values (regression ``c``)."""

from __future__ import annotations

from stat_engine.distributions.continuous.normal import Normal

_TAU_STAR = -2.62
_TAU_MIN = -18.86
_TAU_MAX = 0.92

_TAU_SMALL = (2.1659, 1.4412, 0.038269)
_TAU_LARGE = (1.7339, 0.93202, -0.12745, -0.010368)

_CRIT_ASYM = (-3.43035, -2.86154, -2.56677)
_CRIT_FINITE_ONE = (-3.43035, -6.5393, -16.786, -79.433)
_CRIT_FINITE_FIVE = (-2.86154, -2.8903, -4.234, -40.040)
_CRIT_FINITE_TEN = (-2.56677, -1.5384, -2.809, 0.0)


def _mackinnon_polyval(coefficients: tuple[float, ...], argument: float) -> float:
    total = 0.0
    for coef in reversed(coefficients):
        total = total * argument + coef
    return total


def mackinnon_p_value(statistic: float) -> float:
    """Approximate one-sided ADF p-value for a constant-only specification."""
    if statistic > _TAU_MAX:
        return 1.0
    if statistic < _TAU_MIN:
        return 0.0
    coefs = _TAU_SMALL if statistic <= _TAU_STAR else _TAU_LARGE
    normal = Normal()
    return float(normal.cdf(_mackinnon_polyval(coefs, statistic)))


def mackinnon_critical_values(*, nobs: int | None) -> dict[str, float]:
    """Return 1%, 5%, and 10% critical values for the constant specification."""
    if nobs is None:
        one, five, ten = _CRIT_ASYM
    else:
        inverse_n = 1.0 / float(nobs)
        one = _mackinnon_polyval(_CRIT_FINITE_ONE, inverse_n)
        five = _mackinnon_polyval(_CRIT_FINITE_FIVE, inverse_n)
        ten = _mackinnon_polyval(_CRIT_FINITE_TEN, inverse_n)
    return {"1%": one, "5%": five, "10%": ten}