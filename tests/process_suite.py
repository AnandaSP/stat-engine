"""Synthetic data-generating processes for the statistical engine.

Each process records the parameters that created it and the limitations of
what the current algorithms can conclude. Samples use the in-repo
distributions and a fixed ``random.Random`` seed. They are not a claim that
a later algorithm identified that distribution.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from stat_engine.distributions.continuous.beta import Beta
from stat_engine.distributions.continuous.gamma import Gamma
from stat_engine.distributions.continuous.lognormal import Lognormal
from stat_engine.distributions.continuous.normal import Normal
from stat_engine.distributions.continuous.student_t import StudentT
from stat_engine.distributions.discrete.bernoulli import Bernoulli
from stat_engine.distributions.discrete.negative_binomial import NegativeBinomial
from stat_engine.distributions.discrete.poisson import Poisson
from stat_engine.ingestion.table import InMemoryTable

PROCESS_IDS: tuple[str, ...] = (
    "normal_continuous",
    "right_skewed",
    "heavy_tailed",
    "binary_outcome",
    "nominal_categories",
    "ordinal_categories",
    "poisson_counts",
    "overdispersed_counts",
    "zero_inflated_counts",
    "positive_continuous",
    "unit_proportion",
    "missing_completely_at_random",
    "structured_missingness",
    "extreme_outliers",
    "repeated_measurements",
    "clustered_observations",
    "time_series_trend",
    "time_series_seasonality",
    "autocorrelation",
    "known_treatment_effect",
    "confounding",
    "collider",
    "selection_bias",
    "target_leakage",
)


@dataclass(frozen=True)
class ProcessDataset:
    """One seeded sample, the truth used to build it, and known limits."""

    process_id: str
    title: str
    ground_truth: dict[str, object]
    limitations: tuple[str, ...]
    numeric: tuple[int | float, ...] = ()
    labels: tuple[str, ...] = ()
    columns: tuple[tuple[str, tuple[object, ...]], ...] = ()
    groups: tuple[tuple[float, ...], ...] = ()
    series: tuple[float, ...] = ()

    def frame(self) -> InMemoryTable:
        """Return a DataFrame-like table of ``columns``."""
        if not self.columns:
            raise ValueError(f"{self.process_id} has no columns")
        return InMemoryTable(dict(self.columns))


def all_processes() -> tuple[ProcessDataset, ...]:
    """Return the 24 processes in catalog order."""
    processes = (
        normal_continuous(),
        right_skewed(),
        heavy_tailed(),
        binary_outcome(),
        nominal_categories(),
        ordinal_categories(),
        poisson_counts(),
        overdispersed_counts(),
        zero_inflated_counts(),
        positive_continuous(),
        unit_proportion(),
        missing_completely_at_random(),
        structured_missingness(),
        extreme_outliers(),
        repeated_measurements(),
        clustered_observations(),
        time_series_trend(),
        time_series_seasonality(),
        autocorrelation(),
        known_treatment_effect(),
        confounding(),
        collider(),
        selection_bias(),
        target_leakage(),
    )
    ids = tuple(process.process_id for process in processes)
    if ids != PROCESS_IDS:
        raise RuntimeError("process catalog order does not match PROCESS_IDS")
    return processes


def normal_continuous() -> ProcessDataset:
    """Independent normal draws with a known mean and scale."""
    mu = 10.0
    sigma = 2.0
    values = _normal(_rng(101), 500, mu, sigma)
    return _process(
        "normal_continuous",
        "Normally distributed continuous variable",
        {"family": "normal", "mu": mu, "sigma": sigma, "sample_size": len(values)},
        (
            "Normality diagnostics do not identify a normal distribution.",
            "Jarque-Bera uses a large-sample chi-square approximation.",
            "A large Jarque-Bera p-value is not proof of normality.",
        ),
        numeric=values,
        columns=(("measurement", values),),
    )


def right_skewed() -> ProcessDataset:
    """Lognormal draws with a positive population skewness."""
    mu = 0.0
    sigma = 0.9
    values = Lognormal(mu=mu, sigma=sigma).sample(600, generator=_rng(102))
    return _process(
        "right_skewed",
        "Strongly right-skewed variable",
        {
            "family": "lognormal",
            "mu": mu,
            "sigma": sigma,
            "support": "positive",
            "sample_size": len(values),
        },
        (
            "Positive moment skewness is not a named lognormal fit.",
            "The decision engine can flag strong non-normality from these "
            "diagnostics. It does not choose a transform.",
        ),
        numeric=values,
        columns=(("measurement", values),),
    )


def heavy_tailed() -> ProcessDataset:
    """Student-t draws whose excess kurtosis exists and exceeds the normal."""
    df = 5.0
    values = StudentT(df=df).sample(700, generator=_rng(103))
    return _process(
        "heavy_tailed",
        "Heavy-tailed variable",
        {
            "family": "student_t",
            "df": df,
            "excess_kurtosis": 6.0 / (df - 4.0),
            "sample_size": len(values),
        },
        (
            "Tail features do not identify a t distribution.",
            "Sample kurtosis for a heavy tail is noisy. The comparison is "
            "with the normal reference stored on the result, not a fitted df.",
        ),
        numeric=values,
        columns=(("measurement", values),),
    )


def binary_outcome() -> ProcessDataset:
    """Bernoulli trials at a known success probability."""
    probability = 0.3
    draws = Bernoulli(p=probability).sample(900, generator=_rng(104))
    flags = tuple(bool(value) for value in draws)
    return _process(
        "binary_outcome",
        "Binary outcome",
        {
            "family": "bernoulli",
            "p": probability,
            "sample_size": len(draws),
        },
        (
            "The exact binomial test checks a supplied null probability. "
            "It does not estimate a regression.",
            "Boolean storage is profiled as binary. The 0/1 copy is the "
            "same draw written as integers for the binomial test.",
        ),
        numeric=draws,
        columns=(("active", flags),),
    )


def nominal_categories() -> ProcessDataset:
    """Unordered categories with known probabilities."""
    labels = ("red", "blue", "green")
    weights = (0.5, 0.3, 0.2)
    drawn = _categories(_rng(105), 800, labels, weights)
    return _process(
        "nominal_categories",
        "Nominal categories",
        {
            "family": "categorical",
            "levels": ",".join(labels),
            "probabilities": ",".join(str(weight) for weight in weights),
            "ordered": False,
            "sample_size": len(drawn),
        },
        (
            "A nominal profile does not impose an order.",
            "Frequencies estimate the known probabilities. They are not a "
            "goodness-of-fit claim unless a test is run against integer "
            "expected counts.",
        ),
        labels=drawn,
        columns=(("color", drawn),),
    )


def ordinal_categories() -> ProcessDataset:
    """A known ordered vocabulary with known probabilities."""
    labels = ("low", "medium", "high")
    weights = (0.5, 0.3, 0.2)
    drawn = _categories(_rng(106), 800, labels, weights)
    return _process(
        "ordinal_categories",
        "Ordinal categories",
        {
            "family": "ordinal",
            "levels": ",".join(labels),
            "probabilities": ",".join(str(weight) for weight in weights),
            "ordered": True,
            "sample_size": len(drawn),
        },
        (
            "Ordinal detection uses a known vocabulary such as low/medium/high.",
            "The profile does not fit a rank model or score the categories.",
        ),
        labels=drawn,
        columns=(("rating", drawn),),
    )


def poisson_counts() -> ProcessDataset:
    """Poisson counts with equal mean and variance."""
    mu = 3.5
    values = Poisson(mu=mu).sample(800, generator=_rng(107))
    return _process(
        "poisson_counts",
        "Poisson-like count data",
        {"family": "poisson", "mu": mu, "sample_size": len(values)},
        (
            "The dispersion index is sample variance divided by the mean. "
            "It does not test a Poisson model.",
            "A count profile can recommend overdispersion and zero-inflation "
            "screens. Those screens are not a distribution choice.",
        ),
        numeric=values,
        columns=(("count", values),),
    )


def overdispersed_counts() -> ProcessDataset:
    """Negative-binomial counts with variance well above the mean."""
    successes = 2
    probability = 0.25
    values = NegativeBinomial(n=successes, p=probability).sample(
        800,
        generator=_rng(108),
    )
    mean = successes * (1.0 - probability) / probability
    variance = successes * (1.0 - probability) / probability**2
    return _process(
        "overdispersed_counts",
        "Overdispersed count data",
        {
            "family": "negative_binomial",
            "n": successes,
            "p": probability,
            "mean": mean,
            "variance": variance,
            "sample_size": len(values),
        },
        (
            "Variance above the mean does not identify a negative binomial.",
            "No negative-binomial maximum likelihood fit is run here. "
            "The point-estimate families are normal, exponential, Poisson, "
            "and Bernoulli.",
        ),
        numeric=values,
        columns=(("count", values),),
    )


def zero_inflated_counts() -> ProcessDataset:
    """A structural-zero mixture with a Poisson count component."""
    structural = 0.55
    mu = 3.0
    rng = _rng(109)
    counts = Poisson(mu=mu).sample(900, generator=rng)
    values = tuple(
        0 if rng.random() < structural else count for count in counts
    )
    return _process(
        "zero_inflated_counts",
        "Zero-inflated count data",
        {
            "family": "zero_inflated_poisson",
            "structural_zero_probability": structural,
            "component_mu": mu,
            "sample_size": len(values),
        },
        (
            "The elevation flag is a margin over the Poisson zero probability, "
            "not a zero-inflated model.",
            "Extra zeros also raise the dispersion index, so an "
            "overdispersion flag is not specific to this mixture.",
        ),
        numeric=values,
        columns=(("count", values),),
    )


def positive_continuous() -> ProcessDataset:
    """Gamma draws supported on the positive reals."""
    shape = 2.0
    scale = 3.0
    values = Gamma(shape=shape, scale=scale).sample(500, generator=_rng(110))
    return _process(
        "positive_continuous",
        "Positive continuous data",
        {
            "family": "gamma",
            "shape": shape,
            "scale": scale,
            "mean": shape * scale,
            "sample_size": len(values),
        },
        (
            "Positivity is not a semantic type. The column is continuous.",
            "There is no gamma maximum-likelihood family. The dispersion "
            "index is omitted because the values are not counts.",
        ),
        numeric=values,
        columns=(("amount", values),),
    )


def unit_proportion() -> ProcessDataset:
    """Beta draws on the unit interval."""
    shape_a = 2.0
    shape_b = 5.0
    values = Beta(a=shape_a, b=shape_b).sample(500, generator=_rng(111))
    return _process(
        "unit_proportion",
        "Bounded 0-1 proportion",
        {
            "family": "beta",
            "a": shape_a,
            "b": shape_b,
            "mean": shape_a / (shape_a + shape_b),
            "sample_size": len(values),
        },
        (
            "A unit-interval column is profiled as continuous, not as a "
            "proportion.",
            "A range check can confirm the declared bounds. It does not fit "
            "a beta distribution.",
        ),
        numeric=values,
        columns=(("share", values),),
    )


def missing_completely_at_random() -> ProcessDataset:
    """Row-index masks. Stored values do not determine which cells are missing."""
    size = 900
    values = tuple(float(index % 2) for index in range(size))
    first_obs = tuple(
        None if index % 5 == 0 else value
        for index, value in enumerate(values)
    )
    second_obs = tuple(
        None if index % 5 == 1 else value
        for index, value in enumerate(values)
    )
    missing_count = sum(value is None for value in first_obs)
    missing_count += sum(value is None for value in second_obs)
    return _process(
        "missing_completely_at_random",
        "Missing completely at random",
        {
            "mechanism": "mcar_by_row_index",
            "missing_count": missing_count,
            "sample_size": size,
        },
        (
            "The missingness screen is a pairwise Welch comparison, not "
            "Little's MCAR test.",
            "A large screening p-value does not establish MCAR. This sample "
            "balances the compared means, so a flag would be a false departure.",
            "The cleaning rule names that screen only when at least two "
            "columns have gaps.",
        ),
        columns=(
            ("intact", values),
            ("masked", first_obs),
            ("also_masked", second_obs),
        ),
    )


def structured_missingness() -> ProcessDataset:
    """Two columns are missing together when a driver is large."""
    rng = _rng(113)
    size = 700
    driver = _normal(rng, size, 0.0, 1.0)
    left = _normal(rng, size, 0.0, 1.0)
    right = _normal(rng, size, 0.0, 1.0)
    threshold = 0.8
    left_obs = tuple(
        None if value > threshold else item
        for value, item in zip(driver, left, strict=True)
    )
    right_obs = tuple(
        None if value > threshold else item
        for value, item in zip(driver, right, strict=True)
    )
    return _process(
        "structured_missingness",
        "Structured missingness",
        {
            "mechanism": "mar_on_driver",
            "rule": "left and right missing when driver > 0.8",
            "threshold": threshold,
            "sample_size": size,
        },
        (
            "A mean shift tied to the missingness indicator is not a MAR "
            "or MNAR finding.",
            "Missingness correlation describes co-occurrence of gaps. It "
            "does not name the driver.",
        ),
        columns=(
            ("driver", driver),
            ("left", left_obs),
            ("right", right_obs),
        ),
    )


def extreme_outliers() -> ProcessDataset:
    """A normal sample with two planted extreme points."""
    values = list(_normal(_rng(114), 300, 0.0, 1.0))
    values[-2] = -80.0
    values[-1] = 80.0
    planted = tuple(values)
    return _process(
        "extreme_outliers",
        "Extreme outliers",
        {
            "family": "normal_with_planted_outliers",
            "planted_values": "-80,80",
            "sample_size": len(planted),
        },
        (
            "Tukey fences flag rows. They do not delete them.",
            "The decision engine does not turn an outlier flag into a "
            "required deletion.",
            "Kurtosis reacts to the planted points. It does not say which "
            "rows to remove.",
        ),
        numeric=planted,
        columns=(("measurement", planted),),
    )


def repeated_measurements() -> ProcessDataset:
    """Subjects measured under three conditions with a known shift."""
    rng = _rng(115)
    subjects = 40
    effects = (0.0, 4.0, 8.0)
    subject_effect = _normal(rng, subjects, 0.0, 1.0)
    groups: list[tuple[float, ...]] = []
    for effect in effects:
        noise = _normal(rng, subjects, 0.0, 0.4)
        groups.append(
            tuple(
                effect + person + shock
                for person, shock in zip(subject_effect, noise, strict=True)
            )
        )
    return _process(
        "repeated_measurements",
        "Repeated measurements",
        {
            "family": "repeated_measures",
            "condition_effects": ",".join(str(effect) for effect in effects),
            "n_subjects": subjects,
            "n_conditions": len(effects),
        },
        (
            "Repeated-measures ANOVA assumes sphericity and independent "
            "subjects.",
            "The recommendation engine has a repeated-measures design hint "
            "but no rule that names repeated_measures_anova.",
            "Input is one sequence per condition, aligned by subject.",
        ),
        groups=tuple(groups),
    )


def clustered_observations() -> ProcessDataset:
    """Observations that share a cluster mean."""
    rng = _rng(116)
    n_clusters = 12
    per_cluster = 20
    separation = 5.0
    within = 0.5
    groups = tuple(
        _normal(rng, per_cluster, cluster * separation, within)
        for cluster in range(n_clusters)
    )
    return _process(
        "clustered_observations",
        "Clustered observations",
        {
            "family": "cluster_means",
            "n_clusters": n_clusters,
            "per_cluster": per_cluster,
            "separation": separation,
            "within_sd": within,
        },
        (
            "One-way ANOVA can detect mean differences across the supplied "
            "clusters. It is not an intraclass correlation.",
            "No cluster-robust standard error is computed. Treating the "
            "rows as independent would overstate precision.",
        ),
        groups=groups,
    )


def time_series_trend() -> ProcessDataset:
    """A linear trend plus independent noise, in time order."""
    slope = 0.2
    intercept = 1.0
    size = 180
    noise = _normal(_rng(117), size, 0.0, 1.0)
    series = tuple(
        intercept + slope * float(time) + shock
        for time, shock in enumerate(noise)
    )
    return _process(
        "time_series_trend",
        "Time-series data with trend",
        {
            "family": "linear_trend",
            "intercept": intercept,
            "slope": slope,
            "noise_sd": 1.0,
            "sample_size": size,
        },
        (
            "The slope is an ordinary-least-squares association with time, "
            "not a causal trend.",
            "The augmented Dickey-Fuller test uses a constant specification "
            "and has no separate trend term.",
            "The recommendation engine has no time-series rule, so a trending "
            "column is not sent to a stationarity test.",
        ),
        series=series,
        columns=(("series", series),),
    )


def time_series_seasonality() -> ProcessDataset:
    """A fixed seasonal sine wave plus small noise."""
    period = 12
    amplitude = 3.0
    size = 240
    noise = _normal(_rng(118), size, 0.0, 0.35)
    series = tuple(
        amplitude * math.sin(2.0 * math.pi * time / period) + shock
        for time, shock in enumerate(noise)
    )
    return _process(
        "time_series_seasonality",
        "Time-series data with seasonality",
        {
            "family": "seasonal_sine",
            "period": period,
            "amplitude": amplitude,
            "sample_size": size,
        },
        (
            "A moving average is descriptive smoothing, not a seasonal model.",
            "A large seasonal autocorrelation is exploratory. No confidence "
            "band is attached.",
        ),
        series=series,
    )


def autocorrelation() -> ProcessDataset:
    """A stationary AR(1) series after a burn-in."""
    phi = 0.8
    size = 500
    burn_in = 200
    noise = _normal(_rng(119), size + burn_in, 0.0, 1.0)
    covariate = _normal(_rng(120), size, 0.0, 1.0)
    current = 0.0
    kept: list[float] = []
    for index, shock in enumerate(noise):
        current = phi * current + shock
        if index >= burn_in:
            kept.append(current)
    series = tuple(kept)
    return _process(
        "autocorrelation",
        "Data with autocorrelation",
        {
            "family": "ar1",
            "phi": phi,
            "sample_size": len(series),
        },
        (
            "The autocorrelation function has no confidence band.",
            "Durbin-Watson and Ljung-Box screens do not identify an AR(1) "
            "coefficient, and identifies_issue stays false.",
            "The covariate used for the residual screen is independent of "
            "the series. It is not a cause.",
        ),
        series=series,
        columns=(("covariate", covariate),),
    )


def known_treatment_effect() -> ProcessDataset:
    """Randomized treatment with a constant additive effect."""
    tau = 1.25
    rng = _rng(121)
    size = 2000
    treatment = Bernoulli(p=0.5).sample(size, generator=rng)
    covariate = _normal(rng, size, 0.0, 1.0)
    noise = _normal(rng, size, 0.0, 1.0)
    outcome = tuple(
        tau * float(treated) + shock
        for treated, shock in zip(treatment, noise, strict=True)
    )
    return _process(
        "known_treatment_effect",
        "Dataset with known causal treatment effect",
        {
            "family": "randomized_ate",
            "tau": tau,
            "treatment_probability": 0.5,
            "sample_size": size,
        },
        (
            "Randomization makes the crude mean difference an estimate of "
            "the average treatment effect in this design.",
            "Propensity weighting is not required. It should still land "
            "near the same effect when the covariate is unrelated.",
            "The propensity result does not set identifies_causal_effect. "
            "The number is an estimate under stated assumptions.",
        ),
        columns=(
            ("treatment", treatment),
            ("outcome", outcome),
            ("covariate", covariate),
        ),
    )


def confounding() -> ProcessDataset:
    """Treatment and outcome both depend on an observed confounder."""
    tau = 2.0
    beta = 3.5
    rng = _rng(122)
    size = 2500
    confounder = _normal(rng, size, 0.0, 1.0)
    treatment = tuple(
        1 if rng.random() < _logistic(1.6 * value) else 0 for value in confounder
    )
    noise = _normal(rng, size, 0.0, 1.0)
    outcome = tuple(
        tau * float(treated) + beta * value + shock
        for treated, value, shock in zip(
            treatment,
            confounder,
            noise,
            strict=True,
        )
    )
    return _process(
        "confounding",
        "Dataset with confounding",
        {
            "family": "confounded_ate",
            "tau": tau,
            "confounder_slope": beta,
            "treatment_logit": "1.6 * confounder",
            "sample_size": size,
        },
        (
            "The crude treated-minus-control mean is not the treatment effect.",
            "Outcome regression and inverse-probability weighting use the "
            "observed confounder only. They do not remove an unmeasured one.",
            "Backdoor adjustment is a graph check. It does not fit the "
            "outcome model.",
        ),
        columns=(
            ("treatment", treatment),
            ("outcome", outcome),
            ("confounder", confounder),
        ),
    )


def collider() -> ProcessDataset:
    """Two independent causes of a common child."""
    exposure, outcome, selection = _collider_sample(_rng(123), 2500)
    return _process(
        "collider",
        "Dataset with collider structure",
        {
            "family": "collider",
            "edges": "exposure->selection, outcome->selection",
            "marginal_association": "none",
            "sample_size": len(exposure),
        },
        (
            "Collider detection reports graph structure only.",
            "Exposure and outcome are generated independently, so a marginal "
            "correlation near zero is expected before any conditioning.",
        ),
        columns=(
            ("exposure", exposure),
            ("outcome", outcome),
            ("selection", selection),
        ),
    )


def selection_bias() -> ProcessDataset:
    """The collider sample restricted to a high selection score."""
    exposure, outcome, selection = _collider_sample(_rng(124), 3000)
    kept = tuple(index for index, value in enumerate(selection) if value > 0.0)
    return _process(
        "selection_bias",
        "Dataset with selection bias",
        {
            "family": "selection_on_collider",
            "rule": "selection > 0",
            "selected_count": len(kept),
            "sample_size": len(exposure),
        },
        (
            "Conditioning on the collider opens a non-causal association "
            "between exposure and outcome.",
            "The induced correlation is not a treatment effect.",
            "Partial correlation given the selection score shows the same "
            "opened path on the full sample.",
        ),
        columns=(
            ("exposure", exposure),
            ("outcome", outcome),
            ("selection", selection),
        ),
        groups=(tuple(float(index) for index in kept),),
    )


def target_leakage() -> ProcessDataset:
    """One column copies the target and another only borrows its name."""
    rng = _rng(125)
    size = 400
    outcome = _normal(rng, size, 0.0, 1.0)
    feature = _normal(rng, size, 0.0, 1.0)
    name_only = _normal(rng, size, 5.0, 1.0)
    return _process(
        "target_leakage",
        "Dataset with target leakage",
        {
            "family": "target_copy",
            "leaking_column": "shadow",
            "name_only_column": "y_true_unrelated",
            "innocent_column": "feature",
            "sample_size": size,
        },
        (
            "Findings are potential leakage, not proof that a column must "
            "be dropped.",
            "A column name that mentions the target is weak evidence when "
            "the values do not match.",
        ),
        columns=(
            ("outcome", outcome),
            ("shadow", outcome),
            ("feature", feature),
            ("y_true_unrelated", name_only),
        ),
    )


def _process(
    process_id: str,
    title: str,
    ground_truth: dict[str, object],
    limitations: tuple[str, ...],
    *,
    numeric: Sequence[int | float] = (),
    labels: Sequence[str] = (),
    columns: Sequence[tuple[str, Sequence[object]]] = (),
    groups: Sequence[Sequence[float]] = (),
    series: Sequence[float] = (),
) -> ProcessDataset:
    return ProcessDataset(
        process_id=process_id,
        title=title,
        ground_truth=dict(ground_truth),
        limitations=limitations,
        numeric=tuple(numeric),
        labels=tuple(labels),
        columns=tuple((name, tuple(values)) for name, values in columns),
        groups=tuple(tuple(group) for group in groups),
        series=tuple(series),
    )


def _rng(seed: int) -> random.Random:
    return random.Random(seed)


def _normal(
    generator: random.Random,
    size: int,
    mu: float,
    sigma: float,
) -> tuple[float, ...]:
    return Normal(mu=mu, sigma=sigma).sample(size, generator=generator)


def _categories(
    generator: random.Random,
    size: int,
    labels: tuple[str, ...],
    weights: tuple[float, ...],
) -> tuple[str, ...]:
    return tuple(generator.choices(labels, weights=weights, k=size))


def _logistic(value: float) -> float:
    if value >= 0.0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _collider_sample(
    generator: random.Random,
    size: int,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    exposure = _normal(generator, size, 0.0, 1.0)
    outcome = _normal(generator, size, 0.0, 1.0)
    shock = _normal(generator, size, 0.0, 0.3)
    selection = tuple(
        left + right + noise
        for left, right, noise in zip(exposure, outcome, shock, strict=True)
    )
    return exposure, outcome, selection
