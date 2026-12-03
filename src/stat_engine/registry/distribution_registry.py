"""Registry of parametric distribution families."""

from __future__ import annotations

from stat_engine.registry._metadata import DistributionMetadata
from stat_engine.registry._registry import NamedRegistry

_DISCRETE = (
    DistributionMetadata(
        name="bernoulli",
        import_path="stat_engine.distributions.discrete.bernoulli.Bernoulli",
        kind="discrete",
        parameter_names=("p",),
        support_summary="{0, 1}",
        description="Single Bernoulli trial.",
        tags=("discrete",),
    ),
    DistributionMetadata(
        name="binomial",
        import_path="stat_engine.distributions.discrete.binomial.Binomial",
        kind="discrete",
        parameter_names=("n", "p"),
        support_summary="0, ..., n",
        tags=("discrete",),
    ),
    DistributionMetadata(
        name="poisson",
        import_path="stat_engine.distributions.discrete.poisson.Poisson",
        kind="discrete",
        parameter_names=("mu",),
        support_summary="0, 1, 2, ...",
        tags=("discrete", "count"),
    ),
    DistributionMetadata(
        name="geometric",
        import_path="stat_engine.distributions.discrete.geometric.Geometric",
        kind="discrete",
        parameter_names=("p",),
        support_summary="1, 2, 3, ...",
        tags=("discrete",),
    ),
    DistributionMetadata(
        name="negative_binomial",
        import_path=(
            "stat_engine.distributions.discrete.negative_binomial.NegativeBinomial"
        ),
        kind="discrete",
        parameter_names=("n", "p"),
        support_summary="0, 1, 2, ...",
        tags=("discrete", "count"),
    ),
    DistributionMetadata(
        name="multinomial",
        import_path="stat_engine.distributions.discrete.multinomial.Multinomial",
        kind="discrete",
        parameter_names=("n", "probabilities"),
        support_summary="count vectors summing to n",
        tags=("discrete", "multivariate"),
    ),
)

_CONTINUOUS = (
    DistributionMetadata(
        name="uniform",
        import_path="stat_engine.distributions.continuous.uniform.Uniform",
        kind="continuous",
        parameter_names=("low", "high"),
        support_summary="[low, high]",
        tags=("continuous",),
    ),
    DistributionMetadata(
        name="normal",
        import_path="stat_engine.distributions.continuous.normal.Normal",
        kind="continuous",
        parameter_names=("mu", "sigma"),
        support_summary="all reals",
        tags=("continuous", "location_scale"),
    ),
    DistributionMetadata(
        name="student_t",
        import_path="stat_engine.distributions.continuous.student_t.StudentT",
        kind="continuous",
        parameter_names=("df", "loc", "scale"),
        support_summary="all reals",
        tags=("continuous",),
    ),
    DistributionMetadata(
        name="chi_square",
        import_path="stat_engine.distributions.continuous.chi_square.ChiSquare",
        kind="continuous",
        parameter_names=("df",),
        support_summary="[0, inf)",
        tags=("continuous",),
    ),
    DistributionMetadata(
        name="f_distribution",
        import_path="stat_engine.distributions.continuous.f_distribution.FDistribution",
        kind="continuous",
        parameter_names=("dfn", "dfd"),
        support_summary="[0, inf)",
        tags=("continuous",),
    ),
    DistributionMetadata(
        name="exponential",
        import_path="stat_engine.distributions.continuous.exponential.Exponential",
        kind="continuous",
        parameter_names=("scale",),
        support_summary="[0, inf)",
        tags=("continuous",),
    ),
    DistributionMetadata(
        name="gamma",
        import_path="stat_engine.distributions.continuous.gamma.Gamma",
        kind="continuous",
        parameter_names=("shape", "scale"),
        support_summary="[0, inf)",
        tags=("continuous",),
    ),
    DistributionMetadata(
        name="weibull",
        import_path="stat_engine.distributions.continuous.weibull.Weibull",
        kind="continuous",
        parameter_names=("shape", "scale"),
        support_summary="[0, inf)",
        tags=("continuous",),
    ),
    DistributionMetadata(
        name="lognormal",
        import_path="stat_engine.distributions.continuous.lognormal.Lognormal",
        kind="continuous",
        parameter_names=("mu", "sigma"),
        support_summary="(0, inf)",
        tags=("continuous",),
    ),
    DistributionMetadata(
        name="beta",
        import_path="stat_engine.distributions.continuous.beta.Beta",
        kind="continuous",
        parameter_names=("a", "b"),
        support_summary="[0, 1]",
        tags=("continuous", "bounded"),
    ),
    DistributionMetadata(
        name="pareto",
        import_path="stat_engine.distributions.continuous.pareto.Pareto",
        kind="continuous",
        parameter_names=("shape", "scale"),
        support_summary="[scale, inf)",
        tags=("continuous",),
    ),
    DistributionMetadata(
        name="logistic",
        import_path="stat_engine.distributions.continuous.logistic.Logistic",
        kind="continuous",
        parameter_names=("loc", "scale"),
        support_summary="all reals",
        tags=("continuous",),
    ),
)


def _registry() -> NamedRegistry:
    registry = NamedRegistry()
    registry.register_many(_DISCRETE + _CONTINUOUS)
    return registry


DISTRIBUTION_REGISTRY = _registry()