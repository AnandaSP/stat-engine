"""Sampling and estimation tests."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from typing import Any

import pytest

from stat_engine.core import ValidationError
from stat_engine.estimation import (
    MLE,
    BootstrapCI,
    DifferenceMeansCI,
    MeanCI,
    MethodOfMoments,
    ParametricFamily,
    ProportionCI,
    VarianceCI,
)
from stat_engine.sampling import (
    Bootstrap,
    ClusterSampling,
    Jackknife,
    SimpleRandomSampling,
    StratifiedSampling,
    SystematicSampling,
)


def test_simple_random_sampling_is_reproducible() -> None:
    population = list(range(20))
    first = SimpleRandomSampling(5, seed=7).run(population)
    second = SimpleRandomSampling(5, seed=7).run(population)
    assert _evidence(first)["selected_indices"] == _evidence(second)["selected_indices"]
    assert _evidence(first)["seeded"] is True
    assert _evidence(first)["population_size"] == 20
    assert _evidence(first)["sample_size"] == 5


def test_stratified_and_cluster_sampling_report_population_fields() -> None:
    population = ["a1", "a2", "b1", "b2", "b3"]
    labels = ["A", "A", "B", "B", "B"]
    stratified = StratifiedSampling(3, seed=1).run((population, labels))
    clusters = ClusterSampling(1, seed=2).run((population, labels))
    assert _evidence(stratified)["sample_size"] == 3
    assert _evidence(clusters)["n_clusters_selected"] == 1
    assert len(_evidence(clusters)["selected_values"]) == 2


def test_systematic_sampling_step_and_start() -> None:
    result = SystematicSampling(4, seed=0).run(list(range(10)))
    evidence = _evidence(result)
    assert evidence["step"] == 2
    assert evidence["start_index"] == 1
    assert evidence["selected_indices"] == (1, 3, 5, 7, 9)


def test_bootstrap_and_jackknife_return_replicates() -> None:
    sample = [1.0, 2.0, 3.0, 4.0]
    boot = Bootstrap(n_resamples=50, seed=11).run(sample)
    jack = Jackknife().run(sample)
    assert len(_evidence(boot)["bootstrap_replicates"]) == 50
    assert len(_evidence(jack)["leave_one_out_statistics"]) == 4


def test_mle_and_moments_normal_estimates() -> None:
    data = [1.0, 2.0, 3.0, 4.0]
    mle = MLE(ParametricFamily.NORMAL).run(data)
    moments = MethodOfMoments(ParametricFamily.NORMAL).run(data)
    mle_estimates = _evidence(mle)["population_parameter_estimates"]
    assert isinstance(mle_estimates, Mapping)
    assert mle_estimates["mu"] == pytest.approx(2.5)
    moment_estimates = _evidence(moments)["population_parameter_estimates"]
    assert isinstance(moment_estimates, Mapping)
    assert moment_estimates["mu"] == pytest.approx(2.5)


def test_mean_ci_matches_manual_t_interval() -> None:
    data = [2.0, 4.0, 6.0, 8.0]
    result = MeanCI(level=0.95).run(data)
    assert result.confidence_interval is not None
    assert result.p_value is None
    mean = sum(data) / len(data)
    variance = sum((value - mean) ** 2 for value in data) / (len(data) - 1)
    std_error = math.sqrt(variance / len(data))
    from stat_engine.distributions.continuous.student_t import StudentT

    critical = StudentT(3).ppf(0.975)
    margin = critical * std_error
    assert result.confidence_interval.lower == pytest.approx(mean - margin)
    assert result.confidence_interval.upper == pytest.approx(mean + margin)


def test_proportion_ci_contains_sample_proportion() -> None:
    data = [1, 0, 1, 1, 0]
    result = ProportionCI().run(data)
    assert result.confidence_interval is not None
    assert result.confidence_interval.lower <= 0.6 <= result.confidence_interval.upper


def test_difference_means_ci_simulation_coverage() -> None:
    rng = random.Random(0)
    covered = 0
    trials = 400
    for _ in range(trials):
        first = [rng.gauss(0.0, 1.0) for _ in range(25)]
        second = [rng.gauss(0.2, 1.0) for _ in range(25)]
        result = DifferenceMeansCI(level=0.95).run((first, second))
        interval = result.confidence_interval
        assert interval is not None
        if interval.lower <= -0.2 <= interval.upper:
            covered += 1
    assert covered / trials == pytest.approx(0.95, abs=0.08)


def test_bootstrap_ci_simulation_for_mean() -> None:
    rng = random.Random(1)
    sample = [rng.gauss(1.0, 1.0) for _ in range(30)]
    result = BootstrapCI(level=0.9, n_resamples=500, seed=5).run(sample)
    assert result.confidence_interval is not None
    assert result.confidence_interval.lower < sum(sample) / len(sample)
    assert result.confidence_interval.upper > sum(sample) / len(sample)


def test_variance_ci_under_normality_reference() -> None:
    data = [1.0, 2.0, 2.5, 3.0, 10.0]
    result = VarianceCI(level=0.9).run(data)
    assert result.confidence_interval is not None
    assert result.confidence_interval.lower > 0.0


def test_unseeded_sampling_warns() -> None:
    result = SimpleRandomSampling(2).run([1, 2, 3, 4])
    assert any("not reproducible" in warning for warning in result.warnings)


def test_invalid_sample_sizes_are_rejected() -> None:
    with pytest.raises(ValidationError, match="sample_size"):
        SimpleRandomSampling(10).run([1, 2, 3])
    with pytest.raises(ValidationError, match="at least 2"):
        MeanCI().run([1.0])


def _evidence(result: object) -> Mapping[str, Any]:
    metadata = result.metadata  # type: ignore[attr-defined]
    evidence = metadata["evidence"]
    assert isinstance(evidence, Mapping)
    return evidence
