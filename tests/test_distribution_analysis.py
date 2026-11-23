"""Distribution-analysis evidence, without distribution labels."""

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import pytest
from scipy import stats

from stat_engine.core import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.descriptive.mean import MissingValuePolicy
from stat_engine.distribution_analysis import (
    ECDFAnalysis,
    HistogramAnalysis,
    MultimodalityDetection,
    NormalityAnalysis,
    OverdispersionDetection,
    QQPlotAnalysis,
    SkewnessAnalysis,
    TailAnalysis,
    ZeroInflationDetection,
)
from stat_engine.distributions import Normal

_ALGORITHMS = (
    HistogramAnalysis(),
    ECDFAnalysis(),
    QQPlotAnalysis(),
    NormalityAnalysis(),
    SkewnessAnalysis(),
    TailAnalysis(),
    MultimodalityDetection(),
    ZeroInflationDetection(),
    OverdispersionDetection(),
)


@pytest.mark.parametrize("algorithm", _ALGORITHMS, ids=lambda item: item.name)
def test_results_are_evidence_and_json(algorithm: HistogramAnalysis) -> None:
    result = algorithm.run([1, 2, 2, 4, 7])

    assert result.algorithm_name == algorithm.name
    assert result.interpretation is None
    assert result.metadata["identifies_distribution"] is False
    limitations = result.metadata["limitations"]
    assert isinstance(limitations, tuple)
    assert "do not identify" in limitations[0]
    document = result.to_dict()
    json.dumps(document)
    metadata = document["metadata"]
    assert isinstance(metadata, dict)
    assert metadata["sample_size"] == 5


def test_histogram_uses_freedman_diaconis_on_a_short_series() -> None:
    result = HistogramAnalysis().run([1, 2, 3, 4, 5, 6, 7, 8])
    evidence = _evidence(result)

    assert evidence["bin_rule"] == "freedman_diaconis"
    assert evidence["bin_count"] == 2
    assert evidence["counts"] == (4, 4)
    assert evidence["bin_edges"] == (1.0, 4.5, 8.0)
    assert evidence["densities"] == (4 / (8 * 3.5), 4 / (8 * 3.5))


def test_constant_histogram_has_no_density() -> None:
    result = HistogramAnalysis().run([3, 3, 3])
    evidence = _evidence(result)

    assert evidence["bin_rule"] == "degenerate"
    assert evidence["counts"] == (3,)
    assert evidence["densities"] is None
    limitations = result.metadata["limitations"]
    assert isinstance(limitations, tuple)
    assert any("bin width is 0" in item for item in limitations)


def test_ecdf_steps_at_distinct_values() -> None:
    evidence = _evidence(ECDFAnalysis().run([1, 2, 2, 4]))

    assert evidence["definition"] == "right_continuous"
    assert evidence["values"] == (1.0, 2.0, 4.0)
    assert evidence["cumulative_counts"] == (1, 3, 4)
    assert evidence["cumulative_proportions"] == (0.25, 0.75, 1.0)


def test_qq_positions_match_the_standard_normal_quantile() -> None:
    sample = [1.0, 2.0, 4.0, 8.0]
    evidence = _evidence(QQPlotAnalysis().run(sample))
    positions = evidence["plotting_positions"]
    theoretical = evidence["theoretical_quantiles"]
    reference = stats.norm()

    assert evidence["plotting_position"] == "blom"
    assert evidence["sample_quantiles"] == (1.0, 2.0, 4.0, 8.0)
    for position, quantile in zip(positions, theoretical, strict=True):
        assert quantile == pytest.approx(float(reference.ppf(position)), abs=1e-8)
    correlation = evidence["correlation"]
    assert isinstance(correlation, float)
    assert 0.9 < correlation < 1.0


def test_qq_correlation_is_omitted_for_a_constant_sample() -> None:
    evidence = _evidence(QQPlotAnalysis().run([5, 5, 5]))

    assert evidence["correlation"] is None
    assert evidence["slope"] == 0.0
    assert evidence["intercept"] == 5.0
    assert evidence["sample_quantiles"] == (5.0, 5.0, 5.0)


def test_normality_jarque_bera_matches_scipy() -> None:
    sample = [1, 2, 2, 3, 4, 6, 9]
    result = NormalityAnalysis().run(sample)
    evidence = _evidence(result)
    statistic, p_value = stats.jarque_bera(sample)

    assert evidence["skewness"] == pytest.approx(float(stats.skew(sample)), abs=1e-10)
    assert evidence["excess_kurtosis"] == pytest.approx(
        float(stats.kurtosis(sample)),
        abs=1e-10,
    )
    jarque = evidence["jarque_bera"]
    assert jarque["statistic"] == pytest.approx(float(statistic), abs=1e-8)
    assert jarque["p_value"] == pytest.approx(float(p_value), abs=1e-8)
    assert jarque["degrees_of_freedom"] == 2
    assert evidence["lilliefors_statistic"] > 0.0
    assert evidence["qq_correlation"] is not None
    assert "distribution" not in (result.interpretation or "")


def test_normality_omits_moments_that_are_undefined() -> None:
    evidence = _evidence(NormalityAnalysis().run([4, 4]))

    assert evidence["skewness"] is None
    assert evidence["jarque_bera"] is None
    assert evidence["lilliefors_statistic"] is None


def test_skewness_reports_the_direction_of_a_long_right_tail() -> None:
    evidence = _evidence(SkewnessAnalysis().run([1, 1, 1, 1, 10]))

    assert evidence["moment_skewness"] > 0.0
    assert evidence["adjusted_skewness"] > 0.0
    assert evidence["mean_minus_median"] > 0.0
    symmetric = _evidence(SkewnessAnalysis().run([1, 2, 3, 4, 5]))
    assert symmetric["moment_skewness"] == pytest.approx(0.0, abs=1e-12)
    assert symmetric["bowley_skewness"] == pytest.approx(0.0, abs=1e-12)


def test_tail_fences_count_a_distant_point() -> None:
    evidence = _evidence(TailAnalysis().run([1, 2, 3, 4, 5, 40]))

    assert evidence["above_upper_fence"] == 1
    assert evidence["below_lower_fence"] == 0
    assert evidence["excess_kurtosis"] > 0.0
    assert evidence["normal_reference_beyond_two_sd"] == pytest.approx(
        2.0 * (1.0 - Normal().cdf(2.0))
    )
    assert evidence["tail_quantile_ratio"] is not None


def test_separated_clusters_have_two_density_modes() -> None:
    clustered = MultimodalityDetection().run([0, 0, 0, 0, 10, 10, 10, 10])
    evidence = _evidence(clustered)

    assert evidence["bandwidth_rule"] == "silverman"
    assert evidence["mode_count"] == 2
    assert evidence["mode_locations"][0] < 2.0
    assert evidence["mode_locations"][1] > 8.0


def test_an_even_sequence_has_one_density_mode() -> None:
    result = MultimodalityDetection().run([1, 2, 3, 4, 5, 6, 7, 8])
    evidence = _evidence(result)

    assert evidence["mode_count"] == 1


def test_zero_inflation_flags_extra_zeros_against_a_poisson_mean() -> None:
    counts = ZeroInflationDetection().run([0, 0, 0, 0, 0, 0, 0, 10])
    evidence = _evidence(counts)
    mean = 10 / 8

    assert evidence["zero_count"] == 7
    assert evidence["zero_proportion"] == pytest.approx(7 / 8)
    assert evidence["poisson_zero_probability"] == pytest.approx(math.exp(-mean))
    assert evidence["excess_zero_proportion"] > evidence["zero_margin"]
    assert evidence["elevated_zero_frequency"] is True


def test_zero_comparison_is_omitted_for_non_counts() -> None:
    result = ZeroInflationDetection().run([-1.0, 0.0, 0.5, 1.5])
    evidence = _evidence(result)

    assert evidence["nonnegative_integer"] is False
    assert evidence["poisson_zero_probability"] is None
    assert evidence["elevated_zero_frequency"] is False
    assert evidence["zero_count"] == 1
    limitations = result.metadata["limitations"]
    assert isinstance(limitations, tuple)
    assert any("non-negative integers" in item for item in limitations)


def test_overdispersion_compares_sample_variance_with_the_mean() -> None:
    evidence = _evidence(OverdispersionDetection().run([0, 0, 0, 5, 5, 5]))

    assert evidence["mean"] == pytest.approx(2.5)
    assert evidence["sample_variance"] == pytest.approx(7.5)
    assert evidence["variance_divisor"] == 5
    assert evidence["dispersion_index"] == pytest.approx(3.0)
    assert evidence["variance_exceeds_mean"] is True
    assert evidence["dispersion_compared_with_mean"] == "greater"

    tight = _evidence(OverdispersionDetection().run([1, 1, 1, 1, 2]))
    assert tight["dispersion_index"] < 1.0
    assert tight["variance_exceeds_mean"] is False


def test_overdispersion_index_requires_count_data() -> None:
    evidence = _evidence(OverdispersionDetection().run([0.5, 1.5, 2.5]))

    assert evidence["nonnegative_integer"] is False
    assert evidence["sample_variance"] is not None
    assert evidence["dispersion_index"] is None
    assert evidence["variance_exceeds_mean"] is None


def test_missing_values_can_be_omitted() -> None:
    result = ECDFAnalysis(missing=MissingValuePolicy.OMIT).run([1, None, 2])

    assert result.metadata["sample_size"] == 2
    assert result.metadata["missing_count"] == 1
    assert result.warnings == ("Omitted 1 missing value.",)
    assert _evidence(result)["values"] == (1.0, 2.0)


def test_invalid_samples_and_settings_are_rejected() -> None:
    with pytest.raises(ValidationError, match="real number"):
        HistogramAnalysis().run([1, True, 3])
    with pytest.raises(ValidationError, match="one-dimensional"):
        ECDFAnalysis().run([1, [2, 3]])
    with pytest.raises(ValidationError, match="at least one"):
        QQPlotAnalysis().run([])
    with pytest.raises(ValidationError, match="MissingValuePolicy"):
        NormalityAnalysis(missing="omit")  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="between 0 and 1"):
        ZeroInflationDetection(zero_margin=1.5)
    with pytest.raises(ValidationError, match="at least 8"):
        MultimodalityDetection(grid_size=4)
    with pytest.raises(ValidationError, match="missing") as error:
        SkewnessAnalysis().run([1, float("nan")])

    assert error.value.field == "data[1]"


def test_single_observation_still_returns_evidence(
    sample: Sequence[int] = (3,),
) -> None:
    histogram = _evidence(HistogramAnalysis().run(sample))
    zeros = _evidence(ZeroInflationDetection().run(sample))
    dispersion = _evidence(OverdispersionDetection().run(sample))

    assert histogram["bin_count"] == 1
    assert zeros["zero_count"] == 0
    assert dispersion["sample_variance"] is None
    assert dispersion["dispersion_index"] is None


def _evidence(result: AnalysisResult) -> Mapping[str, Any]:
    value = result.metadata["evidence"]
    assert isinstance(value, Mapping)
    return cast(Mapping[str, Any], value)
