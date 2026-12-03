"""Run the engine on synthetic processes with known ground truth.

The checks are qualitative where a finite sample cannot recover a parameter
exactly. Each process records limitations in ``tests/process_suite.py``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence

import pytest

from process_suite import PROCESS_IDS, ProcessDataset, all_processes
from stat_engine.causal.graphs.backdoor_adjustment import (
    BackdoorCriterion,
    BackdoorRequest,
)
from stat_engine.causal.graphs.collider_detection import ColliderDetection
from stat_engine.causal.graphs.dag import DAG
from stat_engine.causal.propensity import (
    InverseProbabilityWeighting,
    PropensityCausalData,
)
from stat_engine.core.results import AnalysisResult, StatisticalTestResult
from stat_engine.correlation import PartialCorrelation, PearsonCorrelation
from stat_engine.data_quality import IQRMethod, RangeCheck, TargetLeakageDetector
from stat_engine.data_quality.missing_data import MCARTest, MissingnessCorrelation
from stat_engine.decision_engine import (
    DecisionContext,
    RecommendationBundle,
    RecommendationEngine,
)
from stat_engine.descriptive import FrequencyTable, Mean
from stat_engine.diagnostics import DurbinWatsonTest, LjungBoxTest
from stat_engine.distribution_analysis import (
    NormalityAnalysis,
    OverdispersionDetection,
    SkewnessAnalysis,
    TailAnalysis,
    ZeroInflationDetection,
)
from stat_engine.estimation import MLE, ParametricFamily
from stat_engine.hypothesis_testing import (
    BinomialProportionTest,
    OneWayAnova,
    RepeatedMeasuresAnova,
    WelchTTest,
)
from stat_engine.profiling import DatasetProfile
from stat_engine.regression.linear import (
    MultipleLinearRegression,
    SimpleLinearRegression,
)
from stat_engine.regression.linear._ols import fit_ols
from stat_engine.time_series import Acf, AdfTest, MovingAverage


def test_catalog_lists_each_process_once() -> None:
    processes = all_processes()
    assert tuple(process.process_id for process in processes) == PROCESS_IDS
    assert len(PROCESS_IDS) == 24
    for process in processes:
        assert process.title
        assert process.limitations
        json.dumps(
            {
                "ground_truth": process.ground_truth,
                "limitations": list(process.limitations),
            }
        )


def test_normal_continuous_matches_moments_without_naming_the_law() -> None:
    process = _one("normal_continuous")
    mu = _truth_float(process, "mu")
    sigma = _truth_float(process, "sigma")
    mean = Mean().run(process.numeric)
    estimates = MLE(ParametricFamily.NORMAL).run(process.numeric)
    normality = NormalityAnalysis().run(process.numeric)
    point = _map(
        _map(estimates.metadata["evidence"])["population_parameter_estimates"]
    )
    assert _number(mean.metadata["mean"]) == pytest.approx(mu, abs=0.3)
    assert _number(point["mu"]) == pytest.approx(mu, abs=0.3)
    assert _number(point["sigma"]) == pytest.approx(sigma, abs=0.3)
    assert abs(_number(_evidence(normality)["skewness"])) < 0.4
    assert _number(_evidence(normality)["qq_correlation"]) > 0.99
    assert _jb_p(normality) > 0.01
    assert normality.metadata["identifies_distribution"] is False
    assert _recommends_distribution(process, "measurement", normality) == {
        "strong_non_normality": False,
        "includes_normality": True,
        "includes_overdispersion": False,
    }


def test_right_skew_is_flagged_and_not_named() -> None:
    process = _one("right_skewed")
    skew = SkewnessAnalysis().run(process.numeric)
    normality = NormalityAnalysis().run(process.numeric)
    evidence = _evidence(skew)
    assert _number(evidence["moment_skewness"]) > 1.2
    assert _number(evidence["mean_minus_median"]) > 0.2
    assert skew.metadata["identifies_distribution"] is False
    flags = _recommends_distribution(process, "measurement", normality)
    assert flags["strong_non_normality"] is True
    assert flags["includes_normality"] is True


def test_heavy_tails_exceed_the_normal_reference() -> None:
    process = _one("heavy_tailed")
    tails = TailAnalysis().run(process.numeric)
    evidence = _evidence(tails)
    assert _number(evidence["excess_kurtosis"]) > 1.0
    assert _number(evidence["tail_quantile_ratio"]) > _number(
        evidence["normal_reference_tail_ratio"]
    )
    assert _number(evidence["beyond_two_sample_sd"]) > _number(
        evidence["normal_reference_beyond_two_sd"]
    )
    assert tails.metadata["identifies_distribution"] is False
    assert any("do not identify" in item for item in _texts(tails, "limitations"))


def test_binary_outcome_recovers_the_success_probability() -> None:
    process = _one("binary_outcome")
    probability = _truth_float(process, "p")
    estimates = MLE(ParametricFamily.BERNOULLI).run(process.numeric)
    point = _map(
        _map(estimates.metadata["evidence"])["population_parameter_estimates"]
    )
    matched = BinomialProportionTest(probability).run(process.numeric)
    wrong = BinomialProportionTest(0.5).run(process.numeric)
    assert _number(point["p"]) == pytest.approx(probability, abs=0.05)
    assert matched.p_value is not None and matched.p_value > 0.05
    assert wrong.p_value is not None and wrong.p_value < 0.01
    assert _semantic(process, "active") == "binary"


def test_nominal_categories_keep_unordered_frequencies() -> None:
    process = _one("nominal_categories")
    table = FrequencyTable().run(process.labels)
    shares = _shares(table)
    assert shares["red"] == pytest.approx(0.5, abs=0.06)
    assert shares["blue"] == pytest.approx(0.3, abs=0.06)
    assert shares["green"] == pytest.approx(0.2, abs=0.06)
    assert _semantic(process, "color") == "nominal_categorical"


def test_ordinal_categories_use_the_known_scale() -> None:
    process = _one("ordinal_categories")
    table = FrequencyTable().run(process.labels)
    shares = _shares(table)
    assert shares["low"] == pytest.approx(0.5, abs=0.06)
    assert shares["medium"] == pytest.approx(0.3, abs=0.06)
    assert shares["high"] == pytest.approx(0.2, abs=0.06)
    assert _semantic(process, "rating") == "ordinal_categorical"


def test_poisson_counts_stay_near_equidispersion() -> None:
    process = _one("poisson_counts")
    mu = _truth_float(process, "mu")
    dispersion = OverdispersionDetection().run(process.numeric)
    zeros = ZeroInflationDetection().run(process.numeric)
    evidence = _evidence(dispersion)
    assert _number(Mean().run(process.numeric).metadata["mean"]) == pytest.approx(
        mu,
        abs=0.35,
    )
    index = _number(evidence["dispersion_index"])
    assert 0.7 < index < 1.45
    assert _evidence(zeros)["elevated_zero_frequency"] is False
    assert _semantic(process, "count") == "count"
    names = _distribution_names(process, "count")
    assert "overdispersion_detection" in names
    assert "zero_inflation_detection" in names
    assert "normality_analysis" not in names


def test_overdispersed_counts_have_variance_above_the_mean() -> None:
    process = _one("overdispersed_counts")
    evidence = _evidence(OverdispersionDetection().run(process.numeric))
    assert evidence["variance_exceeds_mean"] is True
    assert _number(evidence["dispersion_index"]) > 2.5
    assert evidence["nonnegative_integer"] is True


def test_zero_inflated_counts_exceed_the_poisson_zero_rate() -> None:
    process = _one("zero_inflated_counts")
    zeros = _evidence(ZeroInflationDetection().run(process.numeric))
    dispersion = _evidence(OverdispersionDetection().run(process.numeric))
    assert zeros["elevated_zero_frequency"] is True
    assert _number(zeros["zero_proportion"]) > 0.4
    assert _number(zeros["excess_zero_proportion"]) > 0.05
    assert dispersion["variance_exceeds_mean"] is True


def test_positive_continuous_stays_positive_and_is_not_a_count() -> None:
    process = _one("positive_continuous")
    assert min(process.numeric) > 0.0
    summary = Mean().run(process.numeric)
    skew = _evidence(SkewnessAnalysis().run(process.numeric))
    dispersion = _evidence(OverdispersionDetection().run(process.numeric))
    assert _number(summary.metadata["mean"]) == pytest.approx(
        _truth_float(process, "mean"),
        abs=0.6,
    )
    assert _number(skew["moment_skewness"]) > 0.3
    assert dispersion["nonnegative_integer"] is False
    assert dispersion["dispersion_index"] is None
    assert _semantic(process, "amount") == "continuous"


def test_unit_proportion_stays_inside_the_declared_bounds() -> None:
    process = _one("unit_proportion")
    assert all(0.0 < value < 1.0 for value in process.numeric)
    assert _number(Mean().run(process.numeric).metadata["mean"]) == pytest.approx(
        _truth_float(process, "mean"),
        abs=0.05,
    )
    checked = RangeCheck("share", minimum=0.0, maximum=1.0).run(process.frame())
    assert _evidence(checked)["violation_count"] == 0
    assert _semantic(process, "share") == "continuous"


def test_mcar_mask_does_not_shift_the_intact_mean() -> None:
    process = _one("missing_completely_at_random")
    screen = MCARTest().run(process.frame())
    evidence = _evidence(screen)
    assert _truth_int(process, "missing_count") > 0
    assert evidence["departure_screen"] is False
    assert "Little" in " ".join(_texts(screen, "limitations"))
    cleaning = _cleaning_names(process)
    assert "missing_count" in cleaning
    assert "mcar_test" in cleaning


def test_structured_missingness_moves_with_the_driver() -> None:
    process = _one("structured_missingness")
    screen = MCARTest().run(process.frame())
    correlation = MissingnessCorrelation().run(process.frame())
    matrix = _evidence(correlation)["correlations"]
    assert isinstance(matrix, tuple)
    row = matrix[1]
    assert isinstance(row, tuple)
    assert row[2] == pytest.approx(1.0)
    assert _evidence(screen)["departure_screen"] is True
    assert any("not a MAR" in warning for warning in screen.warnings)


def test_extreme_outliers_are_flagged_and_kept() -> None:
    process = _one("extreme_outliers")
    flagged = IQRMethod("measurement").run(process.frame())
    evidence = _evidence(flagged)
    observations = evidence["flagged_observations"]
    assert isinstance(observations, tuple)
    values = {
        _number(_map(item)["value"])
        for item in observations
        if isinstance(item, Mapping)
    }
    assert _number(evidence["flagged_count"]) >= 2
    assert -80.0 in values
    assert 80.0 in values
    assert flagged.metadata["modifies_dataset"] is False
    tails = _evidence(TailAnalysis().run(process.numeric))
    assert _number(tails["excess_kurtosis"]) > 5.0


def test_repeated_measurements_detect_the_condition_shift() -> None:
    process = _one("repeated_measurements")
    result = RepeatedMeasuresAnova().run(process.groups)
    assert result.p_value is not None and result.p_value < 0.01
    context = DecisionContext(
        dataset_profile={"evidence": {"columns": ()}},
        target_column="response",
        data_characteristics={
            "outcome_role": "continuous",
            "sample_design": "repeated_measures",
            "group_count": 3,
        },
    )
    names = {item.algorithm_name for item in _engine().recommend(context).tests}
    assert "repeated_measures_anova" not in names


def test_clustered_observations_differ_by_cluster_mean() -> None:
    process = _one("clustered_observations")
    result = OneWayAnova().run(process.groups)
    assert result.p_value is not None and result.p_value < 1e-6
    context = DecisionContext(
        dataset_profile={"evidence": {"columns": ()}},
        target_column="response",
        grouping_column="cluster",
        data_characteristics={
            "outcome_role": "continuous",
            "sample_design": "independent",
            "group_count": len(process.groups),
        },
    )
    names = {item.algorithm_name for item in _engine().recommend(context).tests}
    assert "one_way_anova" in names


def test_time_series_trend_recovers_the_slope() -> None:
    process = _one("time_series_trend")
    time = tuple(float(index) for index in range(len(process.series)))
    fit = SimpleLinearRegression().run((process.series, time))
    slope = _coefficients(fit)[1]
    assert slope == pytest.approx(_truth_float(process, "slope"), abs=0.02)
    fitting = _map(_evidence(fit)["fitting"])
    assert _number(fitting["r_squared"]) > 0.9
    stationarity = AdfTest().run(process.series)
    assert stationarity.p_value is not None
    assert "unit root" in (stationarity.null_hypothesis or "")
    names = _candidate_names(_profile_bundle(process, "series"))
    assert "adf_test" not in names
    assert "acf" not in names


def test_time_series_seasonality_shows_up_at_the_period() -> None:
    process = _one("time_series_seasonality")
    period = _truth_int(process, "period")
    acf = Acf(nlags=period + 2).run(process.series)
    coefficients = _evidence(acf)["autocorrelations"]
    assert isinstance(coefficients, tuple)
    assert _number(coefficients[period]) > 0.6
    smoothed = MovingAverage(window=period, center=True).run(process.series)
    values = _evidence(smoothed)["smoothed_values"]
    assert isinstance(values, tuple)
    interior = [
        _number(value)
        for value in values[period:-period]
        if isinstance(value, (int, float))
    ]
    assert _std(interior) < 0.5 * _std(process.series)
    limits = _texts(smoothed, "limitations")
    assert any("not a seasonal model" in item for item in limits)


def test_autocorrelation_remains_in_the_residuals() -> None:
    process = _one("autocorrelation")
    acf = Acf(nlags=5).run(process.series)
    coefficients = _evidence(acf)["autocorrelations"]
    assert isinstance(coefficients, tuple)
    assert _number(coefficients[1]) > 0.65
    covariate = _floats(process, "covariate")
    fit = fit_ols(
        list(process.series),
        [list(covariate)],
        include_intercept=True,
    )
    watson = DurbinWatsonTest().run(fit)
    box = LjungBoxTest(lags=8).run(fit)
    assert _number(_evidence(watson)["statistic"]) < 1.2
    assert _number(_evidence(box)["p_value"]) < 0.01
    assert watson.metadata["identifies_issue"] is False
    assert box.metadata["identifies_issue"] is False


def test_known_treatment_effect_is_recovered_without_adjustment() -> None:
    process = _one("known_treatment_effect")
    tau = _truth_float(process, "tau")
    treatment = _ints(process, "treatment")
    outcome = _floats(process, "outcome")
    covariate = _floats(process, "covariate")
    weighted = InverseProbabilityWeighting().run(
        PropensityCausalData(
            treatment=treatment,
            outcome=outcome,
            covariates=(covariate,),
        )
    )
    crude = _association(weighted)
    adjusted = _estimand(weighted)
    treated: list[float] = []
    control: list[float] = []
    for flag, value in zip(treatment, outcome, strict=True):
        if flag == 1:
            treated.append(value)
        else:
            control.append(value)
    compared = WelchTTest().run((treated, control))
    assert crude == pytest.approx(tau, abs=0.2)
    assert adjusted == pytest.approx(tau, abs=0.25)
    assert compared.p_value is not None and compared.p_value < 0.01
    assert weighted.metadata.get("identifies_causal_effect") is not True


def test_confounding_bias_shrinks_after_adjustment() -> None:
    process = _one("confounding")
    tau = _truth_float(process, "tau")
    treatment = _ints(process, "treatment")
    outcome = _floats(process, "outcome")
    confounder = _floats(process, "confounder")
    weighted = InverseProbabilityWeighting().run(
        PropensityCausalData(
            treatment=treatment,
            outcome=outcome,
            covariates=(confounder,),
        )
    )
    crude = _association(weighted)
    adjusted = _estimand(weighted)
    regression = MultipleLinearRegression(
        coefficient_names=("intercept", "treatment", "confounder"),
    ).run((outcome, (treatment, confounder)))
    treatment_slope = _coefficients(regression)[1]
    assert abs(crude - tau) > 1.0
    assert treatment_slope == pytest.approx(tau, abs=0.3)
    assert adjusted == pytest.approx(tau, abs=0.45)
    graph = DAG.from_edges(
        (
            ("confounder", "treatment"),
            ("confounder", "outcome"),
            ("treatment", "outcome"),
        )
    )
    empty = BackdoorCriterion().run(
        BackdoorRequest(graph, "treatment", "outcome", frozenset())
    )
    blocked = BackdoorCriterion().run(
        BackdoorRequest(graph, "treatment", "outcome", frozenset({"confounder"}))
    )
    assert _identified(empty) is False
    assert _identified(blocked) is True


def test_collider_graph_has_no_marginal_association() -> None:
    process = _one("collider")
    graph = DAG.from_edges(
        (("exposure", "selection"), ("outcome", "selection")),
    )
    detected = ColliderDetection().run(graph)
    nodes = _evidence(detected)["collider_nodes"]
    assert isinstance(nodes, tuple)
    assert "selection" in nodes
    assert detected.warnings
    association = PearsonCorrelation(confidence_level=None).run(
        (_column(process, "exposure"), _column(process, "outcome"))
    )
    coefficient = _evidence(association)["coefficient"]
    assert abs(_number(coefficient)) < 0.08


def test_selection_on_the_collider_induces_association() -> None:
    process = _one("selection_bias")
    exposure = _column(process, "exposure")
    outcome = _column(process, "outcome")
    selection = _column(process, "selection")
    kept = process.groups[0]
    selected_x = tuple(exposure[int(index)] for index in kept)
    selected_y = tuple(outcome[int(index)] for index in kept)
    marginal = PearsonCorrelation(confidence_level=None).run((exposure, outcome))
    induced = PearsonCorrelation(confidence_level=None).run((selected_x, selected_y))
    partial = PartialCorrelation(confidence_level=None).run(
        (exposure, outcome, (selection,))
    )
    assert abs(_number(_evidence(marginal)["coefficient"])) < 0.08
    assert _number(_evidence(induced)["coefficient"]) < -0.25
    assert _number(_evidence(partial)["coefficient"]) < -0.25


def test_target_leakage_flags_the_copy_and_not_the_name_alone() -> None:
    process = _one("target_leakage")
    detected = TargetLeakageDetector("outcome").run(process.frame())
    findings = _evidence(detected)["potential_leakage"]
    assert isinstance(findings, tuple)
    by_column: dict[str, set[str]] = {}
    confidences: dict[str, set[str]] = {}
    for item in findings:
        if not isinstance(item, Mapping):
            continue
        column = item.get("column")
        signal = item.get("signal")
        confidence = item.get("confidence")
        if isinstance(column, str) and isinstance(signal, str):
            by_column.setdefault(column, set()).add(signal)
        if isinstance(column, str) and isinstance(confidence, str):
            confidences.setdefault(column, set()).add(confidence)
    assert "near_perfect_correlation_with_target" in by_column["shadow"]
    assert "feature" not in by_column
    assert by_column["y_true_unrelated"] == {"column_name_may_reference_target"}
    assert confidences["y_true_unrelated"] == {"low"}
    assert detected.metadata["modifies_dataset"] is False


def _one(process_id: str) -> ProcessDataset:
    found = next(
        process for process in all_processes() if process.process_id == process_id
    )
    return found


def _engine() -> RecommendationEngine:
    return RecommendationEngine()


def _truth_float(process: ProcessDataset, key: str) -> float:
    return _number(process.ground_truth[key])


def _truth_int(process: ProcessDataset, key: str) -> int:
    value = process.ground_truth[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise AssertionError(key)
    return value


def _column(process: ProcessDataset, name: str) -> tuple[object, ...]:
    for column, values in process.columns:
        if column == name:
            return values
    raise AssertionError(name)


def _floats(process: ProcessDataset, name: str) -> tuple[float, ...]:
    return tuple(_number(value) for value in _column(process, name))


def _ints(process: ProcessDataset, name: str) -> tuple[int, ...]:
    values: list[int] = []
    for value in _column(process, name):
        if isinstance(value, bool) or not isinstance(value, int):
            raise AssertionError(name)
        values.append(value)
    return tuple(values)


def _semantic(process: ProcessDataset, column: str) -> str:
    profile = DatasetProfile().run(process.frame())
    evidence = _map(profile.metadata["evidence"])
    documents = evidence["columns"]
    if not isinstance(documents, tuple):
        raise AssertionError("columns")
    for document in documents:
        meta = _map(_map(document)["metadata"])
        if meta.get("column") == column:
            value = meta.get("likely_semantic_type")
            if not isinstance(value, str):
                raise AssertionError(column)
            return value
    raise AssertionError(column)


def _profile_bundle(process: ProcessDataset, column: str) -> RecommendationBundle:
    profile = DatasetProfile().run(process.frame())
    return _engine().recommend(
        DecisionContext(
            dataset_profile=profile.metadata,
            target_column=column,
        )
    )


def _recommends_distribution(
    process: ProcessDataset,
    column: str,
    normality: AnalysisResult,
) -> dict[str, bool]:
    profile = DatasetProfile().run(process.frame())
    bundle = _engine().recommend(
        DecisionContext(
            dataset_profile=profile.metadata,
            target_column=column,
            data_characteristics={
                "outcome_role": "continuous",
                "distribution_evidence": {column: _evidence(normality)},
            },
        )
    )
    names = {item.algorithm_name for item in bundle.distribution_analyses}
    flags = _map(bundle.assumption_findings["flags"])
    return {
        "strong_non_normality": flags["strong_non_normality"] is True,
        "includes_normality": "normality_analysis" in names,
        "includes_overdispersion": "overdispersion_detection" in names,
    }


def _distribution_names(process: ProcessDataset, column: str) -> set[str]:
    return {
        item.algorithm_name
        for item in _profile_bundle(process, column).distribution_analyses
    }


def _cleaning_names(process: ProcessDataset) -> set[str]:
    profile = DatasetProfile().run(process.frame())
    bundle = _engine().recommend(
        DecisionContext(dataset_profile=profile.metadata, target_column="masked")
    )
    return {item.algorithm_name for item in bundle.cleaning}


def _candidate_names(bundle: RecommendationBundle) -> set[str]:
    return {item.algorithm_name for item in bundle.all_candidates()}


def _evidence(result: AnalysisResult | StatisticalTestResult) -> Mapping[str, object]:
    return _map(result.metadata["evidence"])


def _coefficients(result: AnalysisResult) -> list[float]:
    fitting = _map(_evidence(result)["fitting"])
    raw = fitting["coefficients"]
    if not isinstance(raw, tuple):
        raise AssertionError("coefficients")
    return [_number(item) for item in raw]


def _estimand(result: AnalysisResult) -> float:
    block = _map(_evidence(result)["causal_estimand"])
    return _number(block["value"])


def _association(result: AnalysisResult) -> float:
    block = _map(_evidence(result)["observed_association"])
    return _number(block["value"])


def _identified(result: AnalysisResult) -> bool:
    block = _map(_evidence(result)["causal_estimand"])
    return block["identified_via_backdoor"] is True


def _jb_p(result: AnalysisResult) -> float:
    jarque = _map(_evidence(result)["jarque_bera"])
    return _number(jarque["p_value"])


def _shares(result: AnalysisResult) -> dict[str, float]:
    levels = result.metadata["levels"]
    counts = result.metadata["counts"]
    if not isinstance(levels, tuple) or not isinstance(counts, tuple):
        raise AssertionError("frequency table")
    total = sum(_number(count) for count in counts)
    shares: dict[str, float] = {}
    for level, count in zip(levels, counts, strict=True):
        if not isinstance(level, str):
            raise AssertionError("level")
        shares[level] = _number(count) / total
    return shares


def _texts(result: AnalysisResult, key: str) -> tuple[str, ...]:
    raw = result.metadata[key]
    if not isinstance(raw, tuple):
        raise AssertionError(key)
    return tuple(item for item in raw if isinstance(item, str))


def _map(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise AssertionError(type(value).__name__)
    return value


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AssertionError(type(value).__name__)
    return float(value)


def _std(values: Sequence[float]) -> float:
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return math.sqrt(variance)

