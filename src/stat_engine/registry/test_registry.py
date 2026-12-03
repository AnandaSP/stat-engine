"""Registry of hypothesis tests and related inferential tests."""

from __future__ import annotations

from stat_engine.registry._builders import statistical_test
from stat_engine.registry._metadata import (
    GroupCountRequirement,
    SampleDesign,
    SemanticDataType,
)
from stat_engine.registry._registry import NamedRegistry

_NUMERIC = (SemanticDataType.NUMERIC,)
_BINARY = (SemanticDataType.BINARY,)
_CATEGORICAL = (SemanticDataType.CATEGORICAL,)
_CONTINGENCY = (SemanticDataType.CATEGORICAL, SemanticDataType.COUNT)

_IID = ("Independent observations.",)
_NORMALITY = ("Approximate normality or large-sample justification.",)

_STANDARD_OUTPUTS = (
    "statistic",
    "p_value",
    "null_hypothesis",
    "alternative_hypothesis",
)


def _registry() -> NamedRegistry:
    registry = NamedRegistry()
    tests = (
        statistical_test(
            name="binomial_proportion_test",
            import_path=(
                "stat_engine.hypothesis_testing.one_sample.binomial_proportion_test"
                ".BinomialProportionTest"
            ),
            supported_data_types=_BINARY,
            required_inputs=("binary_sample", "null_proportion"),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.ONE_SAMPLE,
            sample_design=SampleDesign.INDEPENDENT,
            assumptions=("Bernoulli trials.", "Known null proportion."),
            parametric=True,
            estimates_effect=True,
            supports_confidence_interval=False,
            description="Exact test of H0: p = p0 on {0, 1} data.",
        ),
        statistical_test(
            name="welch_t_test",
            import_path=(
                "stat_engine.hypothesis_testing.two_sample.welch_t_test.WelchTTest"
            ),
            supported_data_types=_NUMERIC,
            required_inputs=("group_a", "group_b"),
            outputs=_STANDARD_OUTPUTS + ("confidence_interval", "effect_size"),
            number_of_groups=GroupCountRequirement.TWO_INDEPENDENT,
            sample_design=SampleDesign.INDEPENDENT,
            assumptions=_IID + _NORMALITY,
            robustness_properties=("Robust to unequal variances (Welch).",),
            parametric=True,
            estimates_effect=True,
            supports_confidence_interval=True,
            description="Two-sample mean comparison with unequal variance.",
        ),
        statistical_test(
            name="mann_whitney_u",
            import_path=(
                "stat_engine.hypothesis_testing.nonparametric.mann_whitney_u"
                ".MannWhitneyUTest"
            ),
            supported_data_types=_NUMERIC,
            required_inputs=("group_a", "group_b"),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.TWO_INDEPENDENT,
            sample_design=SampleDesign.INDEPENDENT,
            assumptions=_IID,
            robustness_properties=("Distribution-free.",),
            parametric=False,
            estimates_effect=True,
            description="Rank-based two-sample location test.",
        ),
        statistical_test(
            name="wilcoxon_signed_rank",
            import_path=(
                "stat_engine.hypothesis_testing.nonparametric.wilcoxon_signed_rank"
                ".WilcoxonSignedRankTest"
            ),
            supported_data_types=_NUMERIC,
            required_inputs=("paired_differences",),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.TWO_PAIRED,
            sample_design=SampleDesign.PAIRED,
            assumptions=_IID,
            parametric=False,
            estimates_effect=True,
            description="Signed-rank test for paired differences.",
        ),
        statistical_test(
            name="sign_test",
            import_path=(
                "stat_engine.hypothesis_testing.nonparametric.sign_test.SignTest"
            ),
            supported_data_types=_NUMERIC,
            required_inputs=("paired_differences",),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.TWO_PAIRED,
            sample_design=SampleDesign.PAIRED,
            assumptions=_IID,
            parametric=False,
            estimates_effect=False,
            description="Sign test for paired differences.",
        ),
        statistical_test(
            name="one_way_anova",
            import_path=(
                "stat_engine.hypothesis_testing.multi_group.one_way_anova.OneWayAnova"
            ),
            supported_data_types=_NUMERIC,
            required_inputs=("groups",),
            outputs=_STANDARD_OUTPUTS + ("effect_size",),
            number_of_groups=GroupCountRequirement.K_INDEPENDENT,
            sample_design=SampleDesign.INDEPENDENT,
            assumptions=_IID + _NORMALITY + ("Homogeneous group variances.",),
            parametric=True,
            estimates_effect=True,
            description="One-way ANOVA for k independent groups.",
        ),
        statistical_test(
            name="welch_anova",
            import_path=(
                "stat_engine.hypothesis_testing.multi_group.welch_anova.WelchAnova"
            ),
            supported_data_types=_NUMERIC,
            required_inputs=("groups",),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.K_INDEPENDENT,
            sample_design=SampleDesign.INDEPENDENT,
            assumptions=_IID + _NORMALITY,
            robustness_properties=("Heterogeneous variances across groups.",),
            parametric=True,
            estimates_effect=True,
            description="Welch one-way ANOVA for unequal variances.",
        ),
        statistical_test(
            name="kruskal_wallis",
            import_path=(
                "stat_engine.hypothesis_testing.nonparametric.kruskal_wallis"
                ".KruskalWallisTest"
            ),
            supported_data_types=_NUMERIC,
            required_inputs=("groups",),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.K_INDEPENDENT,
            sample_design=SampleDesign.INDEPENDENT,
            assumptions=_IID,
            parametric=False,
            estimates_effect=False,
            description="Nonparametric one-way ANOVA.",
        ),
        statistical_test(
            name="friedman_test",
            import_path=(
                "stat_engine.hypothesis_testing.nonparametric.friedman_test"
                ".FriedmanTest"
            ),
            supported_data_types=_NUMERIC,
            required_inputs=("blocks", "treatments"),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.K_RELATED,
            sample_design=SampleDesign.REPEATED_MEASURES,
            assumptions=_IID,
            parametric=False,
            estimates_effect=False,
            description="Nonparametric repeated-measures test.",
        ),
        statistical_test(
            name="repeated_measures_anova",
            import_path=(
                "stat_engine.hypothesis_testing.multi_group.repeated_measures_anova"
                ".RepeatedMeasuresAnova"
            ),
            supported_data_types=_NUMERIC,
            required_inputs=("subject", "condition", "outcome"),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.K_RELATED,
            sample_design=SampleDesign.REPEATED_MEASURES,
            assumptions=_IID + _NORMALITY + ("Sphericity (documented limitation).",),
            parametric=True,
            estimates_effect=True,
            description="Repeated-measures ANOVA.",
        ),
        statistical_test(
            name="two_way_anova",
            import_path=(
                "stat_engine.hypothesis_testing.multi_group.two_way_anova.TwoWayAnova"
            ),
            supported_data_types=_NUMERIC,
            required_inputs=("factor_a", "factor_b", "outcome"),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.K_INDEPENDENT,
            sample_design=SampleDesign.INDEPENDENT,
            assumptions=_IID + _NORMALITY,
            parametric=True,
            estimates_effect=True,
            description="Balanced two-way ANOVA.",
        ),
        statistical_test(
            name="post_hoc_tests",
            import_path=(
                "stat_engine.hypothesis_testing.multi_group.post_hoc_tests"
                ".PostHocTests"
            ),
            supported_data_types=_NUMERIC,
            required_inputs=("groups",),
            outputs=("comparisons", "p_values", "confidence_intervals"),
            number_of_groups=GroupCountRequirement.K_INDEPENDENT,
            sample_design=SampleDesign.INDEPENDENT,
            assumptions=("Valid preceding omnibus test recommended.",),
            parametric=True,
            estimates_effect=True,
            supports_confidence_interval=True,
            supports_p_value=True,
            description="Tukey-Kramer style pairwise comparisons.",
        ),
        statistical_test(
            name="chi_square_independence",
            import_path=(
                "stat_engine.hypothesis_testing.categorical.chi_square_independence"
                ".ChiSquareIndependenceTest"
            ),
            supported_data_types=_CONTINGENCY,
            required_inputs=("contingency_table",),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.CONTINGENCY,
            sample_design=SampleDesign.INDEPENDENT,
            assumptions=_IID + ("Expected counts adequately large.",),
            parametric=True,
            estimates_effect=False,
            description="Chi-square test of independence.",
        ),
        statistical_test(
            name="chi_square_goodness_of_fit",
            import_path=(
                "stat_engine.hypothesis_testing.categorical"
                ".chi_square_goodness_of_fit.ChiSquareGoodnessOfFitTest"
            ),
            supported_data_types=_CATEGORICAL,
            required_inputs=("observed_counts", "expected_proportions"),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.ONE_SAMPLE,
            sample_design=SampleDesign.INDEPENDENT,
            assumptions=_IID,
            parametric=True,
            estimates_effect=False,
            description="Goodness-of-fit chi-square test.",
        ),
        statistical_test(
            name="fisher_exact_test",
            import_path=(
                "stat_engine.hypothesis_testing.categorical.fisher_exact_test"
                ".FisherExactTest"
            ),
            supported_data_types=_CONTINGENCY,
            required_inputs=("two_by_two_table",),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.CONTINGENCY,
            sample_design=SampleDesign.INDEPENDENT,
            assumptions=_IID,
            parametric=False,
            estimates_effect=True,
            description="Exact test for 2x2 tables.",
        ),
        statistical_test(
            name="mcnemar_test",
            import_path=(
                "stat_engine.hypothesis_testing.categorical.mcnemar_test.McNemarTest"
            ),
            supported_data_types=_BINARY,
            required_inputs=("paired_binary_table",),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.TWO_PAIRED,
            sample_design=SampleDesign.PAIRED,
            assumptions=_IID,
            parametric=True,
            estimates_effect=False,
            description="McNemar test for paired binary outcomes.",
        ),
        statistical_test(
            name="cochran_q_test",
            import_path=(
                "stat_engine.hypothesis_testing.categorical.cochran_q_test"
                ".CochranQTest"
            ),
            supported_data_types=_BINARY,
            required_inputs=("binary_blocks",),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.K_RELATED,
            sample_design=SampleDesign.REPEATED_MEASURES,
            assumptions=_IID,
            parametric=True,
            estimates_effect=False,
            description="Cochran Q for related binary responses.",
        ),
        statistical_test(
            name="pearson_correlation_test",
            import_path=(
                "stat_engine.hypothesis_testing.correlation.pearson_correlation_test"
                ".PearsonCorrelationTest"
            ),
            supported_data_types=_NUMERIC,
            required_inputs=("x", "y"),
            outputs=_STANDARD_OUTPUTS + ("confidence_interval",),
            number_of_groups=GroupCountRequirement.NOT_APPLICABLE,
            sample_design=SampleDesign.INDEPENDENT,
            assumptions=_IID + _NORMALITY,
            parametric=True,
            estimates_effect=True,
            supports_confidence_interval=True,
            description="Test of Pearson correlation coefficient.",
        ),
        statistical_test(
            name="spearman_correlation_test",
            import_path=(
                "stat_engine.hypothesis_testing.correlation"
                ".spearman_correlation_test.SpearmanCorrelationTest"
            ),
            supported_data_types=_NUMERIC,
            required_inputs=("x", "y"),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.NOT_APPLICABLE,
            sample_design=SampleDesign.INDEPENDENT,
            assumptions=_IID,
            parametric=False,
            estimates_effect=True,
            description="Test of Spearman rank correlation.",
        ),
        statistical_test(
            name="kendall_tau_test",
            import_path=(
                "stat_engine.hypothesis_testing.correlation.kendall_tau_test"
                ".KendallTauTest"
            ),
            supported_data_types=_NUMERIC,
            required_inputs=("x", "y"),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.NOT_APPLICABLE,
            sample_design=SampleDesign.INDEPENDENT,
            assumptions=_IID,
            parametric=False,
            estimates_effect=True,
            description="Test of Kendall tau-b.",
        ),
        statistical_test(
            name="partial_correlation_test",
            import_path=(
                "stat_engine.hypothesis_testing.correlation.partial_correlation_test"
                ".PartialCorrelationTest"
            ),
            supported_data_types=_NUMERIC,
            required_inputs=("x", "y", "controls"),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.NOT_APPLICABLE,
            sample_design=SampleDesign.INDEPENDENT,
            assumptions=_IID + _NORMALITY,
            parametric=True,
            estimates_effect=True,
            description="Partial correlation significance test.",
        ),
        statistical_test(
            name="distance_correlation_test",
            import_path=(
                "stat_engine.hypothesis_testing.correlation.distance_correlation_test"
                ".DistanceCorrelationTest"
            ),
            supported_data_types=_NUMERIC,
            required_inputs=("x", "y"),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.NOT_APPLICABLE,
            sample_design=SampleDesign.INDEPENDENT,
            assumptions=_IID,
            robustness_properties=("Nonparametric permutation inference.",),
            parametric=False,
            estimates_effect=True,
            description="Permutation test for distance correlation.",
        ),
        statistical_test(
            name="mutual_information_test",
            import_path=(
                "stat_engine.hypothesis_testing.correlation.mutual_information_test"
                ".MutualInformationTest"
            ),
            supported_data_types=_NUMERIC,
            required_inputs=("x", "y"),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.NOT_APPLICABLE,
            sample_design=SampleDesign.INDEPENDENT,
            assumptions=_IID,
            parametric=False,
            estimates_effect=False,
            description="Chi-square on bins for discretized MI.",
        ),
        statistical_test(
            name="adf_test",
            import_path="stat_engine.time_series.stationarity.adf_test.AdfTest",
            supported_data_types=(SemanticDataType.SEQUENCE, SemanticDataType.NUMERIC),
            required_inputs=("time_series",),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.ONE_SAMPLE,
            sample_design=SampleDesign.NOT_APPLICABLE,
            assumptions=("Weak stationarity under null.",),
            parametric=True,
            estimates_effect=False,
            description="Augmented Dickey-Fuller unit root test.",
            tags=("time_series",),
        ),
        statistical_test(
            name="kpss_test",
            import_path="stat_engine.time_series.stationarity.kpss_test.KpssTest",
            supported_data_types=(SemanticDataType.SEQUENCE, SemanticDataType.NUMERIC),
            required_inputs=("time_series",),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.ONE_SAMPLE,
            sample_design=SampleDesign.NOT_APPLICABLE,
            assumptions=("Stationarity under alternative.",),
            parametric=True,
            estimates_effect=False,
            description="KPSS stationarity test.",
            tags=("time_series",),
        ),
        statistical_test(
            name="breusch_pagan_test",
            import_path=(
                "stat_engine.diagnostics.breusch_pagan_test.BreuschPaganTest"
            ),
            supported_data_types=_NUMERIC,
            required_inputs=("ols_fit",),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.NOT_APPLICABLE,
            sample_design=SampleDesign.NOT_APPLICABLE,
            assumptions=("Auxiliary regression on squared residuals.",),
            parametric=True,
            estimates_effect=False,
            description="Breusch-Pagan heteroskedasticity test.",
            tags=("regression_diagnostics",),
        ),
        statistical_test(
            name="white_test",
            import_path="stat_engine.diagnostics.white_test.WhiteTest",
            supported_data_types=_NUMERIC,
            required_inputs=("ols_fit",),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.NOT_APPLICABLE,
            sample_design=SampleDesign.NOT_APPLICABLE,
            assumptions=("Flexible variance function.",),
            parametric=True,
            estimates_effect=False,
            description="White heteroskedasticity test.",
            tags=("regression_diagnostics",),
        ),
        statistical_test(
            name="durbin_watson_test",
            import_path=(
                "stat_engine.diagnostics.durbin_watson_test.DurbinWatsonTest"
            ),
            supported_data_types=_NUMERIC,
            required_inputs=("ols_fit",),
            outputs=("statistic", "p_value"),
            number_of_groups=GroupCountRequirement.NOT_APPLICABLE,
            sample_design=SampleDesign.NOT_APPLICABLE,
            assumptions=("Ordered regression residuals.",),
            parametric=True,
            estimates_effect=False,
            supports_p_value=True,
            description="Durbin-Watson autocorrelation test.",
            tags=("regression_diagnostics",),
        ),
        statistical_test(
            name="ljung_box_test",
            import_path="stat_engine.diagnostics.ljung_box_test.LjungBoxTest",
            supported_data_types=_NUMERIC,
            required_inputs=("ols_fit",),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.NOT_APPLICABLE,
            sample_design=SampleDesign.NOT_APPLICABLE,
            assumptions=("Residual series for portmanteau test.",),
            parametric=True,
            estimates_effect=False,
            description="Ljung-Box portmanteau test.",
            tags=("regression_diagnostics",),
        ),
        statistical_test(
            name="mcar_test",
            import_path="stat_engine.data_quality.missing_data.mcar_test.MCARTest",
            supported_data_types=(SemanticDataType.TABULAR, SemanticDataType.NUMERIC),
            required_inputs=("dataframe",),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.NOT_APPLICABLE,
            sample_design=SampleDesign.OBSERVATIONAL,
            assumptions=("Welch screening only; not definitive MCAR proof.",),
            parametric=True,
            estimates_effect=False,
            description="Screening test for MCAR (not Little's test).",
            tags=("missing_data",),
        ),
        statistical_test(
            name="parallel_trends_test",
            import_path=(
                "stat_engine.causal.difference_in_differences.parallel_trends"
                ".ParallelTrendsTest"
            ),
            supported_data_types=(SemanticDataType.PANEL, SemanticDataType.NUMERIC),
            required_inputs=("did_panel",),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.TWO_INDEPENDENT,
            sample_design=SampleDesign.OBSERVATIONAL,
            assumptions=("Pre-trend parallelism (diagnostic only).",),
            parametric=True,
            estimates_effect=False,
            description="DiD parallel trends diagnostic.",
            tags=("causal",),
        ),
        statistical_test(
            name="placebo_did_test",
            import_path=(
                "stat_engine.causal.difference_in_differences.placebo_test"
                ".PlaceboDidTest"
            ),
            supported_data_types=(SemanticDataType.PANEL, SemanticDataType.NUMERIC),
            required_inputs=("did_panel", "placebo_period"),
            outputs=_STANDARD_OUTPUTS,
            number_of_groups=GroupCountRequirement.TWO_INDEPENDENT,
            sample_design=SampleDesign.OBSERVATIONAL,
            assumptions=("Placebo treatment timing.",),
            parametric=True,
            estimates_effect=False,
            description="Placebo treatment period in DiD.",
            tags=("causal",),
        ),
        statistical_test(
            name="difference_in_differences",
            import_path=(
                "stat_engine.causal.difference_in_differences.did"
                ".DifferenceInDifferences"
            ),
            supported_data_types=(SemanticDataType.PANEL, SemanticDataType.NUMERIC),
            required_inputs=("did_panel",),
            outputs=_STANDARD_OUTPUTS + ("confidence_interval",),
            number_of_groups=GroupCountRequirement.TWO_INDEPENDENT,
            sample_design=SampleDesign.OBSERVATIONAL,
            assumptions=("Parallel trends.", "No concurrent shocks."),
            parametric=True,
            estimates_effect=True,
            supports_confidence_interval=True,
            description="Two-way DiD estimator.",
            tags=("causal",),
        ),
    )
    registry.register_many(tests)
    return registry


TEST_REGISTRY = _registry()