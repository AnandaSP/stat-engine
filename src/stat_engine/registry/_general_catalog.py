"""Catalog metadata for non-test Algorithm implementations."""

from __future__ import annotations

from stat_engine.registry._builders import algorithm
from stat_engine.registry._metadata import (
    AlgorithmCategory,
    ProblemType,
    SemanticDataType,
)

_NUMERIC = (SemanticDataType.NUMERIC,)
_SEQUENCE = (SemanticDataType.SEQUENCE, SemanticDataType.NUMERIC)
_TABULAR = (SemanticDataType.TABULAR,)


def general_algorithm_entries() -> tuple:
    desc = AlgorithmCategory.DESCRIPTIVE
    out_stats = ("statistic", "metadata")
    seq_in = ("numeric_sequence",)

    descriptive = (
        algorithm(
            name="mean",
            import_path="stat_engine.descriptive.mean.Mean",
            category=desc,
            problem_type=ProblemType.DESCRIPTION,
            supported_data_types=_SEQUENCE,
            required_inputs=seq_in,
            outputs=out_stats,
        ),
        algorithm(
            name="median",
            import_path="stat_engine.descriptive.median.Median",
            category=desc,
            problem_type=ProblemType.DESCRIPTION,
            supported_data_types=_SEQUENCE,
            required_inputs=seq_in,
            outputs=out_stats,
        ),
        algorithm(
            name="variance",
            import_path="stat_engine.descriptive.variance.Variance",
            category=desc,
            problem_type=ProblemType.DESCRIPTION,
            supported_data_types=_SEQUENCE,
            required_inputs=seq_in,
            outputs=out_stats,
        ),
        algorithm(
            name="standard_deviation",
            import_path=(
                "stat_engine.descriptive.standard_deviation.StandardDeviation"
            ),
            category=desc,
            problem_type=ProblemType.DESCRIPTION,
            supported_data_types=_SEQUENCE,
            required_inputs=seq_in,
            outputs=out_stats,
        ),
        algorithm(
            name="summary_statistics",
            import_path=(
                "stat_engine.descriptive.summary_statistics.SummaryStatistics"
            ),
            category=desc,
            problem_type=ProblemType.DESCRIPTION,
            supported_data_types=_SEQUENCE,
            required_inputs=seq_in,
            outputs=("summary", "metadata"),
        ),
    )

    correlation = (
        algorithm(
            name="pearson_correlation",
            import_path="stat_engine.correlation.pearson_correlation.PearsonCorrelation",
            category=AlgorithmCategory.CORRELATION,
            problem_type=ProblemType.DESCRIPTION,
            supported_data_types=_NUMERIC,
            required_inputs=("x", "y"),
            outputs=("correlation", "metadata"),
        ),
        algorithm(
            name="spearman_correlation",
            import_path="stat_engine.correlation.spearman_correlation.SpearmanCorrelation",
            category=AlgorithmCategory.CORRELATION,
            problem_type=ProblemType.DESCRIPTION,
            supported_data_types=_NUMERIC,
            required_inputs=("x", "y"),
            outputs=("correlation", "metadata"),
        ),
    )

    effect = (
        algorithm(
            name="cohens_d",
            import_path="stat_engine.effect_size.cohens_d.CohensD",
            category=AlgorithmCategory.EFFECT_SIZE,
            problem_type=ProblemType.DESCRIPTION,
            supported_data_types=_NUMERIC,
            required_inputs=("group_a", "group_b"),
            outputs=("effect_size", "metadata"),
        ),
    )

    estimation = (
        algorithm(
            name="mean_ci",
            import_path="stat_engine.estimation.confidence_intervals.mean_ci.MeanCI",
            category=AlgorithmCategory.ESTIMATION,
            problem_type=ProblemType.INFERENCE,
            supported_data_types=_SEQUENCE,
            required_inputs=seq_in,
            outputs=("confidence_interval", "metadata"),
        ),
        algorithm(
            name="bootstrap_ci",
            import_path=(
                "stat_engine.estimation.confidence_intervals.bootstrap_ci.BootstrapCI"
            ),
            category=AlgorithmCategory.ESTIMATION,
            problem_type=ProblemType.INFERENCE,
            supported_data_types=_SEQUENCE,
            required_inputs=seq_in,
            outputs=("confidence_interval", "metadata"),
        ),
    )

    regression = (
        algorithm(
            name="simple_linear_regression",
            import_path=(
                "stat_engine.regression.linear.simple_linear_regression"
                ".SimpleLinearRegression"
            ),
            category=AlgorithmCategory.REGRESSION,
            problem_type=ProblemType.INFERENCE,
            supported_data_types=_NUMERIC,
            required_inputs=("response", "predictor"),
            outputs=("fitting", "inference", "diagnostics"),
        ),
        algorithm(
            name="multiple_linear_regression",
            import_path=(
                "stat_engine.regression.linear.multiple_linear_regression"
                ".MultipleLinearRegression"
            ),
            category=AlgorithmCategory.REGRESSION,
            problem_type=ProblemType.INFERENCE,
            supported_data_types=_NUMERIC,
            required_inputs=("response", "predictors"),
            outputs=("fitting", "inference", "diagnostics"),
        ),
        algorithm(
            name="logistic_regression",
            import_path=(
                "stat_engine.regression.glm.logistic_regression.LogisticRegression"
            ),
            category=AlgorithmCategory.REGRESSION,
            problem_type=ProblemType.INFERENCE,
            supported_data_types=_NUMERIC + (SemanticDataType.BINARY,),
            required_inputs=("response", "predictors"),
            outputs=("fitting", "inference", "diagnostics"),
        ),
    )

    causal = (
        algorithm(
            name="propensity_score",
            import_path="stat_engine.causal.propensity.propensity_score.PropensityScore",
            category=AlgorithmCategory.CAUSAL,
            problem_type=ProblemType.CAUSAL_ESTIMATION,
            supported_data_types=_NUMERIC,
            required_inputs=("treatment", "outcome", "covariates"),
            outputs=("propensity_scores", "overlap_diagnostics"),
        ),
        algorithm(
            name="doubly_robust_estimator",
            import_path=(
                "stat_engine.causal.propensity.doubly_robust_estimator"
                ".DoublyRobustEstimator"
            ),
            category=AlgorithmCategory.CAUSAL,
            problem_type=ProblemType.CAUSAL_ESTIMATION,
            supported_data_types=_NUMERIC,
            required_inputs=("treatment", "outcome", "covariates"),
            outputs=("ate_estimate", "overlap_diagnostics"),
        ),
        algorithm(
            name="t_learner",
            import_path="stat_engine.causal_ml.t_learner.TLearner",
            category=AlgorithmCategory.CAUSAL_ML,
            problem_type=ProblemType.CAUSAL_ESTIMATION,
            supported_data_types=_NUMERIC,
            required_inputs=("treatment", "outcome", "covariates"),
            outputs=("ate", "cate", "overlap_diagnostics"),
        ),
    )

    profiling = (
        algorithm(
            name="dataset_profile",
            import_path="stat_engine.profiling.dataset_profile.DatasetProfile",
            category=AlgorithmCategory.PROFILING,
            problem_type=ProblemType.DESCRIPTION,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe",),
            outputs=("column_profiles", "warnings"),
        ),
    )

    distribution_analysis = (
        algorithm(
            name="normality_analysis",
            import_path=(
                "stat_engine.distribution_analysis.normality_analysis"
                ".NormalityAnalysis"
            ),
            category=AlgorithmCategory.DISTRIBUTION_ANALYSIS,
            problem_type=ProblemType.DESCRIPTION,
            supported_data_types=_SEQUENCE,
            required_inputs=seq_in,
            outputs=("evidence", "metadata"),
        ),
    )

    return (
        descriptive
        + correlation
        + effect
        + estimation
        + regression
        + causal
        + profiling
        + distribution_analysis
    )