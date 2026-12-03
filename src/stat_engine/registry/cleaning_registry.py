"""Registry of data-quality and missing-data algorithms."""

from __future__ import annotations

from stat_engine.registry._builders import cleaning
from stat_engine.registry._metadata import CleaningRole, SemanticDataType
from stat_engine.registry._registry import NamedRegistry

_TABULAR = (SemanticDataType.TABULAR,)


def _registry() -> NamedRegistry:
    registry = NamedRegistry()
    entries = (
        cleaning(
            name="missing_count",
            import_path="stat_engine.data_quality.missing_data.missing_count.MissingCount",
            role=CleaningRole.DIAGNOSIS,
            modifies_dataset=False,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe",),
            outputs=("missing_count", "by_column", "rows_with_gaps"),
        ),
        cleaning(
            name="missing_percentage",
            import_path=(
                "stat_engine.data_quality.missing_data.missing_percentage"
                ".MissingPercentage"
            ),
            role=CleaningRole.DIAGNOSIS,
            modifies_dataset=False,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe",),
            outputs=("overall_percentage", "column_percentages"),
        ),
        cleaning(
            name="missing_pattern",
            import_path=(
                "stat_engine.data_quality.missing_data.missing_pattern.MissingPattern"
            ),
            role=CleaningRole.DIAGNOSIS,
            modifies_dataset=False,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe",),
            outputs=("patterns", "row_counts"),
        ),
        cleaning(
            name="missingness_correlation",
            import_path=(
                "stat_engine.data_quality.missing_data.missingness_correlation"
                ".MissingnessCorrelation"
            ),
            role=CleaningRole.DIAGNOSIS,
            modifies_dataset=False,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe",),
            outputs=("correlation_matrix",),
        ),
        cleaning(
            name="mean_imputation",
            import_path=(
                "stat_engine.data_quality.missing_data.mean_imputation.MeanImputation"
            ),
            role=CleaningRole.TRANSFORMATION,
            modifies_dataset=True,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "columns"),
            outputs=("dataset_copy", "number_changed", "provenance"),
        ),
        cleaning(
            name="median_imputation",
            import_path=(
                "stat_engine.data_quality.missing_data.median_imputation"
                ".MedianImputation"
            ),
            role=CleaningRole.TRANSFORMATION,
            modifies_dataset=True,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "columns"),
            outputs=("dataset_copy", "number_changed", "provenance"),
        ),
        cleaning(
            name="mode_imputation",
            import_path=(
                "stat_engine.data_quality.missing_data.mode_imputation.ModeImputation"
            ),
            role=CleaningRole.TRANSFORMATION,
            modifies_dataset=True,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "columns"),
            outputs=("dataset_copy", "number_changed", "provenance"),
        ),
        cleaning(
            name="constant_imputation",
            import_path=(
                "stat_engine.data_quality.missing_data.constant_imputation"
                ".ConstantImputation"
            ),
            role=CleaningRole.TRANSFORMATION,
            modifies_dataset=True,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "columns", "fill_value"),
            outputs=("dataset_copy", "number_changed", "provenance"),
        ),
        cleaning(
            name="random_sample_imputation",
            import_path=(
                "stat_engine.data_quality.missing_data.random_sample_imputation"
                ".RandomSampleImputation"
            ),
            role=CleaningRole.TRANSFORMATION,
            modifies_dataset=True,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "columns"),
            optional_inputs=("seed", "generator"),
            outputs=("dataset_copy", "number_changed", "provenance"),
        ),
        cleaning(
            name="forward_fill",
            import_path="stat_engine.data_quality.missing_data.forward_fill.ForwardFill",
            role=CleaningRole.TRANSFORMATION,
            modifies_dataset=True,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "columns"),
            outputs=("dataset_copy", "number_changed", "provenance"),
        ),
        cleaning(
            name="backward_fill",
            import_path=(
                "stat_engine.data_quality.missing_data.backward_fill.BackwardFill"
            ),
            role=CleaningRole.TRANSFORMATION,
            modifies_dataset=True,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "columns"),
            outputs=("dataset_copy", "number_changed", "provenance"),
        ),
        cleaning(
            name="interpolation",
            import_path=(
                "stat_engine.data_quality.missing_data.interpolation.Interpolation"
            ),
            role=CleaningRole.TRANSFORMATION,
            modifies_dataset=True,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "columns"),
            outputs=("dataset_copy", "number_changed", "provenance"),
        ),
        cleaning(
            name="iqr_method",
            import_path="stat_engine.data_quality.outliers.iqr_method.IQRMethod",
            role=CleaningRole.DETECTION,
            modifies_dataset=False,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "columns"),
            outputs=("flagged_rows", "evidence"),
        ),
        cleaning(
            name="z_score_method",
            import_path="stat_engine.data_quality.outliers.z_score_method.ZScoreMethod",
            role=CleaningRole.DETECTION,
            modifies_dataset=False,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "columns"),
            outputs=("flagged_rows", "evidence"),
        ),
        cleaning(
            name="modified_z_score",
            import_path=(
                "stat_engine.data_quality.outliers.modified_z_score.ModifiedZScore"
            ),
            role=CleaningRole.DETECTION,
            modifies_dataset=False,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "columns"),
            outputs=("flagged_rows", "evidence"),
        ),
        cleaning(
            name="percentile_method",
            import_path=(
                "stat_engine.data_quality.outliers.percentile_method.PercentileMethod"
            ),
            role=CleaningRole.DETECTION,
            modifies_dataset=False,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "columns"),
            outputs=("flagged_rows", "evidence"),
        ),
        cleaning(
            name="exact_duplicates",
            import_path=(
                "stat_engine.data_quality.duplicates.exact_duplicates.ExactDuplicates"
            ),
            role=CleaningRole.DETECTION,
            modifies_dataset=False,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe",),
            outputs=("duplicate_groups", "row_indices"),
        ),
        cleaning(
            name="duplicate_keys",
            import_path=(
                "stat_engine.data_quality.duplicates.duplicate_keys.DuplicateKeys"
            ),
            role=CleaningRole.DETECTION,
            modifies_dataset=False,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "key_columns"),
            outputs=("duplicate_keys", "groups"),
        ),
        cleaning(
            name="range_check",
            import_path="stat_engine.data_quality.validity.range_check.RangeCheck",
            role=CleaningRole.DETECTION,
            modifies_dataset=False,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "column", "bounds"),
            outputs=("violations", "counts"),
        ),
        cleaning(
            name="allowed_values_check",
            import_path=(
                "stat_engine.data_quality.validity.allowed_values_check"
                ".AllowedValuesCheck"
            ),
            role=CleaningRole.DETECTION,
            modifies_dataset=False,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "column", "allowed"),
            outputs=("violations", "counts"),
        ),
        cleaning(
            name="regex_validation",
            import_path=(
                "stat_engine.data_quality.validity.regex_validation.RegexValidation"
            ),
            role=CleaningRole.DETECTION,
            modifies_dataset=False,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "column", "pattern"),
            outputs=("violations", "counts"),
        ),
        cleaning(
            name="datetime_validation",
            import_path=(
                "stat_engine.data_quality.validity.datetime_validation"
                ".DatetimeValidation"
            ),
            role=CleaningRole.DETECTION,
            modifies_dataset=False,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "column"),
            outputs=("parse_failures", "counts"),
        ),
        cleaning(
            name="category_normalizer",
            import_path=(
                "stat_engine.data_quality.categorical.category_normalizer"
                ".CategoryNormalizer"
            ),
            role=CleaningRole.TRANSFORMATION,
            modifies_dataset=True,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "columns"),
            outputs=("dataset_copy", "provenance"),
        ),
        cleaning(
            name="rare_category_detector",
            import_path=(
                "stat_engine.data_quality.categorical.rare_category_detector"
                ".RareCategoryDetector"
            ),
            role=CleaningRole.DETECTION,
            modifies_dataset=False,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "columns"),
            outputs=("rare_levels", "counts"),
        ),
        cleaning(
            name="numeric_string_parser",
            import_path=(
                "stat_engine.data_quality.numeric.numeric_string_parser"
                ".NumericStringParser"
            ),
            role=CleaningRole.TRANSFORMATION,
            modifies_dataset=True,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "columns"),
            outputs=("dataset_copy", "provenance"),
        ),
        cleaning(
            name="target_leakage_detector",
            import_path=(
                "stat_engine.data_quality.leakage.target_leakage_detector"
                ".TargetLeakageDetector"
            ),
            role=CleaningRole.DETECTION,
            modifies_dataset=False,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "target_column"),
            outputs=("suspect_columns", "warnings"),
        ),
        cleaning(
            name="temporal_leakage_detector",
            import_path=(
                "stat_engine.data_quality.leakage.temporal_leakage_detector"
                ".TemporalLeakageDetector"
            ),
            role=CleaningRole.DETECTION,
            modifies_dataset=False,
            supported_data_types=_TABULAR,
            required_inputs=("dataframe", "time_column", "target_column"),
            outputs=("suspect_columns", "warnings"),
        ),
    )
    registry.register_many(entries)
    return registry


CLEANING_REGISTRY = _registry()