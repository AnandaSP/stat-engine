"""Smoke tests for the package layout."""

import importlib

import stat_engine

SUBPACKAGES = (
    "core",
    "ingestion",
    "profiling",
    "data_quality",
    "transformations",
    "probability",
    "descriptive",
    "distributions",
    "distribution_analysis",
    "sampling",
    "estimation",
    "hypothesis_testing",
    "effect_size",
    "power_analysis",
    "correlation",
    "regression",
    "diagnostics",
    "resampling",
    "robust",
    "multivariate",
    "time_series",
    "survival",
    "experimental_design",
    "ab_testing",
    "causal",
    "causal_ml",
    "machine_learning",
    "decision_engine",
    "registry",
    "visualization",
    "pipelines",
    "utils",
)


def test_version() -> None:
    assert stat_engine.__version__ == "0.1.0"


def test_subpackages_import() -> None:
    for name in SUBPACKAGES:
        importlib.import_module(f"stat_engine.{name}")
