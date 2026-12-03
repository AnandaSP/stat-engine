"""Rule-based statistical recommendations (not automatic execution)."""

from stat_engine.decision_engine._context import (
    AnalysisCandidate,
    CandidateKind,
    DecisionContext,
    ReasonStrength,
    RecommendationBundle,
)
from stat_engine.decision_engine.analysis_selector import select_analyses
from stat_engine.decision_engine.assumption_checker import (
    assumption_flags,
    check_assumptions,
)
from stat_engine.decision_engine.cleaning_selector import select_cleaning
from stat_engine.decision_engine.distribution_selector import (
    select_distribution_analyses,
)
from stat_engine.decision_engine.model_selector import select_models
from stat_engine.decision_engine.recommendation_engine import (
    RecommendationEngine,
    recommend,
)
from stat_engine.decision_engine.test_selector import select_tests

__all__ = (
    "AnalysisCandidate",
    "CandidateKind",
    "DecisionContext",
    "ReasonStrength",
    "RecommendationBundle",
    "RecommendationEngine",
    "assumption_flags",
    "check_assumptions",
    "recommend",
    "select_analyses",
    "select_cleaning",
    "select_distribution_analyses",
    "select_models",
    "select_tests",
)