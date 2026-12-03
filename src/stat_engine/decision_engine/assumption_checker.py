"""Derive assumption flags and violations from profile and distribution evidence."""

from __future__ import annotations

from collections.abc import Mapping

from stat_engine.decision_engine._context import (
    DecisionContext,
    OutcomeRole,
    SampleDesignHint,
    likely_semantic_type,
    mapping_get_bool,
    mapping_get_mapping,
    outcome_role_from_semantic,
    unique_count,
)

_JARQUE_STRONG_ALPHA = 0.01
_JARQUE_MODERATE_ALPHA = 0.05
_QQ_CORRELATION_THRESHOLD = 0.94
_VARIANCE_RATIO_THRESHOLD = 2.0
_SMALL_SAMPLE_THRESHOLD = 30


def check_assumptions(context: DecisionContext) -> dict[str, object]:
    """Return machine-readable assumption state for rule selectors.

    Uses ``data_characteristics`` when present; otherwise infers only what the
    dataset profile and optional ``distribution_evidence`` justify.
    """
    if context.assumption_findings:
        return dict(context.assumption_findings)

    characteristics = context.data_characteristics
    precomputed = mapping_get_mapping(characteristics, "assumption_flags")
    if precomputed is not None:
        return _assemble_report(precomputed, characteristics, context)

    flags: dict[str, object] = {}
    violations: list[str] = []
    notes: list[str] = []

    design = _sample_design(characteristics)
    flags["sample_design"] = design.value
    flags["group_count"] = _group_count(context, characteristics)

    outcome = _outcome_role(context, characteristics)
    flags["outcome_role"] = outcome.value

    dist = mapping_get_mapping(characteristics, "distribution_evidence")
    normality = _normality_flags(dist, context.target_column)
    flags.update(normality)

    variance = _variance_flags(characteristics)
    flags.update(variance)

    sample_size = _sample_size(characteristics, context)
    flags["small_sample"] = (
        sample_size is not None and sample_size < _SMALL_SAMPLE_THRESHOLD
    )
    if flags.get("small_sample"):
        notes.append(
            f"At least one relevant sample has n < {_SMALL_SAMPLE_THRESHOLD}; "
            "asymptotic tests may be unreliable."
        )

    if flags.get("strong_non_normality"):
        violations.append("strong_non_normality")
    if flags.get("unequal_variance"):
        violations.append("unequal_variance")

    return _assemble_report(flags, characteristics, context, violations, notes)


def assumption_flags(context: DecisionContext) -> Mapping[str, object]:
    """Shorthand: return only the ``flags`` sub-mapping."""
    report = check_assumptions(context)
    flags = report.get("flags")
    if isinstance(flags, Mapping):
        return flags
    return {}


def _assemble_report(
    flags: Mapping[str, object],
    characteristics: Mapping[str, object],
    context: DecisionContext,
    violations: list[str] | None = None,
    notes: list[str] | None = None,
) -> dict[str, object]:
    violation_list = list(violations or ())
    note_list = list(notes or ())
    explicit = mapping_get_mapping(characteristics, "assumption_violations")
    if explicit is not None:
        for key, value in explicit.items():
            if value and str(key) not in violation_list:
                violation_list.append(str(key))
    return {
        "flags": dict(flags),
        "violations": tuple(violation_list),
        "notes": tuple(note_list),
        "target_column": context.target_column,
        "grouping_column": context.grouping_column,
    }


def _outcome_role(
    context: DecisionContext, characteristics: Mapping[str, object]
) -> OutcomeRole:
    raw = characteristics.get("outcome_role")
    if isinstance(raw, str):
        try:
            return OutcomeRole(raw)
        except ValueError:
            pass
    if context.target_column:
        semantic = likely_semantic_type(context.dataset_profile, context.target_column)
        return outcome_role_from_semantic(semantic)
    return OutcomeRole.UNKNOWN


def _sample_design(characteristics: Mapping[str, object]) -> SampleDesignHint:
    raw = characteristics.get("sample_design")
    if isinstance(raw, str):
        try:
            return SampleDesignHint(raw)
        except ValueError:
            pass
    return SampleDesignHint.INDEPENDENT


def _group_count(
    context: DecisionContext, characteristics: Mapping[str, object]
) -> int | None:
    explicit = characteristics.get("group_count")
    if isinstance(explicit, int):
        return explicit
    if context.grouping_column:
        count = unique_count(context.dataset_profile, context.grouping_column)
        return count
    return None


def _sample_size(
    characteristics: Mapping[str, object], context: DecisionContext
) -> int | None:
    explicit = characteristics.get("sample_size")
    if isinstance(explicit, int):
        return explicit
    min_group = characteristics.get("min_group_size")
    if isinstance(min_group, int):
        return min_group
    if context.target_column:
        meta = characteristics.get("target_non_missing_count")
        if isinstance(meta, int):
            return meta
    return None


def _normality_flags(
    distribution_evidence: Mapping[str, object] | None,
    target_column: str | None,
) -> dict[str, object]:
    flags: dict[str, object] = {
        "strong_non_normality": False,
        "moderate_non_normality": False,
        "normality_unknown": True,
    }
    if distribution_evidence is None or target_column is None:
        return flags

    target_ev = distribution_evidence.get(target_column)
    if not isinstance(target_ev, Mapping):
        target_ev = distribution_evidence.get("target")
    if not isinstance(target_ev, Mapping):
        return flags

    jarque = target_ev.get("jarque_bera")
    qq = target_ev.get("qq_correlation")
    strong = False
    moderate = False

    if isinstance(jarque, Mapping):
        p_value = jarque.get("p_value")
        if isinstance(p_value, (int, float)):
            if p_value < _JARQUE_STRONG_ALPHA:
                strong = True
            elif p_value < _JARQUE_MODERATE_ALPHA:
                moderate = True

    if isinstance(qq, (int, float)) and qq < _QQ_CORRELATION_THRESHOLD:
        moderate = True
        if qq < _QQ_CORRELATION_THRESHOLD - 0.05:
            strong = True

    override_strong = mapping_get_bool(target_ev, "strong_non_normality")
    override_moderate = mapping_get_bool(target_ev, "moderate_non_normality")
    if override_strong is True:
        strong = True
    if override_moderate is True:
        moderate = True

    flags["strong_non_normality"] = strong
    flags["moderate_non_normality"] = moderate and not strong
    flags["normality_unknown"] = jarque is None and qq is None and not strong
    return flags


def _variance_flags(characteristics: Mapping[str, object]) -> dict[str, object]:
    flags: dict[str, object] = {
        "unequal_variance": False,
        "variance_ratio": None,
    }
    explicit = mapping_get_bool(characteristics, "unequal_variance")
    if explicit is not None:
        flags["unequal_variance"] = explicit
        return flags

    variances = characteristics.get("group_variances")
    if isinstance(variances, (list, tuple)) and len(variances) >= 2:
        numeric = [float(v) for v in variances if isinstance(v, (int, float))]
        if len(numeric) >= 2 and min(numeric) > 0:
            ratio = max(numeric) / min(numeric)
            flags["variance_ratio"] = ratio
            flags["unequal_variance"] = ratio >= _VARIANCE_RATIO_THRESHOLD
    return flags