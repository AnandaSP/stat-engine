"""Duplicate row detection."""

from stat_engine.data_quality.duplicates.duplicate_keys import DuplicateKeys
from stat_engine.data_quality.duplicates.exact_duplicates import ExactDuplicates

__all__ = ["DuplicateKeys", "ExactDuplicates"]
