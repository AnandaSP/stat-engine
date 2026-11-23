"""Rows that share the same values on a key subset.

Only rows with observed key values are grouped. Duplicate groups list row
indices. No row is removed.
"""

from __future__ import annotations

from collections.abc import Sequence

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.data_quality._quality import detection_result
from stat_engine.data_quality.duplicates._duplicates import (
    key_duplicate_groups,
    require_keys,
)
from stat_engine.data_quality.missing_data._table import (
    BlankStringPolicy,
    read_frame,
    require_blank_policy,
)


class DuplicateKeys(Algorithm[object, AnalysisResult]):
    """Find rows that duplicate a chosen key."""

    name = "duplicate_keys"

    def __init__(
        self,
        keys: Sequence[str],
        *,
        blanks: BlankStringPolicy = BlankStringPolicy.MISSING,
    ) -> None:
        self.keys = require_keys(keys)
        self.blanks = require_blank_policy(blanks)

    def validate(self, data: object) -> None:
        frame = read_frame(data, blanks=self.blanks)
        for key in self.keys:
            if key not in frame.names:
                raise ValidationError(
                    f"column {key!r} is not in the frame",
                    field="keys",
                )

    def execute(self, data: object) -> AnalysisResult:
        frame = read_frame(data, blanks=self.blanks)
        groups = key_duplicate_groups(frame, self.keys)
        return detection_result(
            self.name,
            blanks=self.blanks,
            frame=frame,
            evidence={
                "keys": self.keys,
                "duplicate_group_count": len(groups),
                "groups": groups,
            },
            limitations=("Rows with a missing key value are not grouped.",),
        )
