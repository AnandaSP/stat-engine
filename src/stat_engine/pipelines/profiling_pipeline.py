"""Profile a loaded table. The table is not modified."""

from __future__ import annotations

from stat_engine.core.results import AnalysisResult
from stat_engine.profiling.dataset_profile import DatasetProfile


class ProfilingPipeline:
    """Run :class:`~stat_engine.profiling.dataset_profile.DatasetProfile`."""

    def run(self, frame: object) -> AnalysisResult:
        """Return the dataset profile for ``frame``."""
        return DatasetProfile().run(frame)
