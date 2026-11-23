"""Arithmetic mean of a small sample."""

from stat_engine.descriptive.mean import Mean, MissingValuePolicy

complete = Mean().run([10, 12, 11, 13])
print(complete.metadata["mean"])

with_missing = Mean(missing=MissingValuePolicy.OMIT).run([10, None, 12])
print(with_missing.to_dict())
