"""Count missing cells, then fill a copy of the table."""

import pandas as pd

from stat_engine.data_quality.missing_data import MeanImputation, MissingCount

frame = pd.DataFrame(
    {
        "day": ["2020-01-01", "2020-01-02", "2020-01-03"],
        "value": [10.0, None, 30.0],
        "city": ["Rome", "Rome", None],
    }
)

counts = MissingCount().run(frame)
filled = MeanImputation(columns=("value",)).run(frame)

print("missing cells", counts.metadata["original_missing_count"])
print("changed", filled.metadata["number_changed"])
print("value", filled.dataset_values[1])
print("caller unchanged", frame["value"].tolist())
