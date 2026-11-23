"""Profile a small table without changing it."""

import pandas as pd

from stat_engine.profiling import DatasetProfile

frame = pd.DataFrame(
    {
        "customer_id": list(range(101, 109)),
        "visits": [0, 2, 2, 5, 1, 0, 3, 2],
        "city": ["Rome", "Oslo", "Rome", "Paris", "Oslo", "Rome", "Paris", "Oslo"],
        "note": [
            "Asked for a replacement after the seal failed.",
            "Left a long note about the late delivery.",
            "Described the missing parts in the first shipment.",
            "Requested a callback about the invoice.",
            "Wrote that the device failed during the first week.",
            "Explained which accessories were missing from the box.",
            "Asked for the warranty terms after reading the manual.",
            "Described the steps already tried before calling support.",
        ],
    }
)

profile = DatasetProfile().run(frame)
for column in profile.metadata["evidence"]["columns"]:
    metadata = column["metadata"]
    print(
        metadata["column"],
        metadata["storage_type"],
        metadata["likely_semantic_type"],
        round(float(metadata["semantic_confidence"]), 2),
    )
