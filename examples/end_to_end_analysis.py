"""Run the statistical engine on the synthetic example table.

The CSV is only read. Requested tests are executed and returned in the
report. The file on disk is left unchanged.
"""

from pathlib import Path

from stat_engine.pipelines import StatisticalEngine

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "datasets" / "example.csv"


def main() -> None:
    engine = StatisticalEngine()
    report = engine.analyze(
        EXAMPLE,
        execute=("summary_statistics", "welch_t_test", "mann_whitney_u"),
    )
    payload = report.to_dict()
    print("rows", payload["row_count"])
    print("target", payload["target_column"])
    print("grouping", payload["grouping_column"])
    print("modifies_source", payload["modifies_source"])
    print("patterns", payload["distribution"]["patterns"])
    print("quality checks", len(payload["quality_report"]["results"]))
    print(
        "cleaning",
        [item["algorithm_name"] for item in payload["cleaning_recommendations"]],
    )
    print(
        "tests",
        [
            (item["algorithm_name"], item["rule_id"], item["reason_strength"])
            for item in payload["candidate_tests"]
        ],
    )
    print(
        "executed",
        [
            (item["algorithm_name"], item["status"])
            for item in payload["executed_results"]
        ],
    )


if __name__ == "__main__":
    main()
