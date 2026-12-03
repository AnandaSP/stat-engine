"""End-to-end pipeline: load, profile, recommend, optional execute."""

from __future__ import annotations

import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import pytest

from stat_engine.core import ValidationError
from stat_engine.pipelines import StatisticalEngine

EXAMPLE = (
    Path(__file__).resolve().parents[1] / "datasets" / "example.csv"
)


def test_analyze_example_csv_recommends_without_editing_file() -> None:
    before = EXAMPLE.read_bytes()
    report = StatisticalEngine().analyze(EXAMPLE)
    assert EXAMPLE.read_bytes() == before
    payload = report.to_dict()
    assert payload["modifies_source"] is False
    assert payload["source_format"] == "csv"
    assert payload["target_column"] == "score"
    assert payload["grouping_column"] == "group"
    assert payload["row_count"] == 24
    assert payload["dataset_profile"]["algorithm_name"] == "dataset_profile"
    assert payload["quality_report"]["modifies_dataset"] is False
    quality_names = {
        item["algorithm_name"] for item in payload["quality_report"]["results"]
    }
    assert "missing_count" in quality_names
    assert "iqr_method" in quality_names
    cleaning = {item["algorithm_name"] for item in payload["cleaning_recommendations"]}
    assert "missing_count" in cleaning
    tests = {item["algorithm_name"] for item in payload["candidate_tests"]}
    assert "welch_t_test" in tests
    assert payload["executed_results"] == []
    patterns = payload["distribution"]["patterns"]
    assert "unequal_group_variance" in patterns
    assert any("strong_non_normality" in pattern for pattern in patterns)


def test_execute_is_explicit_and_returns_structured_results() -> None:
    report = StatisticalEngine().analyze(
        EXAMPLE,
        target_column="score",
        grouping_column="group",
        execute=("welch_t_test", "mann_whitney_u", "summary_statistics"),
    )
    by_name = {item.algorithm_name: item for item in report.statistical_report.executed}
    assert by_name["welch_t_test"].status == "ok"
    assert by_name["mann_whitney_u"].status == "ok"
    assert by_name["summary_statistics"].status == "ok"
    welch = by_name["welch_t_test"].result
    assert welch is not None
    assert welch["algorithm_name"] == "welch_t_test"
    assert "p_value" in welch


def test_imputation_returns_a_copy_and_leaves_the_file() -> None:
    before = EXAMPLE.read_bytes()
    report = StatisticalEngine().analyze(
        EXAMPLE,
        execute=("median_imputation",),
    )
    assert EXAMPLE.read_bytes() == before
    executed = report.statistical_report.executed[0]
    assert executed.status == "ok"
    assert executed.result is not None
    assert executed.result["metadata"]["modifies_dataset"] is True
    assert report.modifies_source is False


def test_analyze_xlsx(tmp_path: Path) -> None:
    path = tmp_path / "sheet.xlsx"
    _write_xlsx(
        path,
        [
            ["group", "score"],
            ["A", "1.0"],
            ["A", "1.2"],
            ["B", "5.0"],
            ["B", "9.0"],
        ],
    )
    report = StatisticalEngine().analyze(path)
    assert report.source_format == "xlsx"
    assert report.target_column == "score"
    assert report.grouping_column == "group"
    assert report.row_count == 4


def test_rejects_unknown_suffix(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="csv"):
        StatisticalEngine().analyze(path)


def _write_xlsx(path: Path, rows: list[list[str]]) -> None:
    sheet_rows = []
    for row_index, row in enumerate(rows, start=1):
        cells = []
        for column_index, value in enumerate(row):
            ref = f"{chr(ord('A') + column_index)}{row_index}"
            cells.append(
                f'<c r="{ref}" t="inlineStr"><is><t>{escape(value)}</t></is></c>'
            )
        sheet_rows.append(f'<row r="{row_index}">{"".join(cells)}</row>')
    sheet = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheetData>{''.join(sheet_rows)}</sheetData></worksheet>"
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        "Type="
        '"http://schemas.openxmlformats.org/officeDocument/2006/'
        'relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/>'
        "</Relationships>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        "Type="
        '"http://schemas.openxmlformats.org/officeDocument/2006/'
        'relationships/officeDocument" '
        'Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        "</Types>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", root_rels)
        archive.writestr("xl/workbook.xml", workbook)
        archive.writestr("xl/_rels/workbook.xml.rels", rels)
        archive.writestr("xl/worksheets/sheet1.xml", sheet)
