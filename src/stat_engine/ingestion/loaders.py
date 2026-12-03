"""Load CSV and Excel workbooks into an in-memory table.

CSV uses the standard library. ``.xlsx`` is read as Office Open XML.
The source file is only read. Nothing is written back.
"""

from __future__ import annotations

import csv
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from stat_engine.core.errors import ValidationError
from stat_engine.ingestion.table import InMemoryTable

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_INTEGER = re.compile(r"[+-]?\d+")
_CELL_REF = re.compile(r"^([A-Za-z]+)(\d+)$")


def load_table(path: str | Path) -> tuple[InMemoryTable, str]:
    """Return ``(table, format)`` for a ``.csv`` or ``.xlsx`` path."""
    source = Path(path)
    if not source.is_file():
        raise ValidationError(f"file not found: {source}", field="path")
    suffix = source.suffix.lower()
    if suffix == ".csv":
        return _load_csv(source), "csv"
    if suffix == ".xlsx":
        return _load_xlsx(source), "xlsx"
    if suffix in {".xls", ".xlsm"}:
        raise ValidationError(
            "only .csv and .xlsx are supported",
            field="path",
        )
    raise ValidationError(
        "path must be a .csv or .xlsx file",
        field="path",
    )


def _load_csv(path: Path) -> InMemoryTable:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as error:
            raise ValidationError("CSV file is empty", field="path") from error
        names = _header(header)
        columns: list[list[object]] = [[] for _ in names]
        for row_index, row in enumerate(reader, start=2):
            if len(row) != len(names):
                raise ValidationError(
                    f"row {row_index} has {len(row)} cells, expected {len(names)}",
                    field="path",
                )
            for index, cell in enumerate(row):
                columns[index].append(_parse_csv_cell(cell))
    return InMemoryTable(dict(zip(names, columns, strict=True)))


def _load_xlsx(path: Path) -> InMemoryTable:
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as error:
        raise ValidationError("xlsx file is not a zip archive", field="path") from error
    with archive:
        sheet_name = _first_sheet_path(archive)
        shared = _shared_strings(archive)
        root = ElementTree.fromstring(archive.read(sheet_name))
    rows = _sheet_rows(root, shared)
    if not rows:
        raise ValidationError("xlsx sheet is empty", field="path")
    width = max(len(row) for row in rows)
    header_cells = list(rows[0]) + [None] * (width - len(rows[0]))
    names = _header(
        ["" if cell is None else str(cell) for cell in header_cells],
    )
    columns: list[list[object]] = [[] for _ in names]
    for row in rows[1:]:
        padded = list(row) + [None] * (width - len(row))
        for index, cell in enumerate(padded[: len(names)]):
            columns[index].append(cell)
    return InMemoryTable(dict(zip(names, columns, strict=True)))


def _header(cells: list[str]) -> tuple[str, ...]:
    names = [cell.strip() for cell in cells]
    if not names or any(name == "" for name in names):
        raise ValidationError(
            "header must be non-empty unique strings",
            field="columns",
        )
    if len(set(names)) != len(names):
        raise ValidationError("column names must be unique", field="columns")
    return tuple(names)


def _parse_csv_cell(cell: str) -> object:
    text = cell.strip()
    if text == "":
        return None
    lowered = text.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if _INTEGER.fullmatch(text):
        return int(text)
    try:
        number = float(text)
    except ValueError:
        return text
    if number != number or number in {float("inf"), float("-inf")}:
        return text
    return number


def _first_sheet_path(archive: zipfile.ZipFile) -> str:
    try:
        workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
        rels = ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    except KeyError as error:
        raise ValidationError(
            "xlsx workbook is missing sheet metadata",
            field="path",
        ) from error
    sheets = workbook.findall("m:sheets/m:sheet", _NS)
    if not sheets:
        raise ValidationError("xlsx workbook has no sheets", field="path")
    relation_id = sheets[0].attrib.get(
        "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    )
    target: str | None = None
    for rel in rels:
        if rel.tag == f"{_REL}Relationship" and rel.attrib.get("Id") == relation_id:
            target = rel.attrib.get("Target")
            break
    if target is None:
        raise ValidationError("xlsx sheet relationship is missing", field="path")
    if target.startswith("/"):
        return target.lstrip("/")
    if target.startswith("xl/"):
        return target
    return f"xl/{target}"


def _shared_strings(archive: zipfile.ZipFile) -> tuple[str, ...]:
    if "xl/sharedStrings.xml" not in archive.namelist():
        return ()
    root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
    values: list[str] = []
    for item in root.findall("m:si", _NS):
        parts = [node.text or "" for node in item.findall(".//m:t", _NS)]
        values.append("".join(parts))
    return tuple(values)


def _sheet_rows(
    root: ElementTree.Element,
    shared: tuple[str, ...],
) -> list[list[object | None]]:
    rows: list[list[object | None]] = []
    for row in root.findall("m:sheetData/m:row", _NS):
        cells: dict[int, object | None] = {}
        for cell in row.findall("m:c", _NS):
            ref = cell.attrib.get("r", "")
            match = _CELL_REF.match(ref)
            if match is None:
                continue
            index = _column_index(match.group(1))
            cells[index] = _xlsx_value(cell, shared)
        if not cells:
            rows.append([])
            continue
        width = max(cells) + 1
        rows.append([cells.get(index) for index in range(width)])
    return rows


def _xlsx_value(
    cell: ElementTree.Element,
    shared: tuple[str, ...],
) -> object | None:
    kind = cell.attrib.get("t")
    if kind == "inlineStr":
        node = cell.find("m:is/m:t", _NS)
        text = "" if node is None or node.text is None else node.text
        return _parse_csv_cell(text)
    value = cell.find("m:v", _NS)
    if value is None or value.text is None:
        return None
    if kind == "s":
        index = int(value.text)
        if index < 0 or index >= len(shared):
            raise ValidationError(
                "xlsx shared string index is out of range",
                field="path",
            )
        return _parse_csv_cell(shared[index])
    if kind == "b":
        return value.text == "1"
    return _parse_csv_cell(value.text)


def _column_index(letters: str) -> int:
    index = 0
    for character in letters.upper():
        index = index * 26 + (ord(character) - ord("A") + 1)
    return index - 1
