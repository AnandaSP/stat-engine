"""Load CSV and Excel tables without modifying the source file."""

from stat_engine.ingestion.loaders import load_table
from stat_engine.ingestion.table import InMemoryTable, validate_table

__all__ = (
    "InMemoryTable",
    "load_table",
    "validate_table",
)
