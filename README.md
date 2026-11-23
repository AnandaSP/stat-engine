# stat-engine

A Python statistical analysis engine. Core algorithms will be implemented in this package. Reference libraries may be used later for comparison, not as the implementation.

This repository currently contains the package layout only.

## Layout

- `src/stat_engine/` — importable package, one subpackage per concern
- `tests/` — automated tests
- `examples/` — usage examples
- `datasets/` — sample datasets
- `notebooks/` — exploratory notebooks

## Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check src tests
mypy
```
