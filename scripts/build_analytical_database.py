"""Build a DuckDB analytical database from a seeded synthetic dataset.

Only the detector-input tables are written; ground truth is discarded and never reaches
the file. Use it to try the API's "configured database" source, for example with Docker:

    uv run python scripts/build_analytical_database.py --seed 7 data/processed/financial.duckdb

The output directory must exist and the file must not (nothing is overwritten).
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from src.api.routes.audit import SIZE_SETTINGS
from src.api.schemas.audit import DatasetSize
from src.generate.generator import GeneratorConfig, generate_dataset
from src.ingestion.validation import detector_tables_from
from src.storage.analytical_db import AnalyticalDatabase


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="new .duckdb file to create")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--size", choices=[s.value for s in DatasetSize], default="small")
    args = parser.parse_args(argv)

    if args.output.exists():
        parser.error(f"{args.output} already exists; choose a new path")
    if not args.output.parent.is_dir():
        parser.error(f"directory {args.output.parent} does not exist")
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("seed must be between 0 and 2**32 - 1")

    dataset = generate_dataset(
        GeneratorConfig(seed=args.seed, **SIZE_SETTINGS[DatasetSize(args.size)])
    )
    tables = detector_tables_from(dataset.financial)
    del dataset  # ground truth stays out of the analytical database
    with AnalyticalDatabase.open(args.output) as database:
        counts = database.load_tables(tables)
    print(f"wrote {args.output}: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
