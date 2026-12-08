"""Command-line entry point: rebuild the database with synthetic data.

Usage (from the project root):
    python scripts/seed.py
WARNING: this deletes and recreates every table in DATABASE_URL.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `inventory_ai` importable

from inventory_ai import config  # noqa: E402
from inventory_ai.data.generate import generate  # noqa: E402
from inventory_ai.db.seed import export_csvs, seed_database  # noqa: E402
from inventory_ai.db.session import engine  # noqa: E402


def main() -> None:
    print(f"Database: {config.DATABASE_URL}")
    data = generate()
    counts = seed_database(engine, data)
    export_csvs(data)
    for name, n in counts.items():
        print(f"  {name:16s} {n:>7,}")
    print(f"CSV copies written to {config.SYNTHETIC_CSV_DIR}")
    print(config.SYNTHETIC_LABEL)


if __name__ == "__main__":
    main()
