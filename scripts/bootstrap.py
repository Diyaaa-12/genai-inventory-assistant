"""Build data and models only if they are missing (used by Docker's one-off `init` service).

Usage:
    python scripts/bootstrap.py      # does nothing if the database is already ready

Why this file exists: in docker-compose the API and UI containers wait for this step,
so two containers never seed or train the same empty database at the same time.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inventory_ai.bootstrap import bootstrap  # noqa: E402
from inventory_ai.db.session import engine  # noqa: E402


def main() -> None:
    start = time.time()
    did_work = bootstrap(engine)
    if did_work:
        print(f"Seeded the database and trained the models in {time.time() - start:.0f} s.")
    else:
        print("Database and models already present; nothing to do.")


if __name__ == "__main__":
    main()
