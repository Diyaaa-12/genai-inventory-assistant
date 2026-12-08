"""Insert a clearly-labelled SYNTHETIC approve/reject history, so weight learning can be demonstrated.

Usage:
    python scripts/make_decision_history.py          # 120 decisions
    python scripts/make_decision_history.py --n 40
    python scripts/make_decision_history.py --clear  # remove synthetic decisions again

Rows are stored with synthetic = True and decided_by = 'synthetic_manager'.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import delete  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from inventory_ai.bootstrap import insert_synthetic_decisions  # noqa: E402
from inventory_ai.db.models import Base, Decision  # noqa: E402
from inventory_ai.db.session import engine  # noqa: E402
from inventory_ai.inventory.priority import HIDDEN_PREFERENCE  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=120)
    parser.add_argument("--clear", action="store_true")
    args = parser.parse_args()
    if args.clear:
        Base.metadata.create_all(engine)
        with Session(engine) as s:
            s.execute(delete(Decision).where(Decision.synthetic.is_(True)))
            s.commit()
        print("Synthetic decisions removed.")
        return
    df = insert_synthetic_decisions(engine, args.n)
    print(f"Inserted {len(df)} SYNTHETIC decisions ({df['approved'].mean():.0%} approved).")
    print(f"Hidden preference used to generate them: {HIDDEN_PREFERENCE}")


if __name__ == "__main__":
    main()
