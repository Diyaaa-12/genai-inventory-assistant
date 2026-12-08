"""First-run setup: if the database has no data or no trained model, build everything.

Why this file exists: three places start from an empty database: Streamlit Cloud
(temporary disk), a new Docker volume (empty PostgreSQL), and a fresh clone. They all
call `bootstrap()`, so the steps are written once:
    generate synthetic data -> seed DB -> export CSVs -> train + backtest -> synthetic decisions
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
from sqlalchemy import delete, inspect, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from inventory_ai import config
from inventory_ai.db.models import Base, Decision, Item

DEFAULT_DECISIONS = 120


def is_ready(engine: Engine) -> bool:
    """True when forecasts exist in the DB and a trained demand model exists on disk."""
    insp = inspect(engine)
    if not insp.has_table("forecasts") or not insp.has_table("decisions"):
        return False
    with engine.connect() as c:
        has_forecasts = c.execute(text("SELECT COUNT(*) FROM forecasts")).scalar() > 0
    return has_forecasts and any(config.MODELS_DIR.glob("demand_xgb_v*"))


def insert_synthetic_decisions(engine: Engine, n: int = DEFAULT_DECISIONS) -> pd.DataFrame:
    """Replace the SYNTHETIC approve/reject history (synthetic=True) with `n` new rows."""
    from inventory_ai.inventory.priority import synthetic_decisions
    Base.metadata.create_all(engine)
    df = synthetic_decisions(n)
    with Session(engine) as s:
        s.execute(delete(Decision).where(Decision.synthetic.is_(True)))
        item_ids = list(s.scalars(select(Item.id)))
        start = datetime(2026, 6, 1, 10, 0)
        for i, r in enumerate(df.itertuples()):
            s.add(Decision(item_id=item_ids[i % len(item_ids)], decided_at=start + timedelta(days=i),
                           decided_by="synthetic_manager", approved=bool(r.approved),
                           shortage_ratio=r.shortage_ratio, urgency=r.urgency, criticality=r.criticality,
                           stockout_cost=r.stockout_cost, synthetic=True))
        s.commit()
    return df


def bootstrap(engine: Engine, n_folds: int = 4) -> bool:
    """Build data and models if missing. Returns True if it did the work, False if already ready."""
    if is_ready(engine):
        return False
    from inventory_ai.data.generate import generate
    from inventory_ai.db.seed import export_csvs, seed_database
    from inventory_ai.forecasting.pipeline import run_training

    data = generate()
    seed_database(engine, data)
    export_csvs(data)
    run_training(engine, n_folds=n_folds)
    insert_synthetic_decisions(engine)
    return True
