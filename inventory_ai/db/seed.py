"""Fill an empty database with the synthetic dataset and the demo users.

Why this file exists: one function rebuilds the whole data layer from scratch,
so the app, the tests and Streamlit Cloud (which starts with an empty disk)
all get exactly the same data.
"""
from __future__ import annotations

import pandas as pd
from sqlalchemy import insert
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from inventory_ai import config
from inventory_ai.auth import DEMO_USERS, hash_password
from inventory_ai.data.generate import SyntheticData, generate
from inventory_ai.db.models import (
    Base, CalendarEvent, Delivery, Department, Footfall, Item, StockLevel, Supplier, Usage, User,
)


def _records(df: pd.DataFrame, date_cols: tuple[str, ...] = ()) -> list[dict]:
    """DataFrame -> list of dicts, with pandas Timestamps turned into plain dates."""
    out = df.copy()
    for c in date_cols:
        out[c] = pd.to_datetime(out[c]).dt.date
    return out.to_dict(orient="records")


def seed_database(engine: Engine, data: SyntheticData | None = None) -> dict[str, int]:
    """Drop and recreate every table, then insert the dataset. Returns row counts."""
    data = data or generate()
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)

    with Session(engine) as s:
        # Parent tables first, so foreign keys are satisfied.
        s.execute(insert(Department), _records(data.departments))
        s.execute(insert(Supplier), _records(data.suppliers))
        s.execute(insert(Item), _records(data.items))
        s.execute(insert(CalendarEvent), _records(data.calendar, ("date",)))
        s.execute(insert(Footfall), _records(data.footfall, ("date",)))
        s.execute(insert(Usage), _records(data.usage.drop(columns=["sku"]), ("date",)))
        s.execute(insert(Delivery), _records(data.deliveries, ("order_date", "delivered_date")))
        s.execute(insert(StockLevel), _records(data.stock, ("as_of",)))
        for username, password, role, dept in DEMO_USERS:
            h, salt = hash_password(password)
            s.add(User(username=username, password_hash=h, salt=salt, role=role, department_code=dept))
        s.commit()

    return {
        "items": len(data.items), "calendar_events": len(data.calendar), "footfall_days": len(data.footfall),
        "usage_rows": len(data.usage), "deliveries": len(data.deliveries), "users": len(DEMO_USERS),
    }


def export_csvs(data: SyntheticData) -> None:
    """Write the dataset as CSV files (also handy as sample files for the upload page)."""
    out = config.SYNTHETIC_CSV_DIR
    out.mkdir(parents=True, exist_ok=True)
    data.items.to_csv(out / "items.csv", index=False)
    data.footfall.to_csv(out / "footfall.csv", index=False)
    data.calendar.to_csv(out / "calendar.csv", index=False)
    data.usage[["date", "sku", "quantity", "source"]].to_csv(out / "usage.csv", index=False)
    data.deliveries.to_csv(out / "deliveries.csv", index=False)
    stock = data.stock.merge(data.items[["id", "sku"]], left_on="item_id", right_on="id")
    stock[["sku", "on_hand", "in_transit", "as_of"]].to_csv(out / "inventory.csv", index=False)
