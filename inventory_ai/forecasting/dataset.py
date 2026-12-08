"""Load history from the database and turn the event calendar into model features.

Why this file exists: both models (Prophet and XGBoost) and the backtest need
the same inputs. Loading them in one place guarantees they all see identical data.

Important: the models only see what a real complex would know, namely the event
*calendar* (is it a festival? which convention day? how many days since a film
release?). They never see the generator's hidden multipliers.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sqlalchemy.engine import Engine


@dataclass
class History:
    """Everything the forecasting code needs, as DataFrames."""
    footfall: pd.DataFrame   # date, total
    usage: pd.DataFrame      # date, item_id, quantity
    calendar: pd.DataFrame   # date, kind, name (includes future known events)
    items: pd.DataFrame      # id, sku, name, department_code
    deliveries: pd.DataFrame
    suppliers: pd.DataFrame


def load_history(engine: Engine) -> History:
    """Read the tables with pandas (simple and fast for a few thousand rows)."""
    def read(sql: str, dates: list[str] | None = None) -> pd.DataFrame:
        return pd.read_sql(sql, engine, parse_dates=dates or [])

    return History(
        footfall=read("SELECT date, total FROM footfall ORDER BY date", ["date"]),
        usage=read("SELECT date, item_id, quantity FROM usage ORDER BY item_id, date", ["date"]),
        calendar=read("SELECT date, kind, name FROM calendar_events ORDER BY date", ["date"]),
        items=read("SELECT id, sku, name, department_code FROM items ORDER BY id"),
        deliveries=read("SELECT * FROM deliveries", ["order_date", "delivered_date"]),
        suppliers=read("SELECT * FROM suppliers"),
    )


def day_number(dates: pd.Series) -> dict[pd.Timestamp, int]:
    """For consecutive event dates, number them 1, 2, 3, ... (day 1 of the convention, day 2, ...)."""
    numbers: dict[pd.Timestamp, int] = {}
    for d in sorted(set(dates)):
        numbers[d] = numbers.get(d - pd.Timedelta(days=1), 0) + 1
    return numbers


def calendar_features(calendar: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per date with the calendar features used by the demand model.

    is_festival    : 1 on a festival day
    convention_day : 0 = no convention, else 1, 2, 3 = day of the convention
    cinema_day     : 0 = none, 1 = film release day, 2 / 3 = the following days (opening weekend)
    """
    feats = pd.DataFrame(index=pd.DatetimeIndex(dates, name="date"))
    festivals = set(calendar.loc[calendar["kind"] == "festival", "date"])
    feats["is_festival"] = feats.index.isin(festivals).astype(int)

    conv = day_number(calendar.loc[calendar["kind"] == "convention", "date"])
    feats["convention_day"] = [conv.get(d, 0) for d in feats.index]

    feats["cinema_day"] = 0
    for release in calendar.loc[calendar["kind"] == "cinema_release", "date"]:
        for k in range(3):
            d = release + pd.Timedelta(days=k)
            if d in feats.index and feats.loc[d, "cinema_day"] == 0:
                feats.loc[d, "cinema_day"] = k + 1
    return feats
