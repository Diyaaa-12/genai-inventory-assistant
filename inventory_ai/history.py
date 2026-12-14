"""Old data by date: pick a date range and add it up per day, week or month.

Why this file exists: the Past data page shows what was really recorded (visitors, items used). The adding
up is done here, not in the page, so it can be tested without opening the app. Nothing is forecast here.
"""
from __future__ import annotations

from datetime import date

import pandas as pd

PERIODS = {"Day": "D", "Week": "W-SUN", "Month": "M"}   # pandas period codes; a week runs Monday to Sunday


def by_period(df: pd.DataFrame, start: date, end: date, period: str = "Day") -> pd.DataFrame:
    """Add up `value` per day, week or month, for start <= date <= end.

    df: columns date, value. Returns one row per period: date (its first day), value (the sum), days
    (recorded days inside the range) and full_days (days a whole period has). days < full_days means the
    total is low only because the week or month is cut off by the chosen dates."""
    chosen = df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))]
    first_day = chosen["date"].dt.to_period(PERIODS[period]).dt.start_time.rename("date")
    out = chosen.groupby(first_day)["value"].agg(value="sum", days="count").reset_index()
    periods = out["date"].dt.to_period(PERIODS[period])
    out["full_days"] = (periods.dt.end_time.dt.normalize() - periods.dt.start_time).dt.days + 1
    return out
