"""Tests for inventory_ai/history.py: old data added up per day, week and month, inside a date range."""
from datetime import date

import pandas as pd

from inventory_ai.history import by_period

# 14 days from Mon 30 Nov to Sun 13 Dec 2026, value = 1, 2, 3, ... 14
DF = pd.DataFrame({"date": pd.date_range("2026-11-30", periods=14), "value": range(1, 15)})


def test_day_range_includes_both_ends():
    out = by_period(DF, date(2026, 12, 1), date(2026, 12, 3))
    assert out["value"].tolist() == [2, 3, 4] and out["days"].tolist() == [1, 1, 1]


def test_weeks_start_on_monday_and_show_half_weeks():
    out = by_period(DF, date(2026, 12, 2), date(2026, 12, 13), "Week")
    assert out["date"].tolist() == [pd.Timestamp("2026-11-30"), pd.Timestamp("2026-12-07")]
    assert out["value"].tolist() == [3 + 4 + 5 + 6 + 7, sum(range(8, 15))]
    assert out["days"].tolist() == [5, 7] and out["full_days"].tolist() == [7, 7]   # the first week is only partly inside the range


def test_months_and_empty_range():
    out = by_period(DF, date(2026, 11, 30), date(2026, 12, 13), "Month")
    assert out["value"].tolist() == [1, sum(range(2, 15))]
    assert out["days"].tolist() == [1, 13] and out["full_days"].tolist() == [30, 31]
    assert by_period(DF, date(2025, 1, 1), date(2025, 1, 5), "Month").empty
