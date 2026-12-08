"""Inventory evaluation metrics from slide 7: stockout days and excess inventory.

Why this file exists: WAPE (forecasting), RAG accuracy and approval rate are
computed in their own modules; these two inventory metrics need the plan and the
forecasts together, so they live here, outside the UI, where they can be tested.

Definitions (projections over the 28-day forecast horizon, synthetic data):
  stockout days     = days on which projected stock (available - cumulative P50 demand)
                      falls below zero. Shown two ways: if nothing is ordered, and if the
                      recommended order is placed today and arrives after the lead time.
  excess inventory  = available stock above a target maximum of
                      reorder point + one week (7 days) of average demand,
                      i.e. more than one order cycle beyond what is needed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REVIEW_PERIOD_DAYS = 7   # stock is reviewed weekly; more than one cycle above the reorder point is excess


def stockout_days(plan: pd.DataFrame, forecasts: pd.DataFrame) -> pd.DataFrame:
    """Per item: projected stockout days without ordering and with the recommended order."""
    rows = []
    for it in plan.itertuples():
        p50 = forecasts[forecasts["item_id"] == it.item_id].sort_values("date")["p50"].to_numpy()
        used = np.cumsum(p50)
        without = it.available - used
        arrival = np.zeros(len(p50))
        arrival[min(it.lead_time_days, len(p50)) - 1:] = it.order_qty   # order arrives after lead time
        with_order = without + arrival
        rows.append({"sku": it.sku, "name": it.name, "department_code": it.department_code,
                     "stockout_days_no_order": int((without < 0).sum()),
                     "stockout_days_with_order": int((with_order < 0).sum()),
                     "first_stockout_no_order": int(np.argmax(without < 0)) + 1 if (without < 0).any() else None})
    return pd.DataFrame(rows)


def excess_inventory(plan: pd.DataFrame) -> pd.DataFrame:
    """Per item: units and rupee value held above reorder point + one review period of demand."""
    df = plan[["sku", "name", "department_code", "available", "reorder_point", "mean_daily_demand",
               "unit_cost"]].copy()
    df["target_max"] = df["reorder_point"] + REVIEW_PERIOD_DAYS * df["mean_daily_demand"]
    df["excess_units"] = (df["available"] - df["target_max"]).clip(lower=0).round(1)
    df["excess_value"] = (df["excess_units"] * df["unit_cost"]).round(2)
    return df
