"""Supplier lead time: plain statistics, deliberately no machine learning.

Why no ML: each supplier has only about 50 past orders, and we have no features
that explain a delay (no traffic or strike data). A model would just learn noise.
The mean, standard deviation and 90th percentile of past lead times are honest,
easy to check by hand, and they are exactly what the safety stock formula needs
(mean LT and sigma LT).
"""
from __future__ import annotations

import pandas as pd


def lead_time_stats(deliveries: pd.DataFrame, suppliers: pd.DataFrame) -> pd.DataFrame:
    """One row per supplier: n_orders, quoted, mean, std, p90, max (days)."""
    # A consolidated order has one row per item; count each order once.
    orders = deliveries.drop_duplicates(["supplier_id", "order_date"]).copy()
    orders["lead_days"] = (orders["delivered_date"] - orders["order_date"]).dt.days
    stats = orders.groupby("supplier_id")["lead_days"].agg(
        n_orders="count", mean="mean", std="std",
        p90=lambda s: s.quantile(0.9), max="max",
    ).reset_index()
    out = suppliers[["id", "name", "department_code", "quoted_lead_time_days"]].merge(
        stats, left_on="id", right_on="supplier_id", how="left")
    return out.drop(columns="supplier_id").rename(columns={"id": "supplier_id", "quoted_lead_time_days": "quoted"})
