"""Walk-forward backtesting: how accurate would our forecasts have been in the past?

Why this file exists: a forecast is only trustworthy if it has been tested on
data it never saw. We replay the last 4 x 28 days of history:

    fold 1: train on everything up to day T-112, forecast the next 28 days, compare
    fold 2: train up to T-84,  forecast 28 days, compare
    fold 3: train up to T-56,  ...
    fold 4: train up to T-28,  ...

The split is always by TIME (never random): a random split would let the model
train on Tuesday and be tested on the Monday before, i.e. see the future.

Each fold also runs two simple baselines. A model is only worth its complexity
if it beats them:
    seasonal naive : repeat the last observed week (same weekday last week)
    moving avg 28  : the average of the last 28 observed days, flat
Both baselines use only data up to the forecast origin, like the models.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from inventory_ai.forecasting.dataset import History, calendar_features
from inventory_ai.forecasting.demand import fit_demand, forecast_recursive
from inventory_ai.forecasting.footfall import fit_footfall, predict_footfall
from inventory_ai.forecasting.metrics import bias, interval_coverage, wape

N_FOLDS = 4
FOLD_DAYS = 28


def fold_origins(last_day: pd.Timestamp, n_folds: int = N_FOLDS, days: int = FOLD_DAYS) -> list[pd.Timestamp]:
    """Last training day of each fold, oldest first."""
    return [last_day - pd.Timedelta(days=days * k) for k in range(n_folds, 0, -1)]


def time_split(df: pd.DataFrame, origin: pd.Timestamp, days: int = FOLD_DAYS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train = up to and including origin; test = the next `days` days."""
    end = origin + pd.Timedelta(days=days)
    return df[df["date"] <= origin], df[(df["date"] > origin) & (df["date"] <= end)]


def seasonal_naive(train_values: pd.Series, horizon: int) -> np.ndarray:
    """Repeat the last 7 observed values: day h of the forecast = same weekday in the last week."""
    last_week = train_values.to_numpy()[-7:]
    return np.array([last_week[h % 7] for h in range(horizon)])


def moving_average(train_values: pd.Series, horizon: int, window: int = 28) -> np.ndarray:
    """A flat forecast equal to the mean of the last `window` observed values."""
    return np.full(horizon, train_values.to_numpy()[-window:].mean())


@dataclass
class BacktestOutput:
    footfall: pd.DataFrame   # date, fold, actual, prophet_p10/p50/p90, seasonal_naive, moving_avg_28
    demand: pd.DataFrame     # date, fold, item_id, actual, p10, p50, p90, seasonal_naive, moving_avg_28


def run_backtest(h: History, n_folds: int = N_FOLDS, fold_days: int = FOLD_DAYS) -> BacktestOutput:
    """Run every fold for both models and both baselines. Takes about a minute."""
    last_day = h.footfall["date"].max()
    cal_all = calendar_features(h.calendar, pd.date_range(h.footfall["date"].min(), h.calendar["date"].max()))
    ff_rows, dm_rows = [], []

    for fold, origin in enumerate(fold_origins(last_day, n_folds, fold_days), start=1):
        ff_train, ff_test = time_split(h.footfall, origin, fold_days)
        us_train, us_test = time_split(h.usage, origin, fold_days)
        assert ff_train["date"].max() < ff_test["date"].min()   # no leakage, checked every fold
        test_dates = pd.DatetimeIndex(ff_test["date"])

        # ---- footfall: Prophet vs baselines
        prophet = fit_footfall(ff_train, h.calendar)
        pf = predict_footfall(prophet, test_dates)
        ff_rows.append(pd.DataFrame({
            "date": test_dates, "fold": fold, "actual": ff_test["total"].to_numpy(),
            "prophet_p10": pf["p10"].to_numpy(), "prophet_p50": pf["p50"].to_numpy(),
            "prophet_p90": pf["p90"].to_numpy(),
            "seasonal_naive": seasonal_naive(ff_train["total"], len(test_dates)),
            "moving_avg_28": moving_average(ff_train["total"], len(test_dates)),
        }))

        # ---- demand: XGBoost (fed with Prophet's footfall forecast) vs baselines
        dm = fit_demand(us_train, ff_train, cal_all, h.items)
        fc, _ = forecast_recursive(dm, us_train, pf.set_index("date")["p50"], cal_all, test_dates)
        for iid, test_item in us_test.groupby("item_id"):
            train_item = us_train[us_train["item_id"] == iid]["quantity"]
            f_item = fc[fc["item_id"] == iid].sort_values("date")
            dm_rows.append(pd.DataFrame({
                "date": test_item["date"].to_numpy(), "fold": fold, "item_id": iid,
                "actual": test_item["quantity"].to_numpy(),
                "p10": f_item["p10"].to_numpy(), "p50": f_item["p50"].to_numpy(), "p90": f_item["p90"].to_numpy(),
                "seasonal_naive": seasonal_naive(train_item, len(test_item)),
                "moving_avg_28": moving_average(train_item, len(test_item)),
            }))

    return BacktestOutput(pd.concat(ff_rows, ignore_index=True), pd.concat(dm_rows, ignore_index=True))


def summarise(bt: BacktestOutput, items: pd.DataFrame) -> pd.DataFrame:
    """Turn raw backtest predictions into score rows (one per target, level, key and method)."""
    rows = []

    def add(target, level, key, method, actual, pred, sigma=None, coverage=None):
        rows.append({"target": target, "level": level, "key": key, "method": method,
                     "wape": wape(actual, pred), "bias": bias(actual, pred), "n_points": len(actual),
                     "sigma_error": sigma, "interval_coverage": coverage})

    f = bt.footfall
    add("footfall", "overall", "all", "prophet", f["actual"], f["prophet_p50"],
        coverage=interval_coverage(f["actual"], f["prophet_p10"], f["prophet_p90"]))
    add("footfall", "overall", "all", "seasonal_naive", f["actual"], f["seasonal_naive"])
    add("footfall", "overall", "all", "moving_avg_28", f["actual"], f["moving_avg_28"])

    d = bt.demand.merge(items[["id", "sku", "department_code"]], left_on="item_id", right_on="id")
    groups = [("overall", "all", d)]
    groups += [("department", dept, g) for dept, g in d.groupby("department_code")]
    groups += [("item", sku, g) for sku, g in d.groupby("sku")]
    for level, key, g in groups:
        # sigma_error is only meaningful per item (units differ between items).
        sigma = float((g["actual"] - g["p50"]).std()) if level == "item" else None
        add("demand", level, key, "xgboost", g["actual"], g["p50"], sigma=sigma,
            coverage=interval_coverage(g["actual"], g["p10"], g["p90"]))
        add("demand", level, key, "seasonal_naive", g["actual"], g["seasonal_naive"])
        add("demand", level, key, "moving_avg_28", g["actual"], g["moving_avg_28"])
    return pd.DataFrame(rows)
