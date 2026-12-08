"""Parameter 2: daily item demand, forecast with ONE global XGBoost model per quantile.

Why XGBoost: demand depends on many external, tabular features (footfall,
weekday, events, recent usage). Gradient-boosted trees handle that well,
capture interactions (e.g. "convention day AND Food Court") without us
writing them by hand, and train in seconds.

Why one GLOBAL model (all 21 items together) instead of 21 models: items share
patterns (weekends, events), so each item learns from the others; and 1 model
scales to thousands of SKUs where 1,000 separate models would not.
To put a paper cup (about 970/day) and a kg of grease (about 3/day) on the same
scale, the target and lag features are divided by each item's average usage
("scale"), and predictions are multiplied back.

Why quantiles: three models are trained with the pinball (quantile) loss,
objective "reg:quantileerror", for P10, P50 and P90. P50 is the median forecast
used for lead-time demand; P10-P90 is the confidence range the deck promises.

Lags and the multi-day horizon: lag_7 is only known 7 days ahead. For later days
we forecast RECURSIVELY: each day's P50 is appended to the series and used as a
lag for the following days. The backtest uses the same recursion, so its error
is honest about this.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from inventory_ai import config

QUANTILES = {"p10": 0.10, "p50": 0.50, "p90": 0.90}

FEATURES = [
    "footfall",        # visitors that day (actual when training, Prophet P50 when forecasting)
    "dow",             # day of week 0=Mon..6=Sun
    "is_weekend",
    "month",
    "is_festival",
    "convention_day",  # 0 none, 1..3
    "cinema_day",      # 0 none, 1..3
    "department",      # categorical
    "item",            # categorical (SKU)
    "lag_7", "lag_14",       # scaled usage 7 and 14 days earlier
    "rmean_7", "rmean_28",   # scaled average usage of the previous 7 / 28 days
]

# Fixed, documented settings (no tuning: tuning would need another time-based validation split).
XGB_PARAMS = dict(
    n_estimators=400, learning_rate=0.05, max_depth=6,
    subsample=0.8, colsample_bytree=0.8,          # randomness against overfitting
    tree_method="hist", enable_categorical=True,  # native handling of department/item columns
    random_state=config.RANDOM_SEED,
)


@dataclass
class DemandModel:
    """The three trained quantile models plus what is needed to use them."""
    models: dict[str, XGBRegressor]
    scales: pd.Series          # item_id -> average daily usage in the training data
    items: pd.DataFrame        # id, sku, department_code
    train_end: pd.Timestamp


def _categoricals(df: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Fix the category lists so training and forecasting use identical codes."""
    df["department"] = pd.Categorical(df["department"], categories=list(config.DEPARTMENTS))
    df["item"] = pd.Categorical(df["item"], categories=sorted(items["sku"]))
    return df


def build_training_frame(usage: pd.DataFrame, footfall: pd.DataFrame, cal_feats: pd.DataFrame,
                         items: pd.DataFrame, scales: pd.Series) -> pd.DataFrame:
    """One row per (item, day) with all FEATURES and the target `y` (scaled usage)."""
    df = usage.merge(items[["id", "sku", "department_code"]], left_on="item_id", right_on="id")
    df = df.sort_values(["item_id", "date"]).reset_index(drop=True)
    df["y"] = df["quantity"] / df["item_id"].map(scales)

    g = df.groupby("item_id")["y"]
    df["lag_7"] = g.shift(7)
    df["lag_14"] = g.shift(14)
    # shift(1) first: a rolling mean for day t must use days before t only (no peeking at t).
    df["rmean_7"] = g.transform(lambda s: s.shift(1).rolling(7).mean())
    df["rmean_28"] = g.transform(lambda s: s.shift(1).rolling(28).mean())

    df["footfall"] = df["date"].map(footfall.set_index("date")["total"])
    df = df.join(cal_feats, on="date")
    df["dow"] = df["date"].dt.day_of_week
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["month"] = df["date"].dt.month
    df["department"] = df["department_code"]
    df["item"] = df["sku"]
    df = df.dropna(subset=["lag_14", "rmean_28"])   # the first 28 days have no full history
    return _categoricals(df, items)


def fit_demand(usage: pd.DataFrame, footfall: pd.DataFrame, cal_feats: pd.DataFrame,
               items: pd.DataFrame) -> DemandModel:
    """Train the P10, P50 and P90 models on all rows up to the last date in `usage`.

    Training uses ACTUAL footfall (the true relationship between visitors and usage).
    At forecast time the Prophet forecast is used instead, and the backtest measures
    the combined error of both models.
    """
    scales = usage.groupby("item_id")["quantity"].mean().clip(lower=1e-6)
    train = build_training_frame(usage, footfall, cal_feats, items, scales)
    models = {}
    for name, alpha in QUANTILES.items():
        m = XGBRegressor(objective="reg:quantileerror", quantile_alpha=alpha, **XGB_PARAMS)
        m.fit(train[FEATURES], train["y"])
        models[name] = m
    return DemandModel(models, scales, items[["id", "sku", "department_code"]].copy(), usage["date"].max())


def forecast_recursive(model: DemandModel, usage: pd.DataFrame, footfall_forecast: pd.Series,
                       cal_feats: pd.DataFrame, dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast every item for `dates` (consecutive days right after `usage` ends).

    footfall_forecast: date -> forecast footfall (Prophet P50).
    Returns (forecasts with date, item_id, p10, p50, p90; the feature rows used, for SHAP).
    """
    items = model.items
    # Scaled history per item; predictions get appended as we go.
    series = {
        iid: list(grp.sort_values("date")["quantity"] / model.scales[iid])
        for iid, grp in usage.groupby("item_id")
    }
    out_rows, feat_rows = [], []
    for d in dates:
        rows = []
        for _, it in items.iterrows():
            s = series[it["id"]]
            rows.append({
                "date": d, "item_id": it["id"],
                "footfall": float(footfall_forecast[d]),
                "dow": d.day_of_week, "is_weekend": int(d.day_of_week >= 5), "month": d.month,
                "is_festival": int(cal_feats.loc[d, "is_festival"]),
                "convention_day": int(cal_feats.loc[d, "convention_day"]),
                "cinema_day": int(cal_feats.loc[d, "cinema_day"]),
                "department": it["department_code"], "item": it["sku"],
                "lag_7": s[-7], "lag_14": s[-14],
                "rmean_7": float(np.mean(s[-7:])), "rmean_28": float(np.mean(s[-28:])),
            })
        X = _categoricals(pd.DataFrame(rows), items)
        preds = np.column_stack([model.models[q].predict(X[FEATURES]) for q in QUANTILES])
        preds = np.sort(np.clip(preds, 0, None), axis=1)   # never negative; P10 <= P50 <= P90
        for i, row in X.iterrows():
            iid = row["item_id"]
            series[iid].append(preds[i, 1])                  # P50 becomes history for later lags
            scale = model.scales[iid]
            out_rows.append({"date": d, "item_id": iid, "p10": preds[i, 0] * scale,
                             "p50": preds[i, 1] * scale, "p90": preds[i, 2] * scale})
        feat_rows.append(X)
    return pd.DataFrame(out_rows), pd.concat(feat_rows, ignore_index=True)
