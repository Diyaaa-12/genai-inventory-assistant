"""Explain demand forecasts with SHAP: "why is demand for takeaway boxes high on 18 Dec?"

Why SHAP: for one prediction it splits the forecast into a base value (the
model's average output) plus one contribution per feature, and the parts add up
exactly to the prediction. Example: base 1.0 + convention_day +0.25 +
footfall +0.12 + ... = 1.42 x the item's average daily usage.
We use TreeExplainer, which computes these exactly for tree models.

Contributions are computed on the scaled target (usage / item average) and
multiplied by the item's scale, so they are shown in real units.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from xgboost import XGBRegressor

from inventory_ai import config
from inventory_ai.forecasting.demand import FEATURES
from inventory_ai.forecasting.store import latest_model_dir


def _explainer(model: XGBRegressor) -> shap.TreeExplainer:
    return shap.TreeExplainer(model)


def global_importance(model: XGBRegressor, X: pd.DataFrame) -> dict[str, float]:
    """Mean |SHAP value| per feature over the rows in X: how much each feature moves forecasts overall."""
    values = _explainer(model).shap_values(X[FEATURES])
    imp = np.abs(values).mean(axis=0)
    return {f: round(float(v), 4) for f, v in sorted(zip(FEATURES, imp), key=lambda t: -t[1])}


@dataclass
class Explanation:
    sku: str
    date: str
    base_units: float          # average forecast before looking at this day's features
    forecast_units: float      # base + sum of contributions = the P50 forecast
    contributions: pd.DataFrame  # feature, value, contribution_units (largest effect first)


def explain_forecast(sku: str, date: str, model_dir: Path | None = None) -> Explanation:
    """SHAP explanation of the P50 forecast for one item on one future date."""
    model_dir = model_dir or latest_model_dir("demand_xgb")
    meta = json.loads((model_dir / "meta.json").read_text())
    model = XGBRegressor()
    model.load_model(model_dir / "p50.json")

    feats = pd.read_csv(model_dir / "horizon_features.csv", parse_dates=["date"])
    row = feats[(feats["item"] == sku) & (feats["date"] == pd.Timestamp(date))]
    if row.empty:
        raise ValueError(f"No forecast for {sku} on {date} (forecast dates: "
                         f"{feats['date'].min():%Y-%m-%d} to {feats['date'].max():%Y-%m-%d})")
    skus = sorted(i["sku"] for i in meta["items"])
    row = row.copy()
    row["department"] = pd.Categorical(row["department"], categories=list(config.DEPARTMENTS))
    row["item"] = pd.Categorical(row["item"], categories=skus)

    item_id = str(int(row["item_id"].iloc[0]))
    scale = meta["scales"][item_id]
    exp = _explainer(model)
    values = exp.shap_values(row[FEATURES])[0]
    base = float(np.ravel(exp.expected_value)[0])

    contrib = pd.DataFrame({
        "feature": FEATURES,
        "value": [row[f].iloc[0] for f in FEATURES],
        "contribution_units": values * scale,
    }).sort_values("contribution_units", key=np.abs, ascending=False).reset_index(drop=True)
    return Explanation(sku, str(pd.Timestamp(date).date()), base * scale,
                       (base + values.sum()) * scale, contrib)
