"""Find and load the saved model files written by the training pipeline.

Why this file exists: the SHAP page and the what-if simulator both need the
trained models back from disk; this keeps the "where are the files" logic in one place.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from xgboost import XGBRegressor

from inventory_ai import config
from inventory_ai.forecasting.demand import QUANTILES, DemandModel


def latest_model_dir(name: str) -> Path:
    """Folder of the newest model called `name` (highest version number), e.g. demand_xgb."""
    dirs = sorted(config.MODELS_DIR.glob(f"{name}_v*"),
                  key=lambda p: int(p.name.split("_v")[1].split("_")[0]))
    if not dirs:
        raise FileNotFoundError(f"No trained {name} model in {config.MODELS_DIR}. Run: python scripts/train.py")
    return dirs[-1]


def load_demand_model(model_dir: Path | None = None) -> DemandModel:
    """Rebuild the DemandModel (three quantile models + item scales) from disk."""
    model_dir = model_dir or latest_model_dir("demand_xgb")
    meta = json.loads((model_dir / "meta.json").read_text())
    models = {}
    for q in QUANTILES:
        m = XGBRegressor()
        m.load_model(model_dir / f"{q}.json")
        models[q] = m
    scales = pd.Series({int(k): v for k, v in meta["scales"].items()})
    items = pd.DataFrame(meta["items"])
    return DemandModel(models, scales, items, pd.Timestamp(meta["train_end"]))


def load_footfall_components(model_dir: Path | None = None) -> tuple[pd.DataFrame, dict[str, float]]:
    """Prophet's breakdown of the horizon forecast, and the learned effect of each event type.

    components: date, trend, multiplicative_terms, plus one column per event type
                (footfall P50 = trend x (1 + multiplicative_terms))
    effects:    e.g. {"convention_day_1": 0.44, ..., "cinema_release_+0": 0.21, ...}
    """
    model_dir = model_dir or latest_model_dir("footfall_prophet")
    comps = pd.read_csv(model_dir / "components.csv", parse_dates=["date"])
    effects = json.loads((model_dir / "meta.json").read_text())["event_effects"]
    return comps, effects
