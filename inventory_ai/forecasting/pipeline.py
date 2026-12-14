"""The nightly batch job: backtest, retrain, forecast, save. Run by scripts/train.py.

Why this file exists (scalability): heavy work (training, 28-day forecasts for
every item) happens ONCE here, and the results go into the `forecasts` table.
The UI and the API only read that table, so a page load never trains a model
and stays fast however many users there are.

Steps:
  1. walk-forward backtest (4 folds)  -> backtest_results (incl. sigma_d per item)
                                         and past_forecasts (day by day, for the graph)
  2. train Prophet on all footfall    -> forecast the next 28 days of footfall
  3. train XGBoost P10/P50/P90        -> forecast the next 28 days of every item
  4. save model files under models/<version>/ and register them in model_versions
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from prophet.serialize import model_to_json
from sqlalchemy import delete, func, insert, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from inventory_ai import config
from inventory_ai.db.models import BacktestResult, Base, Forecast, ModelVersion, PastForecast
from inventory_ai.forecasting.backtest import BacktestOutput, run_backtest, summarise
from inventory_ai.forecasting.dataset import calendar_features, load_history
from inventory_ai.forecasting.demand import FEATURES, QUANTILES, XGB_PARAMS, fit_demand, forecast_recursive
from inventory_ai.forecasting.explain import global_importance
from inventory_ai.forecasting.footfall import fit_footfall, predict_footfall


@dataclass
class TrainingReport:
    footfall_version: str
    demand_version: str
    scores: pd.DataFrame          # backtest summary
    footfall_forecast: pd.DataFrame
    demand_forecast: pd.DataFrame


def _next_version(session: Session, name: str) -> str:
    """demand_xgb_v1, demand_xgb_v2, ... one more than the highest version in the database OR on disk,
    so a re-seeded database never reuses (and overwrites) an older model folder."""
    n_db = session.scalar(select(func.count()).select_from(ModelVersion).where(ModelVersion.name == name))
    on_disk = [int(p.name.split("_v")[1].split("_")[0]) for p in config.MODELS_DIR.glob(f"{name}_v*")]
    return f"{name}_v{max([n_db, *on_disk]) + 1}"


def footfall_components(prophet, h, horizon: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict[str, float]]:
    """Save Prophet's breakdown so the what-if simulator can switch events on/off without retraining.

    In multiplicative mode: footfall = trend x (1 + multiplicative_terms), and
    multiplicative_terms = weekly + yearly + one term per event type. Removing an
    event = subtracting its term; adding one = adding its learned effect.
    """
    dates = pd.date_range(h.footfall["date"].min(), horizon[-1])
    pred = prophet.predict(pd.DataFrame({"ds": dates})).set_index("ds")
    event_cols = [c for c in pred.columns if c.startswith("convention_day_") and not c.endswith(("_lower", "_upper"))]
    event_cols += ["cinema_release"] if "cinema_release" in pred.columns else []

    effects: dict[str, float] = {}
    hist = pred.loc[: h.footfall["date"].max()]
    for c in event_cols:
        if c.startswith("convention_day_"):
            nonzero = hist[c][hist[c] != 0]
            effects[c] = float(nonzero.median()) if len(nonzero) else 0.0
    releases = h.calendar.loc[h.calendar["kind"] == "cinema_release", "date"]
    for k in range(3):   # effect on the release day (+0) and the two days after
        days = [d + pd.Timedelta(days=k) for d in releases if d + pd.Timedelta(days=k) in hist.index]
        effects[f"cinema_release_+{k}"] = float(hist.loc[days, "cinema_release"].median()) if days else 0.0

    comp = pred.loc[horizon, ["trend", "multiplicative_terms", *event_cols]].reset_index(names="date")
    return comp, effects


def save_past_forecasts(s: Session, bt: BacktestOutput, ff_version: str, dm_version: str) -> None:
    """Keep the backtest day by day (forecast and actual), replacing the rows of the previous run."""
    rows = [{"kind": "footfall", "item_id": None, "date": r.date.date(), "fold": r.fold, "actual": r.actual,
             "p10": r.prophet_p10, "p50": r.prophet_p50, "p90": r.prophet_p90, "model_version": ff_version}
            for r in bt.footfall.itertuples()]
    rows += [{"kind": "demand", "item_id": int(r.item_id), "date": r.date.date(), "fold": r.fold, "actual": r.actual,
              "p10": r.p10, "p50": r.p50, "p90": r.p90, "model_version": dm_version}
             for r in bt.demand.itertuples()]
    s.execute(delete(PastForecast))
    s.execute(insert(PastForecast), rows)


def run_training(engine: Engine, n_folds: int = 4) -> TrainingReport:
    Base.metadata.create_all(engine)     # creates the Phase 2 tables on an older database
    h = load_history(engine)
    last_day = h.footfall["date"].max()
    horizon = pd.date_range(last_day + pd.Timedelta(days=1), periods=config.FORECAST_HORIZON_DAYS, freq="D")
    cal = calendar_features(h.calendar, pd.date_range(h.footfall["date"].min(), horizon[-1]))
    now = datetime.now().replace(microsecond=0)

    # 1. backtest
    bt = run_backtest(h, n_folds=n_folds)
    scores = summarise(bt, h.items)

    # 2-3. final models on all history, then forecast the horizon
    prophet = fit_footfall(h.footfall, h.calendar)
    ff_fc = predict_footfall(prophet, horizon)
    demand = fit_demand(h.usage, h.footfall, cal, h.items)
    dm_fc, horizon_features = forecast_recursive(demand, h.usage, ff_fc.set_index("date")["p50"], cal, horizon)

    with Session(engine) as s:
        ff_version = _next_version(s, "footfall_prophet")
        dm_version = _next_version(s, "demand_xgb")

        # 4. save model files
        ff_dir = config.MODELS_DIR / f"{ff_version}_{now:%Y-%m-%d}"
        dm_dir = config.MODELS_DIR / f"{dm_version}_{now:%Y-%m-%d}"
        ff_dir.mkdir(parents=True, exist_ok=True)
        dm_dir.mkdir(parents=True, exist_ok=True)
        (ff_dir / "model.json").write_text(model_to_json(prophet))
        components, effects = footfall_components(prophet, h, horizon)
        components.to_csv(ff_dir / "components.csv", index=False)
        (ff_dir / "meta.json").write_text(json.dumps({"event_effects": effects}, indent=2))
        for q, m in demand.models.items():
            m.save_model(dm_dir / f"{q}.json")
        horizon_features.to_csv(dm_dir / "horizon_features.csv", index=False)
        meta = {
            "features": FEATURES, "quantiles": QUANTILES, "params": XGB_PARAMS,
            "scales": {str(k): float(v) for k, v in demand.scales.items()},
            "items": demand.items.to_dict(orient="records"),
            "train_end": str(last_day.date()),
            "feature_importance": global_importance(demand.models["p50"], horizon_features),
        }
        (dm_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

        s.add(ModelVersion(name="footfall_prophet", version=ff_version, trained_at=now, train_end=last_day.date(),
                           path=str(ff_dir.relative_to(config.ROOT_DIR)),
                           params=json.dumps({"seasonality_mode": "multiplicative", "yearly_fourier": 6,
                                              "interval_width": 0.8})))
        s.add(ModelVersion(name="demand_xgb", version=dm_version, trained_at=now, train_end=last_day.date(),
                           path=str(dm_dir.relative_to(config.ROOT_DIR)), params=json.dumps(XGB_PARAMS)))

        # Forecast table holds only the latest run (older versions stay in model_versions).
        s.execute(delete(Forecast))
        rows = [{"kind": "footfall", "item_id": None, "date": r.date.date(), "p10": r.p10, "p50": r.p50,
                 "p90": r.p90, "model_version": ff_version, "created_at": now} for r in ff_fc.itertuples()]
        rows += [{"kind": "demand", "item_id": int(r.item_id), "date": r.date.date(), "p10": r.p10,
                  "p50": r.p50, "p90": r.p90, "model_version": dm_version, "created_at": now}
                 for r in dm_fc.itertuples()]
        s.execute(insert(Forecast), rows)

        score_rows = scores.replace({np.nan: None}).to_dict(orient="records")
        for r in score_rows:
            r["model_version"] = ff_version if r["target"] == "footfall" else dm_version
        s.execute(insert(BacktestResult), score_rows)
        save_past_forecasts(s, bt, ff_version, dm_version)
        s.commit()

    return TrainingReport(ff_version, dm_version, scores, ff_fc, dm_fc)
