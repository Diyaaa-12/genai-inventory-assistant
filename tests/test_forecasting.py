"""Phase 2 tests: metrics, time-based splitting (no leakage), baselines, lead time, quantile forecasts, SHAP."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sqlalchemy.orm import Session

from inventory_ai.data.generate import generate
from inventory_ai.db.models import Base, PastForecast
from inventory_ai.db.session import make_engine
from inventory_ai.forecasting.backtest import (
    BacktestOutput, fold_origins, moving_average, run_backtest, seasonal_naive, time_split,
)
from inventory_ai.forecasting.dataset import History, calendar_features
from inventory_ai.forecasting.demand import FEATURES, fit_demand, forecast_recursive
from inventory_ai.forecasting.explain import _explainer
from inventory_ai.forecasting.lead_time import lead_time_stats
from inventory_ai.forecasting.metrics import interval_coverage, wape
from inventory_ai.forecasting.pipeline import save_past_forecasts

SMALL_ITEMS = [1, 8, 15]   # one item per department keeps the tests fast


@pytest.fixture(scope="module")
def small_history() -> History:
    d = generate()
    items = d.items[d.items["id"].isin(SMALL_ITEMS)][["id", "sku", "name", "department_code"]]
    return History(
        footfall=d.footfall[["date", "total"]],
        usage=d.usage[d.usage["item_id"].isin(SMALL_ITEMS)][["date", "item_id", "quantity"]],
        calendar=d.calendar, items=items.reset_index(drop=True),
        deliveries=d.deliveries, suppliers=d.suppliers,
    )


def test_wape_worked_example():
    assert wape([100, 200], [110, 180]) == pytest.approx(0.10)
    assert interval_coverage([1, 5, 9], [0, 0, 0], [6, 6, 6]) == pytest.approx(2 / 3)


def test_time_split_has_no_overlap():
    df = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=100)})
    for origin in fold_origins(df["date"].max(), n_folds=3, days=28):
        train, test = time_split(df, origin, 28)
        assert train["date"].max() < test["date"].min()
        assert len(test) <= 28


def test_baselines():
    history = pd.Series([1, 2, 3, 4, 5, 6, 7] * 4, dtype=float)
    assert list(seasonal_naive(history, 9)) == [1, 2, 3, 4, 5, 6, 7, 1, 2]
    assert moving_average(history, 3)[0] == pytest.approx(4.0)


def test_calendar_features_number_convention_days(small_history):
    cal = small_history.calendar
    feats = calendar_features(cal, pd.date_range("2026-12-17", "2026-12-21"))
    assert list(feats["convention_day"]) == [0, 1, 2, 3, 0]
    assert list(feats["cinema_day"])[1:4] == [1, 2, 3]   # release on Fri 18 Dec + opening weekend


def test_lead_time_stats_by_hand():
    deliveries = pd.DataFrame({
        "supplier_id": [1, 1, 1, 1], "item_id": [1, 2, 1, 1],
        "order_date": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-02-01", "2026-03-01"]),
        "delivered_date": pd.to_datetime(["2026-01-05", "2026-01-05", "2026-02-07", "2026-03-06"]),
    })
    suppliers = pd.DataFrame({"id": [1], "name": ["S"], "department_code": ["FC"], "quoted_lead_time_days": [4]})
    row = lead_time_stats(deliveries, suppliers).iloc[0]
    assert row["n_orders"] == 3            # the two rows of the consolidated Jan order count once
    assert row["mean"] == pytest.approx(5.0)   # lead times 4, 6, 5


def test_backtest_does_not_see_the_future(small_history):
    """Change every actual value inside the test window: the forecasts must not change."""
    bt1 = run_backtest(small_history, n_folds=1, fold_days=14)
    origin = fold_origins(small_history.footfall["date"].max(), 1, 14)[0]
    tampered = History(**{**small_history.__dict__})
    tampered.usage = small_history.usage.copy()
    tampered.usage.loc[tampered.usage["date"] > origin, "quantity"] *= 10
    tampered.footfall = small_history.footfall.copy()
    tampered.footfall.loc[tampered.footfall["date"] > origin, "total"] *= 10
    bt2 = run_backtest(tampered, n_folds=1, fold_days=14)
    np.testing.assert_allclose(bt1.demand["p50"], bt2.demand["p50"])
    np.testing.assert_allclose(bt1.footfall["prophet_p50"], bt2.footfall["prophet_p50"])


def test_past_forecasts_are_saved_day_by_day_and_replaced():
    """Saving twice must not duplicate rows: the table holds only the latest backtest."""
    days = pd.to_datetime(["2026-12-06", "2026-12-07"])
    bt = BacktestOutput(
        footfall=pd.DataFrame({"date": days, "fold": 1, "actual": [100, 200], "prophet_p10": [80, 150],
                               "prophet_p50": [110, 190], "prophet_p90": [130, 220]}),
        demand=pd.DataFrame({"date": days, "fold": 1, "item_id": 1, "actual": [10, 20], "p10": [8, 15],
                             "p50": [11, 19], "p90": [13, 22]}))
    engine = make_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        save_past_forecasts(s, bt, "ff_v1", "dm_v1")
        save_past_forecasts(s, bt, "ff_v2", "dm_v2")
        s.commit()
        rows = s.query(PastForecast).order_by(PastForecast.kind, PastForecast.date).all()
    assert [(r.kind, r.item_id, r.actual, r.p50, r.model_version) for r in rows] == [
        ("demand", 1, 10, 11, "dm_v2"), ("demand", 1, 20, 19, "dm_v2"),
        ("footfall", None, 100, 110, "ff_v2"), ("footfall", None, 200, 190, "ff_v2")]


@pytest.fixture(scope="module")
def small_model(small_history):
    h = small_history
    cal = calendar_features(h.calendar, pd.date_range(h.footfall["date"].min(), h.calendar["date"].max()))
    model = fit_demand(h.usage, h.footfall, cal, h.items)
    dates = pd.date_range(h.footfall["date"].max() + pd.Timedelta(days=1), periods=10)
    ff = pd.Series(12000.0, index=dates)
    fc, feats = forecast_recursive(model, h.usage, ff, cal, dates)
    return model, fc, feats


def test_quantile_forecasts_are_ordered_and_non_negative(small_model):
    _, fc, _ = small_model
    assert len(fc) == 10 * len(SMALL_ITEMS)
    assert (fc["p10"] >= 0).all()
    assert (fc["p10"] <= fc["p50"]).all() and (fc["p50"] <= fc["p90"]).all()


def test_shap_contributions_add_up_to_the_prediction(small_model):
    model, _, feats = small_model
    p50 = model.models["p50"]
    exp = _explainer(p50)
    values = exp.shap_values(feats[FEATURES])
    reconstructed = np.ravel(exp.expected_value)[0] + values.sum(axis=1)
    np.testing.assert_allclose(reconstructed, p50.predict(feats[FEATURES]), rtol=1e-3, atol=1e-3)
