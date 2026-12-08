"""Phase 3 tests: slide 5 reproduction, formulas, plan, entropy and learned weights."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from inventory_ai import config
from inventory_ai.inventory import formulas as f
from inventory_ai.inventory.priority import (
    CRITERIA, blend_alpha, compute_weights, criteria_table, entropy_weights, learned_weights,
    rank_shortages, synthetic_decisions,
)
from inventory_ai.inventory.simulate import PlanInputs, compute_plan, manual_what_if


# ------------------------------------------------------------ slide 5 (must match the deck exactly)

def test_slide5_manual_mode_reproduces_the_deck():
    t = manual_what_if(attendance_pct=20, lead_time_delay_days=2).set_index("department")
    assert t["whatif_daily_demand"].to_dict() == {"Food Court": 396, "Housekeeping": 312, "Facility Maintenance": 84}
    assert t["base_reorder_point"].to_dict() == {"Food Court": 1900, "Housekeeping": 1220, "Facility Maintenance": 590}
    assert t["whatif_reorder_point"].to_dict() == {"Food Court": 3022, "Housekeeping": 2052,
                                                   "Facility Maintenance": 856}
    assert t["whatif_order_qty"].to_dict() == {"Food Court": 1422, "Housekeeping": 902, "Facility Maintenance": 336}
    assert list(t.index) == ["Food Court", "Housekeeping", "Facility Maintenance"]   # slide's shortage ranking


# ------------------------------------------------------------ formulas

def test_lead_time_demand_constant_equals_sum_of_forecasts():
    assert f.lead_time_demand(396, 7) == 2772
    assert f.lead_time_demand([396] * 10, 7) == pytest.approx(2772)
    assert f.lead_time_demand([300, 300, 700, 999], 3) == 1300
    with pytest.raises(ValueError):
        f.lead_time_demand([1, 2], 3)


def test_z_values_and_safety_stock_example():
    assert f.z_value(0.95) == pytest.approx(1.645, abs=1e-3)
    assert f.z_value(0.98) == pytest.approx(2.054, abs=1e-3)
    assert f.safety_stock(2.054, 5, 60, 330, 1.1) == pytest.approx(795, abs=1)
    assert f.safety_stock(1.645, 5, 0, 330, 0) == 0   # no uncertainty -> no safety stock


def test_order_quantity_rounding_and_moq():
    assert f.order_quantity(3022, 1600) == 1422
    assert f.order_quantity(3022, 1600, pack_size=50, moq=500) == 1450
    assert f.order_quantity(1700, 1600, pack_size=50, moq=500) == 500       # MOQ wins
    assert f.order_quantity(1500, 1600, pack_size=50, moq=500) == 0         # enough stock
    assert f.order_quantity(330 * 1.2 * 7 + 250, 1600) == 1422             # float noise not rounded up


def test_dates_and_cover():
    assert f.order_by_date(date(2026, 12, 18), 7) == date(2026, 12, 11)
    assert f.days_of_cover(1600, 400) == 4
    assert f.available_stock(1200, 400) == 1600


# ------------------------------------------------------------ data-driven plan (no database)

def _inputs(on_hand=500.0, sigma=10.0):
    items = pd.DataFrame([{"id": 1, "sku": "X1", "name": "Test", "department_code": "FC", "unit": "pcs",
                           "unit_cost": 10.0, "pack_size": 10, "moq": 20, "criticality": 5,
                           "stockout_penalty": 60.0, "supplier_id": 1, "on_hand": on_hand, "in_transit": 0.0}])
    dates = pd.date_range("2026-12-08", periods=28)
    p50 = [100.0] * 10 + [300.0] * 3 + [100.0] * 15      # an "event" on days 11-13
    fc = pd.DataFrame({"item_id": 1, "date": dates, "p10": 0.0, "p50": p50, "p90": 0.0})
    lead = pd.DataFrame({"supplier_id": [1], "mean": [4.2], "std": [1.0]})
    return PlanInputs(items, fc, lead, {"X1": sigma}, date(2026, 12, 7))


def test_plan_applies_the_formulas():
    row = compute_plan(_inputs()).iloc[0]
    assert row["lead_time_days"] == 5                     # 4.2 days rounded up
    assert row["lead_time_demand"] == 500                 # 5 days x 100
    z = f.z_value(config.DEFAULT_SERVICE_LEVELS["FC"])
    assert row["safety_stock"] == pytest.approx(f.safety_stock(z, 5, 10, 100, 1.0), abs=0.1)
    assert row["reorder_point"] == pytest.approx(row["lead_time_demand"] + row["safety_stock"], abs=0.2)
    assert row["order_qty"] % 10 == 0 and row["order_qty"] >= row["reorder_point"] - 500
    assert row["order_by"] == row["required_by"] - pd.Timedelta(days=5)


def test_lead_time_delay_and_plan_date_change_the_window():
    base = compute_plan(_inputs()).iloc[0]
    delayed = compute_plan(_inputs(), lead_time_delay_days=2).iloc[0]
    assert delayed["lead_time_demand"] == 700
    later = compute_plan(_inputs(on_hand=2000), plan_offset_days=7).iloc[0]
    assert later["available"] == 2000 - 700               # 7 days of forecast used before the plan date
    assert later["lead_time_demand"] == 100 * 3 + 300 * 2  # window days 8-12 includes the event
    assert base["plan_date"] == date(2026, 12, 7)


# ------------------------------------------------------------ entropy weights

def test_entropy_hand_example_constant_criterion_gets_zero():
    crit = pd.DataFrame({"shortage_ratio": [0.2, 0.2, 0.2], "urgency": [1.0, 2.0, 3.0],
                         "criticality": [5.0, 5.0, 5.0], "stockout_cost": [100.0, 100.0, 100.0]})
    res = entropy_weights(crit)
    assert res.weights["urgency"] == pytest.approx(1.0)
    assert res.weights[["shortage_ratio", "criticality", "stockout_cost"]].sum() == pytest.approx(0)
    assert res.entropy["urgency"] == pytest.approx(0.579, abs=1e-3)


def test_entropy_weights_sum_to_one_and_are_non_negative():
    rng = np.random.default_rng(1)
    crit = pd.DataFrame(rng.random((12, 4)) * [1, 3, 5, 10000], columns=CRITERIA)
    w = entropy_weights(crit).weights
    assert w.sum() == pytest.approx(1.0) and (w >= 0).all()


def test_entropy_with_one_shortage_uses_equal_weights():
    crit = pd.DataFrame([[0.5, 1.0, 3.0, 100.0]], columns=CRITERIA)
    res = entropy_weights(crit)
    assert (res.weights == 0.25).all() and "equal weights" in res.note


# ------------------------------------------------------------ learned weights and blending

def test_learned_weights_recover_the_hidden_preference():
    lr = learned_weights(synthetic_decisions(120))
    assert lr.weights is not None
    assert (lr.weights >= 0).all() and lr.weights.sum() == pytest.approx(1.0)
    # The synthetic manager cares most about urgency, then criticality.
    assert set(lr.weights.nlargest(2).index) == {"urgency", "criticality"}


def test_too_few_decisions_means_entropy_only():
    lr = learned_weights(synthetic_decisions(120).head(29))
    assert lr.weights is None
    crit = pd.DataFrame(np.random.default_rng(2).random((5, 4)), columns=CRITERIA)
    w = compute_weights(crit, synthetic_decisions(120).head(29))
    assert w.source == "entropy" and w.alpha == 0


def test_blend_alpha_rule():
    assert [blend_alpha(n) for n in (0, 29, 30, 60, 120)] == [0, 0, 0.3, 0.6, 0.8]


def test_ranking_puts_the_worst_shortage_first():
    plan = pd.DataFrame({
        "sku": ["A", "B"], "order_qty": [900.0, 10.0], "reorder_point": [1000.0, 1000.0],
        "lead_time_days": [7, 2], "days_of_cover": [1.0, 10.0], "criticality": [5, 1],
        "shortage_units": [900.0, 10.0], "stockout_penalty": [50.0, 5.0],
    })
    crit = criteria_table(plan)
    ranked = rank_shortages(crit, pd.Series(0.25, index=CRITERIA))
    assert list(ranked["sku"]) == ["A", "B"] and ranked["priority_score"].iloc[0] == pytest.approx(1.0)


# ------------------------------------------------------------ what-if on the real trained models

def _models_trained() -> bool:
    return any(config.MODELS_DIR.glob("demand_xgb_v*")) and any(config.MODELS_DIR.glob("footfall_prophet_v*"))


@pytest.mark.skipif(not _models_trained(), reason="run scripts/seed.py and scripts/train.py first")
def test_what_if_reruns_the_models_consistently():
    from inventory_ai.db.session import engine
    from inventory_ai.inventory.simulate import WhatIf, run_what_if, scenario_forecasts

    stored = pd.read_sql("SELECT item_id, date, p50 FROM forecasts WHERE kind='demand'", engine, parse_dates=["date"])
    rerun, _ = scenario_forecasts(engine, WhatIf())
    merged = stored.merge(rerun, on=["item_id", "date"])
    np.testing.assert_allclose(merged["p50_x"], merged["p50_y"], rtol=1e-6)   # no change -> same numbers

    on = run_what_if(engine, WhatIf(plan_offset_days=7)).plan.set_index("sku")
    off = run_what_if(engine, WhatIf(convention_on=False, plan_offset_days=7)).plan.set_index("sku")
    assert off.loc["FC01", "lead_time_demand"] < on.loc["FC01", "lead_time_demand"]
    base = run_what_if(engine, WhatIf()).plan["lead_time_demand"].sum()
    more = run_what_if(engine, WhatIf(attendance_pct=20)).plan["lead_time_demand"].sum()
    assert more > base                                                          # +20% visitors -> more demand
