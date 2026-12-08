"""Inventory plan and what-if simulation.

Why this file exists: it turns forecasts + stock + lead times into the numbers a
manager acts on (reorder point, order quantity, order-by date), and lets them ask
"what if attendance is 20% higher / the supplier is 2 days late / the convention
is cancelled?".

Two modes:
  * Manual mode: the deck's slide 5 inputs (constant daily demand), reproduced exactly.
  * Data-driven mode: per item, using the precomputed P50 forecasts, supplier
    lead-time statistics and backtest error (sigma_d) for safety stock.

For a what-if that changes demand (attendance, events), footfall is rebuilt from
Prophet's saved components and the XGBoost models are re-run, so the change flows
through the same models as the normal forecast. Nothing is retrained.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from inventory_ai import config
from inventory_ai.forecasting.dataset import calendar_features, load_history
from inventory_ai.forecasting.demand import forecast_recursive
from inventory_ai.forecasting.lead_time import lead_time_stats
from inventory_ai.forecasting.store import load_demand_model, load_footfall_components
from inventory_ai.inventory import formulas as f

# ====================================================================== manual mode (slide 5)


@dataclass(frozen=True)
class ManualInput:
    department: str
    daily_demand: float
    lead_time_days: int
    safety_stock: float
    available: float


SLIDE5_INPUTS = [
    ManualInput("Food Court", 330, 5, 250, 1600),
    ManualInput("Housekeeping", 260, 4, 180, 1150),
    ManualInput("Facility Maintenance", 70, 7, 100, 520),
]


def manual_what_if(inputs: list[ManualInput] = SLIDE5_INPUTS, attendance_pct: float = 20,
                   lead_time_delay_days: int = 2) -> pd.DataFrame:
    """Slide 5: reorder point = daily demand x lead time + safety stock, base vs what-if."""
    rows = []
    for m in inputs:
        whatif_daily = m.daily_demand * (1 + attendance_pct / 100)
        whatif_lt = m.lead_time_days + lead_time_delay_days
        base_rp = f.reorder_point(f.lead_time_demand(m.daily_demand, m.lead_time_days), m.safety_stock)
        whatif_rp = f.reorder_point(f.lead_time_demand(whatif_daily, whatif_lt), m.safety_stock)
        rows.append({
            "department": m.department,
            "daily_demand": m.daily_demand, "whatif_daily_demand": round(whatif_daily, 2),
            "lead_time_days": m.lead_time_days, "whatif_lead_time_days": whatif_lt,
            "safety_stock": m.safety_stock, "available": m.available,
            "base_reorder_point": round(base_rp, 2), "whatif_reorder_point": round(whatif_rp, 2),
            "base_order_qty": f.order_quantity(base_rp, m.available),
            "whatif_order_qty": f.order_quantity(whatif_rp, m.available),
        })
    return pd.DataFrame(rows).sort_values("whatif_order_qty", ascending=False).reset_index(drop=True)


# ====================================================================== data-driven mode


@dataclass
class PlanInputs:
    """Everything compute_plan needs, as plain DataFrames (so it can be tested without a database)."""
    items: pd.DataFrame       # id, sku, name, department_code, unit_cost, pack_size, moq, criticality,
                              # stockout_penalty, supplier_id, on_hand, in_transit
    forecasts: pd.DataFrame   # item_id, date, p10, p50, p90 (the horizon, consecutive days)
    lead_times: pd.DataFrame  # supplier_id, mean, std
    sigma_d: dict[str, float]  # sku -> std dev of daily forecast errors (backtest)
    today: date
    forecast_version: str = "unknown"


def load_plan_inputs(engine: Engine) -> PlanInputs:
    """Read stock, precomputed forecasts, lead-time history and backtest errors."""
    items = pd.read_sql(
        "SELECT i.id, i.sku, i.name, i.department_code, i.unit, i.unit_cost, i.pack_size, i.moq, "
        "i.criticality, i.stockout_penalty, i.supplier_id, s.on_hand, s.in_transit "
        "FROM items i JOIN stock_levels s ON s.item_id = i.id ORDER BY i.id", engine)
    forecasts = pd.read_sql("SELECT item_id, date, p10, p50, p90, model_version FROM forecasts "
                            "WHERE kind = 'demand' ORDER BY item_id, date", engine, parse_dates=["date"])
    if forecasts.empty:
        raise RuntimeError("No forecasts in the database. Run: python scripts/train.py")
    version = str(forecasts["model_version"].iloc[0])
    sig = pd.read_sql(text("SELECT key, sigma_error FROM backtest_results WHERE target = 'demand' "
                           "AND level = 'item' AND method = 'xgboost' AND model_version = :v"),
                      engine, params={"v": version})   # bound parameter, never string-formatted SQL
    deliveries = pd.read_sql("SELECT * FROM deliveries", engine, parse_dates=["order_date", "delivered_date"])
    suppliers = pd.read_sql("SELECT * FROM suppliers", engine)
    today = pd.read_sql("SELECT MAX(date) AS d FROM footfall", engine, parse_dates=["d"])["d"].iloc[0].date()
    return PlanInputs(items, forecasts, lead_time_stats(deliveries, suppliers),
                      dict(zip(sig["key"], sig["sigma_error"])), today, version)


def compute_plan(inp: PlanInputs, service_levels: dict[str, float] | None = None,
                 lead_time_delay_days: int = 0, plan_offset_days: int = 0) -> pd.DataFrame:
    """One row per item with every formula's result. Pure function: no database access.

    plan_offset_days: plan as if ordering N days from today. The stock on that day is
    projected as today's available stock minus the forecast usage until then (no other
    deliveries assumed), and the lead-time window starts on that day. With 0 we plan today.
    """
    service_levels = service_levels or config.DEFAULT_SERVICE_LEVELS
    lead = inp.lead_times.set_index("supplier_id")
    rows = []
    for it in inp.items.itertuples():
        fc_all = inp.forecasts[inp.forecasts["item_id"] == it.id].sort_values("date")
        offset = min(plan_offset_days, len(fc_all) - 1)
        used_before = float(fc_all["p50"].iloc[:offset].sum())   # forecast usage until the plan date
        fc = fc_all.iloc[offset:]
        p50 = fc["p50"].tolist()
        lt_mean, lt_std = float(lead.loc[it.supplier_id, "mean"]), float(lead.loc[it.supplier_id, "std"])
        # Whole days of lead time (rounded up: a 5.5-day average means planning for 6) + any what-if delay.
        lt_days = min(math.ceil(lt_mean - f.EPS) + lead_time_delay_days, len(p50))

        ltd = f.lead_time_demand(p50, lt_days)
        d_mean = ltd / lt_days
        level = service_levels[it.department_code]
        sigma_d = inp.sigma_d.get(it.sku, 0.0)
        ss = f.safety_stock(f.z_value(level), lt_days, sigma_d, d_mean, lt_std)
        rp = f.reorder_point(ltd, ss)
        avail = max(0.0, f.available_stock(it.on_hand, it.in_transit) - used_before)
        qty = f.order_quantity(rp, avail, it.pack_size, it.moq)

        # Required-by date: first day projected stock (available - cumulative forecast) drops below
        # safety stock. If that never happens within the horizon, the day after the horizon.
        projected = avail - fc["p50"].cumsum()
        below = fc["date"][projected.to_numpy() < ss]
        required_by = (below.iloc[0] if len(below) else fc["date"].iloc[-1] + pd.Timedelta(days=1)).date()

        rows.append({
            "item_id": it.id, "sku": it.sku, "name": it.name, "department_code": it.department_code,
            "unit": it.unit, "on_hand": it.on_hand, "in_transit": it.in_transit, "available": avail,
            "lead_time_days": lt_days, "lead_time_mean": round(lt_mean, 2), "lead_time_std": round(lt_std, 2),
            "mean_daily_demand": round(d_mean, 2), "sigma_d": round(sigma_d, 2),
            "service_level": level, "z": round(f.z_value(level), 3),
            "lead_time_demand": round(ltd, 1), "safety_stock": round(ss, 1), "reorder_point": round(rp, 1),
            "below_reorder_point": avail < rp,
            "shortage_units": round(max(0.0, rp - avail), 1),
            "order_qty": qty, "order_value": round(qty * it.unit_cost, 2),
            "days_of_cover": round(f.days_of_cover(avail, sum(p50) / len(p50)), 2),
            "required_by": required_by,
            "order_by": f.order_by_date(required_by, lt_days),
            # Overdue: the latest safe order date is already before the plan date.
            "overdue": f.order_by_date(required_by, lt_days) < inp.today + timedelta(days=offset),
            "plan_date": inp.today + timedelta(days=offset),
            "criticality": it.criticality, "stockout_penalty": it.stockout_penalty, "unit_cost": it.unit_cost,
            "pack_size": it.pack_size, "moq": it.moq, "forecast_version": inp.forecast_version,
        })
    return pd.DataFrame(rows)


# ====================================================================== what-if


@dataclass(frozen=True)
class WhatIf:
    """A scenario. The default (all unchanged) is the baseline plan."""
    attendance_pct: float = 0.0          # +20 = 20% more visitors every day of the horizon
    lead_time_delay_days: int = 0        # every supplier is this many days slower
    convention_on: bool = True           # False = cancel conventions in the horizon
    cinema_on: bool = True               # False = no film releases in the horizon
    add_convention_start: date | None = None   # add a new 3-day convention starting on this date
    plan_offset_days: int = 0            # plan as if ordering N days from today (0 = today)

    @property
    def changes_demand(self) -> bool:
        return (self.attendance_pct != 0 or not self.convention_on or not self.cinema_on
                or self.add_convention_start is not None)


def scenario_forecasts(engine: Engine, s: WhatIf) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Demand forecasts and footfall for a scenario -> (forecasts, footfall[date, baseline, scenario]).

    Footfall: Prophet (multiplicative) says footfall = trend x (1 + terms), where terms
    = weekly + yearly + one term per event. Cancelling an event subtracts its term;
    adding a convention adds the effect Prophet learned for convention days 1-3;
    attendance scales the result. XGBoost then re-forecasts demand with the new
    footfall and event features.
    """
    comps, effects = load_footfall_components()
    horizon = pd.DatetimeIndex(comps["date"])
    terms = comps["multiplicative_terms"].to_numpy().copy()
    baseline_ff = comps["trend"].to_numpy() * (1 + terms)

    h = load_history(engine)
    cal = calendar_features(h.calendar, pd.date_range(h.footfall["date"].min(), horizon[-1]))
    conv_cols = [c for c in comps.columns if c.startswith("convention_day_")]
    if not s.convention_on:
        terms -= comps[conv_cols].sum(axis=1).to_numpy() if conv_cols else 0
        cal.loc[horizon, "convention_day"] = 0
    if not s.cinema_on:
        terms -= comps["cinema_release"].to_numpy() if "cinema_release" in comps else 0
        cal.loc[horizon, "cinema_day"] = 0
    if s.add_convention_start is not None:
        for k in range(3):
            d = pd.Timestamp(s.add_convention_start) + pd.Timedelta(days=k)
            if d in horizon and cal.loc[d, "convention_day"] == 0:
                terms[horizon.get_loc(d)] += effects.get(f"convention_day_{k + 1}", 0.0)
                cal.loc[d, "convention_day"] = k + 1

    scenario_ff = (comps["trend"].to_numpy() * (1 + terms) * (1 + s.attendance_pct / 100)).clip(min=0)
    model = load_demand_model()
    fc, _ = forecast_recursive(model, h.usage, pd.Series(scenario_ff, index=horizon), cal, horizon)
    footfall = pd.DataFrame({"date": horizon, "baseline": baseline_ff, "scenario": scenario_ff})
    return fc, footfall


@dataclass
class WhatIfResult:
    scenario: WhatIf
    baseline: pd.DataFrame     # plan without changes
    plan: pd.DataFrame         # plan under the scenario
    footfall: pd.DataFrame | None  # date, baseline, scenario (None if demand unchanged)

    def comparison(self) -> pd.DataFrame:
        """Side-by-side per item: base vs what-if reorder point and order quantity."""
        cols = ["sku", "name", "department_code", "available", "reorder_point", "order_qty", "lead_time_days"]
        out = self.baseline[cols].merge(self.plan[["sku", "reorder_point", "order_qty", "lead_time_days",
                                                    "lead_time_demand"]], on="sku", suffixes=("_base", "_whatif"))
        return out.sort_values("order_qty_whatif", ascending=False).reset_index(drop=True)


def run_what_if(engine: Engine, s: WhatIf = WhatIf(), service_levels: dict[str, float] | None = None) -> WhatIfResult:
    """Baseline plan + scenario plan. Demand is re-forecast only if the scenario changes it."""
    inp = load_plan_inputs(engine)
    baseline = compute_plan(inp, service_levels, plan_offset_days=s.plan_offset_days)
    footfall = None
    if s.changes_demand:
        fc, footfall = scenario_forecasts(engine, s)
        inp = PlanInputs(inp.items, fc, inp.lead_times, inp.sigma_d, inp.today, inp.forecast_version + " (what-if)")
    plan = compute_plan(inp, service_levels, s.lead_time_delay_days, s.plan_offset_days)
    return WhatIfResult(s, baseline, plan, footfall)
