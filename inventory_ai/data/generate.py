"""Synthetic data generator for the commercial complex.

Why this file exists: we have no real company data, so this file creates two
years of realistic, *reproducible* daily records (fixed seed). Everything it
produces is labelled SYNTHETIC in the UI and docs.

The causal story it encodes is the one from slide 3 of the deck:

    calendar (festivals, conventions, cinema releases, weekends)
        -> daily footfall
            -> Food Court covers        -> packaging demand
            -> Housekeeping turnover    -> cleaning / hygiene demand
            -> equipment running hours  -> maintenance consumables demand

Each step is a small function so it can be explained line by line.
All names (suppliers, events) are fictional.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from inventory_ai import config

# ============================================================== static catalogue

# Suppliers: (id, name, department, quoted lead time, chance of delay, max extra delay days)
SUPPLIERS = [
    (1, "PackRight Disposables", "FC", 5, 0.25, 3),
    (2, "Annapurna Food Supplies", "FC", 3, 0.15, 2),
    (3, "ShineWell Cleaning Distributors", "HK", 4, 0.30, 3),
    (4, "HygieneHub Traders", "HK", 3, 0.20, 2),
    (5, "TechMaint Industrial Stores", "FM", 7, 0.35, 4),
]


@dataclass(frozen=True)
class ItemSpec:
    """Static facts about one item. `rate` is units used per unit of the department's driver:
    FC per 1,000 covers, HK per 1,000 visitors, FM per 100 equipment-hours."""
    item_id: int
    sku: str
    name: str
    dept: str
    unit: str
    rate: float
    unit_cost: float     # rupees
    pack_size: int
    moq: int
    supplier_id: int
    criticality: int     # 1..5, mirrored in the service-level policy document
    event_boost: float   # extra multiplier on convention days (e.g. more takeaway at expos)


ITEMS: list[ItemSpec] = [
    # ---- Food Court: driven by covers (meals served)
    ItemSpec(1, "FC01", "Takeaway boxes", "FC", "pcs", 78.0, 6.5, 50, 500, 1, 5, 1.15),
    ItemSpec(2, "FC02", "Paper cups", "FC", "pcs", 214.0, 2.2, 100, 1000, 1, 5, 1.10),
    ItemSpec(3, "FC03", "Napkin packs (100)", "FC", "packs", 10.7, 55.0, 10, 50, 2, 3, 1.00),
    ItemSpec(4, "FC04", "Cutlery packs", "FC", "packs", 90.0, 4.0, 100, 500, 1, 4, 1.15),
    ItemSpec(5, "FC05", "Paper straws", "FC", "pcs", 143.0, 0.9, 250, 1000, 1, 2, 1.00),
    ItemSpec(6, "FC06", "Carry bags", "FC", "pcs", 60.0, 3.5, 100, 500, 2, 3, 1.20),
    ItemSpec(7, "FC07", "Food-safe gloves", "FC", "pairs", 28.6, 3.0, 100, 200, 2, 4, 1.00),
    # ---- Housekeeping: driven by visitors (venue turnover)
    ItemSpec(8, "HK01", "Floor cleaner", "HK", "litre", 2.2, 120.0, 5, 20, 3, 4, 1.20),
    ItemSpec(9, "HK02", "Hand wash", "HK", "litre", 2.7, 95.0, 5, 20, 3, 5, 1.00),
    ItemSpec(10, "HK03", "Garbage bags", "HK", "pcs", 23.6, 4.5, 50, 200, 4, 5, 1.25),
    ItemSpec(11, "HK04", "Tissue rolls", "HK", "rolls", 19.0, 18.0, 48, 96, 4, 5, 1.00),
    ItemSpec(12, "HK05", "Toilet cleaner", "HK", "litre", 1.27, 85.0, 5, 10, 3, 4, 1.00),
    ItemSpec(13, "HK06", "Disinfectant spray", "HK", "bottles", 1.6, 150.0, 12, 24, 3, 3, 1.10),
    ItemSpec(14, "HK07", "Air freshener refills", "HK", "pcs", 1.1, 220.0, 6, 12, 4, 2, 1.00),
    # ---- Facility Maintenance: driven by equipment running hours
    ItemSpec(15, "FM01", "HVAC air filters", "FM", "pcs", 1.07, 850.0, 4, 8, 5, 4, 1.10),
    ItemSpec(16, "FM02", "Lubricant grease", "FM", "kg", 0.54, 420.0, 1, 5, 5, 3, 1.00),
    ItemSpec(17, "FM03", "LED tube lights", "FM", "pcs", 1.6, 260.0, 10, 20, 5, 4, 1.00),
    ItemSpec(18, "FM04", "Electrical fuses", "FM", "pcs", 0.9, 45.0, 20, 40, 5, 5, 1.00),
    ItemSpec(19, "FM05", "Cable tie packs", "FM", "packs", 0.7, 90.0, 10, 10, 5, 2, 1.00),
    ItemSpec(20, "FM06", "Water treatment chemical", "FM", "kg", 2.1, 180.0, 25, 50, 5, 4, 1.05),
    ItemSpec(21, "FM07", "Battery packs (AA x4)", "FM", "packs", 1.25, 120.0, 10, 20, 5, 2, 1.00),
]

# The departments in the original design. Items of any department added later are generated
# with a separate random stream (see generate()), so adding one never changes these three.
ORIGINAL_DEPARTMENTS = ("FC", "HK", "FM")

# Which departmental record each department's usage comes from (slide 2: three separate systems).
SOURCES = {"FC": "food_court_stock_sheet", "HK": "housekeeping_counts", "FM": "maintenance_work_orders"}

# Indian festivals (approximate dates). Multiplier = effect on footfall that day.
# Some are < 1: on Holi and on Diwali day itself people celebrate at home.
FESTIVAL_EFFECT = {
    "Christmas": 1.45, "New Year's Eve": 1.50, "New Year": 1.30, "Republic Day": 1.20,
    "Holi": 0.80, "Eid al-Fitr": 1.25, "Independence Day": 1.20, "Dussehra": 1.30,
    "Diwali": 0.90, "Diwali shopping": 1.40,
}
FESTIVAL_DATES = {
    "2024-12-25": "Christmas", "2024-12-31": "New Year's Eve", "2025-01-01": "New Year",
    "2025-01-26": "Republic Day", "2025-03-14": "Holi", "2025-03-31": "Eid al-Fitr",
    "2025-08-15": "Independence Day", "2025-10-02": "Dussehra", "2025-10-20": "Diwali",
    "2025-12-25": "Christmas", "2025-12-31": "New Year's Eve", "2026-01-01": "New Year",
    "2026-01-26": "Republic Day", "2026-03-04": "Holi", "2026-03-20": "Eid al-Fitr",
    "2026-08-15": "Independence Day", "2026-10-20": "Dussehra", "2026-11-08": "Diwali",
    "2026-12-25": "Christmas", "2026-12-31": "New Year's Eve", "2027-01-01": "New Year",
}

# The demo scenario from slide 3: a 3-day convention over a weekend + a cinema release.
SCENARIO_CONVENTION = ("Winter Business Convention 2026", date(2026, 12, 18), 3)  # Fri-Sun
SCENARIO_CINEMA_RELEASE = date(2026, 12, 18)

# Footfall shape
BASE_FOOTFALL = 9800                     # an ordinary weekday at the start of the history
ANNUAL_GROWTH = 0.06                     # the complex gets 6% busier per year
WEEKDAY_EFFECT = [0.88, 0.85, 0.90, 0.95, 1.10, 1.38, 1.32]  # Mon..Sun
CONVENTION_DAY_EFFECT = [1.45, 1.65, 1.85]  # builds across the three days (slide 3)
CINEMA_EVENING_VISITORS = [2600, 1800, 1300]  # release Fri, then Sat, Sun (opening weekend)


# ============================================================== output container

@dataclass
class SyntheticData:
    """All generated tables as pandas DataFrames, ready for the database."""
    departments: pd.DataFrame
    suppliers: pd.DataFrame
    items: pd.DataFrame
    calendar: pd.DataFrame     # date, kind, name (history + forecast horizon)
    footfall: pd.DataFrame     # date, total, cinema_evening (history only)
    usage: pd.DataFrame        # date, item_id, sku, quantity, source (history only)
    deliveries: pd.DataFrame   # supplier_id, item_id, order_date, delivered_date, quantity
    stock: pd.DataFrame        # item_id, on_hand, in_transit, as_of


# ============================================================== step 1: calendar

def history_dates() -> pd.DatetimeIndex:
    """The 730 observed days ending on config.HISTORY_END."""
    start = config.HISTORY_END - timedelta(days=config.HISTORY_DAYS - 1)
    return pd.date_range(start, config.HISTORY_END, freq="D")


def all_dates() -> pd.DatetimeIndex:
    """History plus the forecast horizon (events are known in advance)."""
    end = config.HISTORY_END + timedelta(days=config.FORECAST_HORIZON_DAYS)
    return pd.date_range(history_dates()[0], end, freq="D")


def build_calendar(rng: np.random.Generator) -> pd.DataFrame:
    """List every special day: festivals, convention days and cinema releases."""
    dates = all_dates()
    rows: list[dict] = []

    # Festivals (plus 3 "Diwali shopping" days before Diwali).
    for d, name in FESTIVAL_DATES.items():
        day = pd.Timestamp(d)
        if dates[0] <= day <= dates[-1]:
            rows.append({"date": day, "kind": "festival", "name": name})
            if name == "Diwali":
                for k in (1, 2, 3):
                    rows.append({"date": day - pd.Timedelta(days=k), "kind": "festival", "name": "Diwali shopping"})

    # Conventions in the history: a 3-day event every 45-75 days, starting on a random weekday.
    start = dates[0] + pd.Timedelta(days=int(rng.integers(15, 40)))
    last_allowed = pd.Timestamp(config.HISTORY_END) - pd.Timedelta(days=10)
    number = 1
    while start <= last_allowed:
        for k in range(3):
            rows.append({"date": start + pd.Timedelta(days=k), "kind": "convention",
                         "name": f"Trade Convention #{number} (day {k + 1})"})
        number += 1
        start += pd.Timedelta(days=int(rng.integers(45, 76)))

    # The demo convention inside the forecast horizon.
    name, first_day, length = SCENARIO_CONVENTION
    for k in range(length):
        rows.append({"date": pd.Timestamp(first_day) + pd.Timedelta(days=k), "kind": "convention",
                     "name": f"{name} (day {k + 1})"})

    # Major cinema releases happen on Fridays (about 1 Friday in 3), plus the scenario release.
    for day in dates[dates.day_of_week == 4]:
        if day.date() == SCENARIO_CINEMA_RELEASE or rng.random() < 0.35:
            rows.append({"date": day, "kind": "cinema_release", "name": "Major film release"})

    cal = pd.DataFrame(rows).drop_duplicates(["date", "kind"]).sort_values(["date", "kind"])
    return cal.reset_index(drop=True)


def calendar_flags(cal: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Turn the event list into one row per date with numeric columns:
    festival_effect, convention_day (0 = none, 1..3), cinema_day (0 = none, 1..3)."""
    flags = pd.DataFrame(index=dates)
    flags["festival_effect"] = 1.0
    flags["convention_day"] = 0
    flags["cinema_day"] = 0

    for _, ev in cal.iterrows():
        d = ev["date"]
        if ev["kind"] == "festival" and d in flags.index:
            flags.loc[d, "festival_effect"] *= FESTIVAL_EFFECT[ev["name"]]
        elif ev["kind"] == "convention" and d in flags.index:
            flags.loc[d, "convention_day"] = int(ev["name"].split("day ")[1].rstrip(")"))
        elif ev["kind"] == "cinema_release":
            # The opening weekend: release day = 1, next day = 2, the day after = 3.
            for k in range(3):
                dk = d + pd.Timedelta(days=k)
                if dk in flags.index and flags.loc[dk, "cinema_day"] == 0:
                    flags.loc[dk, "cinema_day"] = k + 1
    return flags


# ============================================================== step 2: footfall

def yearly_effect(dates: pd.DatetimeIndex) -> np.ndarray:
    """Smooth yearly shape: busiest around Christmas, a smaller bump in the May-June holidays."""
    doy = dates.day_of_year.to_numpy()
    winter = 0.06 * np.cos(2 * np.pi * (doy - 358) / 365.25)
    summer = 0.05 * np.exp(-(((doy - 150) / 25.0) ** 2))
    return 1.0 + winter + summer


def simulate_footfall(rng: np.random.Generator, flags: pd.DataFrame) -> pd.DataFrame:
    """Daily visitors = base x growth x weekday x yearly x festival x convention x noise
    + cinema evening visitors."""
    dates = flags.index
    years = (dates - dates[0]).days.to_numpy() / 365.25
    growth = 1.0 + ANNUAL_GROWTH * years
    weekday = np.array(WEEKDAY_EFFECT)[dates.day_of_week]
    conv_day = flags["convention_day"].to_numpy()
    convention = np.where(conv_day > 0, np.array([1.0] + CONVENTION_DAY_EFFECT)[conv_day], 1.0)
    noise = rng.lognormal(mean=0.0, sigma=0.05, size=len(dates))

    daytime = (BASE_FOOTFALL * growth * weekday * yearly_effect(dates)
               * flags["festival_effect"].to_numpy() * convention * noise)

    cin_day = flags["cinema_day"].to_numpy()
    cinema = np.where(cin_day > 0, np.array([0] + CINEMA_EVENING_VISITORS)[cin_day], 0)
    cinema = cinema * rng.lognormal(0.0, 0.10, size=len(dates))

    return pd.DataFrame({
        "date": dates,
        "total": np.round(daytime + cinema).astype(int),
        "cinema_evening": np.round(cinema).astype(int),
    })


# ============================================================== step 3: department drivers

def department_drivers(footfall: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """What actually consumes stock in each department.

    covers          = meals served: 38% of daytime visitors eat, 55% of cinema-goers do
    turnover        = visitors, +15% extra cleaning on convention days
    equipment_hours = HVAC/escalators/lifts: a fixed base + more hours when busier
    """
    total = footfall["total"].to_numpy()
    cinema = footfall["cinema_evening"].to_numpy()
    is_conv = (flags.loc[footfall["date"], "convention_day"].to_numpy() > 0).astype(float)
    return pd.DataFrame({
        "date": footfall["date"].to_numpy(),
        "covers": 0.38 * (total - cinema) + 0.55 * cinema,
        "turnover": total * (1.0 + 0.15 * is_conv),
        "equipment_hours": 320 + 0.022 * total + 90 * is_conv,
        "is_convention": is_conv,
    })


# ============================================================== step 4: item usage

def simulate_usage(rng: np.random.Generator, drivers: pd.DataFrame,
                   items: list[ItemSpec] | None = None) -> pd.DataFrame:
    """Daily usage of every item = rate x driver x weekday effect x event boost, with noise.

    Noise is a Gamma-Poisson mix: Gamma gives day-to-day variation in the rate,
    Poisson makes the result a whole number. Maintenance is lumpier (smaller k).
    """
    dates = pd.DatetimeIndex(drivers["date"])
    weekend = dates.day_of_week >= 5
    driver_col = {"FC": ("covers", 1000.0), "HK": ("turnover", 1000.0), "FM": ("equipment_hours", 100.0)}
    gamma_k = {"FC": 20.0, "HK": 20.0, "FM": 8.0}

    frames = []
    for it in items if items is not None else ITEMS:
        col, per = driver_col[it.dept]
        expected = it.rate * drivers[col].to_numpy() / per
        if it.dept == "FM":
            # Planned maintenance happens on weekdays, so weekday usage is a bit higher.
            expected = expected * np.where(weekend, 0.85, 1.08)
        expected = expected * np.where(drivers["is_convention"].to_numpy() > 0, it.event_boost, 1.0)

        k = gamma_k[it.dept]
        qty = rng.poisson(expected * rng.gamma(shape=k, scale=1.0 / k, size=len(expected)))
        frames.append(pd.DataFrame({
            "date": dates, "item_id": it.item_id, "sku": it.sku,
            "quantity": qty.astype(float), "source": SOURCES[it.dept],
        }))
    return pd.concat(frames, ignore_index=True)


# ============================================================== step 5: deliveries and stock

def _round_up(qty: float, pack: int, moq: int) -> float:
    """Order at least the MOQ, in whole packs."""
    return float(max(moq, int(np.ceil(qty / pack)) * pack))


def simulate_deliveries(rng: np.random.Generator, usage: pd.DataFrame, suppliers: list[tuple] | None = None,
                        items: list[ItemSpec] | None = None) -> pd.DataFrame:
    """One consolidated order per supplier roughly every 2 weeks.

    Actual lead time = quoted lead time + a random delay (sometimes) - 1 day (rarely early).
    About 50 orders per supplier over 2 years: that is why lead time uses statistics, not ML.
    """
    mean_use = usage.groupby("item_id")["quantity"].mean()
    rows = []
    first = pd.Timestamp(usage["date"].min())
    all_items = items if items is not None else ITEMS
    for sup_id, _name, _dept, quoted, p_delay, max_delay in suppliers if suppliers is not None else SUPPLIERS:
        sup_items = [it for it in all_items if it.supplier_id == sup_id]
        order_day = first + pd.Timedelta(days=int(rng.integers(0, 7)))
        while True:
            lead = quoted
            if rng.random() < p_delay:
                lead += int(rng.integers(1, max_delay + 1))
            elif rng.random() < 0.05:
                lead -= 1
            delivered = order_day + pd.Timedelta(days=lead)
            if delivered > pd.Timestamp(config.HISTORY_END):
                break
            gap = int(rng.integers(11, 18))  # days until the next order
            for it in sup_items:
                rows.append({
                    "supplier_id": sup_id, "item_id": it.item_id,
                    "order_date": order_day, "delivered_date": delivered,
                    "quantity": _round_up(mean_use[it.item_id] * gap, it.pack_size, it.moq),
                })
            order_day += pd.Timedelta(days=gap)
    return pd.DataFrame(rows)


def opening_stock(rng: np.random.Generator, usage: pd.DataFrame,
                  items: list[ItemSpec] | None = None) -> pd.DataFrame:
    """Stock position on HISTORY_END: 3-12 days of cover on hand, and an order
    in transit for about 40% of items."""
    recent = usage[usage["date"] > pd.Timestamp(config.HISTORY_END) - pd.Timedelta(days=28)]
    mean_use = recent.groupby("item_id")["quantity"].mean()
    rows = []
    for it in items if items is not None else ITEMS:
        daily = mean_use[it.item_id]
        on_hand = round(daily * rng.uniform(3, 12))
        in_transit = _round_up(daily * 5, it.pack_size, it.moq) if rng.random() < 0.4 else 0.0
        rows.append({"item_id": it.item_id, "on_hand": float(on_hand),
                     "in_transit": in_transit, "as_of": config.HISTORY_END})
    return pd.DataFrame(rows)


# ============================================================== main entry point

def generate(seed: int = config.RANDOM_SEED) -> SyntheticData:
    """Build the whole synthetic dataset. Same seed -> identical data."""
    rng = np.random.default_rng(seed)

    cal = build_calendar(rng)
    flags_all = calendar_flags(cal, all_dates())
    flags_hist = flags_all.loc[history_dates()]

    footfall = simulate_footfall(rng, flags_hist)
    drivers = department_drivers(footfall, flags_all)

    # The three original departments use the main random stream, in a fixed order.
    base_items = [it for it in ITEMS if it.dept in ORIGINAL_DEPARTMENTS]
    base_sups = [s for s in SUPPLIERS if s[2] in ORIGINAL_DEPARTMENTS]
    usage = simulate_usage(rng, drivers, base_items)
    deliveries = simulate_deliveries(rng, usage, base_sups, base_items)
    stock = opening_stock(rng, usage, base_items)

    # A department added later gets its OWN random stream (seed + 1). Otherwise its extra random
    # draws would shift every draw after them and change all existing data (and the demo story).
    new_items = [it for it in ITEMS if it.dept not in ORIGINAL_DEPARTMENTS]
    if new_items:
        rng_new = np.random.default_rng(seed + 1)
        new_sups = [s for s in SUPPLIERS if s[2] not in ORIGINAL_DEPARTMENTS]
        new_usage = simulate_usage(rng_new, drivers, new_items)
        deliveries = pd.concat([deliveries, simulate_deliveries(rng_new, new_usage, new_sups, new_items)],
                               ignore_index=True)
        stock = pd.concat([stock, opening_stock(rng_new, new_usage, new_items)], ignore_index=True)
        usage = pd.concat([usage, new_usage], ignore_index=True)

    departments = pd.DataFrame([{"code": c, "name": n} for c, n in config.DEPARTMENTS.items()])
    suppliers = pd.DataFrame([
        {"id": s[0], "name": s[1], "department_code": s[2], "quoted_lead_time_days": s[3]} for s in SUPPLIERS
    ])
    items = pd.DataFrame([{
        "id": it.item_id, "sku": it.sku, "name": it.name, "department_code": it.dept,
        "unit": it.unit, "unit_cost": it.unit_cost, "pack_size": it.pack_size, "moq": it.moq,
        "supplier_id": it.supplier_id, "criticality": it.criticality,
        # Lost value per unit short: the item cost times (1 + criticality), so a
        # criticality-5 item costs 6x its price when it runs out.
        "stockout_penalty": it.unit_cost * (1 + it.criticality),
    } for it in ITEMS])

    return SyntheticData(departments, suppliers, items, cal, footfall, usage, deliveries, stock)
