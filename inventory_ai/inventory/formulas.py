"""Inventory formulas from slides 5 and 6, one small function each.

Why this file exists: these are the numbers a manager acts on, so each formula
is isolated, documented with a worked example, and tested (tests/test_inventory.py
reproduces slide 5 exactly). No other file re-implements them.

Worked example used throughout (slide 5, Food Court, what-if case):
    daily demand 330 x 1.2 (+20% attendance) = 396 / day
    lead time 5 + 2 days delay              = 7 days
    lead-time demand  = 396 x 7             = 2,772
    safety stock (given on the slide)       = 250
    reorder point     = 2,772 + 250         = 3,022
    available         = 1,600 (on hand + in transit)
    order quantity    = max(0, 3,022 - 1,600) = 1,422
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, timedelta

from scipy.stats import norm

EPS = 1e-9  # tolerance for floating-point noise (330 * 1.2 is 396.00000000000006 in binary floats)


def lead_time_demand(daily_demand: float | Sequence[float], lead_time_days: int) -> float:
    """Units expected to be used while we wait for a delivery.

    - Constant demand (the slide's formula):  daily demand x lead time.
      Example: 396 x 7 = 2,772.
    - Forecast (data-driven mode): the SUM of the daily P50 forecasts over the next
      `lead_time_days` days, so an event inside the window raises it.
      Example: forecasts [300, 300, 700] with lead time 3 -> 1,300.
    With constant demand both give the same answer: the slide's formula is a special case.
    """
    if isinstance(daily_demand, (int, float)):
        return float(daily_demand) * lead_time_days
    window = list(daily_demand)[:lead_time_days]
    if len(window) < lead_time_days:
        raise ValueError(f"Need {lead_time_days} days of forecast, got {len(window)}")
    return float(sum(window))


def z_value(service_level: float) -> float:
    """Number of standard deviations of protection for a target service level.

    service level = probability of NOT running out during a lead time.
    Examples: 90% -> 1.28, 95% -> 1.645, 98% -> 2.054 (standard normal table).
    """
    if not 0.5 <= service_level < 1:
        raise ValueError("service level must be between 0.5 and 1")
    return float(norm.ppf(service_level))


def safety_stock(z: float, lead_time_mean: float, sigma_demand: float,
                 demand_mean: float, sigma_lead_time: float) -> float:
    """Extra stock against BOTH kinds of uncertainty:

        SS = z x sqrt( LT x sigma_d^2  +  d_mean^2 x sigma_LT^2 )

    LT x sigma_d^2        : demand varies day to day, over LT days (variances add up)
    d_mean^2 x sigma_LT^2 : the delivery may come late; each extra day costs d_mean units
    sigma_d comes from the backtest forecast errors, sigma_LT from delivery history.

    Example: z 2.054, LT 5, sigma_d 60, d_mean 330, sigma_LT 1.1
      -> 2.054 x sqrt(5 x 3,600 + 108,900 x 1.21) = 2.054 x sqrt(149,769) = 795 units.
    """
    variance = lead_time_mean * sigma_demand ** 2 + demand_mean ** 2 * sigma_lead_time ** 2
    return z * math.sqrt(variance)


def reorder_point(lead_time_demand_units: float, safety_stock_units: float) -> float:
    """Order when available stock falls to this level. Example: 2,772 + 250 = 3,022."""
    return lead_time_demand_units + safety_stock_units


def available_stock(on_hand: float, in_transit: float) -> float:
    """Stock we can count on: on the shelf + already ordered. Example: 1,200 + 400 = 1,600."""
    return on_hand + in_transit


def order_quantity(reorder_point_units: float, available_units: float,
                   pack_size: int = 1, moq: int = 0) -> float:
    """How much to order now.

        raw = max(0, reorder point - available)
        then round UP to whole packs, and order at least the MOQ.

    Example (slide 5): max(0, 3,022 - 1,600) = 1,422 (pack size 1, no MOQ).
    Example: raw 1,422, pack 50, MOQ 500 -> ceil(1,422 / 50) = 29 packs = 1,450.
    """
    raw = max(0.0, reorder_point_units - available_units)
    if raw <= EPS:
        return 0.0
    packs = math.ceil(raw / pack_size - EPS)   # -EPS so 1422.0000000001 is not rounded up to 1423
    return float(max(moq, packs * pack_size))


def order_by_date(required_by: date, lead_time_days: int) -> date:
    """Latest day to place the order so it arrives in time.
    Example: needed by 18 Dec, lead time 7 days -> order by 11 Dec."""
    return required_by - timedelta(days=lead_time_days)


def days_of_cover(available_units: float, mean_daily_demand: float) -> float:
    """How many days the available stock lasts. Example: 1,600 / 400 per day = 4 days."""
    return available_units / mean_daily_demand if mean_daily_demand > 0 else float("inf")
