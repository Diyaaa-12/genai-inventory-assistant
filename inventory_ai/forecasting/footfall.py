"""Parameter 1: daily footfall, forecast with Prophet.

Why Prophet: footfall is ONE time series with strong weekly and yearly patterns
and known special days. Prophet models exactly that as
    y(t) = trend(t) x (1 + weekly(t) + yearly(t) + holidays(t))
("multiplicative" mode: a Saturday adds a percentage, not a fixed number of
visitors, so the effect grows as the complex grows). Its components can be
plotted, which makes the forecast explainable.

Festivals, convention days and film releases are passed as Prophet "holidays".
They are planned in advance, so they are known for future dates too.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from prophet import Prophet

from inventory_ai import config

from inventory_ai.forecasting.dataset import day_number

logging.getLogger("cmdstanpy").disabled = True   # hide Stan progress messages
logging.getLogger("prophet").setLevel(logging.WARNING)

INTERVAL_WIDTH = 0.80   # the 80% interval runs from P10 to P90


def holidays_frame(calendar: pd.DataFrame) -> pd.DataFrame:
    """Build Prophet's holidays table: columns holiday, ds, lower_window, upper_window."""
    rows = []
    for _, ev in calendar[calendar["kind"] == "festival"].iterrows():
        rows.append({"holiday": ev["name"], "ds": ev["date"], "lower_window": 0, "upper_window": 0})
    # Each convention day gets its own effect, because footfall builds across the 3 days.
    for d, k in day_number(calendar.loc[calendar["kind"] == "convention", "date"]).items():
        rows.append({"holiday": f"convention_day_{min(k, 3)}", "ds": d, "lower_window": 0, "upper_window": 0})
    # A film release lifts evening footfall on the release day and the next two days.
    for d in calendar.loc[calendar["kind"] == "cinema_release", "date"]:
        rows.append({"holiday": "cinema_release", "ds": d, "lower_window": 0, "upper_window": 2})
    return pd.DataFrame(rows)


def fit_footfall(footfall: pd.DataFrame, calendar: pd.DataFrame) -> Prophet:
    """Train Prophet on (date, total). Settings are fixed and documented, not tuned."""
    model = Prophet(
        holidays=holidays_frame(calendar),
        seasonality_mode="multiplicative",
        weekly_seasonality=True,
        yearly_seasonality=6,       # 6 Fourier terms: a smooth yearly curve (only 2 years of data)
        daily_seasonality=False,    # we forecast whole days
        interval_width=INTERVAL_WIDTH,
    )
    model.fit(footfall.rename(columns={"date": "ds", "total": "y"})[["ds", "y"]])
    return model


def predict_footfall(model: Prophet, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Forecast for the given dates -> columns date, p10, p50, p90 (never below 0)."""
    # Prophet draws random samples to estimate the P10-P90 band; a fixed seed makes it reproducible.
    np.random.seed(config.RANDOM_SEED)
    out = model.predict(pd.DataFrame({"ds": dates}))
    return pd.DataFrame({
        "date": out["ds"],
        "p10": out["yhat_lower"].clip(lower=0),
        "p50": out["yhat"].clip(lower=0),
        "p90": out["yhat_upper"].clip(lower=0),
    })
