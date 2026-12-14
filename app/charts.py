"""One place for chart colours and styling, so every page looks the same.

Colour rules (validated reference palette): categorical hues are used in a fixed
order (blue, orange, aqua, ...) and follow the entity, never its rank. Status
colours (good / warning / critical) are reserved for alerts and always appear with
an icon and a text label, never colour alone. One y-axis per chart.

Light and dark theme: chart backgrounds are transparent, and text, grid and the neutral
"history" grey come from ink(), which reads the theme the viewer picked (st.context.theme).
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from inventory_ai import config

SERIES = ["#3B82F6", "#8B5CF6", "#0EA5E9", "#16A34A", "#F59E0B", "#DC2626", "#6366F1", "#EC4899"]
# One fixed colour per department, in config order (FC blue, HK orange, FM aqua; a 4th gets yellow).
DEPT_COLOR = {code: SERIES[i] for i, code in enumerate(config.DEPARTMENTS)}
STATUS = {"good": "#16A34A", "warning": "#F59E0B", "critical": "#DC2626"}
INK = {   # text, muted text, grid lines, neutral marks (history line, "available" bars)
    "light": {"text": "#0F172A", "muted": "#64748B", "grid": "#E2E8F0", "neutral": "#94A3B8"},
    "dark": {"text": "#e6ebf2", "muted": "#9aa6b8", "grid": "#2a3547", "neutral": "#7d8899"},
}


def is_dark() -> bool:
    """True when the viewer uses the dark theme (picked in the ⋮ menu). Unknown (first load, tests) counts
    as light. st.context.theme can be one run behind right after a switch (Streamlit issue #11920)."""
    try:
        return st.context.theme.type == "dark"
    except Exception:   # no browser session (e.g. a plain script)
        return False


def ink(name: str) -> str:
    """A neutral chart colour for the current theme: 'text', 'muted', 'grid' or 'neutral'."""
    return INK["dark" if is_dark() else "light"][name]


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def style(fig: go.Figure, height: int = 360, y_title: str | None = None, x_title: str | None = None) -> go.Figure:
    """Recessive grid, legend on top, hover on, thin marks."""
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)", font=dict(color=ink("text"), size=13), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
        bargap=0.35,
    )
    fig.update_xaxes(showgrid=False, linecolor=ink("grid"), title_text=x_title,
                     tickfont=dict(color=ink("muted")))
    fig.update_yaxes(gridcolor=ink("grid"), zeroline=False, title_text=y_title,
                     tickfont=dict(color=ink("muted")))
    return fig


def band_chart(dates, p10, p50, p90, name: str, color: str = SERIES[0],
               history_dates=None, history=None, unit: str = "") -> go.Figure:
    """Actual values (grey line) + forecast P50 line with a shaded P10-P90 band."""
    fig = go.Figure()
    if history is not None:
        fig.add_trace(go.Scatter(x=history_dates, y=history, name="Actual (history)", mode="lines",
                                 line=dict(color=ink("neutral"), width=2)))
    fig.add_trace(go.Scatter(x=list(dates) + list(dates)[::-1], y=list(p90) + list(p10)[::-1], fill="toself",
                             fillcolor=rgba(color, 0.18), line=dict(width=0), name="P10–P90 range",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=dates, y=p90, name="P90", mode="lines", line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=dates, y=p10, name="P10", mode="lines", line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=dates, y=p50, name=f"{name} forecast (P50)", mode="lines+markers",
                             line=dict(color=color, width=2), marker=dict(size=6)))
    return style(fig, y_title=unit)


def past_chart(actual: pd.DataFrame, past: pd.DataFrame, future: pd.DataFrame, color: str, unit: str) -> go.Figure:
    """Three parts on one time line: the old data, the forecast for days already over, the next 28 days.

    actual: date, value (grey line) | past and future: date, p10, p50, p90. Where the coloured past line
    lies on the grey line, the forecast was right."""
    fig = band_chart(past["date"], past["p10"], past["p50"], past["p90"], "Past", color,
                     actual["date"], actual["value"], unit=unit)
    fig.update_traces(mode="lines", selector=dict(name="Past forecast (P50)"))
    fig.update_traces(name="Actual", selector=dict(name="Actual (history)"))
    fig.add_trace(go.Scatter(x=future["date"], y=future["p50"], name="Next 28 days (P50)", mode="lines",
                             line=dict(color=color, width=2, dash="dot")))
    today = actual["date"].max()
    fig.add_shape(type="line", x0=today, x1=today, y0=0, y1=1, yref="paper",
                  line=dict(color=ink("muted"), width=1, dash="dash"))
    fig.add_annotation(x=today, y=1, yref="paper", text="today", showarrow=False, xanchor="right", xshift=-4,
                       font=dict(color=ink("muted")))
    return fig.update_yaxes(hoverformat=",.0f", rangemode="tozero")


def history_chart(df: pd.DataFrame, kind: str, color: str, unit: str, period: str,
                  events: pd.Series | None = None) -> go.Figure:
    """Recorded values by date, as bars or a line. df: date, value. events: event names by date (optional),
    marked with a triangle above that day, so a peak can be explained."""
    if kind == "Bar":
        trace = go.Bar(x=df["date"], y=df["value"], name="Recorded", marker_color=color)
    else:
        trace = go.Scatter(x=df["date"], y=df["value"], name="Recorded", mode="lines+markers",
                           line=dict(color=color, width=2), marker=dict(size=6))
    fig = go.Figure(trace)
    if events is not None and len(events):
        fig.add_trace(go.Scatter(x=events.index, y=[df["value"].max() * 1.06] * len(events), name="Event",
                                 mode="markers", text=events.values, hovertemplate="%{text}",
                                 marker=dict(symbol="triangle-down", size=10, color=ink("muted"))))
    style(fig, y_title=unit)
    fig.update_yaxes(hoverformat=",.0f", rangemode="tozero")
    return fig.update_xaxes(hoverformat="%b %Y" if period == "Month" else "%a %d %b %Y")
