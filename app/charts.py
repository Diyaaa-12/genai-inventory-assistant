"""One place for chart colours and styling, so every page looks the same.

Colour rules (validated reference palette): categorical hues are used in a fixed
order (blue, orange, aqua, ...) and follow the entity, never its rank. Status
colours (good / warning / critical) are reserved for alerts and always appear with
an icon and a text label, never colour alone. One y-axis per chart.
"""
from __future__ import annotations

import plotly.graph_objects as go

from inventory_ai import config

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# One fixed colour per department, in config order (FC blue, HK orange, FM aqua; a 4th gets yellow).
DEPT_COLOR = {code: SERIES[i] for i, code in enumerate(config.DEPARTMENTS)}
STATUS = {"good": "#0aac23", "warning": "#fbb315", "critical": "#dc3c3d"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def style(fig: go.Figure, height: int = 360, y_title: str | None = None, x_title: str | None = None) -> go.Figure:
    """Recessive grid, legend on top, hover on, thin marks."""
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white", paper_bgcolor="white",
        font=dict(color=TEXT, size=13), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
        bargap=0.35,
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, title_text=x_title, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title_text=y_title, tickfont=dict(color=MUTED))
    return fig


def band_chart(dates, p10, p50, p90, name: str, color: str = SERIES[0],
               history_dates=None, history=None, unit: str = "") -> go.Figure:
    """Actual history (grey line) + forecast P50 line with a shaded P10-P90 band."""
    fig = go.Figure()
    if history is not None:
        fig.add_trace(go.Scatter(x=history_dates, y=history, name="Actual (history)", mode="lines",
                                 line=dict(color="#9c9c9c", width=2)))
    fig.add_trace(go.Scatter(x=list(dates) + list(dates)[::-1], y=list(p90) + list(p10)[::-1], fill="toself",
                             fillcolor=rgba(color, 0.18), line=dict(width=0), name="P10–P90 range",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=dates, y=p90, name="P90", mode="lines", line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=dates, y=p10, name="P10", mode="lines", line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=dates, y=p50, name=f"{name} forecast (P50)", mode="lines+markers",
                             line=dict(color=color, width=2), marker=dict(size=6)))
    return style(fig, y_title=unit)
