"""Page 1 - Dashboard: next event, key numbers, stock health per department, top shortages, upcoming events."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.charts import DEPT_COLOR, STATUS, ink, style
from app.common import dept_name, load_forecasts, load_plan, load_ranked, load_table, page_header
from inventory_ai import config

page_header("Dashboard", "What needs attention today across Food Court, Housekeeping and Facility Maintenance.")

plan = load_plan()
ranked, weights = load_ranked()
pending = load_table("SELECT COUNT(*) AS n FROM purchase_requests WHERE status = 'PENDING'")["n"].iloc[0]
below = plan[plan["below_reorder_point"]]
today = pd.Timestamp(config.HISTORY_END)

# ---------------------------------------------------------------- next convention (the reason to plan ahead)
cal = load_table("SELECT date, kind, name FROM calendar_events", ("date",))
upcoming = cal[cal["date"] > today].sort_values("date")
ff = load_forecasts().query("kind == 'footfall'")[["date", "p50"]].rename(columns={"p50": "forecast footfall"})
conv = upcoming[upcoming["kind"] == "convention"]
if len(conv):
    first, last = conv.iloc[0], conv.iloc[-1]
    days_to = (first["date"] - today).days                     # whole days from "today" in the data
    peak = ff[ff["date"].between(first["date"], last["date"])]["forecast footfall"].max()
    name = first["name"].split(" (day")[0]                     # "Winter Business Convention 2026 (day 1)" -> name
    st.info(f"**{name}**: {first['date']:%a %d %b} – {last['date']:%a %d %b}, starts in **{days_to} days**. "
            f"Forecast peak footfall **{peak:,.0f}** visitors per day.", icon=":material/event:")

# ---------------------------------------------------------------- key numbers
c1, c2, c3, c4 = st.columns(4)
c1.metric("Items below reorder point", f"{len(below)} of {len(plan)}", border=True, icon=":material/warning:")
c2.metric("Departments affected", f"{below['department_code'].nunique()} of {len(config.DEPARTMENTS)}",
          border=True, icon=":material/domain:")
c3.metric("Recommended orders", f"₹{plan['order_value'].sum():,.0f}", border=True,
          icon=":material/payments:")
c4.metric("Pending approvals", int(pending), border=True, icon=":material/pending_actions:")

# ---------------------------------------------------------------- stock health per department
st.subheader("Stock health by department")
st.caption("Available stock as a % of the reorder point. Below 100% means it is time to order.")
health = plan.assign(pct=(plan["available"] / plan["reorder_point"] * 100).round(0))
cols = st.columns(len(config.DEPARTMENTS))
for col, (code, name) in zip(cols, config.DEPARTMENTS.items()):
    d = health[health["department_code"] == code].sort_values("pct")
    n_below = int((d["pct"] < 100).sum())
    fig = go.Figure(go.Bar(
        x=d["pct"], y=d["name"], orientation="h", marker_color=DEPT_COLOR[code],
        customdata=d[["available", "reorder_point", "unit"]],
        hovertemplate="%{y}<br>%{x:.0f}% of reorder point<br>available %{customdata[0]:,.0f} %{customdata[2]}"
                      " / reorder point %{customdata[1]:,.0f}<extra></extra>"))
    fig.add_vline(x=100, line_dash="dot", line_color=STATUS["critical"],
                  annotation_text="reorder point", annotation_position="bottom right",
                  annotation_font_color=ink("muted"))
    style(fig, height=300, x_title="% of reorder point")
    fig.update_layout(hovermode="closest", margin=dict(t=30))
    with col.container(border=True):
        st.markdown(f"**{name}**")
        if n_below:
            st.badge(f"{n_below} below reorder point", icon=":material/warning:", color="orange")
        else:
            st.badge("All above reorder point", icon=":material/check_circle:", color="green")
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- ranked shortages
with st.container(border=True):
    st.subheader("Top shortages")
    st.caption(f"Ranked by priority score (weights {weights['version']}, {weights['source']}): "
               + ", ".join(f"{k.replace('_', ' ')} {v:.2f}" for k, v in weights["weights"].items())
               + ". The Priority weights page shows how they are calculated.")
    if ranked.empty:
        st.success("No item needs an order right now.", icon=":material/check_circle:")
    else:
        show = ranked.head(10).assign(
            department=lambda d: d["department_code"].map(dept_name),
            status=lambda d: d["overdue"].map({True: "⛔ order today (overdue)", False: "⚠️ order by date"}))
        st.dataframe(show[["rank", "sku", "name", "department", "order_qty", "order_value", "order_by", "status",
                           "priority_score"]],
                     hide_index=True, width="stretch",
                     column_config={"rank": st.column_config.NumberColumn("#", width="small"),
                                    "order_qty": st.column_config.NumberColumn("order qty", format="localized"),
                                    "order_value": st.column_config.NumberColumn("order value (₹)", format="localized"),
                                    "order_by": st.column_config.DateColumn("order by", format="ddd DD MMM"),
                                    "priority_score": st.column_config.ProgressColumn("priority", min_value=0,
                                                                                      max_value=1, format="%.2f")})

# ---------------------------------------------------------------- upcoming events
with st.container(border=True):
    st.subheader("Upcoming events (next 28 days)")
    events = upcoming.merge(ff, on="date", how="left")
    events["forecast footfall"] = events["forecast footfall"].round(0)
    events["kind"] = events["kind"].str.replace("_", " ").str.capitalize()
    st.dataframe(events, hide_index=True, width="stretch",
                 column_config={"date": st.column_config.DateColumn("date", format="ddd DD MMM YYYY"),
                                "forecast footfall": st.column_config.NumberColumn("forecast footfall",
                                                                                   format="localized")})
