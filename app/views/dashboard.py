"""Page 1 - Dashboard: stock health per department, items below reorder point, top shortages."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.charts import DEPT_COLOR, STATUS, style
from app.common import dept_name, load_forecasts, load_plan, load_ranked, load_table, synthetic_note
from inventory_ai import config

st.title("📊 Dashboard")
synthetic_note()

plan = load_plan()
ranked, weights = load_ranked()
pending = load_table("SELECT COUNT(*) AS n FROM purchase_requests WHERE status = 'PENDING'")["n"].iloc[0]
below = plan[plan["below_reorder_point"]]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Items below reorder point", f"{len(below)} of {len(plan)}")
c2.metric("Departments affected", f"{below['department_code'].nunique()} of {len(config.DEPARTMENTS)}")
c3.metric("Value of recommended orders", f"₹{plan['order_value'].sum():,.0f}")
c4.metric("Pending approvals", int(pending))

# ---------------------------------------------------------------- stock health per department
st.subheader("Stock health by department")
st.caption("Available stock as a % of the reorder point. Below 100% means it is time to order.")
health = plan.assign(pct=(plan["available"] / plan["reorder_point"] * 100).round(0))
cols = st.columns(len(config.DEPARTMENTS))
for col, (code, name) in zip(cols, config.DEPARTMENTS.items()):
    d = health[health["department_code"] == code].sort_values("pct")
    fig = go.Figure(go.Bar(
        x=d["pct"], y=d["name"], orientation="h", marker_color=DEPT_COLOR[code],
        customdata=d[["available", "reorder_point", "unit"]],
        hovertemplate="%{y}<br>%{x:.0f}% of reorder point<br>available %{customdata[0]:,.0f} %{customdata[2]}"
                      " / reorder point %{customdata[1]:,.0f}<extra></extra>"))
    fig.add_vline(x=100, line_dash="dot", line_color=STATUS["critical"],
                  annotation_text="reorder point", annotation_font_color="#666666")
    style(fig, height=300, x_title="% of reorder point")
    fig.update_layout(hovermode="closest", title=dict(text=f"{name} · {int((d['pct'] < 100).sum())} below",
                                                      font=dict(size=14)))
    col.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- ranked shortages
st.subheader("Top shortages (ranked by priority score)")
st.caption(f"Weights {weights['version']} ({weights['source']}): "
           + ", ".join(f"{k.replace('_', ' ')} {v:.2f}" for k, v in weights["weights"].items())
           + ". See the Priority weights page for how they are calculated.")
if ranked.empty:
    st.success("✅ No item needs an order right now.")
else:
    show = ranked.head(10).assign(
        department=lambda d: d["department_code"].map(dept_name),
        status=lambda d: d["overdue"].map({True: "⛔ order today (overdue)", False: "⚠️ order by date"}))
    st.dataframe(show[["rank", "sku", "name", "department", "available", "reorder_point", "order_qty",
                       "order_value", "order_by", "status", "priority_score"]],
                 hide_index=True, use_container_width=True,
                 column_config={"order_value": st.column_config.NumberColumn("order value (₹)", format="%.0f"),
                                "priority_score": st.column_config.ProgressColumn("priority", min_value=0,
                                                                                  max_value=1, format="%.2f")})

# ---------------------------------------------------------------- upcoming events
st.subheader("Upcoming events (next 28 days)")
cal = load_table("SELECT date, kind, name FROM calendar_events", ("date",))
upcoming = cal[(cal["date"] > pd.Timestamp(config.HISTORY_END))].sort_values("date")
ff = load_forecasts().query("kind == 'footfall'")[["date", "p50"]].rename(columns={"p50": "forecast footfall"})
upcoming = upcoming.merge(ff, on="date", how="left")
upcoming["forecast footfall"] = upcoming["forecast footfall"].round(0)
st.dataframe(upcoming.assign(date=upcoming["date"].dt.strftime("%a %d %b %Y")), hide_index=True,
             use_container_width=True)
