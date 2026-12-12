"""Page 3 - What-if simulator: manual mode (slide 5) and data-driven mode (re-runs the models)."""
from datetime import timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.charts import SERIES, ink, style
from app.common import dept_name, page_header
from inventory_ai import config
from inventory_ai.db.session import engine
from inventory_ai.inventory.simulate import ManualInput, SLIDE5_INPUTS, WhatIf, manual_what_if, run_what_if
from inventory_ai.rag.documents import service_levels

page_header("What-if simulator", "Change attendance, supplier delays or events and see how reorder points and orders change.")
tab_data, tab_manual = st.tabs(["Data-driven (forecasts)", "Manual mode (slide 5)"])

# ---------------------------------------------------------------- data-driven
with tab_data:
    controls = st.container(border=True)
    controls.caption("Footfall is rebuilt from Prophet's components and XGBoost re-forecasts every item; reorder "
                     "points then use the same formulas as the normal plan. Nothing is retrained.")
    c1, c2, c3 = controls.columns(3)
    attendance = c1.slider("Attendance change (%)", -30, 50, 20, step=5)
    delay = c2.slider("Extra supplier delay (days)", 0, 7, 2)
    offset = c3.slider("Plan as of (days from today)", 0, 14, 0,
                       help="0 = today. Higher values project stock forward using the forecast, "
                            "so events inside the next lead time show up in the reorder point.")
    c4, c5, c6 = controls.columns(3)
    conv = c4.toggle("Winter convention (18–20 Dec) on", True)
    cinema = c5.toggle("Film releases on", True)
    add_conv = c6.date_input("Add an extra 3-day convention starting", value=None,
                             min_value=config.HISTORY_END + timedelta(days=1),
                             max_value=config.HISTORY_END + timedelta(days=26))
    dept_filter = controls.multiselect("Departments", list(config.DEPARTMENTS), default=list(config.DEPARTMENTS),
                                 format_func=dept_name)

    @st.cache_data(ttl=300, show_spinner="Re-running the forecasting models...")
    def simulate(attendance, delay, conv, cinema, add_conv, offset):
        r = run_what_if(engine, WhatIf(attendance, delay, conv, cinema, add_conv, offset), service_levels())
        return r.comparison(), r.baseline, r.plan, r.footfall

    comp, base, plan, footfall = simulate(attendance, delay, conv, cinema, add_conv, offset)
    comp = comp[comp["department_code"].isin(dept_filter)]

    m1, m2, m3 = st.columns(3)
    m1.metric("Items below reorder point", int(plan["below_reorder_point"].sum()),
              int(plan["below_reorder_point"].sum() - base["below_reorder_point"].sum()), delta_color="inverse", border=True)
    m2.metric("Units to order (all items)", f"{plan['order_qty'].sum():,.0f}",
              f"{plan['order_qty'].sum() - base['order_qty'].sum():+,.0f}", delta_color="off", delta_arrow="off", border=True)
    m3.metric("Value to order", f"₹{plan['order_value'].sum():,.0f}",
              f"₹{plan['order_value'].sum() - base['order_value'].sum():+,.0f}", delta_color="off", delta_arrow="off", border=True)

    show = comp[(comp["order_qty_base"] > 0) | (comp["order_qty_whatif"] > 0)].copy()
    show["department"] = show["department_code"].map(dept_name)
    st.subheader("Items that need an order")
    number = lambda label: st.column_config.NumberColumn(label, format="localized")   # 1,234 style
    st.dataframe(show[["sku", "name", "department", "available", "lead_time_days_base", "lead_time_days_whatif",
                       "reorder_point_base", "reorder_point_whatif", "order_qty_base", "order_qty_whatif"]],
                 hide_index=True, width="stretch",
                 column_config={"available": number("available"),
                                "lead_time_days_base": number("lead time (days)"),
                                "lead_time_days_whatif": number("→ what-if"),
                                "reorder_point_base": number("reorder point"),
                                "reorder_point_whatif": number("→ what-if"),
                                "order_qty_base": number("order qty"),
                                "order_qty_whatif": number("→ what-if")})

    top = show.head(10)
    fig = go.Figure([go.Bar(x=top["name"], y=top["order_qty_base"], name="Base order qty", marker_color=SERIES[0]),
                     go.Bar(x=top["name"], y=top["order_qty_whatif"], name="What-if order qty",
                            marker_color=SERIES[1])])
    st.plotly_chart(style(fig, y_title="units").update_layout(barmode="group"), width="stretch")
    st.caption("Units differ between items (pieces, litres, kg), so compare each item's pair of bars, not bars "
               "across items.")

    if footfall is not None:
        st.subheader("Footfall: baseline vs scenario")
        fig = go.Figure([go.Scatter(x=footfall["date"], y=footfall["baseline"], name="Baseline footfall",
                                    line=dict(color=SERIES[0], width=2)),
                         go.Scatter(x=footfall["date"], y=footfall["scenario"], name="Scenario footfall",
                                    line=dict(color=SERIES[1], width=2))])
        st.plotly_chart(style(fig, y_title="visitors per day"), width="stretch")

# ---------------------------------------------------------------- manual (slide 5)
with tab_manual:
    st.markdown("Reproduces **slide 5** of the proposal: daily demand assumed constant over the lead time. "
                "Reorder point = daily demand × lead time + safety stock; order = max(0, reorder point − "
                "available).")
    c1, c2 = st.columns(2)
    m_att = c1.number_input("Attendance change (%)", -50, 100, 20, step=5)
    m_delay = c2.number_input("Lead-time delay (days)", 0, 10, 2)
    inputs = st.data_editor(pd.DataFrame([vars(m) for m in SLIDE5_INPUTS]), hide_index=True,
                            width="stretch", disabled=["department"])
    result = manual_what_if([ManualInput(**r) for r in inputs.to_dict(orient="records")], m_att, m_delay)
    st.dataframe(result, hide_index=True, width="stretch")
    fig = go.Figure([go.Bar(x=result["department"], y=result["base_reorder_point"], name="Base reorder point",
                            marker_color=SERIES[0]),
                     go.Bar(x=result["department"], y=result["whatif_reorder_point"], name="What-if reorder point",
                            marker_color=SERIES[1]),
                     go.Bar(x=result["department"], y=result["available"], name="Available stock",
                            marker_color=ink("neutral"))])
    st.plotly_chart(style(fig, y_title="units").update_layout(barmode="group"), width="stretch")
    if m_att == 20 and m_delay == 2 and inputs.equals(pd.DataFrame([vars(m) for m in SLIDE5_INPUTS])):
        st.success("✅ Matches slide 5: orders 1,422 / 902 / 336 (checked by tests/test_inventory.py).")
