"""Page 7 - Evaluation: the deck's five metrics (WAPE, stockout days, excess inventory,
RAG retrieval accuracy, approval/override rate), measured on synthetic data."""
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy.orm import Session

from app.charts import DEPT_COLOR, SERIES, style
from app.common import dept_name, load_backtest, load_forecasts, load_plan, page_header
from inventory_ai.approvals import approval_stats
from inventory_ai.db.session import engine
from inventory_ai.evaluation import REVIEW_PERIOD_DAYS, excess_inventory, stockout_days

page_header("Evaluation", "The five success measures from the proposal, measured on our data.")

plan = load_plan()
fc = load_forecasts().query("kind == 'demand'")
bt = load_backtest()

# ---------------------------------------------------------------- 1. WAPE
st.subheader("1 · Forecast accuracy (WAPE)")
o = bt[bt["level"] == "overall"].set_index(["target", "method"])["wape"]
c = st.columns(4)
c[0].metric("Footfall · Prophet", f"{o[('footfall', 'prophet')]:.1%}",
            f"best baseline {min(o[('footfall', 'seasonal_naive')], o[('footfall', 'moving_avg_28')]):.1%}",
            delta_color="off", delta_arrow="off", border=True)
c[1].metric("Item demand · XGBoost", f"{o[('demand', 'xgboost')]:.1%}",
            f"best baseline {min(o[('demand', 'seasonal_naive')], o[('demand', 'moving_avg_28')]):.1%}",
            delta_color="off", delta_arrow="off", border=True)
cov = bt[(bt["level"] == "overall") & bt["interval_coverage"].notna()].set_index("target")["interval_coverage"]
c[2].metric("P10–P90 coverage · footfall", f"{cov['footfall']:.0%}", "ideal 80%", delta_color="off", delta_arrow="off", border=True)
c[3].metric("P10–P90 coverage · demand", f"{cov['demand']:.0%}", "ideal 80%", delta_color="off", delta_arrow="off", border=True)

# ---------------------------------------------------------------- 2. stockout days
st.subheader("2 · Stockout days (projected, next 28 days)")
so = stockout_days(plan, fc)
c = st.columns(3)
c[0].metric("Item-days short if nothing is ordered", int(so["stockout_days_no_order"].sum()), border=True)
c[1].metric("Item-days short with the recommended orders", int(so["stockout_days_with_order"].sum()), border=True)
c[2].metric("Items that run out without an order", int((so["stockout_days_no_order"] > 0).sum()), border=True)
fig = go.Figure([go.Bar(x=so["sku"], y=so["stockout_days_no_order"], name="No order", marker_color=SERIES[1]),
                 go.Bar(x=so["sku"], y=so["stockout_days_with_order"], name="With recommended order",
                        marker_color=SERIES[0])])
st.plotly_chart(style(fig, y_title="days short").update_layout(barmode="group"), width="stretch")
st.caption("Projected stock = available − cumulative P50 forecast; a recommended order is assumed to arrive after "
           "the lead time. Remaining short days come from items whose stock runs out before an order placed "
           "today can arrive.")

# ---------------------------------------------------------------- 3. excess inventory
st.subheader("3 · Excess inventory")
ex = excess_inventory(plan)
c = st.columns(2)
c[0].metric("Items above target maximum", int((ex["excess_units"] > 0).sum()), border=True)
c[1].metric("Value of excess stock", f"₹{ex['excess_value'].sum():,.0f}", border=True)
st.caption(f"Target maximum = reorder point + {REVIEW_PERIOD_DAYS} days of average demand (one review cycle).")
by_dept = ex.groupby("department_code")["excess_value"].sum()
fig = go.Figure(go.Bar(x=[dept_name(d) for d in by_dept.index], y=by_dept.values,
                       marker_color=[DEPT_COLOR[d] for d in by_dept.index]))
st.plotly_chart(style(fig, height=280, y_title="₹ above target").update_layout(hovermode="closest"),
                width="stretch")

# ---------------------------------------------------------------- 4. RAG
st.subheader("4 · RAG retrieval accuracy")


@st.cache_data(ttl=3600, show_spinner="Running 20 labelled policy questions...")
def rag_eval():
    from inventory_ai.rag.evaluation import evaluate
    from inventory_ai.rag.retriever import get_retriever
    return evaluate(get_retriever())


scores, table = rag_eval()
c = st.columns(3)
c[0].metric("Right policy ranked first (hit@1)", f"{scores['hit@1']:.0%}", border=True)
c[1].metric("Right policy in top 3 (hit@3)", f"{scores['hit@3']:.0%}", border=True)
c[2].metric("Retriever", scores["backend"], border=True)
with st.expander("All 20 questions"):
    st.dataframe(table, hide_index=True, width="stretch")

# ---------------------------------------------------------------- 5. approvals
st.subheader("5 · Approval / override rate")
with Session(engine) as s:
    a = approval_stats(s)
c = st.columns(3)
c[0].metric("Decided requests", a["decided"], border=True)
c[1].metric("Approval rate", "–" if a["approval_rate"] is None else f"{a['approval_rate']:.0%}", border=True)
c[2].metric("Override (reject) rate", "–" if a["override_rate"] is None else f"{a['override_rate']:.0%}", border=True)
st.caption("Counts human decisions on real requests made in this app (the generated training history is excluded).")
