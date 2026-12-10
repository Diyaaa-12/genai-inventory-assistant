"""Page 6 - Priority weights: entropy calculation step by step, learned weights, blend, history."""
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.charts import SERIES, style
from app.common import load_plan, load_ranked, load_table, page_header
from inventory_ai.inventory.priority import ALPHA_CAP, CRITERIA, MIN_DECISIONS, criteria_table

page_header("Priority weights", "How shortages are ranked: entropy weights, weights learned from past decisions, and their blend.")
st.markdown("**Priority score = Σ weightᵢ × normalised criterionᵢ.** The weights are calculated, not chosen: "
            "the **Entropy Weight Method** uses how much each criterion varies across today's shortages, and "
            "**logistic regression** learns from managers' approve/reject decisions. They are blended with "
            f"α = 0 below {MIN_DECISIONS} decisions, then min({ALPHA_CAP}, n/100).")

ranked, info = load_ranked()
ent, lrn = info["entropy"], info["learned"]

c = st.columns(4)
c[0].metric("Weights in use", info["version"], border=True)
c[1].metric("Source", info["source"], border=True)
c[2].metric("α (share of learned)", f"{info['alpha']:.2f}", border=True)
c[3].metric("Decisions available", lrn.n_decisions, border=True)

w = pd.DataFrame({"entropy": ent.weights, "learned": lrn.weights if lrn.weights is not None else None,
                  "final (blended)": pd.Series(info["weights"])}).reindex(CRITERIA)
fig = go.Figure([go.Bar(x=w.index, y=w[col], name=col, marker_color=SERIES[i])
                 for i, col in enumerate(w.columns) if w[col].notna().any()])
st.plotly_chart(style(fig, y_title="weight").update_layout(barmode="group"), width="stretch")

st.subheader("Step 1 — Entropy Weight Method on today's shortages")
if ent.note:
    st.info(ent.note)
# Same row order the entropy calculation used (before ranking), labelled by SKU.
crit = criteria_table(load_plan()).set_index("sku")[CRITERIA]
with st.expander("a) Raw criteria", expanded=True):
    st.dataframe(crit.round(3), width="stretch")
    st.caption("shortage ratio = order qty / reorder point · urgency = lead time / days of cover · criticality "
               "1–5 from policy POL-001 · stockout cost = shortage units × penalty per unit (₹)")
with st.expander("b) Min-max normalised: x' = (x − min) / (max − min)"):
    st.dataframe(ent.normalised.set_axis(crit.index).round(3), width="stretch")
with st.expander("c) Proportions: p = x' / Σ x'"):
    st.dataframe(ent.proportions.set_axis(crit.index).round(3), width="stretch")
st.markdown("d) Entropy, divergence and weight per criterion")
st.dataframe(pd.DataFrame({"entropy e = −(1/ln n) Σ p ln p": ent.entropy, "divergence d = 1 − e": ent.divergence,
                           "weight w = d / Σ d": ent.weights}).round(4), width="stretch")
st.caption("A criterion with the same value for every shortage has entropy 1 and weight 0: it cannot help to "
           "rank them.")

st.subheader("Step 2 — Learned from approval history (logistic regression)")
if lrn.weights is None:
    st.info(lrn.note)
else:
    st.dataframe(pd.DataFrame({"coefficient (standardised)": lrn.coefficients,
                               "weight = max(0, coef) / Σ": lrn.weights}).round(4), width="stretch")
    st.caption(f"Fitted on {lrn.n_decisions} decisions (approval rate {lrn.approval_rate:.0%}). The starting "
               "history comes from scripts/make_decision_history.py; real decisions from the Approvals page are added "
               "automatically.")

st.subheader("Step 3 — Ranked shortages")
st.dataframe(ranked[["rank", "sku", "name", "priority_score", *CRITERIA]].round(3), hide_index=True,
             width="stretch")

st.subheader("Weight history")
hist = load_table("SELECT version, source, alpha, n_decisions, weights, created_at FROM weight_sets ORDER BY id DESC")
hist["weights"] = hist["weights"].map(lambda s: ", ".join(f"{k} {v:.3f}" for k, v in json.loads(s).items()))
st.dataframe(hist, hide_index=True, width="stretch")
