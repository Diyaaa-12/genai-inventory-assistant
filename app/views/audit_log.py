"""Page 8 - Audit log: who did what, when, with which inputs, model version and weights version."""
import json

import pandas as pd
import streamlit as st
from sqlalchemy.orm import Session

from app.common import page_header
from inventory_ai.audit import read_log
from inventory_ai.db.session import engine

page_header("Audit log", "Every answer, request, decision, import and retraining, with who did it and when.")
st.caption("Append-only: the app has no function to edit or delete entries.")

with Session(engine) as s:
    log = read_log(s, limit=500)

if log.empty:
    st.info("No entries yet. Use the Assistant or Approvals pages.")
    st.stop()

c1, c2, c3 = st.columns(3)
action = c1.multiselect("Action", sorted(log["action"].unique()))
user = c2.multiselect("User", sorted(log["user"].unique()))
limit = c3.number_input("Show latest", 10, 500, 100, step=10)
# Start with "keep every row", then narrow by each filter the user picked (empty filter = no narrowing).
keep = pd.Series(True, index=log.index)
if action:
    keep &= log["action"].isin(action)
if user:
    keep &= log["user"].isin(user)
view = log[keep].head(limit)

st.dataframe(view.drop(columns=["details"]), hide_index=True, width="stretch")
entry = st.selectbox("Show details of entry", view["id"])
st.json(json.loads(view.set_index("id").loc[entry, "details"]))
