"""Page 5 - Approvals: pending purchase requests; approve/reject (reason required); create a request."""
import streamlit as st
from sqlalchemy.orm import Session

from app.common import can_manage, current_user, dept_name, get_user_row, load_plan, refresh, page_header
from inventory_ai.approvals import (PENDING, ApprovalError, approval_stats, check_can_decide, create_request,
                                    decide, list_requests)
from inventory_ai.db.models import PurchaseRequest
from inventory_ai.db.session import engine
from inventory_ai.inventory.priority import CRITERIA, criteria_table
from inventory_ai.rag.documents import admin_threshold

page_header("Approvals", "Approve or reject purchase requests. Nothing is ordered without a human decision.")
user = current_user()
st.caption(f"Policy POL-002: managers approve their own department up to ₹{admin_threshold():,.0f}; above that "
           "an admin must approve. A rejection needs a reason. Every decision is audited and used to learn "
           "priority weights.")

with Session(engine) as s:
    stats = approval_stats(s)
    df = list_requests(s)
c = st.columns(4)
c[0].metric("Pending", stats["pending"], border=True)
c[1].metric("Approved", stats["approved"], border=True)
c[2].metric("Rejected", stats["rejected"], border=True)
c[3].metric("Approval rate", "–" if stats["approval_rate"] is None else f"{stats['approval_rate']:.0%}", border=True)

st.subheader("Pending requests")
pending = df[df["status"] == PENDING] if len(df) else df
if pending.empty:
    st.info("No pending requests. Ask the Assistant to raise one, or create one below.")
for r in pending.itertuples():
    with st.container(border=True):
        a, b = st.columns([3, 2])
        a.markdown(f"**#{r.id} · {r.item} ({r.sku})** · {dept_name(r.department)}  \n"
                   f"{r.quantity:,.0f} units · **₹{r.total_value:,.2f}** · needs **{r.required_role}** · "
                   f"by {r.created_by} via {r.source}")
        shown = lambda v: v if isinstance(v, str) and v else "–"   # empty or missing (NaN) -> dash
        a.caption(f"Reason: {r.reason}  \nweights {shown(r.weights_version)} · model {shown(r.model_version)}")
        with Session(engine) as s:
            me = get_user_row(s)
            try:
                check_can_decide(me, s.get(PurchaseRequest, r.id), r.department)
                allowed, why = True, ""
            except ApprovalError as exc:
                allowed, why = False, str(exc)
        if not allowed:
            b.caption(f"🔒 {why}")
            continue
        reason = b.text_input("Reason (required to reject)", key=f"reason_{r.id}")
        x, y = b.columns(2)
        approve = x.button("Approve", key=f"ok_{r.id}", type="primary", width="stretch")
        reject = y.button("Reject", key=f"no_{r.id}", width="stretch")
        if approve or reject:
            with Session(engine) as s:
                try:
                    decide(s, r.id, get_user_row(s), approve, reason)
                    s.commit()
                    refresh()
                    st.rerun()
                except ApprovalError as exc:
                    b.error(str(exc))

if can_manage():
    st.subheader("Create a request manually")
    plan = load_plan()
    if user["role"] == "dept_manager":
        plan = plan[plan["department_code"] == user["department_code"]]
    with st.form("new_request"):
        sku = st.selectbox("Item", plan["sku"],
                           format_func=lambda s: f"{s} · {plan.set_index('sku').loc[s, 'name']} "
                                                 f"(recommended {plan.set_index('sku').loc[s, 'order_qty']:,.0f})")
        qty = st.number_input("Quantity", min_value=1.0, value=float(max(1, plan.set_index("sku").loc[sku, "order_qty"])))
        reason = st.text_input("Reason")
        if st.form_submit_button("Create PENDING request"):
            if len(reason.strip()) < 5:
                st.error("Please give a reason.")
            else:
                crit = criteria_table(load_plan())
                crit = crit[crit["sku"] == sku]
                criteria = {k: float(crit[k].iloc[0]) for k in CRITERIA} if len(crit) else {}
                with Session(engine) as s:
                    item_id = int(plan.set_index("sku").loc[sku, "item_id"])
                    req = create_request(s, item_id, qty, user["username"], reason, criteria, "manual",
                                         model_version=str(plan["forecast_version"].iloc[0]))
                    s.commit()
                refresh()
                st.success(f"Request #{req.id} created as PENDING (needs {req.required_role}).")

st.subheader("History")
done = df[df["status"] != PENDING] if len(df) else df
st.dataframe(done, hide_index=True, width="stretch")
