"""Purchase requests and human approval (human-in-the-loop).

Why this file exists: the assistant must never place an order by itself
(slide 4: "approval gates every sensitive action"). The flow is:

    create_request()  -> status PENDING  (by the agent or a manager)
    decide()          -> APPROVED or REJECTED, only by a human with the right role:
                         department manager for their own department up to the
                         threshold in policy POL-002, admin above it or for any department.
                         A rejection needs a written reason.

Each decision is also saved as a training example (decisions table) for the
learned priority weights; this closes the deck's "Replan" loop.
"""
from __future__ import annotations

import json
from datetime import datetime

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from inventory_ai.audit import log_event
from inventory_ai.auth import can_approve
from inventory_ai.db.models import Decision, Item, PurchaseRequest, User
from inventory_ai.rag.documents import admin_threshold

PENDING, APPROVED, REJECTED = "PENDING", "APPROVED", "REJECTED"


class ApprovalError(Exception):
    """Raised when a user may not perform an approval action."""


def create_request(session: Session, item_id: int, quantity: float, requested_by: str, reason: str,
                   criteria: dict | None = None, source: str = "manual", weights_version: str | None = None,
                   model_version: str | None = None) -> PurchaseRequest:
    """Create a PENDING request. Nothing is ordered until a human approves it."""
    if quantity <= 0:
        raise ValueError("Quantity must be positive")
    item = session.get(Item, item_id)
    if item is None:
        raise ValueError(f"Unknown item id {item_id}")
    total = round(quantity * item.unit_cost, 2)
    required = "admin" if total > admin_threshold() else "dept_manager"
    req = PurchaseRequest(
        item_id=item_id, quantity=quantity, unit_cost=item.unit_cost, total_value=total, status=PENDING,
        required_role=required, reason=reason, source=source, created_by=requested_by,
        created_at=datetime.now().replace(microsecond=0), criteria=json.dumps(criteria or {}),
        weights_version=weights_version, model_version=model_version)
    session.add(req)
    session.flush()
    log_event(session, requested_by, "purchase_request_created",
              {"request_id": req.id, "sku": item.sku, "quantity": quantity, "total_value": total,
               "required_role": required, "reason": reason, "source": source, "criteria": criteria or {}},
              weights_version, model_version)
    return req


def check_can_decide(user: User, req: PurchaseRequest, department_code: str) -> None:
    """Raise ApprovalError unless `user` may approve/reject this request."""
    if not can_approve(user, department_code):
        raise ApprovalError(f"{user.username} ({user.role}) cannot decide requests for department {department_code}")
    if req.required_role == "admin" and user.role != "admin":
        raise ApprovalError(f"Requests above Rs {admin_threshold():,.0f} need an admin (policy POL-002)")


def decide(session: Session, request_id: int, user: User, approve: bool, reason: str = "") -> PurchaseRequest:
    """Approve or reject a PENDING request (a rejection needs a reason)."""
    req = session.get(PurchaseRequest, request_id)
    if req is None:
        raise ValueError(f"No purchase request {request_id}")
    if req.status != PENDING:
        raise ApprovalError(f"Request {request_id} is already {req.status}")
    item = session.get(Item, req.item_id)
    check_can_decide(user, req, item.department_code)
    if not approve and not reason.strip():
        raise ApprovalError("A rejection must include a reason (policy POL-002)")

    req.status = APPROVED if approve else REJECTED
    req.decided_by, req.decided_at = user.username, datetime.now().replace(microsecond=0)
    req.decision_reason = reason.strip() or None

    # Save the decision with the criteria the item had, as training data for learned weights.
    crit = json.loads(req.criteria or "{}")
    if all(k in crit for k in ("shortage_ratio", "urgency", "criticality", "stockout_cost")):
        session.add(Decision(item_id=req.item_id, decided_at=req.decided_at, decided_by=user.username,
                             approved=approve, shortage_ratio=crit["shortage_ratio"], urgency=crit["urgency"],
                             criticality=crit["criticality"], stockout_cost=crit["stockout_cost"],
                             purchase_request_id=req.id, synthetic=False))
    log_event(session, user.username, "purchase_request_" + req.status.lower(),
              {"request_id": req.id, "sku": item.sku, "quantity": req.quantity,
               "total_value": req.total_value, "reason": reason},
              req.weights_version, req.model_version)
    return req


def list_requests(session: Session, status: str | None = None) -> pd.DataFrame:
    q = (select(PurchaseRequest, Item.sku, Item.name, Item.department_code)
         .join(Item, Item.id == PurchaseRequest.item_id).order_by(PurchaseRequest.id.desc()))
    if status:
        q = q.where(PurchaseRequest.status == status)
    rows = []
    for req, sku, name, dept in session.execute(q).all():
        rows.append({"id": req.id, "sku": sku, "item": name, "department": dept, "quantity": req.quantity,
                     "total_value": req.total_value, "status": req.status, "required_role": req.required_role,
                     "reason": req.reason, "source": req.source, "created_by": req.created_by,
                     "created_at": req.created_at, "decided_by": req.decided_by,
                     "decision_reason": req.decision_reason, "weights_version": req.weights_version,
                     "model_version": req.model_version})
    return pd.DataFrame(rows)


def approval_stats(session: Session) -> dict:
    """Approval / override rate (deck metric) over real (non-synthetic) human decisions."""
    df = list_requests(session)
    decided = df[df["status"].isin([APPROVED, REJECTED])] if len(df) else df
    n = len(decided)
    approved = int((decided["status"] == APPROVED).sum()) if n else 0
    return {"decided": n, "approved": approved, "rejected": n - approved,
            "approval_rate": approved / n if n else None,
            "override_rate": (n - approved) / n if n else None,
            "pending": int((df["status"] == PENDING).sum()) if len(df) else 0}
