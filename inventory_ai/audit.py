"""Audit log: an append-only record of every important action.

Why this file exists: slides 4 and 8 promise audit logging. For every request,
approval, rejection, agent answer and weight change we record who, what, when,
the inputs, and which forecast model and priority-weights versions were used, so
any recommendation can be traced back later. There is no update or delete function.
"""
from __future__ import annotations

import json
from datetime import date, datetime

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from inventory_ai.db.models import AuditLog


def _json_default(o):
    if isinstance(o, (date, datetime)):
        return o.isoformat()
    return str(o)


def log_event(session: Session, username: str, action: str, details: dict,
              weights_version: str | None = None, model_version: str | None = None) -> AuditLog:
    """Append one audit entry (committed with the caller's transaction)."""
    entry = AuditLog(ts=datetime.now().replace(microsecond=0), username=username, action=action,
                     details=json.dumps(details, default=_json_default),
                     weights_version=weights_version, model_version=model_version)
    session.add(entry)
    session.flush()
    return entry


def read_log(session: Session, limit: int = 100, action: str | None = None,
             username: str | None = None) -> pd.DataFrame:
    """Most recent entries first, optionally filtered."""
    q = select(AuditLog).order_by(AuditLog.id.desc()).limit(limit)
    if action:
        q = q.where(AuditLog.action == action)
    if username:
        q = q.where(AuditLog.username == username)
    rows = session.scalars(q).all()
    return pd.DataFrame([{"id": r.id, "time": r.ts, "user": r.username, "action": r.action,
                          "details": r.details, "weights_version": r.weights_version,
                          "model_version": r.model_version} for r in rows])
