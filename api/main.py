"""REST API over the same core as the Streamlit app: `uvicorn api.main:app --port 8000`.

Why this file exists: Streamlit Community Cloud runs only the UI process, which imports
`inventory_ai` directly. Other systems (a purchasing system, a mobile app, a load test)
need HTTP. This API exposes the SAME tested functions, mostly through the SAME tool
registry the agents use, so validation, role checks and department scope are written once.

Design choices:
  - Stateless: a login returns a signed token (inventory_ai.auth.create_token), so any
    number of API copies can run behind a load balancer (docker-compose.yml, deploy/nginx.conf).
  - Read endpoints call tools; writes (requests, decisions) go through approvals.py, which
    keeps the human-approval rule and writes the audit log.
  - POST /tools/{name} runs ANY registered tool, so a tool added on exam day is in the API
    with no extra code.
Interactive docs: http://localhost:8000/docs (FastAPI generates them from the models below).
"""
from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

import inventory_ai.db.session as db_session
from inventory_ai import config
from inventory_ai.agents.coordinator import ask
from inventory_ai.agents.tools import REGISTRY, RunWhatIfIn, ToolContext, execute
from inventory_ai.approvals import ApprovalError, decide, list_requests
from inventory_ai.audit import read_log
from inventory_ai.auth import authenticate, create_token, verify_token
from inventory_ai.db.models import Item, User

app = FastAPI(
    title="GenAI Inventory Assistant API",
    version="1.0",
    description=f"{config.SYNTHETIC_LABEL}. Log in at POST /auth/token, then send "
                "'Authorization: Bearer <token>'. Purchase requests are only ever created as PENDING.",
)
bearer = HTTPBearer(auto_error=False)
if config.API_SECRET == config.DEV_API_SECRET:
    logging.getLogger("uvicorn.error").warning(
        "API_SECRET is not set: using the demo secret, so tokens can be forged. Set API_SECRET in .env.")


# ====================================================================== dependencies

def get_engine() -> Engine:
    """The database engine (read at call time, so tests can point it at a copy)."""
    return db_session.engine


def current_user(creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> dict:
    """The token's payload {sub, role, dept, exp}; 401 if missing, forged or expired."""
    payload = verify_token(creds.credentials) if creds else None
    if payload is None:
        raise HTTPException(401, "Missing, invalid or expired token. Log in at POST /auth/token.",
                            headers={"WWW-Authenticate": "Bearer"})
    return payload


def run_tool(name: str, args: dict, user: dict, engine: Engine) -> dict:
    """Run a registered tool as this user and turn a refusal into the right HTTP status."""
    tool = REGISTRY.get(name)
    if tool is None:
        raise HTTPException(404, f"No tool called '{name}'")
    if user["role"] not in tool.allowed_roles:
        raise HTTPException(403, f"Role '{user['role']}' may not use {name}")
    ctx = ToolContext(engine, user["sub"], user["role"], user.get("dept"))
    result = execute(tool, args, ctx)
    if not result.ok:
        error = result.output.get("error", "Tool failed")
        # execute() reports bad arguments with this prefix (pydantic validation); anything else is a
        # refusal or a lookup failure, e.g. an unknown SKU.
        raise HTTPException(422 if error.startswith("Invalid arguments") else 400, error)
    return result.output


# ====================================================================== request / response models

class LoginIn(BaseModel):
    username: str
    password: str


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    department: str | None
    expires_in_hours: float


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    use_llm: bool = Field(True, description="False = rule-based mode (same tools, fixed plan, ~1 s)")


class RequestIn(BaseModel):
    sku: str = Field(description="Item SKU or name")
    quantity: float = Field(gt=0)
    reason: str = Field(min_length=10)


class DecisionIn(BaseModel):
    approve: bool
    reason: str = Field("", description="Required when rejecting (policy POL-002)")


# ====================================================================== public endpoints

@app.get("/health", tags=["system"])
def health(engine: Engine = Depends(get_engine)) -> dict:
    """Liveness check for Docker / load balancers: the database answers and has items."""
    with Session(engine) as s:
        items = s.scalar(select(func.count()).select_from(Item))
    return {"status": "ok", "items": items, "synthetic_data": True}


@app.post("/auth/token", response_model=TokenOut, tags=["auth"])
def login(body: LoginIn, engine: Engine = Depends(get_engine)) -> TokenOut:
    """Check the password (PBKDF2) once and return a signed token for the next requests."""
    with Session(engine) as s:
        user = authenticate(s, body.username, body.password)
    if user is None:
        raise HTTPException(401, "Wrong username or password")
    token = create_token(user.username, user.role, user.department_code)
    return TokenOut(access_token=token, role=user.role, department=user.department_code,
                    expires_in_hours=config.API_TOKEN_HOURS)


# ====================================================================== read endpoints (tools)

@app.get("/stock", tags=["inventory"])
def stock(sku: str | None = None, department: str | None = None, user: dict = Depends(current_user),
          engine: Engine = Depends(get_engine)) -> dict:
    """Current stock vs reorder point, for one item or a department (or everything)."""
    return run_tool("get_stock", {"sku": sku, "department": department}, user, engine)


@app.get("/forecast/{sku}", tags=["inventory"])
def forecast(sku: str, days: int = Query(14, ge=1, le=28), user: dict = Depends(current_user),
             engine: Engine = Depends(get_engine)) -> dict:
    """P10 / P50 / P90 daily demand forecast for the next `days` days.
    `model_used` = the algorithm (XGBoost); `model_version` = which trained version of it."""
    return run_tool("get_forecast", {"sku": sku, "days": days}, user, engine)


@app.get("/reorder/{sku}", tags=["inventory"])
def reorder(sku: str, plan_offset_days: int = Query(0, ge=0, le=14), user: dict = Depends(current_user),
            engine: Engine = Depends(get_engine)) -> dict:
    """Lead-time demand, safety stock, reorder point, order quantity and order-by date."""
    return run_tool("compute_reorder", {"sku": sku, "plan_offset_days": plan_offset_days}, user, engine)


@app.get("/shortages", tags=["inventory"])
def shortages(department: str | None = None, user: dict = Depends(current_user),
              engine: Engine = Depends(get_engine)) -> dict:
    """Items needing an order, ranked by priority score (entropy + learned weights)."""
    return run_tool("rank_shortages", {"department": department}, user, engine)


@app.post("/what-if", tags=["inventory"])
def what_if(body: RunWhatIfIn, user: dict = Depends(current_user), engine: Engine = Depends(get_engine)) -> dict:
    """Re-run the forecasts and reorder plan under a scenario (nothing is retrained or saved)."""
    return run_tool("run_what_if", body.model_dump(), user, engine)


@app.get("/policies/search", tags=["policies"])
def search_policies(q: str = Query(min_length=3), department: str | None = None,
                    user: dict = Depends(current_user), engine: Engine = Depends(get_engine)) -> dict:
    """RAG search over the versioned policy documents."""
    return run_tool("retrieve_policy", {"query": q, "department": department}, user, engine)


@app.get("/tools", tags=["tools"])
def list_tools(user: dict = Depends(current_user)) -> list[dict]:
    """Every tool this user may run, with its JSON schema (the same schema the LLM sees)."""
    return [{"name": t.name, "description": t.description, "sensitive": t.sensitive,
             "parameters": t.schema()["function"]["parameters"]}
            for t in REGISTRY.values() if user["role"] in t.allowed_roles]


@app.post("/tools/{name}", tags=["tools"])
def call_tool(name: str, args: dict[str, Any] | None = None, user: dict = Depends(current_user),
              engine: Engine = Depends(get_engine)) -> dict:
    """Run any registered tool by name with a JSON body of arguments."""
    return run_tool(name, args or {}, user, engine)


# ====================================================================== assistant

@app.post("/ask", tags=["assistant"])
def ask_assistant(body: AskIn, user: dict = Depends(current_user), engine: Engine = Depends(get_engine)) -> dict:
    """Ask the Inventory Coordinator. Returns the answer, the guardrail checks and the tools it used."""
    r = ask(body.question, engine, user["sub"], user["role"], user.get("dept"), use_llm=body.use_llm)
    return {"answer": r.answer, "mode": r.mode, "fallback_reason": r.fallback_reason,
            "grounding": {"numbers_checked": r.grounding.checked, "ungrounded_numbers": r.grounding.ungrounded,
                          "wrong_item_numbers": r.grounding.wrong_item,
                          "citations_checked": r.grounding.citations_checked,
                          "unknown_citations": r.grounding.unknown_citations},
            "tool_calls": [{"tool": x.tool, "arguments": x.arguments, "ok": x.ok} for x in r.results],
            "sources": [{k: p[k] for k in ("doc_id", "version", "section")} for p in r.sources],
            "request_ids": r.request_ids, "weights_version": r.weights_version,
            "model_version": r.model_version, "seconds": r.seconds, "tokens": r.tokens,
            "synthetic_data": True}


# ====================================================================== purchase requests (human approval)

@app.get("/requests", tags=["approvals"])
def get_requests(status: str | None = Query(None, pattern="^(PENDING|APPROVED|REJECTED)$"),
                 user: dict = Depends(current_user), engine: Engine = Depends(get_engine)) -> list[dict]:
    """Purchase requests, newest first."""
    with Session(engine) as s:
        df = list_requests(s, status)
    return df.astype(object).where(df.notna(), None).to_dict(orient="records") if len(df) else []


@app.post("/requests", status_code=201, tags=["approvals"])
def create_purchase_request(body: RequestIn, user: dict = Depends(current_user),
                            engine: Engine = Depends(get_engine)) -> dict:
    """Create a PENDING request (dept_manager / admin). Nothing is ordered until a human approves it."""
    return run_tool("create_purchase_request", body.model_dump(), user, engine)


@app.post("/requests/{request_id}/decision", tags=["approvals"])
def decide_request(request_id: int, body: DecisionIn, user: dict = Depends(current_user),
                   engine: Engine = Depends(get_engine)) -> dict:
    """Approve or reject a PENDING request; role, department and value threshold are checked."""
    with Session(engine) as s:
        db_user = s.scalar(select(User).where(User.username == user["sub"]))
        if db_user is None:
            raise HTTPException(401, "User no longer exists")
        try:
            req = decide(s, request_id, db_user, body.approve, body.reason)
        except ValueError as exc:            # no such request
            raise HTTPException(404, str(exc)) from exc
        except ApprovalError as exc:         # wrong role / department / already decided / no reason
            raise HTTPException(403, str(exc)) from exc
        s.commit()
        return {"request_id": req.id, "status": req.status, "decided_by": req.decided_by}


# ====================================================================== audit

@app.get("/audit", tags=["audit"])
def audit(limit: int = Query(50, ge=1, le=500), action: str | None = None, user: dict = Depends(current_user),
          engine: Engine = Depends(get_engine)) -> list[dict]:
    """Audit log, newest first (managers and admins only)."""
    if user["role"] not in ("dept_manager", "admin"):
        raise HTTPException(403, "Only managers and admins can read the audit log")
    with Session(engine) as s:
        df = read_log(s, limit, action=action)
    rows = df.astype(object).where(df.notna(), None).to_dict(orient="records") if len(df) else []
    for row in rows:                       # details are stored as JSON text; return them as an object
        row["details"] = json.loads(row["details"]) if row.get("details") else {}
    return rows
