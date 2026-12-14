"""Tool registry: the ONLY way agents touch data. Every number the assistant says comes from here.

Why this file exists: the LLM is good at deciding WHAT to look up and explaining
results, and bad at arithmetic. So it never calculates; it calls tools. Each tool is:

    a Python function   - does the work using the tested core code
    an input model      - pydantic: validates the LLM's arguments; its JSON schema
                          is what the LLM sees (Groq "function calling")
    an output model     - pydantic: checks what we send back
    allowed_roles       - who may trigger it (role-based access, slide 6)
    sensitive           - True means it changes something important; such tools only
                          ever create PENDING requests that a human must approve

Scoping: a department agent runs with ctx.scope_department set, and execute()
refuses any item or department outside that scope (slide 4: scoped tools).

ADDING A TOOL (exam day): write one function `def my_tool(ctx, args) -> dict`, one
input model, and one `register(Tool(...))` call at the bottom of this file. See docs/EXTENDING.md.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from inventory_ai import config
from inventory_ai.approvals import create_request
from inventory_ai.audit import read_log
from inventory_ai.db.models import Item
from inventory_ai.inventory.priority import CRITERIA, criteria_table, prioritise
from inventory_ai.inventory.simulate import WhatIf, compute_plan, load_plan_inputs, run_what_if
from inventory_ai.rag.documents import service_levels
from inventory_ai.rag.retriever import retrieve

Dept = Literal[tuple(config.DEPARTMENTS)]   # the allowed codes come from config: FC, HK, FM (+ any added)
ALL_ROLES = ("viewer", "dept_manager", "admin")


# ====================================================================== context and registry types

@dataclass
class ToolContext:
    """Who is asking and what they may touch. One per agent run."""
    engine: Engine
    username: str
    role: str
    user_department: str | None = None
    scope_department: str | None = None          # set for department agents
    cache: dict = field(default_factory=dict)     # plans computed during this run

    def scoped(self, department: str) -> "ToolContext":
        """Same user, restricted to one department (shares the cache)."""
        return ToolContext(self.engine, self.username, self.role, self.user_department, department, self.cache)


class ToolError(Exception):
    """A refusal or failure that is reported back to the agent as the tool's result."""


@dataclass
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    func: Callable[[ToolContext, Any], dict]
    output_model: type[BaseModel] | None = None
    allowed_roles: tuple[str, ...] = ALL_ROLES
    sensitive: bool = False

    def schema(self) -> dict:
        """OpenAI/Groq function-calling schema, generated from the pydantic input model."""
        params = self.input_model.model_json_schema()
        params.pop("title", None)
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": params}}


@dataclass
class ToolResult:
    tool: str
    arguments: dict
    ok: bool
    output: dict

    def as_message_content(self) -> str:
        """The result as the LLM sees it: compacted, because every loop step re-sends all earlier
        messages and the Groq free tier allows only 8,000 tokens per minute. The FULL output is
        kept in self.output; the grounding check and the UI trace use that, not this text."""
        text = json.dumps(_compact(self.output), default=str, separators=(",", ":"))
        return text if len(text) <= MAX_TOOL_CHARS else text[:MAX_TOOL_CHARS] + '..."(truncated)"'


MAX_TOOL_CHARS = 1500     # about 400 tokens per tool result
MAX_LIST_ITEMS = 7        # e.g. 28 forecast days -> the first week (totals and peak day are kept separately)


def _compact(obj):
    """Shorten long lists (keep the first MAX_LIST_ITEMS and say how many were left out)."""
    if isinstance(obj, dict):
        return {k: _compact(v) for k, v in obj.items()}
    if isinstance(obj, list):
        short = [_compact(v) for v in obj[:MAX_LIST_ITEMS]]
        if len(obj) > MAX_LIST_ITEMS:
            short.append(f"... {len(obj) - MAX_LIST_ITEMS} more not shown ({len(obj)} in total)")
        return short
    return obj


REGISTRY: dict[str, Tool] = {}


def register(tool: Tool) -> Tool:
    REGISTRY[tool.name] = tool
    return tool


def execute(tool: Tool, raw_args: dict | str | None, ctx: ToolContext) -> ToolResult:
    """Validate -> check role -> run -> validate output. Never raises: errors go back to the agent."""
    try:
        args_dict = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
    except json.JSONDecodeError:
        return ToolResult(tool.name, {}, False, {"error": "Arguments were not valid JSON"})
    try:
        if ctx.role not in tool.allowed_roles:
            raise ToolError(f"Role '{ctx.role}' is not allowed to use {tool.name}")
        args = tool.input_model.model_validate(args_dict)
        output = tool.func(ctx, args)
        if tool.output_model is not None:
            output = tool.output_model.model_validate(output).model_dump(mode="json")
        return ToolResult(tool.name, args_dict, True, output)
    except ValidationError as exc:
        msgs = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]
        return ToolResult(tool.name, args_dict, False, {"error": "Invalid arguments: " + "; ".join(msgs)})
    except ToolError as exc:
        return ToolResult(tool.name, args_dict, False, {"error": str(exc)})


# ====================================================================== shared helpers

def _resolve_item(ctx: ToolContext, sku_or_name: str) -> Item:
    """Accept a SKU ('FC01') or part of a name ('takeaway boxes'); enforce the agent's scope."""
    text = sku_or_name.strip().lower()
    with Session(ctx.engine) as s:
        items = s.scalars(select(Item)).all()
    match = [i for i in items if i.sku.lower() == text] or [i for i in items if text in i.name.lower()] \
        or [i for i in items if i.name.lower().rstrip("s") in text]
    if not match:
        raise ToolError(f"No item matches '{sku_or_name}'. Use a SKU like FC01 or an item name.")
    item = match[0]
    _check_department(ctx, item.department_code)
    return item


def _check_department(ctx: ToolContext, department: str | None) -> str | None:
    """Department agents may only look at their own department."""
    if ctx.scope_department and department and department != ctx.scope_department:
        raise ToolError(f"This agent is scoped to {config.DEPARTMENTS[ctx.scope_department]} "
                        f"and cannot access {config.DEPARTMENTS.get(department, department)}")
    return department or ctx.scope_department


def _plan(ctx: ToolContext, offset: int = 0) -> pd.DataFrame:
    key = ("plan", offset)
    if key not in ctx.cache:
        ctx.cache[key] = compute_plan(load_plan_inputs(ctx.engine), service_levels(), plan_offset_days=offset)
    return ctx.cache[key]


def _r(x: float, nd: int = 1) -> float:
    return round(float(x), nd)


class Out(BaseModel):
    """Base output model: known fields are checked, extra fields allowed."""
    model_config = ConfigDict(extra="allow")


# ====================================================================== the tools

class GetStockIn(BaseModel):
    sku: str | None = Field(None, description="Item SKU (e.g. FC01) or item name; omit to list a department")
    department: Dept | None = Field(None, description="FC, HK or FM; used when sku is omitted")


class StockOut(Out):
    items: list[dict]
    synthetic_data: bool = True


def get_stock(ctx: ToolContext, a: GetStockIn) -> dict:
    """Current on-hand, in-transit and available stock (and whether it is below the reorder point)."""
    plan = _plan(ctx)
    if a.sku:
        plan = plan[plan["sku"] == _resolve_item(ctx, a.sku).sku]
    else:
        dept = _check_department(ctx, a.department)
        plan = plan[plan["department_code"] == dept] if dept else plan
    cols = ["sku", "name", "department_code", "unit", "on_hand", "in_transit", "available", "reorder_point",
            "below_reorder_point", "days_of_cover"]
    return {"items": plan[cols].to_dict(orient="records"), "synthetic_data": True}


class GetForecastIn(BaseModel):
    sku: str = Field(description="Item SKU or name")
    days: int = Field(14, ge=1, le=28, description="How many days ahead (1-28)")


class ForecastOut(Out):
    sku: str
    total_p50: float
    daily: list[dict]
    model_version: str               # unchanged, so clients written before model_used keep working
    model_used: str | None = None    # added later, so optional: None = no forecast stored yet


def _model_used(version: str) -> str:
    """Model name behind a version: 'demand_xgb_v3' -> 'demand_xgb' -> 'XGBoost'."""
    name = version.rsplit("_v", 1)[0]
    return config.MODEL_NAMES.get(name, name)


def get_forecast(ctx: ToolContext, a: GetForecastIn) -> dict:
    """Daily P10/P50/P90 demand forecast (precomputed by the nightly job), with event flags."""
    item = _resolve_item(ctx, a.sku)
    fc = pd.read_sql(text("SELECT date, p10, p50, p90, model_version FROM forecasts WHERE kind='demand' "
                          "AND item_id = :item ORDER BY date LIMIT :days"),
                     ctx.engine, params={"item": item.id, "days": a.days})
    cal = pd.read_sql("SELECT date, kind, name FROM calendar_events", ctx.engine)
    events = cal.groupby("date")["name"].apply(lambda s: "; ".join(s)).to_dict()
    daily = [{"date": str(r.date), "p10": _r(r.p10), "p50": _r(r.p50), "p90": _r(r.p90),
              "events": events.get(r.date, "")} for r in fc.itertuples()]
    version = str(fc["model_version"].iloc[0]) if len(fc) else None
    return {"sku": item.sku, "name": item.name, "unit": item.unit, "days": a.days,
            "total_p50": _r(fc["p50"].sum()), "peak_day": daily[int(fc["p50"].idxmax())] if daily else None,
            "daily": daily, "model_version": version or "none",
            "model_used": _model_used(version) if version else None, "synthetic_data": True}


class GetLeadTimeIn(BaseModel):
    sku: str = Field(description="Item SKU or name; returns its supplier's lead-time statistics")


def get_lead_time(ctx: ToolContext, a: GetLeadTimeIn) -> dict:
    """Supplier lead time from delivery history: quoted, mean, std dev, 90th percentile."""
    item = _resolve_item(ctx, a.sku)
    lt = load_plan_inputs(ctx.engine).lead_times.set_index("supplier_id").loc[item.supplier_id]
    return {"sku": item.sku, "supplier": lt["name"], "quoted_days": int(lt["quoted"]),
            "mean_days": _r(lt["mean"], 2), "std_days": _r(lt["std"], 2), "p90_days": _r(lt["p90"], 1),
            "orders_observed": int(lt["n_orders"])}


class ComputeReorderIn(BaseModel):
    sku: str = Field(description="Item SKU or name")
    plan_offset_days: int = Field(0, ge=0, le=14, description="Plan as if ordering N days from today")


class ReorderOut(Out):
    sku: str
    reorder_point: float
    order_qty: float
    order_by: str


def compute_reorder(ctx: ToolContext, a: ComputeReorderIn) -> dict:
    """Reorder point, safety stock and order quantity for one item (formulas from slides 5-6)."""
    item = _resolve_item(ctx, a.sku)
    row = _plan(ctx, a.plan_offset_days).set_index("sku").loc[item.sku]
    keys = ["name", "available", "lead_time_days", "lead_time_demand", "safety_stock", "service_level",
            "reorder_point", "below_reorder_point", "order_qty", "order_value", "days_of_cover", "pack_size",
            "moq", "overdue"]
    out = {"sku": item.sku, **{k: (v.item() if hasattr(v, "item") else v) for k, v in row[keys].items()}}
    out.update({"required_by": str(row["required_by"]), "order_by": str(row["order_by"]),
                "plan_date": str(row["plan_date"]), "forecast_version": row["forecast_version"]})
    return out


class RunWhatIfIn(BaseModel):
    attendance_pct: float = Field(0, ge=-50, le=100, description="Change in visitors, e.g. 20 for +20%")
    lead_time_delay_days: int = Field(0, ge=0, le=10, description="Extra supplier delay in days")
    convention_on: bool = Field(True, description="False = cancel conventions in the next 28 days")
    cinema_on: bool = Field(True, description="False = no film releases in the next 28 days")
    plan_offset_days: int = Field(0, ge=0, le=14, description="Plan as if ordering N days from today")
    department: Dept | None = Field(None, description="Limit results to one department")


def run_what_if_tool(ctx: ToolContext, a: RunWhatIfIn) -> dict:
    """Re-run forecasts and reorder points under a scenario; compare with the baseline."""
    dept = _check_department(ctx, a.department)
    res = run_what_if(ctx.engine, WhatIf(a.attendance_pct, a.lead_time_delay_days, a.convention_on, a.cinema_on,
                                         None, a.plan_offset_days), service_levels())
    comp = res.comparison()
    if dept:
        comp = comp[comp["department_code"] == dept]
    comp = comp[(comp["order_qty_base"] > 0) | (comp["order_qty_whatif"] > 0)].head(10)
    return {"scenario": a.model_dump(), "items_needing_orders": comp.round(1).to_dict(orient="records"),
            "below_reorder_point_whatif": int((res.plan["below_reorder_point"]).sum()),
            "below_reorder_point_base": int((res.baseline["below_reorder_point"]).sum())}


class RetrievePolicyIn(BaseModel):
    query: str = Field(min_length=3, description="What you want to know from the policies")
    department: Dept | None = Field(None, description="Department filter")


def retrieve_policy(ctx: ToolContext, a: RetrievePolicyIn) -> dict:
    """Search the versioned policy documents (RAG). Always cite doc_id and version."""
    dept = _check_department(ctx, a.department)
    hits = retrieve(a.query, dept, k=3)
    return {"results": [{"doc_id": h.doc_id, "title": h.title, "section": h.section, "version": h.version,
                         "effective_date": h.effective_date, "text": h.text, "score": h.score} for h in hits]}


class RankShortagesIn(BaseModel):
    department: Dept | None = Field(None, description="Limit to one department")
    plan_offset_days: int = Field(0, ge=0, le=14)


def rank_shortages_tool(ctx: ToolContext, a: RankShortagesIn) -> dict:
    """Rank items needing an order by priority score (entropy/learned weights)."""
    dept = _check_department(ctx, a.department)
    plan = _plan(ctx, a.plan_offset_days)
    with Session(ctx.engine) as s:
        ranked, w = prioritise(s, plan)
        s.commit()
    ctx.cache["weights_version"] = w.version
    if dept:
        ranked = ranked[ranked["department_code"] == dept]
    cols = ["rank", "sku", "name", "department_code", "available", "reorder_point", "order_qty",
            "order_value", "order_by", "priority_score", *CRITERIA]
    top = ranked[cols].head(8).copy()
    top["order_by"] = top["order_by"].astype(str)
    return {"weights_version": w.version, "weights_source": w.source,
            "weights": {k: round(float(v), 3) for k, v in w.weights.items()},
            "shortages": top.round(2).to_dict(orient="records"), "total_shortages": int(len(ranked))}


class CreatePurchaseRequestIn(BaseModel):
    sku: str = Field(description="Item SKU or name")
    quantity: float = Field(gt=0, description="Units to order (use the order_qty from compute_reorder)")
    reason: str = Field(min_length=10, description="Why this order is needed, citing the numbers and policy")


def create_purchase_request_tool(ctx: ToolContext, a: CreatePurchaseRequestIn) -> dict:
    """SENSITIVE: creates a PENDING purchase request. It does NOT place an order; a human must approve."""
    item = _resolve_item(ctx, a.sku)
    if ctx.role == "dept_manager" and ctx.user_department != item.department_code:
        raise ToolError("Managers can only request items for their own department")
    plan = _plan(ctx)
    crit_rows = criteria_table(plan)
    crit_rows = crit_rows[crit_rows["sku"] == item.sku]
    criteria = {c: float(crit_rows[c].iloc[0]) for c in CRITERIA} if len(crit_rows) else {}
    with Session(ctx.engine) as s:
        req = create_request(s, item.id, a.quantity, ctx.username, a.reason, criteria, source="agent",
                             weights_version=ctx.cache.get("weights_version"),
                             model_version=str(plan["forecast_version"].iloc[0]))
        s.commit()
        return {"request_id": req.id, "status": req.status, "sku": item.sku, "quantity": req.quantity,
                "total_value": req.total_value, "required_role": req.required_role,
                "note": "PENDING: no order is placed until a human approves it on the Approvals page."}


class GetAuditLogIn(BaseModel):
    limit: int = Field(10, ge=1, le=50)


def get_audit_log(ctx: ToolContext, a: GetAuditLogIn) -> dict:
    """Most recent audit entries (who did what, when)."""
    with Session(ctx.engine) as s:
        df = read_log(s, a.limit)
    return {"entries": df.astype(str).to_dict(orient="records")}


# ====================================================================== registration (one line per tool)

register(Tool("get_stock", get_stock.__doc__, GetStockIn, get_stock, StockOut))
register(Tool("get_forecast", get_forecast.__doc__, GetForecastIn, get_forecast, ForecastOut))
register(Tool("get_lead_time", get_lead_time.__doc__, GetLeadTimeIn, get_lead_time))
register(Tool("compute_reorder", compute_reorder.__doc__, ComputeReorderIn, compute_reorder, ReorderOut))
register(Tool("run_what_if", run_what_if_tool.__doc__, RunWhatIfIn, run_what_if_tool))
register(Tool("retrieve_policy", retrieve_policy.__doc__, RetrievePolicyIn, retrieve_policy))
register(Tool("rank_shortages", rank_shortages_tool.__doc__, RankShortagesIn, rank_shortages_tool))
register(Tool("create_purchase_request", create_purchase_request_tool.__doc__, CreatePurchaseRequestIn,
              create_purchase_request_tool, allowed_roles=("dept_manager", "admin"), sensitive=True))
register(Tool("get_audit_log", get_audit_log.__doc__, GetAuditLogIn, get_audit_log,
              allowed_roles=("dept_manager", "admin")))

# Which tools each kind of agent gets (scoping).
DEPARTMENT_TOOLS = ["get_stock", "get_forecast", "get_lead_time", "compute_reorder", "retrieve_policy", "run_what_if"]
COORDINATOR_TOOLS = ["rank_shortages", "run_what_if", "retrieve_policy", "compute_reorder",
                     "create_purchase_request", "get_audit_log"]
