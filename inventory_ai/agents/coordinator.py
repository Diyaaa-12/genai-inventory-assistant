"""The Inventory Coordinator Agent: the single entry point for the assistant (slide 4).

Why this file exists: the Coordinator receives the user's question, delegates
department questions to the department agents, compares shortages across
departments, runs what-if simulations, retrieves policies, and, only when asked,
creates a PENDING purchase request for human approval.

ask() is used by the UI and the API. It:
  1. runs the LLM agent loop (Groq), or, if there is no key / Groq fails,
  2. runs a rule-based plan that calls the same tools in the deck's order
     (stock low -> forecast -> policy -> what-if -> coordinator review -> approval request),
  3. checks that every number in the answer is grounded in a tool result,
  4. writes the run to the audit log.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from inventory_ai import config
from inventory_ai.agents.departments import DEPARTMENT_AGENTS, make_delegate_tool
from inventory_ai.agents.guardrails import GroundingReport, check_grounding
from inventory_ai.agents.llm import LLMUnavailable, get_llm
from inventory_ai.agents.loop import TraceStep, run_agent
from inventory_ai.agents.tools import COORDINATOR_TOOLS, REGISTRY, ToolContext, ToolResult, execute
from inventory_ai.agents.trace_text import describe_result
from inventory_ai.audit import log_event
from inventory_ai.rag.documents import admin_threshold

COORDINATOR_PROMPT = (
    "You are the Inventory Coordinator Agent for a multi-purpose commercial complex with three departments: "
    "Food Court (FC), Housekeeping (HK) and Facility Maintenance (FM). All data is synthetic. "
    "The next 28 days include a 3-day convention (18-20 Dec 2026) over a weekend with a cinema release on 18 Dec.\n"
    "Rules:\n"
    "1. NEVER calculate or invent numbers. Every number you write must be copied from a tool result.\n"
    "2. For questions about one department, ask that department's agent (ask_food_court_agent, "
    "ask_housekeeping_agent, ask_facility_maintenance_agent). Findings flow through you.\n"
    "3. Use rank_shortages to compare departments, run_what_if for scenarios (attendance change, supplier "
    "delay, events on/off), retrieve_policy for rules. Cite policies as [doc_id vVERSION], and ONLY "
    "policies that retrieve_policy returned (or a department agent cited); never quote a rule you did not retrieve.\n"
    "4. You cannot place orders. create_purchase_request only creates a PENDING request that a human must "
    "approve. Use it only when the user asks to raise/create a request, with the order_qty from compute_reorder.\n"
    "5. Answer in under 200 words: the situation, your recommendation, the policy sources, and what needs "
    "human approval."
)


@dataclass
class AssistantResponse:
    answer: str
    mode: str                              # llm | rule_based
    trace: list[TraceStep]
    results: list[ToolResult]
    grounding: GroundingReport
    sources: list[dict] = field(default_factory=list)
    fallback_reason: str | None = None
    request_ids: list[int] = field(default_factory=list)
    weights_version: str | None = None
    model_version: str | None = None
    seconds: float = 0.0
    tokens: int = 0                        # LLM tokens used (Groq free tier: 8,000 per minute)


# ====================================================================== rule-based fallback

KEYWORDS = {
    "FC": ["food", "court", "packag", "box", "cup", "cutlery", "napkin", "straw", "glove", "carry bag"],
    "HK": ["housekeep", "clean", "tissue", "hand wash", "garbage", "toilet", "disinfect", "hygiene", "freshener"],
    "FM": ["maintenance", "facility", "filter", "fuse", "hvac", "led", "lubric", "grease", "chemical", "batter",
           "cable"],
}


def _detect_department(q: str) -> str | None:
    q = q.lower()
    scores = {d: sum(k in q for k in words) for d, words in KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else None


def _scenario_from_text(q: str) -> dict:
    """Pull what-if settings out of plain text: '+20% attendance', '2 days delay', 'convention cancelled'."""
    q = q.lower()
    s: dict = {}
    if m := re.search(r"([+-]?\d+(?:\.\d+)?)\s*%", q):
        s["attendance_pct"] = float(m.group(1))
    # "2 days delay", "2-day supplier delay", "delayed by 2 days", "late by 3 days"
    if m := re.search(r"(\d+)[\s-]*days?\s+(?:of\s+)?(?:\w+\s+)?(?:delay|late)", q) or \
            re.search(r"(?:delay|late)\D{0,15}(\d+)\s*days?", q):
        s["lead_time_delay_days"] = int(m.group(1))
    if re.search(r"(cancel|without|no)\s+(the\s+)?convention", q):
        s["convention_on"] = False
    if re.search(r"(cancel|without|no)\s+(the\s+)?(cinema|film|movie)", q):
        s["cinema_on"] = False
    return s


POLICY_WORDS = re.compile(r"\b(approv\w*|who (has|needs|must|can)|polic(y|ies)|rules?|allowed|threshold)\b")
STOCK_WORDS = re.compile(r"\b(short\w*|low|stock|what should|raise|create|run out|below)\b")


def _is_policy_question(q: str) -> bool:
    """'Who has to approve...?', 'What is the policy on...?' -> answer from the policies, not the shortage list."""
    q = q.lower()
    return bool(POLICY_WORDS.search(q)) and not STOCK_WORDS.search(q)


def _amount_from_text(q: str) -> float | None:
    """'an order worth 30,000 rupees' / 'Rs 30000' -> 30000.0 (the largest number in the question)."""
    values = [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", q)]
    return max(values) if values else None


def _policy_answer(question: str, dept: str | None, call) -> str:
    """Rule-based answer to a policy question: the best-matching policy sections, quoted with their source.
    For an approval question with an amount, apply the POL-002 threshold (a rule, not an LLM calculation)."""
    pol = call("retrieve_policy", {"query": question, **({"department": dept} if dept else {})})
    if not pol or not pol["results"]:
        return "I could not find a policy that answers this question."
    lines = []
    amount = _amount_from_text(question)
    if amount and "approv" in question.lower():
        limit = admin_threshold()
        who = "an admin (Operations Head)" if amount > limit else "the department manager (or an admin)"
        lines.append(f"An order worth Rs {amount:,.0f} needs approval by {who}: department managers may approve "
                     f"up to Rs {limit:,.0f} per request [POL-002].")
    for p in pol["results"][:2]:
        text = re.sub(r"\s+", " ", p["text"]).strip()
        lines.append(f"[{p['doc_id']} v{p['version']}] {p['section']}: {text[:350]}")
    lines.append("No purchase is ever placed automatically; a human approves every request.")
    return " ".join(lines)


def rule_based_answer(question: str, ctx: ToolContext) -> tuple[str, list[TraceStep], list[ToolResult]]:
    """Deterministic version of the deck's tool trace, using the same validated tools."""
    trace: list[TraceStep] = []
    results: list[ToolResult] = []
    step = 0

    def call(name: str, args: dict) -> dict | None:
        nonlocal step
        step += 1
        res = execute(REGISTRY[name], args, ctx)
        results.append(res)
        trace.append(TraceStep("Coordinator (rule-based)", step, "act", tool=name, arguments=args, ok=res.ok))
        trace.append(TraceStep("Coordinator (rule-based)", step, "observe",
                               describe_result(name, res.output, res.ok), tool=name, ok=res.ok))
        return res.output if res.ok else None

    dept = _detect_department(question)
    scenario = _scenario_from_text(question)
    if _is_policy_question(question) and not scenario:
        return _policy_answer(question, dept, call), trace, results
    ranked = call("rank_shortages", {"department": dept} if dept else {})
    shortages = (ranked or {}).get("shortages", [])
    if not shortages:
        return ("No items currently need an order" + (f" in {config.DEPARTMENTS[dept]}" if dept else "") + ".",
                trace, results)
    top = shortages[0]
    sku = top["sku"]
    stock = call("get_stock", {"sku": sku})                                                   # stock low
    fc = call("get_forecast", {"sku": sku, "days": 14})                                       # forecast
    pol = call("retrieve_policy", {"query": question, "department": top["department_code"]})  # policy (RAG)
    whatif = call("run_what_if", {**scenario, "department": top["department_code"]}) if scenario else None
    reorder = call("compute_reorder", {"sku": sku})                                            # coordinator review
    # Under a scenario, the recommended quantity is the what-if one (same formulas, scenario inputs).
    w_row = next((r for r in (whatif or {}).get("items_needing_orders", []) if r["sku"] == sku), None)
    qty = w_row["order_qty_whatif"] if w_row else (reorder or {}).get("order_qty", 0)

    lines = [f"Top shortage{' in ' + config.DEPARTMENTS[dept] if dept else ''}: {top['name']} ({sku}), "
             f"priority score {top['priority_score']} using {ranked['weights_version']}."]
    if stock:
        s = stock["items"][0]
        lines.append(f"Available stock is {s['available']:,.0f} {s['unit']} against a reorder point of "
                     f"{s['reorder_point']:,.0f}.")
    if fc:
        lines.append(f"Forecast demand for the next {fc['days']} days is {fc['total_p50']:,.0f} (P50), "
                     f"peaking on {fc['peak_day']['date']} at {fc['peak_day']['p50']:,.0f}.")
    if w_row:
        lines.append(f"What-if ({', '.join(f'{k}={v}' for k, v in scenario.items())}): reorder point "
                     f"{w_row['reorder_point_base']:,.0f} -> {w_row['reorder_point_whatif']:,.0f}, order quantity "
                     f"{w_row['order_qty_base']:,.0f} -> {w_row['order_qty_whatif']:,.0f}.")
    if reorder:
        when = "today (the order-by date has already passed)" if reorder["overdue"] else f"by {reorder['order_by']}"
        lines.append(f"Recommendation: order {qty:,.0f} {when} (lead time {reorder['lead_time_days']} days, "
                     f"service level {reorder['service_level']:.0%}).")
    if pol:
        lines.append("Policies: " + "; ".join(f"[{p['doc_id']} v{p['version']}] {p['section']}"
                                             for p in pol["results"][:2]) + ".")
    wants_request = re.search(r"\b(raise|create|place|submit|request|order it|go ahead)\b", question.lower())
    if wants_request and qty > 0:
        req = call("create_purchase_request", {"sku": sku, "quantity": qty,
                                               "reason": f"Rule-based recommendation for '{question[:80]}'"})
        lines.append(f"Created purchase request #{req['request_id']} (PENDING, needs {req['required_role']})."
                     if req else "Could not create a purchase request with your role.")
    else:
        lines.append("Any purchase still needs human approval on the Approvals page.")
    return " ".join(lines), trace, results


# ====================================================================== main entry point

def ask(question: str, engine: Engine, username: str, role: str, user_department: str | None = None,
        llm=None, use_llm: bool = True) -> AssistantResponse:
    """Answer a question as the Coordinator. Falls back to rule-based mode if the LLM is unavailable."""
    start = time.time()
    ctx = ToolContext(engine, username, role, user_department)
    llm = llm if llm is not None else (get_llm() if use_llm else None)
    fallback_reason = None
    if llm is None:
        fallback_reason = "No GROQ_API_KEY configured" if use_llm else "LLM switched off"
    else:
        try:
            tools = [make_delegate_tool(llm, d) for d in DEPARTMENT_AGENTS] + [REGISTRY[n] for n in COORDINATOR_TOOLS]
            run = run_agent(llm, "Inventory Coordinator", COORDINATOR_PROMPT, question, tools, ctx)
            answer, trace, results, mode = run.answer, run.trace, run.results, "llm"
        except LLMUnavailable as exc:
            fallback_reason = str(exc)
    if fallback_reason:
        answer, trace, results = rule_based_answer(question, ctx)
        mode = "rule_based"

    all_results = results + ctx.cache.get("nested_results", [])
    # A department agent's reply is text written by an LLM, so it is NOT a source: an invented number in it
    # would otherwise confirm itself. The raw results of the tools it called are in nested_results.
    delegates = {a["tool"] for a in DEPARTMENT_AGENTS.values()}
    outputs = [r.output for r in all_results if r.ok and r.tool not in delegates]
    # Trusted sources: tool outputs, the question, and the facts WE put in the prompt (scenario dates,
    # 28-day horizon). Anything else is flagged.
    sources = [p for r in all_results if r.ok and r.tool == "retrieve_policy" for p in r.output["results"]]
    retrieved = {(p["doc_id"], str(p["version"])) for p in sources}   # the only policies it may cite
    grounding = check_grounding(answer, outputs, question + "\n" + COORDINATOR_PROMPT, retrieved)
    request_ids = [r.output["request_id"] for r in all_results if r.ok and r.tool == "create_purchase_request"]
    model_version = next((o.get("forecast_version") or o.get("model_version") for o in outputs
                          if o.get("forecast_version") or o.get("model_version")), None)
    resp = AssistantResponse(answer, mode, trace, all_results, grounding, sources, fallback_reason, request_ids,
                             ctx.cache.get("weights_version"), model_version, round(time.time() - start, 2),
                             getattr(llm, "tokens_used", 0) if mode == "llm" else 0)
    with Session(engine) as s:
        log_event(s, username, "assistant_answer",
                  {"question": question, "mode": mode, "answer": answer, "fallback_reason": fallback_reason,
                   "tools": [r.tool for r in all_results], "ungrounded_numbers": grounding.ungrounded,
                   "wrong_item_numbers": grounding.wrong_item, "unknown_citations": grounding.unknown_citations,
                   "request_ids": request_ids, "tokens": resp.tokens}, resp.weights_version, model_version)
        s.commit()
    return resp
