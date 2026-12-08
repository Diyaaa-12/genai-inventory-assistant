"""The three department agents: Food Court, Housekeeping, Facility Maintenance (slide 4).

Why this file exists: each department has different supplies and rules, so each
gets its own agent with (a) a focused system prompt and (b) tools scoped to its
own department only. They never talk to the user directly: the Coordinator calls
them through a tool such as `ask_food_court_agent`, and their findings flow back
through the Coordinator.

ADDING A DEPARTMENT (exam day): add it to config.DEPARTMENTS, add one entry to
DEPARTMENT_AGENTS below, give it items in the data, and a policy if needed.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from inventory_ai import config
from inventory_ai.agents.loop import run_agent
from inventory_ai.agents.tools import DEPARTMENT_TOOLS, REGISTRY, Tool, ToolContext

DEPARTMENT_AGENTS: dict[str, dict[str, str]] = {
    "FC": {"name": "Food Court Agent", "tool": "ask_food_court_agent",
           "focus": "packaging and serving supplies (takeaway boxes, cups, cutlery, napkins, gloves); "
                    "demand rises with meals served and takeaway share at conventions"},
    "HK": {"name": "Housekeeping Agent", "tool": "ask_housekeeping_agent",
           "focus": "cleaning and hygiene supplies (hand wash, tissue rolls, garbage bags, cleaners); "
                    "demand rises with visitor turnover"},
    "FM": {"name": "Facility Maintenance Agent", "tool": "ask_facility_maintenance_agent",
           "focus": "maintenance consumables (HVAC filters, fuses, LED tubes, lubricants, water treatment "
                    "chemical); demand rises with equipment running hours"},
}


def department_prompt(code: str) -> str:
    a = DEPARTMENT_AGENTS[code]
    return (
        f"You are the {a['name']} of a multi-purpose commercial complex. You handle {a['focus']}. "
        f"You can only see {config.DEPARTMENTS[code]} items (department code {code}). Data is synthetic.\n"
        "Rules: use tools for every fact. NEVER calculate or invent a number: copy numbers exactly from tool "
        "results. Typical steps: ONE get_stock call for your whole department (omit sku), then get_forecast or "
        "compute_reorder only for items below their reorder point, and retrieve_policy "
        "for relevant rules. Reply to the Inventory Coordinator in under 120 words: which items are at risk, "
        "their available stock, reorder point, order quantity and order-by date, and cite policies as "
        "[doc_id vVERSION]."
    )


def department_tools(code: str) -> list[Tool]:
    return [REGISTRY[name] for name in DEPARTMENT_TOOLS]


DEPARTMENT_MAX_STEPS = 4   # a department check needs ~3 tool rounds; fewer steps = fewer tokens (Groq limit)


class AskDepartmentIn(BaseModel):
    question: str = Field(min_length=5, description="What the department agent should check and report")


def make_delegate_tool(llm, code: str) -> Tool:
    """A tool for the Coordinator that runs a department agent and returns its findings."""
    a = DEPARTMENT_AGENTS[code]

    def ask_department(ctx: ToolContext, args: AskDepartmentIn) -> dict:
        sub_ctx = ctx.scoped(code)                          # same user, department-only scope
        run = run_agent(llm, a["name"], department_prompt(code), args.question,
                        department_tools(code), sub_ctx, max_steps=DEPARTMENT_MAX_STEPS, depth=1)
        ctx.cache["subtrace"] = run.trace                   # shown inside the Coordinator's trace
        ctx.cache.setdefault("nested_results", []).extend(run.results)
        # Only the answer goes back to the Coordinator's LLM (saves tokens). The raw tool results are in
        # nested_results, so the grounding check still verifies every number against them.
        return {"agent": a["name"], "answer": run.answer, "tools_used": [r.tool for r in run.results]}

    return Tool(a["tool"], f"Ask the {a['name']} to check its {config.DEPARTMENTS[code]} items: {a['focus']}.",
                AskDepartmentIn, ask_department)
