"""Plain-English text for the trace on the Assistant page.

Why this file exists: a tool returns a dictionary, e.g. {"sku": "FC01", "reorder_point": 3780.1, ...}. That is
right for the LLM and for the number check, but a manager should not have to read it. These functions turn
a tool's arguments and its result into one readable sentence.

This is for DISPLAY only. The LLM and the grounding check still use the full result (ToolResult.output).

A new tool needs nothing here: describe_result() falls back to "label: value" text for tools without
their own sentence. To give a tool its own sentence, write a function and add it to SENTENCES.
"""
from __future__ import annotations

from inventory_ai import config

# Field name -> words shown to the user. A name that is not listed just loses its underscores.
LABELS = {"sku": "item", "attendance_pct": "change in visitors (%)", "lead_time_delay_days": "supplier delay (days)",
          "convention_on": "convention goes ahead", "cinema_on": "film releases go ahead",
          "plan_offset_days": "ordering in (days)", "query": "search", "limit": "number of entries"}
MAX_LISTED = 3      # name at most this many items, then say how many more there are


def _value(v) -> str:
    """One value as text: True -> yes, 2652.6 -> 2,652.6, FC -> Food Court, a list -> how many entries."""
    if isinstance(v, bool):                       # before int: in Python, True is also an int
        return "yes" if v else "no"
    if isinstance(v, (int, float)):
        return f"{v:,.2f}".rstrip("0").rstrip(".")
    if isinstance(v, list):
        return f"{len(v)} entries"
    if isinstance(v, dict):
        return f"{len(v)} values"
    return config.DEPARTMENTS.get(str(v), str(v))


def _pairs(d: dict) -> str:
    """{'sku': 'FC01', 'days': 14} -> 'item: FC01 · days: 14' (empty values are left out)."""
    return " · ".join(f"{LABELS.get(k, str(k).replace('_', ' '))}: {_value(v)}" for k, v in d.items() if v is not None)


def _listed(texts: list[str], total: int | None = None) -> str:
    """['a', 'b', 'c', 'd', 'e'] -> 'a; b; c; and 2 more'. Pass `total` when the tool shortened the list itself."""
    more = (total or len(texts)) - MAX_LISTED
    return "; ".join(texts[:MAX_LISTED]) + (f"; and {more} more" if more > 0 else "")


# ---------------------------------------------------------------- one sentence per tool

def _stock(o: dict) -> str:
    rows = o["items"]
    if len(rows) == 1:
        r = rows[0]
        state = "below" if r["below_reorder_point"] else "not below"
        return (f"{r['name']} ({r['sku']}): {_value(r['available'])} {r['unit']} available, "
                f"{state} the reorder point of {_value(r['reorder_point'])}.")
    low = [f"{r['name']} ({r['sku']})" for r in rows if r["below_reorder_point"]]
    return f"Checked {len(rows)} items; {len(low)} below the reorder point" + (f": {_listed(low)}." if low else ".")


def _forecast(o: dict) -> str:
    peak = o["peak_day"]
    return (f"{o['name']} ({o['sku']}): about {_value(o['total_p50'])} {o['unit']} expected over {o['days']} days, "
            f"highest on {peak['date']} ({_value(peak['p50'])}).")


def _lead_time(o: dict) -> str:
    return (f"{o['supplier']} quotes {o['quoted_days']} days and takes {_value(o['mean_days'])} days on average "
            f"({o['orders_observed']} past orders).")


def _reorder(o: dict) -> str:
    text = (f"{o['name']} ({o['sku']}): {_value(o['available'])} available against a reorder point of "
            f"{_value(o['reorder_point'])} (demand while waiting {_value(o['lead_time_demand'])} + safety stock "
            f"{_value(o['safety_stock'])}).")
    return text + (f" Order {_value(o['order_qty'])} by {o['order_by']}." if o["order_qty"] > 0 else " No order needed.")


def _what_if(o: dict) -> str:
    rows = [f"{r['name']} {_value(r['order_qty_base'])} → {_value(r['order_qty_whatif'])}"
            for r in o["items_needing_orders"]]
    # run_what_if returns at most 10 items, so name the largest instead of saying "and N more".
    return "Largest orders, normal → in this scenario: " + "; ".join(rows[:MAX_LISTED]) + "." if rows else \
        "No item needs an order in this scenario."


def _policy(o: dict) -> str:
    rows = [f"{p['section']} [{p['doc_id']} v{p['version']}]" for p in o["results"]]
    return "Found in the policies: " + _listed(rows) + "." if rows else "No matching policy found."


def _shortages(o: dict) -> str:
    rows = [f"{r['name']} ({r['sku']}), score {_value(r['priority_score'])}" for r in o["shortages"]]
    return f"{o['total_shortages']} items need an order. Most urgent first: {_listed(rows, o['total_shortages'])}." if rows else \
        "No items need an order."


def _request(o: dict) -> str:
    return (f"Purchase request #{o['request_id']} created for {_value(o['quantity'])} of {o['sku']} "
            f"(₹{o['total_value']:,.0f}). Status {o['status']}: nothing is ordered until a person approves it.")


def _audit(o: dict) -> str:
    return f"Read the latest {len(o['entries'])} entries of the audit log."


SENTENCES = {"get_stock": _stock, "get_forecast": _forecast, "get_lead_time": _lead_time,
             "compute_reorder": _reorder, "run_what_if": _what_if, "retrieve_policy": _policy,
             "rank_shortages": _shortages, "create_purchase_request": _request, "get_audit_log": _audit}


# ---------------------------------------------------------------- used by the agent loop and the page

def describe_result(tool: str, output: dict, ok: bool = True) -> str:
    """A tool's result as one sentence. Never raises: a display problem must not stop the agent."""
    if not ok:
        return f"Could not do this: {output.get('error', 'unknown error')}"
    if "agent" in output and "answer" in output:          # a department agent reported back (ask_<dept>_agent)
        return f"{output['agent']} reported back; its answer is in the step above."
    try:
        return SENTENCES[tool](output)
    except (KeyError, IndexError, TypeError, ValueError):  # no sentence for this tool, or its fields changed
        return _pairs(output)


def describe_arguments(arguments: dict | None) -> str:
    """What the tool was asked for: {'sku': 'FC01', 'days': 14} -> 'item: FC01 · days: 14'."""
    return _pairs(arguments) if isinstance(arguments, dict) else ""
