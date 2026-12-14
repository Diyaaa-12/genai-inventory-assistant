"""Page 4 - Assistant: chat with the Inventory Coordinator; see the tool-call trace and policy sources."""
import streamlit as st

from app.common import current_user, refresh, page_header
from inventory_ai import config
from inventory_ai.agents.coordinator import ask
from inventory_ai.agents.trace_text import describe_arguments
from inventory_ai.db.session import engine

page_header("Assistant", "Ask in plain language. The coordinator calls tools and department agents; every number comes from a tool.")
user = current_user()

use_llm = bool(config.GROQ_API_KEY) and st.toggle(
    "Use the LLM", value=bool(config.GROQ_API_KEY), disabled=not config.GROQ_API_KEY,
    help="Off = rule-based mode: the same tools in a fixed order, answers in about a second. Useful when the "
         "free Groq tier is rate-limited (8,000 tokens per minute; one LLM answer can take a minute or more).")
mode_note = (f"LLM: Groq {config.GROQ_MODEL} with tool calling" if use_llm
             else "Rule-based fallback (same tools, fixed plan)" if config.GROQ_API_KEY
             else "No GROQ_API_KEY set: answers use the rule-based fallback (same tools, fixed plan)")
st.caption(f"Mode: {mode_note}. Every number comes from a tool; numbers that cannot be found in tool "
           "results are flagged. The assistant can only create PENDING requests.")

EXAMPLES = {   # short button label -> full question sent to the coordinator
    "Convention order (Food Court)": "Food court stock looks low for the convention weekend. What should we order?",
    "+20% visitors, 2-day delay": "What if attendance is 20% higher and suppliers are 2 days late? "
                                  "Compare all departments.",
    "Critical housekeeping items": "Which housekeeping items must never run out, and are any of them short?",
    "Who approves ₹30,000?": "Who has to approve an order worth 30,000 rupees?",
    "Raise a purchase request": "Raise a purchase request for the top food court shortage.",
}

if "chat" not in st.session_state:
    st.session_state["chat"] = []

st.caption("Try an example:")
cols = st.columns(len(EXAMPLES))
clicked = None
for col, (label, q) in zip(cols, EXAMPLES.items()):
    if col.button(label, help=q, width="stretch"):
        clicked = q


def show_response(r) -> None:
    st.markdown(r.answer)
    if r.grounding.ungrounded:
        st.error("⚠️ Not found in any tool result (check before acting): " + ", ".join(r.grounding.ungrounded))
    else:
        st.caption(f"✅ All {r.grounding.checked} numbers appear in the tool results.")
    if r.grounding.wrong_item:
        st.error("⚠️ Real number, but the tools did not give it for this item (check before acting): "
                 + ", ".join(r.grounding.wrong_item))
    if r.grounding.unknown_citations:
        st.error("⚠️ Cited but never retrieved (possibly invented): " + ", ".join(r.grounding.unknown_citations))
    elif r.grounding.citations_checked:
        st.caption(f"✅ All {r.grounding.citations_checked} policy citations match retrieved documents.")
    if r.request_ids:
        st.info(f"Purchase request(s) {', '.join('#' + str(i) for i in r.request_ids)} created as PENDING. "
                "Approve or reject them on the Approvals page.")
    meta = f"{'LLM' if r.mode == 'llm' else 'Rule-based fallback'} · {r.seconds}s"
    if r.tokens:
        meta += f" · {r.tokens:,} tokens"
    if r.fallback_reason:
        meta += f" · reason: {r.fallback_reason}"
    meta += f" · weights {r.weights_version or '–'} · model {r.model_version or '–'}"
    st.caption(meta)
    with st.expander(f"Tool-call trace ({sum(t.kind == 'act' for t in r.trace)} tool calls)"):
        for t in r.trace:
            indent = "  ↳ " if t.depth else ""
            who = f"{indent}**{t.agent}** · step {t.step}"
            if t.kind == "act":
                asked = describe_arguments(t.arguments)
                st.markdown(f"{who} · Used `{t.tool}` {'✅' if t.ok else '❌'}" + (f" ({asked})" if asked else ""))
            elif t.kind == "observe":
                st.caption(f"{indent}Result: {t.text}")      # a plain sentence, see agents/trace_text.py
            elif t.kind == "plan":
                st.markdown(f"{who} · Plan: {t.text}")
            elif t.depth:                                     # a department agent's own answer
                st.markdown(f"{who} · Answer:\n\n{t.text}")
            else:                                             # the coordinator's answer is already shown in full
                st.markdown(f"{who} · Wrote the answer shown above")
    if r.sources:
        with st.expander(f"Policy sources ({len(r.sources)})"):
            seen = set()
            for s in r.sources:
                key = (s["doc_id"], s["section"])
                if key in seen:
                    continue
                seen.add(key)
                st.markdown(f"**[{s['doc_id']} v{s['version']}] {s['title']} — {s['section']}** "
                            f"(effective {s['effective_date']}, relevance {s['score']:.2f})")
                st.caption(s["text"])


if not st.session_state["chat"]:
    with st.chat_message("assistant"):
        st.markdown("Hello! I'm the **Inventory Coordinator**. Ask me what to order before an event, what happens "
                    "if visitors or delays change, or what a policy says. I hand department questions to the "
                    "Food Court, Housekeeping and Facility Maintenance agents and show every tool I use.")

for q, r in st.session_state["chat"]:
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        show_response(r)

question = st.chat_input("Ask about stock, forecasts, events, policies or approvals...") or clicked
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        wait = " (the free Groq tier may pause for rate limits)" if use_llm else ""
        with st.spinner(f"Coordinator is planning and calling tools{wait}..."):
            resp = ask(question, engine, user["username"], user["role"], user["department_code"], use_llm=use_llm)
        show_response(resp)
    st.session_state["chat"].append((question, resp))
    if resp.request_ids:
        refresh()
