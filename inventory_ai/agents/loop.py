"""The agent loop, written by hand: Plan -> Act -> Observe -> Replan (slide 4).

    messages = [system prompt, user question]
    repeat at most MAX_STEPS times:
        PLAN    : send messages + tool schemas to the LLM. It either answers, or asks for tools.
        ACT     : run each requested tool through tools.execute() (validation, roles, scope).
        OBSERVE : append each tool result to the messages.
        REPLAN  : loop: the LLM now sees the results and decides the next step.
    if the LLM answers in plain text -> that is the final answer.
    on the LAST step no tools are offered, so the LLM must answer from what it has.

No framework (LangChain etc.) on purpose: every step is visible here and in the
trace the UI shows, so it can be explained and debugged.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from inventory_ai import config
from inventory_ai.agents.llm import LLMReply
from inventory_ai.agents.tools import Tool, ToolContext, ToolResult, execute


@dataclass
class TraceStep:
    agent: str
    step: int
    kind: str              # plan | act | observe | answer | stop
    text: str = ""
    tool: str | None = None
    arguments: dict | None = None
    ok: bool = True
    depth: int = 0         # 0 = coordinator, 1 = a department agent called by it


@dataclass
class AgentRun:
    agent: str
    answer: str
    trace: list[TraceStep] = field(default_factory=list)
    results: list[ToolResult] = field(default_factory=list)
    steps_used: int = 0
    stopped_early: bool = False


FINAL_STEP_NOTE = ("Step limit reached: no more tools. Write your final answer now, using only numbers that "
                   "appear in the tool results above. Say plainly if something could not be checked.")


def _summary(output: dict, limit: int = 220) -> str:
    text = json.dumps(output, default=str)
    return text if len(text) <= limit else text[:limit] + " ..."


def run_agent(llm, agent: str, system_prompt: str, user_message: str, tools: list[Tool], ctx: ToolContext,
              max_steps: int = config.AGENT_MAX_STEPS, depth: int = 0) -> AgentRun:
    """Run one agent until it answers or hits max_steps. Raises LLMUnavailable if the LLM fails."""
    by_name = {t.name: t for t in tools}
    schemas = [t.schema() for t in tools]
    messages: list[dict] = [{"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_message}]
    run = AgentRun(agent, "")

    for step in range(1, max_steps + 1):
        run.steps_used = step
        last = step == max_steps
        if last:
            # Last step: no tools offered, so the model MUST answer from the results it already has.
            # Without this, a model that keeps calling tools would end with no answer at all.
            messages.append({"role": "user", "content": FINAL_STEP_NOTE})
        reply: LLMReply = llm.chat(messages, None if last else schemas)                 # PLAN

        if not reply.tool_calls or last:                                                 # final answer
            run.answer = (reply.content or "").strip()
            run.stopped_early = last    # answered only because the step limit forced it
            if not run.answer:          # very rare: the model returned nothing even when forced
                run.answer = (f"I stopped after the maximum of {max_steps} steps without a final answer. "
                              "The tool results gathered so far are shown in the trace.")
            run.trace.append(TraceStep(agent, step, "stop" if last else "answer", run.answer, depth=depth))
            return run

        run.trace.append(TraceStep(agent, step, "plan", reply.content or
                                   "Decides to call: " + ", ".join(c.name for c in reply.tool_calls), depth=depth))
        messages.append({"role": "assistant", "content": reply.content or "",
                         "tool_calls": [{"id": c.id, "type": "function",
                                         "function": {"name": c.name, "arguments": c.arguments}}
                                        for c in reply.tool_calls]})
        for call in reply.tool_calls:
            tool = by_name.get(call.name)
            if tool is None:   # the model asked for a tool it was not given (scope guardrail)
                result = ToolResult(call.name, {}, False, {"error": f"Tool '{call.name}' is not available to {agent}"})
            else:
                result = execute(tool, call.arguments, ctx)                              # ACT
            run.results.append(result)
            run.trace.append(TraceStep(agent, step, "act", tool=call.name, arguments=result.arguments,
                                       ok=result.ok, depth=depth))
            run.trace.extend(ctx.cache.pop("subtrace", []))   # steps of a department agent, if one ran
            run.trace.append(TraceStep(agent, step, "observe", _summary(result.output), tool=call.name,
                                       ok=result.ok, depth=depth))
            messages.append({"role": "tool", "tool_call_id": call.id,                    # OBSERVE
                             "content": result.as_message_content()})
        # REPLAN: the loop continues and the LLM sees the new results.

    return run   # not reached: the last step always returns above
