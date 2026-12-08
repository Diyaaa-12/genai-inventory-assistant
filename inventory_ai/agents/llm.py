"""Thin wrapper around the Groq API (model from config.GROQ_MODEL) with native tool calling.

Why this file exists: the rest of the agent code talks to a tiny interface,
`chat(messages, tools) -> LLMReply`, so (a) tests can use a scripted fake LLM,
and (b) switching provider means changing only this file.

Reliability: per-minute rate limits (HTTP 429) wait as long as Groq's "retry-after"
header says (capped at MAX_WAIT_SECONDS); connection and server errors are retried with
back-off (1 s, 2 s, 4 s). A DAILY token limit, a bad key or a missing model cannot be
fixed by waiting, so they fail at once. Then LLMUnavailable is raised and the coordinator
falls back to the rule-based answer, so the app keeps working even without internet or an
API key (important on exam day). Error messages are kept short and contain no account details,
because they are shown in the UI and saved in the audit log.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from inventory_ai import config

RETRIES = 4
MAX_WAIT_SECONDS = 30   # longest single wait for a per-minute rate limit


class LLMUnavailable(Exception):
    """The LLM could not be reached or keeps failing."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str          # JSON text, exactly as the model produced it


@dataclass
class LLMReply:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)


class GroqLLM:
    def __init__(self, api_key: str, model: str = config.GROQ_MODEL):
        import groq
        self._groq = groq
        self.client = groq.Groq(api_key=api_key, timeout=30, max_retries=0)   # retries are done below, visibly
        self.model = model
        self.tokens_used = 0      # prompt + completion tokens, summed over calls (shown in the UI)

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMReply:
        last_error: Exception | None = None
        for attempt in range(RETRIES + 1):
            try:
                # Send tools only when there are some: some models reject tool_choice=None (HTTP 400).
                extra = {"tools": tools, "tool_choice": "auto"} if tools else {}
                if self.model.startswith("openai/gpt-oss"):
                    # Reasoning models "think" in hidden tokens that count against the free tier's
                    # 8,000 tokens/minute. Low effort is enough: the tools do all calculations.
                    extra.update(reasoning_effort="low", include_reasoning=False)
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages,
                    temperature=0.1,      # low randomness: consistent, factual answers
                    max_tokens=900, **extra,
                )
                msg = resp.choices[0].message
                calls = [ToolCall(c.id, c.function.name, c.function.arguments or "{}") for c in (msg.tool_calls or [])]
                if resp.usage:
                    self.tokens_used += resp.usage.total_tokens
                return LLMReply(msg.content, calls)
            except self._groq.RateLimitError as exc:
                if "per day" in str(exc):                 # daily budget used up: waiting seconds won't help
                    raise LLMUnavailable("Groq daily token limit reached (free tier); try again later") from exc
                last_error = LLMUnavailable("Groq rate limit (tokens per minute) still reached after retries")
                if attempt < RETRIES:
                    time.sleep(_retry_after(exc))
            except (self._groq.APIConnectionError, self._groq.InternalServerError) as exc:
                last_error = LLMUnavailable(f"Cannot reach Groq ({type(exc).__name__})")
                if attempt < RETRIES:
                    time.sleep(2 ** attempt)          # 1 s, 2 s, 4 s, 8 s
            except self._groq.BadRequestError as exc:   # e.g. the model produced a malformed tool call
                last_error = LLMUnavailable(f"Groq rejected the request (HTTP 400): {_error_code(exc)}")
                if attempt >= 1:
                    break
            except self._groq.AuthenticationError as exc:
                raise LLMUnavailable("Groq rejected the API key") from exc
            except self._groq.APIStatusError as exc:    # any other HTTP error, e.g. 404 model not found
                raise LLMUnavailable(f"Groq error {exc.status_code}: {_error_code(exc)}") from exc
        raise last_error or LLMUnavailable("Groq unavailable")


def _retry_after(exc) -> float:
    """Seconds Groq asks us to wait (its 'retry-after' header), at most MAX_WAIT_SECONDS."""
    try:
        return min(float(exc.response.headers.get("retry-after", 2)), MAX_WAIT_SECONDS)
    except (AttributeError, TypeError, ValueError):
        return 2.0


def _error_code(exc) -> str:
    """The short error code from Groq's reply (e.g. 'model_not_found'), never the full text."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            return str(err.get("code") or err.get("type") or "unknown")
    return "unknown"


def get_llm() -> GroqLLM | None:
    """The configured LLM, or None if there is no GROQ_API_KEY (then the rule-based mode is used)."""
    return GroqLLM(config.GROQ_API_KEY) if config.GROQ_API_KEY else None
