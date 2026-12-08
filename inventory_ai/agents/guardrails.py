"""Guardrails against hallucinated numbers and citations (slide 6: "grounded retrieval, tool validation").

Why this file exists: the LLM is told to copy numbers from tool results and to cite
only policies it retrieved, but we check that it did:
  - every number in the final answer must appear in some tool output (or the question / our prompt);
  - every citation like [POL-002 v1.1] must be a document version that retrieve_policy returned.
Anything else is flagged in the UI, so a manager never acts on an invented number or rule.

The other guardrails live where they act:
  - max steps per agent run           -> loop.py (config.AGENT_MAX_STEPS)
  - argument validation, roles, scope -> tools.execute()
  - sensitive tools only create PENDING requests -> approvals.py
  - retry with back-off, rule-based fallback     -> llm.py, coordinator.py
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

# Thousands separators: comma, or the thin / no-break spaces some LLMs write ("5 664" = 5,664).
SEPARATORS = "," + chr(0x00A0) + chr(0x2009) + chr(0x202F)   # comma, no-break, thin, narrow no-break space
NUMBER = re.compile(
    rf"(?<![\w.])-?\d{{1,3}}(?:[{SEPARATORS}]\d{{3}})+(?:\.\d+)?%?"   # grouped: 1,422 / 5 664 / 13 107.3
    r"|(?<![\w.])-?\d[\d,]*(?:\.\d+)?%?"                               # plain: 1422 / 98% / 0.68
)
SMALL_INT_LIMIT = 10   # ignore 0-10: list numbering, "3 departments", "day 2"


def extract_numbers(text: str) -> list[tuple[str, float]]:
    """'Order 1,422 units (98%)' -> [('1,422', 1422.0), ('98%', 98.0)]."""
    out = []
    for raw in NUMBER.findall(text or ""):
        clean = re.sub(f"[{SEPARATORS}]", "", raw).rstrip("%")
        try:
            out.append((raw, float(clean)))
        except ValueError:
            continue
    return out


def numbers_in(obj) -> set[float]:
    """Every number inside a tool output (nested dicts/lists, numbers inside strings too)."""
    text = json.dumps(obj, default=str)
    return {v for _, v in extract_numbers(text)}


def _matches(value: float, sources: set[float]) -> bool:
    for s in sources:
        tol = max(0.5, 0.01 * abs(s))          # allow rounding: 1421.6 may be written 1,422
        if abs(value - s) <= tol or abs(value - s * 100) <= max(0.5, abs(s)):  # 0.98 may be written 98%
            return True
    return False


# LLMs write hyphens in several ways ("POL-002", or with a non-breaking hyphen U+2011, or a dash).
HYPHENS = "-" + chr(0x2010) + chr(0x2011) + chr(0x2013)
# A citation is "<doc_id> v<version>", with or without brackets: [POL-002 v1.1], (POL-002 v1.1), [policy_doc v1.3].
CITATION = re.compile(rf"([A-Za-z][\w]*(?:[{HYPHENS}]\w+)?) v(\d+(?:\.\d+)*)")
DOC_ID = re.compile(rf"(?<!\w)POL[{HYPHENS}]\d{{3}}(?!\d)")   # a policy named without a version


def _normalise(doc_id: str) -> str:
    return re.sub(f"[{HYPHENS}]", "-", doc_id)


@dataclass
class GroundingReport:
    checked: int = 0
    ungrounded: list[str] = field(default_factory=list)
    citations_checked: int = 0
    unknown_citations: list[str] = field(default_factory=list)   # cited but never retrieved

    @property
    def ok(self) -> bool:
        return not self.ungrounded and not self.unknown_citations


def check_citations(answer: str, retrieved: set[tuple[str, str]], report: GroundingReport) -> None:
    """Flag policies the answer names but retrieve_policy never returned.
    "<id> v<version>" must match a retrieved (doc_id, version); a bare "POL-xxx" must match a retrieved doc_id."""
    answer = answer or ""
    retrieved_ids = {doc_id for doc_id, _ in retrieved}
    for doc_id, version in CITATION.findall(answer):
        report.citations_checked += 1
        if (_normalise(doc_id), version) not in retrieved:
            report.unknown_citations.append(f"{_normalise(doc_id)} v{version}")
    for doc_id in {_normalise(d) for d in DOC_ID.findall(CITATION.sub("", answer))}:   # names without a version
        report.citations_checked += 1
        if doc_id not in retrieved_ids:
            report.unknown_citations.append(doc_id)


def check_grounding(answer: str, tool_outputs: list, user_message: str = "",
                    retrieved: set[tuple[str, str]] | None = None) -> GroundingReport:
    """Flag every number in `answer` not found in the tool outputs or the question, and every
    citation not in `retrieved` (the (doc_id, version) pairs retrieve_policy returned)."""
    sources: set[float] = set()
    for out in tool_outputs:
        sources |= numbers_in(out)
    sources |= {v for _, v in extract_numbers(user_message)}
    report = GroundingReport()
    for raw, value in extract_numbers(answer):
        if abs(value) <= SMALL_INT_LIMIT and value == int(value):
            continue
        report.checked += 1
        if not _matches(value, sources):
            report.ungrounded.append(raw)
    check_citations(answer, retrieved or set(), report)
    return report
