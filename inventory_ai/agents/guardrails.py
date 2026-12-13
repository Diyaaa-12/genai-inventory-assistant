"""Guardrails against hallucinated numbers and citations (slide 6: "grounded retrieval, tool validation").

Why this file exists: the LLM is told to copy numbers from tool results and to cite
only policies it retrieved, but we check that it did:
  - every number in the final answer must appear in some tool output (or the question / our prompt);
  - a number written next to an item must come from THAT item's tool results (500 may be right for
    takeaway boxes and wrong for paper cups);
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

from inventory_ai import config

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
        if abs(value - s) <= tol:
            return True
        if 0 < s <= 1 and abs(value - s * 100) <= 0.5:   # a share: 0.98 may be written 98%
            return True                                  # (only up to 1, or a 5 would "confirm" 500)
    return False


# LLMs write hyphens in several ways ("POL-002", or with a non-breaking hyphen U+2011, or a dash).
HYPHENS = "-" + chr(0x2010) + chr(0x2011) + chr(0x2013)
# A citation is "<doc_id> v<version>", with or without brackets: [POL-002 v1.1], (POL-002 v1.1), [policy_doc v1.3].
CITATION = re.compile(rf"([A-Za-z][\w]*(?:[{HYPHENS}]\w+)*) v(\d+(?:\.\d+)*)")
DOC_ID = re.compile(rf"(?<!\w)POL[{HYPHENS}]\d{{3}}(?!\d)")   # a policy named without a version


def _normalise(doc_id: str) -> str:
    return re.sub(f"[{HYPHENS}]", "-", doc_id)


@dataclass
class GroundingReport:
    checked: int = 0
    ungrounded: list[str] = field(default_factory=list)
    citations_checked: int = 0
    unknown_citations: list[str] = field(default_factory=list)   # cited but never retrieved
    wrong_item: list[str] = field(default_factory=list)          # real number, wrong item: "500 (FC02, FC05)"

    @property
    def ok(self) -> bool:
        return not self.ungrounded and not self.unknown_citations and not self.wrong_item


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


# ------------------------------------------------------- does the number belong to the item beside it?

SKU = rf"(?:{'|'.join(config.DEPARTMENTS)})\d{{2}}"          # FC01, HK04, FM07 ...
MARK = re.compile(r"<<([\w|]+)>>")                          # an item in the text, e.g. <<FC01>> or <<FC01|FC02>>
MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
DATE = re.compile(rf"\d{{4}}[{HYPHENS}]\d{{2}}[{HYPHENS}]\d{{2}}"                                 # 2026-12-18
                  rf"|\d{{1,2}}(?:\s*[{HYPHENS}]\s*\d{{1,2}})?\s*{MONTH}(?:\s+\d{{4}})?"           # 18-20 Dec 2026
                  rf"|\b{MONTH}\s+\d{{1,2}}(?!\d)")                                              # Dec 18
EACH = re.compile(r"\b(?:each|apiece)\b(?!\s+(?:day|week|month|department|manager|supplier))", re.I)


def facts_by_item(tool_outputs: list) -> tuple[dict[str, set[float]], set[float], dict[str, str]]:
    """Sort the tool numbers by item -> (numbers per SKU, numbers that belong to no item, name -> SKU).
    Every number inside a {"sku": ...} record belongs to that SKU; totals and policy text belong to no item."""
    per_item: dict[str, set[float]] = {}
    shared: set[float] = set()
    names: dict[str, str] = {}

    def walk(obj) -> None:
        if isinstance(obj, dict) and obj.get("sku"):
            per_item.setdefault(obj["sku"], set()).update(numbers_in(obj))
            if obj.get("name"):
                names[obj["name"].lower()] = obj["sku"]
        elif isinstance(obj, (dict, list)):
            for value in (obj.values() if isinstance(obj, dict) else obj):
                walk(value)
        else:
            shared.update(numbers_in(obj))

    walk(tool_outputs)
    return per_item, shared, names


def mark_items(text: str, names: dict[str, str]) -> str:
    """Replace item names and SKUs by marks, so the check can see which item a sentence is about:
    'Paper cups (FC02)' -> '<<FC02>>'     'FC01, FC02 and FC05' -> '<<FC01|FC02|FC05>>' (one list)."""
    words = [re.escape(n) for n in sorted(names, key=len, reverse=True)] + [SKU]
    text = re.sub(rf"(?<!\w)(?:{'|'.join(words)})(?!\w)",
                  lambda m: f"<<{names.get(m[0].lower(), m[0].upper())}>>", text, flags=re.I)
    text = re.sub(r"(<<\w+>>)\W{1,4}\1", r"\1", text)                               # name (SKU): the same item twice
    return re.sub(r"<<\w+>>(?:\s*(?:,\s*and|,|and|&)\s*<<\w+>>)+",
                  lambda m: "<<" + "|".join(MARK.findall(m[0])) + ">>", text)


def check_items(answer: str, tool_outputs: list, trusted: set[float], report: GroundingReport) -> None:
    """Flag real numbers written next to the wrong item.

    Example (a real LLM answer): the tools gave order_qty 500 for FC01 only, and the answer said "three SKUs,
    each 500". 500 exists, so the plain number check passes; here it is flagged for FC02 and FC05.

    The check is a set of text rules, so it stays simple and cautious: a sentence that names no item is
    skipped, unless it says "each" (then it means every item in the answer) or is a bullet under an item."""
    per_item, shared, names = facts_by_item(tool_outputs)
    shared |= trusted
    marked = DATE.sub(" ", mark_items(answer or "", names))
    everyone = sorted({sku for mark in MARK.findall(marked) for sku in mark.split("|")})
    found: dict[str, set[str]] = {}

    def check(text: str, skus: list[str], need_all: bool) -> None:
        for raw, value in extract_numbers(text):
            if (abs(value) <= SMALL_INT_LIMIT and value == int(value)) or raw in report.ungrounded \
                    or _matches(value, shared):
                continue
            wrong = [s for s in skus if not _matches(value, per_item.get(s, set()))]
            if wrong and (need_all or len(wrong) == len(skus)):
                found.setdefault(raw, set()).update(wrong)

    heading: list[str] = []                                  # the item a list of bullets is about
    for line in marked.splitlines():
        bullet = re.match(r"\s*[-*\u2022]\s", line) is not None
        if not bullet and line.strip():
            heading = []
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            if not MARK.search(sentence):
                if EACH.search(sentence) and len(everyone) > 1:
                    check(sentence, everyone, need_all=True)
                elif bullet and heading:
                    check(sentence, heading, need_all=False)
                continue
            skus: list[str] = []
            one_list = False
            # Clause by clause: in "FC01 needs 500, FC02 needs 4,500" each number belongs to its own clause.
            for clause in re.split(r"[,;](?!\d)|\band\b", sentence):
                marks = MARK.findall(clause)
                if marks:          # a clause that names no item continues with the items of the clause before
                    skus = sorted({s for m in marks for s in m.split("|")})
                    one_list = len(marks) == 1
                if skus:
                    # One number for a whole list ("FC01, FC02 and FC05: 500") must be true for all of them;
                    # several numbers ("500, 4,500 and 3,750") only have to match one item of the list.
                    check(clause, skus, need_all=one_list and len(extract_numbers(sentence)) < len(skus))
        named = MARK.findall(line)
        if named:
            heading = named[-1].split("|") if len(named) == 1 else []
    report.wrong_item = [f"{raw} ({', '.join(sorted(skus))})" for raw, skus in found.items()]


def check_grounding(answer: str, tool_outputs: list, user_message: str = "",
                    retrieved: set[tuple[str, str]] | None = None) -> GroundingReport:
    """Flag every number in `answer` not found in the tool outputs or the question, every number written
    next to the wrong item, and every citation not in `retrieved` (the (doc_id, version) pairs
    retrieve_policy returned)."""
    sources: set[float] = set()
    for out in tool_outputs:
        sources |= numbers_in(out)
    trusted = {v for _, v in extract_numbers(user_message)}
    sources |= trusted
    report = GroundingReport()
    for raw, value in extract_numbers(answer):
        if abs(value) <= SMALL_INT_LIMIT and value == int(value):
            continue
        report.checked += 1
        if not _matches(value, sources):
            report.ungrounded.append(raw)
    check_items(answer, tool_outputs, trusted, report)
    check_citations(answer, retrieved or set(), report)
    return report
