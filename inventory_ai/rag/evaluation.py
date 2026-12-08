"""RAG retrieval accuracy (a deck metric): does retrieval find the right policy?

20 questions written by us, each labelled with the policy document that answers it.
hit@1 = share of questions whose top result is that document;
hit@3 = share where it is among the top 3 (what the agent actually reads).
The questions deliberately use different words from the documents (e.g. "sign
off" instead of "approve") so the test shows whether retrieval understands meaning.
"""
from __future__ import annotations

import pandas as pd

# (question, department filter or None, expected doc_id)
EVAL_SET: list[tuple[str, str | None, str]] = [
    ("What service level does the food court target?", "FC", "POL-001"),
    ("How likely should housekeeping be to avoid running out?", "HK", "POL-001"),
    ("Who signs off big orders?", None, "POL-002"),
    ("Can a manager approve a request worth 40,000 rupees?", None, "POL-002"),
    ("Do I need to give a reason when I turn down a request?", None, "POL-002"),
    ("Can we order 1,430 boxes if they come in packs of 50?", "FC", "POL-003"),
    ("What is the smallest quantity a supplier will accept?", None, "POL-003"),
    ("Which vendor supplies cleaning liquids?", "HK", "POL-004"),
    ("When should we look for a different supplier?", None, "POL-004"),
    ("How early should we prepare for a convention?", None, "POL-005"),
    ("What should maintenance check before a big event?", "FM", "POL-005"),
    ("Can we buy a cheaper brand of takeaway boxes in an emergency?", "FC", "POL-006"),
    ("How many takeaway boxes fit in the dry store?", "FC", "POL-006"),
    ("Which washroom items must never run out?", "HK", "POL-007"),
    ("How much stock should each floor closet hold?", "HK", "POL-007"),
    ("What is the maximum water treatment chemical allowed on site?", "FM", "POL-008"),
    ("What protective gear is needed when handling chemicals?", "FM", "POL-008"),
    ("How much stock of fuses must we hold?", "FM", "POL-009"),
    ("What happens when a physical count does not match the system?", None, "POL-010"),
    ("How are uploaded usage files checked?", None, "POL-010"),
]


def evaluate(retriever, k: int = 3) -> tuple[dict[str, float], pd.DataFrame]:
    """Run every question; return ({hit@1, hit@3}, per-question table)."""
    rows = []
    for question, dept, expected in EVAL_SET:
        hits = retriever.search(question, dept, k)
        got = [h.doc_id for h in hits]
        rows.append({"question": question, "department": dept or "any", "expected": expected,
                     "top_result": got[0] if got else None, "top_k": ", ".join(got),
                     "hit@1": got[:1] == [expected], f"hit@{k}": expected in got})
    df = pd.DataFrame(rows)
    return {"hit@1": float(df["hit@1"].mean()), f"hit@{k}": float(df[f"hit@{k}"].mean()),
            "backend": retriever.backend, "n_questions": len(df)}, df
