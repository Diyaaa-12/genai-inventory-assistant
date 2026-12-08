"""Read the policy documents: header (metadata), sections (chunks) and machine-readable rules.

Why this file exists: policies are plain Markdown files with a small header

    ---
    doc_id: POL-001
    department: all        (FC, HK, FM or all)
    version: 2.1
    effective_date: 2026-04-01
    ---

so anyone can edit them, and Git keeps their history (slide 6: "version-controlled
policy base"). Each "## " section becomes one chunk for retrieval. A section called
"Machine-readable rules" holds `key: value` lines the code reads directly, e.g. the
service levels, so the numbers the planner uses come from the same versioned document
the agent quotes.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from inventory_ai import config

RULES_HEADING = "Machine-readable rules"


@dataclass(frozen=True)
class Chunk:
    """One retrievable piece of a policy: a single section with its document's metadata."""
    chunk_id: str        # e.g. POL-001#2
    doc_id: str
    title: str
    section: str
    department: str
    version: str
    effective_date: str
    text: str


def parse_document(path: Path) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Return (header fields, [(section heading, section body), ...])."""
    raw = path.read_text(encoding="utf-8")
    _, header, body = raw.split("---", 2)
    meta = {}
    for line in header.strip().splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    sections, heading, lines = [], None, []
    for line in body.splitlines():
        if line.startswith("## "):
            if heading:
                sections.append((heading, "\n".join(lines).strip()))
            heading, lines = line[3:].strip(), []
        elif heading:
            lines.append(line)
    if heading:
        sections.append((heading, "\n".join(lines).strip()))
    return meta, sections


def load_chunks(policy_dir: Path = config.POLICY_DIR) -> list[Chunk]:
    """All sections of all policy files, except the machine-readable rules (not prose)."""
    chunks = []
    for path in sorted(policy_dir.glob("*.md")):
        meta, sections = parse_document(path)
        for i, (heading, text) in enumerate(sections, start=1):
            if heading == RULES_HEADING:
                continue
            chunks.append(Chunk(
                chunk_id=f"{meta['doc_id']}#{i}", doc_id=meta["doc_id"], title=meta["title"], section=heading,
                department=meta["department"], version=meta["version"], effective_date=meta["effective_date"],
                text=f"{meta['title']} - {heading}: {text}",
            ))
    return chunks


def load_rules(policy_dir: Path = config.POLICY_DIR) -> dict[str, dict]:
    """All machine-readable rules: {"service_level.FC": {"value": 0.98, "doc_id": "POL-001", "version": "2.1"}, ...}"""
    rules = {}
    for path in sorted(policy_dir.glob("*.md")):
        meta, sections = parse_document(path)
        for heading, text in sections:
            if heading != RULES_HEADING:
                continue
            for line in text.splitlines():
                key, _, value = line.partition(":")
                if key.strip():
                    rules[key.strip()] = {"value": float(value), "doc_id": meta["doc_id"], "version": meta["version"]}
    return rules


def service_levels(policy_dir: Path = config.POLICY_DIR) -> dict[str, float]:
    """Service level per department from POL-001; config defaults only if the policy lacks one."""
    rules = load_rules(policy_dir)
    return {d: rules.get(f"service_level.{d}", {"value": default})["value"]
            for d, default in config.DEFAULT_SERVICE_LEVELS.items()}


def admin_threshold(policy_dir: Path = config.POLICY_DIR) -> float:
    """Purchase requests above this value (rupees) need an admin (POL-002)."""
    return load_rules(policy_dir)["approval.admin_threshold_inr"]["value"]


def corpus_fingerprint(policy_dir: Path = config.POLICY_DIR) -> str:
    """Hash of every policy file: if any document changes, the vector index is rebuilt."""
    h = hashlib.sha256()
    for path in sorted(policy_dir.glob("*.md")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]
