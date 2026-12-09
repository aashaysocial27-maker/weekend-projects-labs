"""The twelve projects: what each teaches, its failure, its control, and whether it is built yet."""
from __future__ import annotations

import importlib

PROJECTS = [
    ("p01", "p01_evidence_chat", "Evidence-First Chat With Your Docs", "Retrieval and citations",
     "Remove the answering passage; cite a stale version; cite the neighbouring page",
     "Latest version only · abstain when evidence is missing · support check on every citation"),
    ("p02", None, "RAG Evaluation Dashboard", "Retrieval and answer evaluation",
     "Retrieval improves but the answer adds an unsupported claim",
     "Retrieval and answer scored separately · corpus snapshot · held-out set"),
    ("p03", "p03_support_copilot", "Support Reply Copilot With Approval", "Grounding and execution permissions",
     "Send before approval; change the recipient after approval; reuse an approval",
     "Approval bound to version + payload hash, checked at execution, consumed once"),
    ("p04", None, "Incident Timeline Investigator", "Event normalisation and uncertainty",
     "Delayed log, time-zone offset, uncertain clock", "Event time vs observed time · facts apart from hypotheses"),
    ("p05", None, "Cloud Cost Anomaly Explainer", "Tool use and reproducible analysis",
     "Zero baseline; mixed cost basis", "Numbers from SQL, the model only explains · reconciliation check"),
    ("p06", None, "Natural-Language Data Analyst, Safely", "Schema grounding and restricted SQL",
     "Write statement, forbidden table, stacked statements, expensive join",
     "SQL allowlist + read-only connection + authorizer + work budget"),
    ("p07", None, "GitHub Issue → Reproduction Plan", "Structured extraction and API integration",
     "\"The app crashes.\"", "Unknown fields allowed · ask instead of guessing"),
    ("p08", None, "PRD-to-Test-Case Generator", "Decomposition and requirements coverage",
     "An ambiguous retry rule", "Stable IDs R→AC→TC · ambiguity list"),
    ("p09", None, "Prompt-Injection Firewall Lab", "Trust boundaries and defence testing",
     "Retrieved document tells the assistant to leak a canary or call a tool",
     "Tool allowlist · argument checks · execution gate · output canary check"),
    ("p10", "p10_agent_recovery", "AI Agent With Approvals and Recovery", "State, approvals and idempotency",
     "Lose the response after the ticket was created; deliver twice; change arguments after approval",
     "Stable operation ID · approval bound to arguments · reconcile before retry"),
    ("p11", None, "Meeting Decisions Tracker", "Evidence-backed extraction",
     "\"Maybe Maya could own this\"; \"next Friday\"", "Evidence span required · null when the transcript is silent"),
    ("p12", None, "Codebase Architecture Explorer", "Code retrieval and dependency reasoning",
     "Ask about a feature that doesn't exist; change the repo after indexing",
     "Index version shown · relations labelled parsed / inferred / confirmed"),
]


def rows() -> list[dict]:
    return [{"#": int(pid[1:]), "project": title, "skill": skill, "💥 break it": fail, "🛡 control": ctl,
             "status": "✅ ready" if mod else "planned"} for pid, mod, title, skill, fail, ctl in PROJECTS]


def module(pid: str):
    mod = next(m for p, m, *_ in PROJECTS if p == pid)
    return importlib.import_module(f"wklab.{mod}") if mod else None


def built() -> list[str]:
    return [p for p, m, *_ in PROJECTS if m]
