"""Ready-made experiments for the playground, and saving your own.

Each preset fills both sides of the A/B comparison. Change anything, then save it under your own name.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import tokens

ARTICLES = {p.stem: p.read_text(encoding="utf-8").split("---", 2)[-1].strip()
            for p in sorted((tokens.DATA / "articles").glob("*.md"))}

ASHA = ("Hi, I was charged twice for my PowerCo bill on 2 Dec, two payments of ₹1,200. "
        "Can you refund the duplicate?")
POWERCO_SYSTEM = """You are PowerCo's customer support assistant.
- Be warm and brief: two or three sentences.
- Answer only from the documents provided, and cite each fact with its document ID in square brackets.
- If the documents don't answer the question, say you don't know and give the phone number 0800 123 456."""
SHORT_SYSTEM = "You are a support assistant."
EXAMPLES_CLASSIFY = """User: My power has been off since 6am
Assistant: outage

User: I was charged twice this month
Assistant: billing

User: How do I send a meter reading?
Assistant: meter"""
EXAMPLES_STYLE = """User: When is my bill due?
Assistant: Hi there,
Your bill is due 14 days after it is issued [paying-your-bill].
— PowerCo Support

User: Can I get a smart meter?
Assistant: Hi there,
Yes, smart meters are free to install [meter-readings].
— PowerCo Support"""
TRIAGE_SCHEMA = json.dumps({
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": ["billing", "outage", "meter", "moving", "other"]},
        "urgency": {"type": "string", "enum": ["low", "medium", "high"]},
        "amount": {"type": "number"},
        "reply": {"type": "string"}},
    "required": ["intent", "urgency", "amount", "reply"],
    "additionalProperties": False}, indent=2)


def docs_text(*ids: str) -> str:
    return "\n\n".join(f"[{i}]\n{ARTICLES[i]}" for i in ids)


def parse_docs(text: str) -> list[tuple[str, str]]:
    """'[id]' on its own line starts a document; everything until the next '[id]' is its text."""
    docs, cur, buf = [], None, []
    for line in (text or "").splitlines():
        s = line.strip()
        if s.startswith("[") and s.endswith("]") and " " not in s and len(s) > 2:
            if cur:
                docs.append((cur, "\n".join(buf).strip()))
            cur, buf = s[1:-1], []
        else:
            buf.append(line)
    if cur:
        docs.append((cur, "\n".join(buf).strip()))
    elif "".join(buf).strip():
        docs.append(("doc-1", "\n".join(buf).strip()))
    return docs


def parse_examples(text: str) -> list[tuple[str, str]]:
    """'User: …' then 'Assistant: …' pairs, separated by blank lines."""
    pairs, user, asst, cur = [], None, [], None
    for line in (text or "").splitlines():
        if line.startswith("User:"):
            if user is not None:
                pairs.append((user, "\n".join(asst).strip()))
            user, asst, cur = line[5:].strip(), [], "user"
        elif line.startswith("Assistant:"):
            asst, cur = [line[10:].strip()], "assistant"
        elif cur == "assistant" and line.strip():
            asst.append(line)
        elif cur == "user" and line.strip():
            user += "\n" + line
    if user is not None:
        pairs.append((user, "\n".join(asst).strip()))
    return [(u, a) for u, a in pairs if u and a]


def side(model="haiku", system="", examples="", schema="", temperature=None, effort="default"):
    return {"model": model, "system": system, "examples": examples, "schema": schema,
            "temperature": temperature, "effort": effort}


# name: (what it shows, concepts, shared message, shared documents, side A, side B)
PRESETS = {
    "Model choice: Haiku vs Opus, same prompt": (
        "Same prompt, two Claude models. Compare price, speed, thinking and the answer.", [16, 19],
        ASHA, docs_text("duplicate-payments"),
        side("haiku", POWERCO_SYSTEM), side("opus", POWERCO_SYSTEM)),
    "Two companies: Claude Haiku vs OpenAI small": (
        "Same prompt, two companies' cheap models. Pick any pair from the model menus; you'll be asked for a key.",
        [16, 21], ASHA, docs_text("duplicate-payments"),
        side("haiku", POWERCO_SYSTEM), side("gpt-small", POWERCO_SYSTEM)),
    "Two companies: Gemini Pro vs Grok": (
        "Two more providers' larger models, same prompt and document.", [16, 19],
        ASHA, docs_text("duplicate-payments"),
        side("gemini-pro", POWERCO_SYSTEM), side("grok", POWERCO_SYSTEM)),
    "Open vs closed: Haiku vs the small open model": (
        "A rented closed model against a free open one you run yourself.", [21, 22, 16],
        ASHA, docs_text("duplicate-payments"),
        side("haiku", POWERCO_SYSTEM), side("open", POWERCO_SYSTEM)),
    "System prompt: none vs PowerCo's rules": (
        "The same model with and without standing instructions.", [7, 6],
        ASHA, docs_text("duplicate-payments", "refunds"),
        side("haiku", SHORT_SYSTEM), side("haiku", POWERCO_SYSTEM)),
    "Few-shot: no examples vs three examples": (
        "Three examples teach the model to answer with one label.", [8],
        "There's a strange smell from my meter cupboard and the display is blank", "",
        side("haiku", "Classify the customer's message."),
        side("haiku", "Classify the customer's message.", EXAMPLES_CLASSIFY)),
    "Few-shot: house style from examples": (
        "Examples carry greeting, sign-off and citation style without a single rule.", [8, 6],
        ASHA, docs_text("duplicate-payments"),
        side("haiku", POWERCO_SYSTEM), side("haiku", POWERCO_SYSTEM, EXAMPLES_STYLE)),
    "Chain of thought: direct vs step by step": (
        "Asking for steps first: more output tokens, and often a better answer on multi-step questions.", [18, 19],
        "I paid ₹1,200 twice on 2 Dec and once more on 3 Dec by mistake. It's now 6 Dec. "
        "When should I expect all the duplicates back?", docs_text("duplicate-payments"),
        side("haiku", POWERCO_SYSTEM), side("haiku", POWERCO_SYSTEM + "\n- Think step by step before answering.")),
    "Grounding: no documents vs the policy": (
        "Without the policy the answer sounds just as sure, and is wrong (preview of Lab 6).", [14, 15],
        ASHA, "",
        side("haiku", "You are PowerCo's customer support assistant. Be brief."), side("haiku", POWERCO_SYSTEM)),
    "Structured output: free text vs JSON schema": (
        "A schema turns the answer into data your code can use (preview of Lab 5).", [9],
        ASHA, docs_text("duplicate-payments"),
        side("haiku", POWERCO_SYSTEM), side("haiku", POWERCO_SYSTEM, schema=TRIAGE_SCHEMA)),
    "Temperature on the open model: 0.2 vs 1.6": (
        "Temperature only works on the open model: Claude 5.5 models don't accept it (preview of Lab 5).", [5],
        ASHA, docs_text("duplicate-payments"),
        side("open", POWERCO_SYSTEM, temperature=0.2), side("open", POWERCO_SYSTEM, temperature=1.6)),
}


def saved_path(root: Path | None = None) -> Path:
    return (root or Path.cwd()) / "results" / "my_presets.json"


def load_saved(root: Path | None = None) -> dict:
    p = saved_path(root)
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def save(name: str, preset: dict, root: Path | None = None) -> str:
    p = saved_path(root)
    data = load_saved(root)
    data[name] = preset
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=2, ensure_ascii=False))
        return f"Saved '{name}' to {p}."
    except OSError as e:
        return f"Couldn't save ({e}); it stays in the dropdown until the app stops."
