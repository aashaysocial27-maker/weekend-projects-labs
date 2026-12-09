"""Lab 2 · Build the prompt: system prompts (7), prompt engineering (6), few-shot examples (8), chain of thought (18).

    from llmlab import prompts
    prompts.VERSIONS["v2 · Rules"]                     # a prompt version: system, examples, what changed
    prompts.ladder("haiku")                            # every version on the test set: what each change bought
    prompts.regressions(report_before, report_after)   # questions a change broke
"""
from __future__ import annotations

from . import evals, presets, sim

ROLE = "You are PowerCo's customer support assistant."
RULES = [
    "Be warm and brief: two or three sentences.",
    "Answer only from the documents provided, and cite each fact with its document ID in square brackets.",
    "If the documents don't answer the question, say you don't know and give the phone number 0800 123 456.",
]
STEPS = "Think step by step: find the policy that applies, check the amounts and dates, then answer."

# Each version changes one thing from the one before (concept number in brackets).
VERSIONS: dict[str, dict] = {
    "v0 · Nothing": {"system": "", "examples": [], "changed": "No system prompt: just the question and documents.",
                     "concepts": [6]},
    "v1 · Role": {"system": "You are a support assistant.", "examples": [],
                  "changed": "A one-line role (7).", "concepts": [7]},
    "v2 · Rules": {"system": presets.POWERCO_SYSTEM, "examples": [],
                   "changed": "Clear rules: tone, length, sources, citations, what to do when unsure (6, 7).",
                   "concepts": [6, 7]},
    "v3 · Examples": {"system": presets.POWERCO_SYSTEM, "examples": presets.parse_examples(presets.EXAMPLES_STYLE),
                      "changed": "Two worked examples of the house style (8).", "concepts": [8]},
    "v4 · Steps": {"system": presets.POWERCO_SYSTEM + "\n- " + STEPS,
                   "examples": presets.parse_examples(presets.EXAMPLES_STYLE),
                   "changed": "Ask for steps before the answer (18).", "concepts": [18]},
}


def build_system_prompt(role: str, rules: list[str], fallback: str | None = None) -> str:
    """Role on the first line, then one rule per line as '- rule', then the fallback rule if given."""
    lines = [role.strip()] + [f"- {r.strip()}" for r in rules if r.strip()]
    if fallback:
        lines.append(f"- {fallback.strip()}")
    return "\n".join(lines)


def pick_examples(message: str, bank: list[tuple[str, str]], k: int = 2) -> list[tuple[str, str]]:
    """Dynamic few-shot (8): the k examples whose user text shares the most words with the message.

    Ties keep the bank's order.
    """
    q = sim.words(message)
    ranked = sorted(enumerate(bank), key=lambda ie: (-len(q & sim.words(ie[1][0])), ie[0]))
    return [ex for _, ex in ranked[:k]]


def regressions(before: dict, after: dict) -> list[str]:
    """IDs of questions that were correct before a change and are wrong after it."""
    was = {r["id"]: r["correct"] for r in before["rows"]}
    return [r["id"] for r in after["rows"] if was.get(r["id"]) and not r["correct"]]


def ladder(model_key: str, versions: list[str] | None = None, session: dict | None = None) -> list[dict]:
    """Run each prompt version on the golden set with one model."""
    out = []
    for name in versions or list(VERSIONS):
        v = VERSIONS[name]
        rep = evals.run_set(model_key, system=v["system"], examples=v["examples"], session=session)
        rep["version"] = name
        out.append(rep)
    return out


# Lab 2 classification bank: labelled examples for dynamic few-shot
EXAMPLE_BANK = [
    ("My power has been off since 6am", "outage"),
    ("The whole street is dark after the storm", "outage"),
    ("I was charged twice this month", "billing"),
    ("Why is my bill so high in December?", "billing"),
    ("How do I send a meter reading?", "meter"),
    ("My smart meter display is blank", "meter"),
    ("I'm moving house next week, what do I do?", "moving"),
    ("Please close my account, I've sold the flat", "moving"),
]
