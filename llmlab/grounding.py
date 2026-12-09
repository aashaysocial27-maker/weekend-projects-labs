"""Lab 6 · Check the answer: hallucinations (14), grounding with IDs (15).

    from llmlab import grounding
    grounding.check_answer(answer, documents)     # every claim: cited? supported by its source?
    grounding.guard(answer, documents)            # keep only supported claims, or say "I don't know"
    grounding.compare_grounding("haiku")          # with vs without documents, on the test set
"""
from __future__ import annotations

import re

from . import evals, presets, sim

FALLBACK = "I don't know: I couldn't find that in PowerCo's help articles. Please call 0800 123 456."
NUMBER = re.compile(r"[$₹£€]?\d[\d,]*(?:\.\d+)?%?")
CITE = re.compile(r"\s*\[([a-z0-9-]+)\]")
SKIP = re.compile(r"^(steps:|answer:|hi there|— powerco|sorry|thanks|i'm sorry)", re.I)


def numbers(text: str) -> set[str]:
    """Amounts, counts and IDs in a text, normalised: '$1,200' -> '$1200'."""
    return {n.replace(",", "").rstrip(".") for n in NUMBER.findall(text)}


def claims(answer: str) -> list[dict]:
    """Split an answer into claims (sentences), each with the source IDs it cites."""
    out = []
    for line in answer.splitlines():
        line = re.sub(r"^(\s*[-•]\s*|answer:\s*)", "", line.strip(), flags=re.I)
        for s in re.split(r"(?<=[.!?\]])\s+(?=[A-Z])", line):
            cites = CITE.findall(s)
            text = CITE.sub("", s).strip()
            if len(text.split()) < 3 or SKIP.match(text):
                continue
            for opener in ("I'm sorry about that. ", "Sorry for the trouble. ", "Thanks for flagging this. "):
                text = text.replace(opener, "")
            out.append({"claim": text, "cites": cites})
    return out


def is_supported(claim: str, source: str) -> bool:
    """A claim is supported by a source if every number in it appears in the source, and at least half of its
    content words do."""
    if not numbers(claim) <= numbers(source):
        return False
    content = {w for w in sim.words(claim) if w not in sim.STOP and len(w) > 2}
    if not content:
        return True
    return len(content & sim.words(source)) / len(content) >= 0.5


def check_answer(answer: str, documents: list[tuple[str, str]], support=is_supported) -> list[dict]:
    """A verdict for every claim: supported by the source it cites, or not, and why."""
    docs = dict(documents)
    rows = []
    for c in claims(answer):
        if not c["cites"]:
            any_doc = next((d for d, t in docs.items() if support(c["claim"], t)), None)
            verdict = "no citation" + (f" (but {any_doc} supports it)" if any_doc else ": unsupported")
            ok = False
        elif any(d not in docs for d in c["cites"]):
            verdict, ok = "cites a source it wasn't given", False
        elif any(support(c["claim"], docs[d]) for d in c["cites"]):
            verdict, ok = "supported by its source", True
        else:
            verdict, ok = "cited, but the source doesn't say this", False
        rows.append({"claim": c["claim"], "cites": ", ".join(c["cites"]) or "-", "verdict": verdict, "ok": ok})
    return rows


def guard(answer: str, documents: list[tuple[str, str]], support=is_supported) -> str:
    """Keep only claims supported by the source they cite; if none are left, say you don't know."""
    kept = [f"{r['claim']} [{r['cites']}]" for r in check_answer(answer, documents, support) if r["ok"]]
    return " ".join(kept) if kept else FALLBACK


def invented(answer: str) -> list[str]:
    """Numbers in an answer that appear in none of PowerCo's articles: made up, whatever the model was given."""
    known = set().union(*(numbers(t) for t in presets.ARTICLES.values()))
    return sorted(n for n in numbers(answer) if n not in known and not re.fullmatch(r"\d", n))


def compare_grounding(model_key: str, session=None, items=None) -> list[dict]:
    """The test set three ways: no documents, documents + citation rules, and documents + rules + guard."""
    ungrounded_system = "You are PowerCo's customer support assistant. Be brief and helpful."
    runs = [("No documents", ungrounded_system, 0, False), ("Documents + rules (cite, or say you don't know)",
            presets.POWERCO_SYSTEM, 3, False), ("Documents + rules + guard", presets.POWERCO_SYSTEM, 3, True)]
    out = []
    for label, system, k, use_guard in runs:
        rep = evals.run_set(model_key, system=system, k=k, items=items, session=session)
        made_up = 0
        for row, item in zip(rep["rows"], items or evals.GOLDEN):
            ans = row["answer"]
            if use_guard:
                ans = guard(ans, evals.retrieve(item["question"], k))
                row.update(evals.score(item, ans))
                row["answer"] = ans
            row["invented"] = invented(ans)
            made_up += bool(row["invented"])
        n = len(rep["rows"])
        rep.update(label=label, accuracy=sum(r["correct"] for r in rep["rows"]) / n, invented_rate=made_up / n,
                   wrong_and_confident=sum((not r["correct"]) and not evals.abstained(r["answer"])
                                           for r in rep["rows"]) / n)
        out.append(rep)
    return out
