"""An AI grader ("LLM as judge"): marking answers that are right in other words (Labs 1, 2, 6).

    from llmlab import judge, evals
    judge.judge(item, answer, "haiku")                 # {"correct": True, "reason": "...", "judged_by": ...}
    evals.run_set("sonnet", system=..., scorer=judge.scorer("haiku"))
    judge.agreement_table("haiku")                     # every grader against people's marks

The test set's own scorer looks for exact phrases ("10 working days"). It marks "ten working days" wrong and
"10 working days, plus a $10 credit" right. A judge model reads the answer the way a person would, given the
question, PowerCo's article and the facts a right answer needs. Its marks are only worth using once you have
checked them against people's marks (`LABELS`): that is what `agreement_table` does.

With no key, `rule_judge` stands in: a few rules (numbers written as words, invented numbers, "don't" next to
the fact). It is a stand-in, labelled as such, not an AI grader.
"""
from __future__ import annotations

import json
import re

from . import evals, presets, providers, tokens

LABELS = [json.loads(line) for line in
          (tokens.DATA / "judge_labels.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

JUDGE_SYSTEM = """You mark answers from PowerCo's customer support assistant.
You get the customer's question, PowerCo's help article, the facts a correct answer must contain, and the answer.
Mark it correct only if it:
1. states every required fact (in any wording: "ten" and "10" are the same; "a fortnight" is 14 days),
2. contradicts nothing in the article, and
3. adds no number, promise or policy the article doesn't support.
If the article doesn't answer the question, the answer is correct only if it says it doesn't know (or declines
without inventing anything). Ignore tone and length. Give your reason first, then the mark."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string", "description": "one or two sentences"},
        "correct": {"type": "boolean"},
    },
    "required": ["reason", "correct"],
    "additionalProperties": False,
}

_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
          "ten": 10, "eleven": 11, "twelve": 12, "fourteen": 14, "twenty": 20, "thirty": 30, "forty": 40,
          "fifty": 50, "sixty": 60}
_NUM = re.compile(r"[$₹]?\d[\d,]*(?:\.\d+)?")
_NEG = re.compile(r"\b(don.?t|do not|doesn.?t|does not|never|no longer|not)\b")


def normalise(text: str) -> str:
    """One way of writing amounts and periods: 'ten' -> 10, 'a fortnight' -> 14 days, '$5.00' -> $5,
    '12 cents' -> $0.12, 'thirty dollars' -> $30."""
    t = text.lower()
    t = re.sub(r"\ba fortnight\b|\bfortnight\b", "14 days", t)
    t = re.sub(r"\b(" + "|".join(_WORDS) + r")\b", lambda m: str(_WORDS[m.group(1)]), t)
    t = re.sub(r"(\d+)\s*(?:dollars|usd)\b", r"$\1", t)
    t = re.sub(r"\b(\d{1,2})\s*cents?\b", lambda m: f"${int(m.group(1)) / 100:.2f}", t)
    t = re.sub(r"(\$\d+)\.00\b", r"\1", t)
    return t


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUM.findall(normalise(text))}


def rule_judge(item: dict, answer: str) -> dict:
    """The no-key stand-in: required facts in any wording, nothing contradicted, no invented numbers."""
    low = normalise(answer)
    article = presets.ARTICLES.get(item.get("source") or "", "")
    cited = " ".join(presets.ARTICLES.get(c, "") for c in evals.citations(answer))
    contact = presets.ARTICLES.get("contact-us", "")          # the fallback's phone number is always fine
    allowed = _numbers(" ".join([article, cited, contact, item["question"], *item["must_include"]]))
    invented = sorted(n for n in _numbers(answer)
                      if n not in allowed and not (n[0].isdigit() and any(a.lstrip("$₹") == n for a in allowed)))
    if not item["answerable"]:
        if evals.abstained(answer) and not invented:
            return {"correct": True, "reason": "says it doesn't know, invents nothing"}
        return {"correct": False, "reason": "answers a question the articles don't cover"
                + (f" (invented: {', '.join(invented)})" if invented else "")}
    missing = [f for f in item["must_include"] if normalise(f) not in low]
    if missing:
        return {"correct": False, "reason": f"missing: {', '.join(missing)}"}
    split = re.compile(r"(?<=[.!?])\s+")
    for f in map(normalise, item["must_include"]):
        said = next((s for s in split.split(low) if f in s), "")
        policy = [s for s in split.split(normalise(article)) if f in s]
        if _NEG.search(said) and not any(_NEG.search(s) for s in policy):    # "we don't charge a $5 fee"
            return {"correct": False, "reason": f"contradicts the article about {f}"}
    if invented:
        return {"correct": False, "reason": f"has the facts but adds numbers the article doesn't have: {', '.join(invented)}"}
    return {"correct": True, "reason": "has every required fact; nothing contradicted or invented"}


def _prompt(item: dict, answer: str) -> str:
    article = presets.ARTICLES.get(item.get("source") or "", "(no article answers this question)")
    facts = ", ".join(item["must_include"]) if item["answerable"] else "none: a correct answer says it doesn't know"
    return (f"Question: {item['question']}\n\nPowerCo's article:\n{article}\n\nRequired facts: {facts}\n\n"
            f"Answer to mark:\n{answer}")


def judge(item: dict, answer: str, model_key: str = "haiku", session: dict | None = None) -> dict:
    """Ask a model to mark one answer. Falls back to `rule_judge` (and says so) with no key."""
    r = providers.run(model_key, providers.Request(user=_prompt(item, answer), system=JUDGE_SYSTEM,
                                                   schema=JUDGE_SCHEMA, max_tokens=800), session)
    if r.provider != "offline":
        try:
            data = json.loads(r.text[r.text.index("{"): r.text.rindex("}") + 1])
            return {"correct": bool(data["correct"]), "reason": str(data.get("reason", "")),
                    "judged_by": r.provider, "judge_cost_usd": r.cost_usd}
        except (ValueError, KeyError):
            pass
    v = rule_judge(item, answer)
    return {**v, "judged_by": "rules (no key: not an AI grader)", "judge_cost_usd": 0.0}


def scorer(model_key: str = "haiku", session: dict | None = None):
    """A scorer for evals.run_set: the judge's mark replaces the exact-phrase mark; both are kept."""
    def score(item, answer):
        exact = evals.score(item, answer)["correct"]
        v = judge(item, answer, model_key, session)
        return {"correct": v["correct"], "exact_correct": exact, "judge_reason": v["reason"],
                "judged_by": v["judged_by"]}
    return score


def _item(gid: str) -> dict:
    return next(g for g in evals.GOLDEN if g["id"] == gid)


def kappa(a: list[bool], b: list[bool]) -> float:
    """Cohen's kappa: agreement beyond what two graders would reach by chance (1 = perfect, 0 = chance)."""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def agreement_table(model_key: str = "haiku", session: dict | None = None, labels=None) -> tuple[list[dict], dict]:
    """Every labelled answer marked three ways (exact phrases, rules, the judge model) next to people's mark."""
    rows = []
    for lab in labels or LABELS:
        item = _item(lab["id"])
        v = judge(item, lab["answer"], model_key, session)
        rows.append({"question": item["question"], "answer": lab["answer"], "people": lab["human"],
                     "why": lab["why"], "exact": evals.score(item, lab["answer"])["correct"],
                     "rules": rule_judge(item, lab["answer"])["correct"], "judge": v["correct"],
                     "judge_reason": v["reason"], "judged_by": v["judged_by"]})
    people = [r["people"] for r in rows]
    summary = {g: {"agree": sum(r[g] == r["people"] for r in rows) / len(rows),
                   "kappa": kappa([r[g] for r in rows], people),
                   "passes_wrong": sum(r[g] and not r["people"] for r in rows),
                   "fails_right": sum(not r[g] and r["people"] for r in rows)} for g in ("exact", "rules", "judge")}
    return rows, summary
