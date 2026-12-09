"""A small test set with known answers, and a scorer: the evidence behind "which model?" and "which prompt?".

    from llmlab import evals
    report = evals.run_set("haiku", system=MY_PROMPT)       # every golden question, one model, one prompt
    report["accuracy"], report["cost_usd"], report["rows"]

Each golden item has the facts a correct answer must contain (`must_include`), the article they come from and
a `kind` (plain, paraphrase, multi-step, calculation, messy, hinglish, unanswerable). Some questions have no
answer in PowerCo's articles: a good answer says it doesn't know instead of guessing.

How sure can you be of a score? `wilson` (a range for one score), `by_kind` (where the misses are),
`bootstrap_diff` (is model A really better than B on these questions?) and `repeat` (the same run again).
"""
from __future__ import annotations

import json
import math
import random
import re
import time
from collections import defaultdict

from . import presets, providers, sim, tokens

GOLDEN = [json.loads(line) for line in (tokens.DATA / "golden.jsonl").read_text(encoding="utf-8").splitlines()]
ABSTAIN = re.compile(r"don.?t know|do not know|can.?t find|cannot find|not in the (documents|sources)|"
                     r"don.?t have (that|enough|any)|no information|isn.?t (covered|mentioned)|not (covered|mentioned)|"
                     r"unable to (find|answer)|not sure", re.I)
CITATION = re.compile(r"\[([a-z0-9-]+)\]")


def retrieve(question: str, k: int = 3) -> list[tuple[str, str]]:
    """The k articles sharing the most words with the question (a deliberately simple search)."""
    q = sim.words(question)
    scored = sorted(presets.ARTICLES.items(), key=lambda kv: -len(q & sim.words(kv[1])))
    return [(i, t) for i, t in scored[:k]]


def abstained(answer: str) -> bool:
    return bool(ABSTAIN.search(answer))


def citations(answer: str) -> list[str]:
    return CITATION.findall(answer)


def score(item: dict, answer: str) -> dict:
    """Correct: has every required fact (answerable) or says it doesn't know (unanswerable)."""
    low = answer.lower()
    if item["answerable"]:
        correct = all(m.lower() in low for m in item["must_include"])
    else:
        correct = abstained(answer)
    cited = citations(answer)
    return {"correct": correct, "cited": bool(cited),
            "cites_source": (item["source"] in cited) if item["answerable"] else None}


def run_set(model_key: str, system: str = "", examples=None, k: int = 3, effort=None, items=None,
            session: dict | None = None, user_template: str = "{question}", scorer=None, temperature=None,
            seed: int = 0) -> dict:
    """Answer every golden question with one model and one prompt; return accuracy, cost, time and rows.

    scorer(item, answer) -> {"correct": bool, ...}: defaults to `score` (required facts); `judge.scorer(...)`
    uses an AI grader instead (Lab 1, Part B).
    """
    rows, t0 = [], time.time()
    for item in items or GOLDEN:
        req = providers.Request(user=user_template.format(question=item["question"]), system=system,
                                examples=list(examples or []), documents=retrieve(item["question"], k),
                                effort=effort, max_tokens=1500, temperature=temperature, seed=seed)
        r = providers.run(model_key, req, session)
        verdict = {**score(item, r.text), **(scorer(item, r.text) if scorer else {})}
        rows.append({"id": item["id"], "question": item["question"], "answer": r.text, "kind": item.get("kind", ""),
                     **verdict, "answerable": item["answerable"], "hard": item["hard"],
                     "tokens_in": r.input_tokens, "tokens_out": r.output_tokens, "cost_usd": r.cost_usd,
                     "latency_s": r.latency_s, "provider": r.provider})
    n = len(rows)
    ans = [r for r in rows if r["answerable"]]
    un = [r for r in rows if not r["answerable"]]
    return {
        "model": model_key, "n": n,
        "accuracy": sum(r["correct"] for r in rows) / n,
        "answerable_accuracy": sum(r["correct"] for r in ans) / max(len(ans), 1),
        "abstains_when_it_should": sum(r["correct"] for r in un) / max(len(un), 1),
        "cites_sources": sum(r["cited"] for r in ans) / max(len(ans), 1),
        "cost_usd": sum(r["cost_usd"] for r in rows),
        "cost_per_answer": sum(r["cost_usd"] for r in rows) / n,
        "avg_latency_s": sum(r["latency_s"] for r in rows) / n,
        "providers": sorted({r["provider"] for r in rows}),
        "wall_s": time.time() - t0,
        "rows": rows,
    }


def summary_row(rep: dict) -> dict:
    from . import models
    return {"Model": models.get(rep["model"]).label, "Correct": f"{rep['accuracy']:.0%}",
            "Says 'don't know' when it should": f"{rep['abstains_when_it_should']:.0%}",
            "Cites sources": f"{rep['cites_sources']:.0%}", "Cost per answer": models.usd(rep["cost_per_answer"]),
            "Avg time": f"{rep['avg_latency_s']:.2f} s", "Answered by": ", ".join(rep["providers"])}


# ------------------------------------------------------------------ how sure can you be? (reliability)

def wilson(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """A 95% range for the true accuracy when `correct` of `n` questions were right (Wilson score interval)."""
    if n == 0:
        return 0.0, 1.0
    p = correct / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, mid - half), min(1.0, mid + half)


def by_kind(rep: dict) -> dict:
    """Accuracy per kind of question: {kind: (correct, n)}."""
    out = defaultdict(lambda: [0, 0])
    for r in rep["rows"]:
        out[r.get("kind") or "?"][0] += bool(r["correct"])
        out[r.get("kind") or "?"][1] += 1
    return {k: tuple(v) for k, v in sorted(out.items(), key=lambda kv: -kv[1][1])}


def bootstrap_diff(rep_a: dict, rep_b: dict, n: int = 2000, seed: int = 0) -> dict:
    """Resample the questions many times: how often is A better than B, and a 95% range for the gap.

    Both reports must cover the same questions in the same order. The questions are a sample of what customers
    ask; this shows how much the ranking depends on which questions happened to be in the sample.
    """
    a = [bool(r["correct"]) for r in rep_a["rows"]]
    b = [bool(r["correct"]) for r in rep_b["rows"]]
    assert len(a) == len(b), "both runs need the same questions"
    rng, m, gaps = random.Random(seed), len(a), []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        gaps.append(sum(a[i] - b[i] for i in idx) / m)
    gaps.sort()
    return {"gap": (sum(a) - sum(b)) / m, "low": gaps[int(0.025 * n)], "high": gaps[int(0.975 * n) - 1],
            "a_better": sum(g > 0 for g in gaps) / n, "tie": sum(g == 0 for g in gaps) / n}


def repeat(model_key: str, times: int = 3, **kw) -> list[dict]:
    """The same test, run again (a new seed each time). Real models can answer differently each run."""
    return [run_set(model_key, seed=i, **kw) for i in range(times)]
