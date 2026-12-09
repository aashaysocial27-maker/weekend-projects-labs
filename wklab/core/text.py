"""Small text helpers shared by projects: words, a light stemmer, IDF-weighted overlap, toy embeddings.

These are fixed, readable rules, not models. The toy embedding (character trigrams) is a second, different signal
from keyword search, so hybrid retrieval has something to fuse; it is not a semantic model.
"""
from __future__ import annotations

import math
import re
from collections import Counter

STOP = set("""a an the and or but if of to in on for with at by from as is are was were be been being do does did
i you he she it we they me my your our their this that these those what which who whom when where why how can could
will would shall should may might must have has had not no yes so than then there here about into over under once
up down out off any all some each per long much many get got one""".split())


def stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def words(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9$]+", text.lower()) if w not in STOP and len(w) > 1]


def idf_table(docs: list[str]) -> dict[str, float]:
    n = len(docs)
    df = Counter(t for d in docs for t in set(words(d)))
    return {t: math.log((n + 1) / (c + 0.5)) for t, c in df.items()}


def weighted_coverage(query: str, passage: str, idf: dict[str, float]) -> float:
    """Share of the query's (IDF-weighted) content words that appear in the passage. Words the corpus has never
    seen weigh the most: a question about 'student discounts' is not covered by a passage about refunds."""
    q = set(words(query))
    if not q:
        return 0.0
    top = max(idf.values(), default=1.0) + 1.0
    p = set(words(passage))
    total = sum(idf.get(t, top) for t in q)
    return sum(idf.get(t, top) for t in q & p) / total if total else 0.0


def trigram_vec(text: str) -> Counter:
    t = f"  {' '.join(words(text))}  "
    return Counter(t[i:i + 3] for i in range(len(t) - 2))


def cosine(a: Counter, b: Counter) -> float:
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9$])", text) if s.strip()]
