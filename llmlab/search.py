"""Finding the right document: keyword search vs meaning-based search (embeddings), Lab 6.

    from llmlab import search
    search.top("my card got hit two times for one invoice", search.keyword)
    search.recall_table(["keyword", "letters", "toy meaning"], k=3)
    search.recall_table(["keyword", "embeddings: OpenAI"], k=3, session=...)   # with a key

Grounding (concept 15) only works if the right document is sent. Lab 1's `evals.retrieve` counts shared words,
which fails when the customer uses different words from the article ("lights went out" vs "power cut").
An **embedding** turns a text into a list of numbers so that texts with similar meaning get similar numbers;
search then picks the passages whose numbers are closest to the question's.

Retrievers (all return passages, best first):
- keyword       shared words (what the labs used so far)
- letters       shared 3-letter pieces: survives typos ("wen", "bak") but not new words
- toy meaning   averages word vectors learned from PowerCo's own text (Lab 4): free, offline, weak
- embeddings: OpenAI / Gemini        real embedding models through the API (needs that key)
- embeddings: small open model       a free embedding model downloaded in Colab (sentence-transformers)
- hybrid: …     keyword and embeddings combined (reciprocal rank fusion)

Claude has no embeddings endpoint; Anthropic suggests a dedicated embedding provider. Embedding model names
for OpenAI and Gemini are marked unverified like the chat models: change them with the env vars below.
"""
from __future__ import annotations

import hashlib
import os
import re
from collections import Counter

import numpy as np

from . import evals, keys, presets, sim

# ------------------------------------------------------------------ passages: one per article section

def _passages() -> list[tuple[str, str, str]]:
    out = []
    for doc_id, body in presets.ARTICLES.items():
        for block in re.split(r"\n(?=## )", body.strip()):
            lines = block.strip().splitlines()
            head = lines[0].lstrip("# ").strip() if lines and lines[0].startswith("#") else ""
            text = " ".join(lines[1:] if head else lines).strip()
            if text:
                pid = f"{doc_id}#{re.sub(r'[^a-z0-9]+', '-', head.lower()).strip('-')}"
                out.append((pid, doc_id, f"{head}. {text}" if head else text))
                _MARKDOWN[pid] = f"## {head}\n{text}" if head else text
    return out


_MARKDOWN: dict[str, str] = {}
PASSAGES = _passages()                     # (passage id, article id, text)

# Questions in customers' own words: few words in common with the article that answers them.
PARAPHRASES = [
    ("My card got hit two times for one invoice. Will I see that money again?", "duplicate-payments"),
    ("The lights went out on my whole street. Who do I ring?", "power-cuts"),
    ("We're relocating across town next week. What should I do?", "moving-home"),
    ("Is there a cheaper rate for topping up my car overnight?", "ev-night"),
    ("I'm 72 and use an oxygen concentrator at home. Can you take extra care of me?", "priority-services"),
    ("Money is tight this month. Can I spread out what I owe?", "payment-difficulties"),
    ("Somebody texted me pretending to be you and wanted my login.", "account-security"),
    ("The numbers on the dial in my cupboard look off. Can you check it?", "meter-readings"),
    ("Can I lock in my price so it doesn't go up for a year?", "tariffs"),
    ("There's extra cash sitting in my account. Can I have it back?", "refunds"),
    ("Nobody has fixed my complaint in two months. Who's above you?", "contact-us"),
    ("Why does the statement show a letter next to the number you read?", "bills-explained"),
    ("My automatic payment bounced. Will you try again?", "paying-your-bill"),
    ("Is the 100 percent wind and solar plan available?", "tariffs"),
    ("I'm on a pacemaker and worried about outages.", "priority-services"),
    ("Will you cut me off if I fall behind on payments?", "priority-services"),
    ("How do I stop a stranger getting into my online account?", "account-security"),
    ("Can someone help me with debt for free?", "payment-difficulties"),
    ("What's the daily fee for just being connected?", "bills-explained"),
    ("Do I have to pay a penalty to leave the standard plan?", "tariffs"),
]


def retrieval_set(kinds=("paraphrase", "messy", "hinglish")) -> list[tuple[str, str, str]]:
    """(question, article id, kind): the paraphrases above plus the test set's harder kinds."""
    out = [(q, d, "in other words") for q, d in PARAPHRASES]
    out += [(g["question"], g["source"], g["kind"]) for g in evals.GOLDEN if g["answerable"] and g["kind"] in kinds]
    return out


# ------------------------------------------------------------------ retrievers: question -> [(passage, score)]

def cosine(a, b) -> float:
    """How alike two embeddings are: 1 = same direction, 0 = unrelated (the dot product of the unit vectors)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(a @ b / ((np.linalg.norm(a) * np.linalg.norm(b)) or 1.0))


def _rank(scores) -> list[tuple[tuple[str, str, str], float]]:
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    return [(PASSAGES[i], float(scores[i])) for i in order]


def keyword(question: str):
    """Shared words (stemmed, no stop words): the search the labs used so far."""
    q = sim.words(question)
    return _rank([len(q & sim.words(t)) for _, _, t in PASSAGES])


def _grams(text: str, n: int = 3) -> Counter:
    out = Counter()
    for w in re.sub(r"[^a-z0-9$ ]", " ", text.lower()).split():
        w = f" {w} "
        out.update(w[i:i + n] for i in range(len(w) - n + 1))
    return out


_G = [_grams(t) for _, _, t in PASSAGES]
_DF = Counter(g for c in _G for g in c)


def _tfidf(c: Counter) -> dict:
    v = {g: x * np.log(len(_G) / _DF[g]) for g, x in c.items() if g in _DF}
    n = np.sqrt(sum(x * x for x in v.values())) or 1.0
    return {g: x / n for g, x in v.items()}


_GV = [_tfidf(c) for c in _G]


def letters(question: str):
    """Shared 3-letter pieces, weighted by rarity (TF-IDF): forgives typos, not different words."""
    qv = _tfidf(_grams(question))
    return _rank([sum(qv.get(g, 0.0) * x for g, x in d.items()) for d in _GV])


def _toy_vec(text: str) -> np.ndarray:
    from .inside import word_vectors
    wv = word_vectors(32)
    v = [wv[w] for w in re.findall(r"[a-z₹$0-9]+", text.lower()) if w in wv and w not in sim.STOP]
    v = np.mean(v, 0) if v else np.zeros(32)
    return v / (np.linalg.norm(v) + 1e-9)


def toy_meaning(question: str):
    """Average of word vectors learned from PowerCo's text (Lab 4): a tiny, offline stand-in for embeddings."""
    D = np.array([_toy_vec(t) for _, _, t in PASSAGES])
    return _rank(D @ _toy_vec(question))


# ------------------------------------------------------------------ real embeddings

EMBED_MODELS = {   # unverified names: override with LLMLAB_OPENAI_EMBED / LLMLAB_GEMINI_EMBED / LLMLAB_LOCAL_EMBED
    "openai": os.environ.get("LLMLAB_OPENAI_EMBED", "text-embedding-3-small"),
    "gemini": os.environ.get("LLMLAB_GEMINI_EMBED", "gemini-embedding-001"),
    "local": os.environ.get("LLMLAB_LOCAL_EMBED", "sentence-transformers/all-MiniLM-L6-v2"),
}
_CACHE: dict[str, np.ndarray] = {}
_LOCAL = {}


def embed(texts: list[str], provider: str, session: dict | None = None) -> np.ndarray:
    """Embeddings for `texts` (rows normalised to length 1). Raises if the provider can't be used."""
    model = EMBED_MODELS[provider]
    todo = [t for t in texts if f"{provider}|{model}|{t}" not in _CACHE]
    if todo:
        if provider == "local":
            if "m" not in _LOCAL:
                from sentence_transformers import SentenceTransformer
                _LOCAL["m"] = SentenceTransformer(model)
            vecs = _LOCAL["m"].encode(todo)
        else:
            api_key = keys.get(provider, session)
            if not api_key:
                raise RuntimeError(f"no {keys.PROVIDERS[provider][2]} API key")
            if provider == "openai":
                from .providers import _openai_client
                resp = _openai_client("openai", api_key).embeddings.create(model=model, input=todo)
                vecs = [d.embedding for d in resp.data]
            else:
                from google import genai
                resp = genai.Client(api_key=api_key).models.embed_content(model=model, contents=todo)
                vecs = [e.values for e in resp.embeddings]
        for t, v in zip(todo, vecs):
            v = np.asarray(v, dtype=float)
            _CACHE[f"{provider}|{model}|{t}"] = v / (np.linalg.norm(v) + 1e-9)
    return np.array([_CACHE[f"{provider}|{model}|{t}"] for t in texts])


def embeddings(provider: str, session: dict | None = None):
    """A retriever that ranks passages by cosine similarity of embeddings."""
    def retrieve(question: str):
        D = embed([t for _, _, t in PASSAGES], provider, session)
        return _rank(D @ embed([question], provider, session)[0])
    retrieve.__name__ = f"embeddings_{provider}"
    return retrieve


def hybrid(a, b, k: int = 60):
    """Reciprocal rank fusion: a passage ranked high by either search ranks high overall."""
    def retrieve(question: str):
        score = Counter()
        for f in (a, b):
            for rank, (p, _) in enumerate(f(question)):
                score[p[0]] += 1 / (k + rank + 1)
        return _rank([score[p[0]] for p in PASSAGES])
    return retrieve


EMBED_LABELS = {"embeddings: OpenAI": "openai", "embeddings: Gemini": "gemini",
                "embeddings: small open model": "local"}


def retriever(name: str, session: dict | None = None):
    """A retriever by its label (the playground's dropdown)."""
    if name.startswith("hybrid: "):
        return hybrid(keyword, retriever(name[len("hybrid: "):], session))
    if name in EMBED_LABELS:
        return embeddings(EMBED_LABELS[name], session)
    return {"keyword": keyword, "letters": letters, "toy meaning": toy_meaning}[name]


def available(session: dict | None = None) -> list[str]:
    """The retrievers that can run now: offline ones, plus embeddings for keys you have."""
    names = ["keyword", "letters", "toy meaning"]
    names += [label for label, p in EMBED_LABELS.items() if p != "local" and keys.get(p, session)]
    if "m" in _LOCAL:
        names.append("embeddings: small open model")
    names += [f"hybrid: {n}" for n in names if n.startswith("embeddings")]
    return names


def load_local(model: str | None = None) -> str:
    """Download the free embedding model (about 90 MB; Colab has sentence-transformers)."""
    if model:
        EMBED_MODELS["local"] = model
    embed(["warm up"], "local")
    return EMBED_MODELS["local"]


# ------------------------------------------------------------------ measuring search

def top(question: str, retrieve, k: int = 3) -> list[dict]:
    return [{"Rank": i + 1, "Passage": pid, "Score": round(s, 3), "Text": text[:160]}
            for i, ((pid, _, text), s) in enumerate(retrieve(question)[:k])]


def documents_for(question: str, retrieve, k: int = 3) -> list[tuple[str, str]]:
    """The top-k passages as documents for a prompt: (article id, passage text), so citations stay article IDs."""
    merged: dict[str, list[str]] = {}
    for (pid, doc, _), _ in retrieve(question)[:k]:           # two passages from one article: one document
        merged.setdefault(doc, []).append(_MARKDOWN[pid])
    return [(doc, "\n\n".join(parts)) for doc, parts in merged.items()]


def recall(retrieve, items=None, k: int = 3) -> dict:
    """Share of questions whose answering article is among the top-k passages, overall and by kind."""
    items = items or retrieval_set()
    hits, by = [], {}
    for q, doc, kind in items:
        found = doc in [d for (_, d, _), _ in retrieve(q)[:k]]
        hits.append({"question": q, "article": doc, "kind": kind, "found": found,
                     "got": retrieve(q)[0][0][0] if not found else ""})
        by.setdefault(kind, []).append(found)
    return {"recall": sum(h["found"] for h in hits) / len(hits),
            "by_kind": {kd: (sum(v), len(v)) for kd, v in by.items()}, "rows": hits}


def recall_table(names: list[str], k: int = 3, session: dict | None = None, items=None) -> tuple[list[dict], dict]:
    """One row per retriever: recall@k overall and per kind. Returns (rows, {name: recall report})."""
    rows, reps = [], {}
    for name in names:
        try:
            rep = recall(retriever(name, session), items, k)
        except Exception as e:                                 # no key, no package, API error
            rows.append({"Search": name, f"Found in top {k}": f"can't run: {str(e)[:80]}"})
            continue
        reps[name] = rep
        rows.append({"Search": name, f"Found in top {k}": f"{rep['recall']:.0%}",
                     **{kd: f"{c}/{n}" for kd, (c, n) in rep["by_kind"].items()}})
    return rows, reps


def fingerprint(text: str, dim: int = 64) -> list[float]:
    """A deterministic fake embedding (hashed words): only for tests of the API plumbing."""
    v = np.zeros(dim)
    for w in sim.words(text):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1
    return list(v)
