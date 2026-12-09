"""Lab 5 · The model writes: temperature & top-p (5), structured outputs (9).

    from llmlab import sampling
    words, logits, source = sampling.next_logits("PowerCo reverses duplicate charges within")
    sampling.apply_temperature(logits, 0.7)        # scores -> probabilities
    sampling.top_p_filter(probs, 0.9)              # keep the likeliest tokens that add up to 90%
    sampling.validate(data, sampling.TICKET_SCHEMA)  # what's wrong with a JSON answer
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

import numpy as np

from . import tokens

INTENTS = ["outage", "billing", "payment", "refund", "meter", "tariff", "moving", "account", "other"]
TICKET_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": INTENTS},
        "urgency": {"type": "string", "enum": ["low", "medium", "high"]},
        "needs_human": {"type": "boolean"},
        "account_id": {"type": ["string", "null"]},
    },
    "required": ["intent", "urgency", "needs_human", "account_id"],
    "additionalProperties": False,
}
TICKET_SYSTEM = ("You sort PowerCo's support tickets. Reply in JSON with intent (" + ", ".join(INTENTS) +
                 "), urgency (low, medium, high), needs_human (true or false) and account_id (like PC-100268, "
                 "or null).")


# ------------------------------------------------------------------ next-token scores (5)
class ToyLM:
    """A word-level language model counted from PowerCo's text: the next word's score is how often it followed
    the previous two words (falling back to one). Tiny, but its scores behave like a real model's logits."""

    def __init__(self):
        self.tri, self.bi, self.uni = defaultdict(Counter), defaultdict(Counter), Counter()
        for t in tokens.corpus():
            w = re.findall(r"[A-Za-z₹$0-9][A-Za-z₹$0-9,.'-]*", t)
            w = [x.rstrip(".,") or x for x in w]
            for i, x in enumerate(w):
                self.uni[x.lower()] += 1
                if i >= 1:
                    self.bi[w[i - 1].lower()][x] += 1
                if i >= 2:
                    self.tri[(w[i - 2].lower(), w[i - 1].lower())][x] += 1

    def next_logits(self, text: str, k: int = 20):
        w = [x.rstrip(".,").lower() for x in re.findall(r"[A-Za-z₹$0-9][A-Za-z₹$0-9,.'-]*", text)]
        counts = Counter()
        if len(w) >= 2:
            counts.update({x: 3 * c for x, c in self.tri.get((w[-2], w[-1]), {}).items()})
        if w:
            counts.update(self.bi.get(w[-1], {}))
        if not counts:
            counts = Counter({x: c for x, c in self.uni.most_common(k)})
        top = counts.most_common(k)
        return [x for x, _ in top], np.log(np.array([c for _, c in top], dtype=float))


_TOY = None


def toy() -> ToyLM:
    global _TOY
    if _TOY is None:
        _TOY = ToyLM()
    return _TOY


def real_next_logits(text: str, k: int = 20):
    """The open model's top-k next tokens and their logits, if it is loaded."""
    from . import providers
    if not providers.open_model_ready():
        return None
    try:
        import torch
        tok, model = providers._OPEN["tok"], providers._OPEN["model"]
        ids = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            logits = model(**ids).logits[0, -1].float()
        top = torch.topk(logits, k)
        return [tok.decode([i]) for i in top.indices.tolist()], top.values.cpu().numpy()
    except Exception:
        return None


def next_logits(text: str, k: int = 20):
    """(candidates, logits, source): the open model's when loaded, otherwise the PowerCo toy model's."""
    real = real_next_logits(text, k)
    if real:
        return real[0], real[1], "the open model"
    w, l = toy().next_logits(text, k)
    return w, l, "a toy model counted from PowerCo's articles"


def apply_temperature(logits, temperature: float) -> np.ndarray:
    """Probabilities from scores. Temperature 0 means always the top token."""
    logits = np.asarray(logits, dtype=float)
    if temperature <= 0:
        p = np.zeros_like(logits)
        p[int(np.argmax(logits))] = 1.0
        return p
    z = logits / temperature
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def top_p_filter(probs, top_p: float) -> np.ndarray:
    """Keep the most likely tokens until their total reaches top_p (always at least one); renormalise."""
    probs = np.asarray(probs, dtype=float)
    order = np.argsort(-probs, kind="stable")
    cum = np.cumsum(probs[order])
    keep_n = int(np.searchsorted(cum, top_p - 1e-12) + 1)
    out = np.zeros_like(probs)
    out[order[:keep_n]] = probs[order[:keep_n]]
    return out / out.sum()


def sample(probs, rng) -> int:
    return int(rng.choice(len(probs), p=probs))


def generate(prompt: str, n_words: int = 12, temperature: float = 0.7, top_p: float = 1.0, seed: int = 0) -> str:
    """Continue the prompt word by word with the toy model."""
    rng = np.random.default_rng(seed)
    text = prompt
    for _ in range(n_words):
        words, logits = toy().next_logits(text)
        p = top_p_filter(apply_temperature(logits, temperature), top_p)
        text += " " + words[sample(p, rng)]
    return text


def entropy_bits(probs) -> float:
    p = np.asarray(probs)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def distinct(texts) -> float:
    """Share of different texts among the samples: 1/n means always the same, 1.0 means all different."""
    return len(set(texts)) / len(texts)


# ------------------------------------------------------------------ structured outputs (9)
def parse_json_reply(text: str):
    """Best-effort: the JSON object in a reply (strips ```json fences and any words around it); None if none."""
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        return json.loads(t[start: end + 1])
    except ValueError:
        return None


def strict_json(text: str):
    """What plain code does: json.loads the whole reply; None if that fails."""
    try:
        return json.loads(text)
    except ValueError:
        return None


def validate(data, schema: dict = TICKET_SCHEMA) -> list[str]:
    """Plain-language problems with data against a JSON schema ([] means valid)."""
    import jsonschema
    if data is None:
        return ["not JSON"]
    v = jsonschema.Draft202012Validator(schema)
    return [f"{'/'.join(map(str, e.path)) or 'answer'}: {e.message}" for e in v.iter_errors(data)]


def tickets():
    return [json.loads(line) for line in (tokens.DATA / "tickets.jsonl").read_text(encoding="utf-8").splitlines()]


def extract(model_key: str, use_schema: bool, items=None, session=None, parse=strict_json) -> dict:
    """Sort every ticket into JSON with or without a schema. Returns rates and rows."""
    from . import providers
    rows = []
    for t in items or tickets():
        req = providers.Request(user=t["text"], system=TICKET_SYSTEM, schema=TICKET_SCHEMA if use_schema else None,
                                max_tokens=400)
        r = providers.run(model_key, req, session)
        data = r.data if use_schema else parse(r.text)
        try:
            strict = json.loads(r.text)
        except ValueError:
            strict = None
        problems = validate(data)
        rows.append({"ticket": t["ticket_id"], "text": t["text"], "reply": r.text, "json.loads works": strict is not None,
                     "parsed": data is not None, "valid": not problems, "problems": "; ".join(problems),
                     "intent right": bool(data) and data.get("intent") == t["label"]["intent"],
                     "urgency right": bool(data) and data.get("urgency") == t["label"]["urgency"],
                     "provider": r.provider})
    n = len(rows)
    return {"model": model_key, "schema": use_schema, "rows": rows,
            "loads": sum(r["json.loads works"] for r in rows) / n, "parsed": sum(r["parsed"] for r in rows) / n,
            "valid": sum(r["valid"] for r in rows) / n, "intent": sum(r["intent right"] for r in rows) / n,
            "urgency": sum(r["urgency right"] for r in rows) / n}
