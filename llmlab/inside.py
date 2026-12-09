"""Lab 4 · The model reads it: transformer (2), self-attention (3), KV cache (17), prompt caching (10),
cache-friendly order (11).

    from llmlab import inside
    inside.attention(Q, K, V, causal=True)          # numpy self-attention: (output, weights)
    inside.attention_for(text)                      # real attention from the open model, or a toy built from PowerCo text
    inside.TinyDecoder().generate([1, 2, 3], 20, use_cache=True)
    inside.PromptCache("haiku").send(blocks, t=0)   # simulate the prompt cache
"""
from __future__ import annotations

import hashlib
import html
import re
import time
from collections import Counter

import numpy as np

from . import models, tokens


# ------------------------------------------------------------------ self-attention (3)
def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)          # subtract the max: same result, no overflow
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, causal: bool = True):
    """Scaled dot-product attention for one head. Q, K, V: (tokens, d). Returns (output, weights)."""
    d = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d)
    if causal:                                            # a token may only look at itself and earlier tokens
        n = scores.shape[0]
        scores = np.where(np.tril(np.ones((n, n), dtype=bool)), scores, -np.inf)
    w = softmax(scores, axis=-1)
    return w @ V, w


_WV = {}


def word_vectors(dim: int = 16) -> dict[str, np.ndarray]:
    """Small word vectors learned from PowerCo's text (co-occurrence + SVD): words used together point the same way."""
    if dim in _WV:
        return _WV[dim]
    sents = [re.findall(r"[a-z₹$0-9]+", s.lower()) for t in tokens.corpus() for s in re.split(r"[.!?\n]", t)]
    vocab = [w for w, c in Counter(w for s in sents for w in s).most_common(1500)]
    idx = {w: i for i, w in enumerate(vocab)}
    M = np.zeros((len(vocab), len(vocab)))
    for s in sents:
        for i, w in enumerate(s):
            for u in s[max(0, i - 4): i + 5]:
                if u != w and w in idx and u in idx:
                    M[idx[w], idx[u]] += 1
    M = np.log1p(M)
    U, S, _ = np.linalg.svd(M - M.mean(0), full_matrices=False)
    vecs = U[:, :dim] * S[:dim]
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    _WV[dim] = {w: vecs[i] for i, w in enumerate(vocab)}
    return _WV[dim]


def toy_attention(text: str, dim: int = 16, sharpness: float = 6.0):
    """Attention over the words of `text`, with PowerCo word vectors as queries and keys. Returns (words, weights).

    A word's vector is always most similar to itself, so the toy only lets each word look at *earlier* words
    (real models learn separate query and key weights instead)."""
    wv = word_vectors(dim)
    words = re.findall(r"[A-Za-z₹$0-9,]+", text)[:40]
    from .sim import STOP
    zero = np.zeros(dim)                                 # small words carry little meaning in this toy
    E = np.stack([zero if w.lower().strip(",") in STOP else wv.get(w.lower().strip(","), zero) for w in words])
    scores = (E @ E.T) * sharpness
    n = len(words)
    allowed = np.tril(np.ones((n, n), dtype=bool), k=-1)
    allowed[0, 0] = True
    w = softmax(np.where(allowed, scores, -np.inf))
    return words, w


def real_attention(text: str, layer: int = -1):
    """Attention from the open model (averaged over heads) if it is loaded, else None."""
    from . import providers
    if not providers.open_model_ready():
        return None
    try:
        import torch
        tok, model = providers._OPEN["tok"], providers._OPEN["model"]
        ids = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model(**ids, output_attentions=True)
        w = out.attentions[layer][0].float().mean(0).cpu().numpy()
        pieces = [tok.decode([i]) for i in ids["input_ids"][0].tolist()]
        return pieces, w
    except Exception:
        return None


def attention_for(text: str, layer: int = -1):
    """(pieces, weights, source): the open model's real attention when loaded, otherwise the PowerCo toy."""
    real = real_attention(text, layer)
    if real:
        return real[0], real[1], "the open model (real attention, averaged over heads)"
    words, w = toy_attention(text)
    return words, w, "a toy built from PowerCo's text (word vectors as queries and keys)"


def attention_html(pieces, w, max_tokens: int = 30) -> str:
    """A heatmap: row = the token reading, column = the token it looks at. Darker = more attention."""
    pieces, w = pieces[-max_tokens:], w[-max_tokens:, -max_tokens:]
    def lab(p):
        return html.escape(p.replace(" ", "·").replace("\n", "↵")[:10])
    head = "".join(f'<th style="writing-mode:vertical-rl;font-weight:400;padding:2px">{lab(p)}</th>' for p in pieces)
    rows = []
    for i, p in enumerate(pieces):
        cells = "".join(
            f'<td title="{lab(p)} → {lab(pieces[j])}: {w[i, j]:.2f}" style="background:rgba(5,150,105,{min(1, w[i, j] * 1.6):.2f});'
            f'width:18px;height:18px"></td>' if j <= i else '<td style="background:#f3f4f6"></td>'
            for j in range(len(pieces)))
        rows.append(f'<tr><th style="text-align:right;font-weight:400;padding-right:4px">{lab(p)}</th>{cells}</tr>')
    return ('<div style="overflow:auto;font:11px system-ui"><table style="border-collapse:collapse">'
            f'<tr><th></th>{head}</tr>{"".join(rows)}</table>'
            '<div style="color:#6b7280;margin-top:4px">Row = the token reading; column = an earlier token it looks at. '
            'Grey: later tokens, hidden by the causal mask.</div></div>')


def top_links(pieces, w, i: int = -1, k: int = 5) -> list[tuple[str, float]]:
    """The k earlier tokens that token i attends to most."""
    i = i % len(pieces)
    order = np.argsort(-w[i, : i + 1])[:k]
    return [(pieces[j], float(w[i, j])) for j in order]


# ------------------------------------------------------------------ transformer + KV cache (2, 17)
class TinyDecoder:
    """A tiny decoder-only transformer in numpy (random weights): embeddings, causal self-attention, an MLP, and a
    next-token head, repeated for `layers`. It generates the same tokens with or without the KV cache; the cache
    only saves work."""

    def __init__(self, vocab: int = 200, d: int = 64, layers: int = 2, seed: int = 0):
        r = np.random.default_rng(seed)
        s = 1 / np.sqrt(d)
        self.d, self.vocab = d, vocab
        self.emb = r.normal(0, 1, (vocab, d))
        self.pos = r.normal(0, 0.1, (4096, d))
        self.L = [dict(q=r.normal(0, s, (d, d)), k=r.normal(0, s, (d, d)), v=r.normal(0, s, (d, d)),
                       o=r.normal(0, s, (d, d)), m1=r.normal(0, s, (d, 4 * d)), m2=r.normal(0, s / 2, (4 * d, d)))
                  for _ in range(layers)]
        self.head = r.normal(0, s, (d, vocab))
        self.work = 0                                    # token-layer computations done (what the cache saves)

    @staticmethod
    def _norm(x):
        return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-5)

    def _block(self, x, layer, cache=None):
        """x: (new tokens, d). With a cache, earlier tokens' keys and values are re-used, not recomputed."""
        h = self._norm(x)
        q, k, v = h @ layer["q"], h @ layer["k"], h @ layer["v"]
        if cache is not None:
            if "k" in cache:
                k, v = np.vstack([cache["k"], k]), np.vstack([cache["v"], v])
            cache["k"], cache["v"] = k, v
        n_new, n_all = q.shape[0], k.shape[0]
        scores = q @ k.T / np.sqrt(self.d)
        mask = np.arange(n_all)[None, :] <= (np.arange(n_new)[:, None] + n_all - n_new)
        a = softmax(np.where(mask, scores, -np.inf)) @ v
        x = x + a @ layer["o"]
        x = x + np.maximum(0, self._norm(x) @ layer["m1"]) @ layer["m2"]
        self.work += n_new
        return x

    def forward(self, ids, start: int = 0, caches=None):
        x = self.emb[ids] + self.pos[start: start + len(ids)]
        for i, layer in enumerate(self.L):
            x = self._block(x, layer, None if caches is None else caches[i])
        return x[-1] @ self.head                         # logits for the next token

    def generate(self, prompt_ids, new_tokens: int, use_cache: bool = True):
        """Greedy generation. Returns (ids, work, seconds)."""
        self.work, t0 = 0, time.perf_counter()
        ids = list(prompt_ids)
        if use_cache:
            caches = [{} for _ in self.L]
            logits = self.forward(ids, 0, caches)        # read the prompt once
            for step in range(new_tokens):
                ids.append(int(np.argmax(logits)))
                if step < new_tokens - 1:
                    logits = self.forward([ids[-1]], len(ids) - 1, caches)   # only the new token
        else:
            for _ in range(new_tokens):
                ids.append(int(np.argmax(self.forward(ids, 0))))         # the whole text, every step
        return ids, self.work, time.perf_counter() - t0


def work_without_cache(prompt_len: int, new_tokens: int) -> int:
    """Token computations per layer to write new_tokens when every step re-reads the whole text."""
    return sum(prompt_len + t for t in range(new_tokens))


def work_with_cache(prompt_len: int, new_tokens: int) -> int:
    """Read the prompt once, then one computation per new token (the last one's output isn't needed)."""
    return prompt_len + max(new_tokens - 1, 0)


def kv_cache_bytes(layers: int, kv_heads: int, head_dim: int, tokens_: int, bytes_per_value: int = 2) -> int:
    """Memory the KV cache needs: a key and a value vector per token, per layer, per KV head."""
    return 2 * layers * kv_heads * head_dim * tokens_ * bytes_per_value


QWEN_05B = dict(layers=24, kv_heads=2, head_dim=64)      # Qwen2.5-0.5B's published configuration


# ------------------------------------------------------------------ prompt caching (10, 11)
STABILITY = {"never": 0, "daily": 1, "per customer": 2, "every request": 3}


def powerco_blocks(customer: str = "Asha Rao, account PC-100268", message: str = "", now: str = "06 Dec 09:14:03"):
    """The parts of a PowerCo request, in the order a first draft might put them. (name, text, how often it changes)"""
    from . import presets
    return [
        ("Date and time", f"Current date and time: {now}", "every request"),
        ("System prompt", presets.POWERCO_SYSTEM, "never"),
        ("Customer", f"Customer: {customer}", "per customer"),
        ("Help articles", "\n\n".join(f"[{k}]\n{v}" for k, v in presets.ARTICLES.items()), "daily"),
        ("Customer's message", message or presets.ASHA, "every request"),
    ]


def cache_friendly(blocks):
    """Stable first, changing last: sort by how often each part changes (ties keep their order)."""
    return sorted(blocks, key=lambda b: STABILITY[b[2]])


class PromptCache:
    """A simulated prompt cache with Claude's rules: the marker goes after the leading parts that are the same
    for everyone ('never' or 'daily'); that start is cached if it is at least the model's minimum; an entry lives
    5 minutes after it was last used; reads cost about a tenth of input, writes 1.25x (Claude)."""

    def __init__(self, model_key: str = "haiku", ttl: float = 300):
        self.card, self.ttl, self.entries = models.get(model_key), ttl, {}
        self.tok = tokens.open_tokenizer()

    def send(self, blocks, t: float, output_tokens: int = 120) -> dict:
        counts = [self.tok.count(b[1]) for b in blocks]
        total = sum(counts)
        n_prefix, i = 0, 0
        while i < len(blocks) and blocks[i][2] in ("never", "daily"):
            n_prefix += counts[i]
            i += 1
        read = wrote = 0
        if n_prefix >= self.card.cache_min_tokens:
            key = hashlib.sha256("\x00".join(b[1] for b in blocks[:i]).encode()).hexdigest()
            if key in self.entries and t - self.entries[key] < self.ttl:
                read = n_prefix
            else:
                wrote = n_prefix if self.card.provider == "claude" else 0
            self.entries[key] = t
        cost = self.card.price(total - read - wrote, output_tokens, read, wrote)
        return {"tokens": total, "cacheable": n_prefix, "read": read, "written": wrote, "cost": cost,
                "no_cache_cost": self.card.price(total, output_tokens)}


def simulate(blocks_for, n_requests: int = 200, gap_s: float = 30, model_key: str = "haiku") -> dict:
    """Send n requests, gap_s seconds apart; blocks_for(i) gives request i's blocks. Returns totals."""
    cache = PromptCache(model_key)
    outs = [cache.send(blocks_for(i), i * gap_s) for i in range(n_requests)]
    cost, base = sum(o["cost"] for o in outs), sum(o["no_cache_cost"] for o in outs)
    return {"hit_rate": sum(o["read"] > 0 for o in outs) / n_requests, "cost": cost, "no_cache_cost": base,
            "saving": 1 - cost / base if base else 0.0, "cacheable_tokens": outs[0]["cacheable"],
            "tokens": outs[0]["tokens"]}


CUSTOMERS = ["Asha Rao, account PC-100268", "Ben Ito, account PC-100305", "Chen Li, account PC-100412",
             "Dana Moss, account PC-100577", "Eli Park, account PC-100613"]


def scenario(order: str):
    """Request i's blocks for a named ordering (used by the notebook and the playground)."""
    def blocks_for(i):
        customer = f"{CUSTOMERS[i % len(CUSTOMERS)].split(',')[0]} #{i}, account PC-{100000 + i}"   # a new customer each time
        b = powerco_blocks(customer, f"Question number {i}: when is my bill due?",
                           f"06 Dec 09:{i // 60 % 60:02d}:{i % 60:02d}")
        if order == "Date first (as drafted)":
            return b
        if order == "Stable first (cache-friendly)":
            return cache_friendly(b)
        if order == "Stable first, but the customer's name in the system prompt":
            b = cache_friendly(b)
            name, text, changes = b[0]          # still labelled 'never': nobody noticed the name inside it
            return [(name, text + f"\nYou are talking to {customer}.", changes)] + b[1:]
        raise ValueError(order)
    return blocks_for


ORDERS = ["Date first (as drafted)", "Stable first (cache-friendly)",
          "Stable first, but the customer's name in the system prompt"]
