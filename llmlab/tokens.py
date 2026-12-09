"""Tokens: see them, count them, estimate them (concepts 1 and 13).

    from llmlab import tokens
    tok = tokens.open_tokenizer()          # the open model's real tokenizer, or the PowerCo tiny BPE
    tok.pieces("Refunds take 10 days")     # [Piece(text='Ref', id=..., ...), ...]
    tokens.claude_count("Refunds take 10 days", "haiku")   # exact count from Claude, or None with no key
    tokens.estimate("Refunds take 10 days")                # the 4-characters rule

Claude's tokenizer isn't public: the API tells you *how many* tokens, never *which* pieces. To see pieces we
use an open tokenizer. Different models cut the same text differently, so counts differ by model.
"""
from __future__ import annotations

import html
import json
import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
OPEN_TOKENIZER_ID = "Qwen/Qwen2.5-0.5B-Instruct"


@dataclass
class Piece:
    text: str        # the characters this token covers ("" when it is part of a multi-byte character)
    id: int
    start: int
    end: int


class Tokenizer:
    """A small common face over different tokenizers."""

    def __init__(self, name: str, encode_fn, vocab_size: int, kind: str):
        self.name, self._encode, self.vocab_size, self.kind = name, encode_fn, vocab_size, kind

    def pieces(self, text: str) -> list[Piece]:
        return self._encode(text)

    def count(self, text: str) -> int:
        return len(self._encode(text))

    def __repr__(self):
        return f"<Tokenizer {self.name} · vocabulary {self.vocab_size:,} · {self.kind}>"


def _pieces_from_offsets(text: str, ids, offsets) -> list[Piece]:
    out, covered = [], 0
    for i, (s, e) in zip(ids, offsets):
        # Byte-level tokenizers split one character (₹, é, an emoji) into several byte tokens with overlapping
        # spans: each character is shown once, on its first token; the other tokens show as ▒.
        out.append(Piece(text[max(s, covered):e], int(i), s, e))
        covered = max(covered, e)
    return out


# ------------------------------------------------------------------ the corpus and the tiny BPE
def corpus() -> list[str]:
    """PowerCo's help articles and support tickets: the text the tiny tokenizer learns from."""
    texts = []
    for p in sorted((DATA / "articles").glob("*.md")):
        body = p.read_text(encoding="utf-8").split("---", 2)[-1]
        texts += [t.strip() for t in body.split("\n\n") if t.strip()]
    for line in (DATA / "tickets.jsonl").read_text(encoding="utf-8").splitlines():
        texts.append(json.loads(line)["text"])
    return texts


def train_bpe(vocab_size: int = 1000, texts: list[str] | None = None, name: str | None = None) -> Tokenizer:
    """Train a byte-level BPE tokenizer in about a second, the way real model tokenizers are made.

    BPE starts from single bytes and keeps merging the most frequent neighbouring pair into a new token
    until the vocabulary is full. Text it saw often becomes one token; rare text stays in small pieces.
    """
    try:
        from tokenizers import Tokenizer as HFTokenizer, decoders, models, pre_tokenizers, trainers
    except ImportError:                       # no `tokenizers` package: a plain splitter, clearly labelled
        return simple_splitter()
    tok = HFTokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts or corpus(), trainer=trainer)

    def enc(text: str) -> list[Piece]:
        e = tok.encode(text)
        return _pieces_from_offsets(text, e.ids, e.offsets)

    return Tokenizer(name or f"PowerCo tiny BPE ({tok.get_vocab_size():,} tokens, trained here)", enc,
                     tok.get_vocab_size(), "byte-level BPE trained on PowerCo's articles")


def simple_splitter() -> Tokenizer:
    """Words, numbers and punctuation. NOT a real tokenizer: used only if `tokenizers` isn't installed."""
    pat = re.compile(r" ?[A-Za-z]+| ?\d{1,3}| ?[^\sA-Za-z\d]|\s+")

    def enc(text):
        return [Piece(m.group(), 0, m.start(), m.end()) for m in pat.finditer(text)]

    return Tokenizer("simple word splitter (not a real tokenizer)", enc, 0, "regex")


@lru_cache(maxsize=1)
def tiny_bpe() -> Tokenizer:
    return train_bpe(1000)


@lru_cache(maxsize=1)
def open_tokenizer() -> Tokenizer:
    """The small open model's real tokenizer if it can be downloaded (Colab can), else the tiny BPE."""
    if os.environ.get("LLMLAB_OFFLINE") != "1":
        try:
            from transformers import AutoTokenizer
            hf = AutoTokenizer.from_pretrained(OPEN_TOKENIZER_ID)

            def enc(text):
                e = hf(text, add_special_tokens=False, return_offsets_mapping=True)
                return _pieces_from_offsets(text, e["input_ids"], e["offset_mapping"])

            return Tokenizer(f"{OPEN_TOKENIZER_ID.split('/')[1]} (the open model's real tokenizer)", enc,
                             len(hf), "byte-level BPE, about 151,000 tokens, many languages")
        except Exception:     # no transformers, no network, or the download failed
            pass
    return tiny_bpe()


# ------------------------------------------------------------------ counting and estimating
def estimate(text: str) -> int:
    """The rule of thumb: about 4 characters per token for English. Fast, free, often off for other text."""
    return max(1, math.ceil(len(text) / 4)) if text else 0


def has_claude_key() -> bool:
    from . import keys
    return keys.has("anthropic")


_count_cache: dict = {}


def exact_count(text: str, model_key: str, session: dict | None = None) -> int | None:
    """The model's own token count for this text, sent as one user message. None if it can't be had (no key).

    Claude, Gemini and Grok count through their APIs (free calls; Claude's count includes a few tokens of message
    wrapping). OpenAI's tokenizer is public, so it counts here with no key and no call.
    """
    from . import keys, models, providers
    card = models.get(model_key)
    mid = providers.model_id_for(card, session)
    if card.provider == "openai":
        tok = openai_tokenizer()
        return tok.count(text) if tok else None
    p = card.provider_key
    if not p or not text or not keys.has(p, session):
        return None
    ck = (text, card.provider, mid)
    if ck in _count_cache:
        return _count_cache[ck]
    api_key = keys.get(p, session)
    try:
        if card.provider == "claude":
            import anthropic
            client = anthropic.Anthropic(api_key=api_key)
            n = client.messages.count_tokens(
                model=mid, messages=[{"role": "user", "content": text}]).input_tokens
        elif card.provider == "gemini":
            from google import genai
            client = genai.Client(api_key=api_key)     # keep a reference: a closed client can't send
            n = client.models.count_tokens(model=mid, contents=text).total_tokens
        elif card.provider == "xai":
            import httpx
            r = httpx.post(providers.XAI_BASE_URL + "/tokenize-text", json={"text": text, "model": mid},
                           headers={"Authorization": f"Bearer {api_key}"}, timeout=30)
            r.raise_for_status()
            n = len(r.json()["token_ids"])
        else:
            return None
    except Exception as e:  # a bad key, an unknown model ID or no network: say so, don't crash a lesson
        print(f"{models.get(model_key).label}: token count failed ({type(e).__name__}: {str(e)[:120]}); "
              "showing estimates only.")
        return None
    _count_cache[ck] = n
    return n


def claude_count(text: str, model_key: str = "haiku", system: str | None = None) -> int | None:
    """Claude's exact count for this text (kept for the notebooks). None without a key."""
    return exact_count(text, model_key)


@lru_cache(maxsize=1)
def openai_tokenizer() -> Tokenizer | None:
    """OpenAI's public tokenizer (o200k_base, via tiktoken): real pieces of a closed model. Downloads once."""
    if os.environ.get("LLMLAB_OFFLINE") == "1":
        return None
    try:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")
    except Exception:
        return None

    def encode(text):
        ids = enc.encode(text, disallowed_special=())
        out, pos, pending = [], 0, b""
        for i in ids:
            pending += enc.decode_single_token_bytes(i)
            try:
                piece = pending.decode("utf-8")
                pending = b""
            except UnicodeDecodeError:        # part of a multi-byte character: show it on the last byte token
                piece = ""
            out.append(Piece(piece, int(i), pos, pos + len(piece)))
            pos += len(piece)
        return out

    return Tokenizer("OpenAI o200k_base (a closed model's real tokenizer)", encode, enc.n_vocab,
                     "byte-level BPE, about 200,000 tokens")


# ------------------------------------------------------------------ showing tokens
_COLOURS = ["#dbeafe", "#fce7f3", "#dcfce7", "#fef3c7", "#ede9fe", "#ffedd5", "#cffafe"]


def pieces_html(pieces: list[Piece], show_ids: bool = False, limit: int = 3000) -> str:
    """Tokens as coloured boxes. Spaces show as ·, new lines as ↵, part of a character as ▒."""
    spans = []
    for n, p in enumerate(pieces[:limit]):
        shown = p.text.replace(" ", "·").replace("\n", "↵\n") if p.text else "▒"
        label = html.escape(shown)
        if show_ids:
            label += f'<sub style="color:#6b7280;font-size:9px">{p.id}</sub>'
        spans.append(f'<span title="token {n + 1} · id {p.id}" style="background:{_COLOURS[n % len(_COLOURS)]};'
                     f'border-radius:3px;padding:1px 1px;margin:0 1px;white-space:pre-wrap">{label}</span>')
    more = f' <i style="color:#6b7280">… and {len(pieces) - limit:,} more</i>' if len(pieces) > limit else ""
    return (f'<div style="font:14px/2.1 ui-monospace,Menlo,monospace;word-break:break-word">{"".join(spans)}'
            f'{more}</div>')


def show(text: str, tokenizer: Tokenizer | None = None, show_ids: bool = False):
    """Display tokens in a notebook."""
    from IPython.display import HTML, display
    tok = tokenizer or open_tokenizer()
    ps = tok.pieces(text)
    display(HTML(f'<div style="font:13px system-ui;color:#374151;margin-bottom:4px"><b>{len(ps)} tokens</b> · '
                 f'{len(text)} characters · {tok.name}</div>' + pieces_html(ps, show_ids)))


SAMPLES = {
    "Asha's question (English)": "Hi, I was charged twice for my PowerCo bill on 2 Dec, two payments of ₹1,200. "
                                 "Can you refund the duplicate?",
    "A help article": (DATA / "articles" / "duplicate-payments.md").read_text(encoding="utf-8").split("---", 2)[-1]
    .strip(),
    "Hindi": "नमस्ते, मेरे बिल का भुगतान दो बार हो गया है। कृपया दूसरा भुगतान वापस करें।",
    "Emoji and slang": "omg my bill is HUGE 😱😱 pls fix asap!!! 🙏",
    "Numbers and IDs": "Account PC-100231, invoice INV-2026-11-0042, amount 1200.00, ref 9f3a7c21e8",
    "JSON": '{"intent": "billing", "urgency": "medium", "needs_human": false, "account_id": "PC-100231"}',
    "Python code": "def refund(amount: float) -> str:\n    return f\"Refunding {amount:.2f}\"\n",
    "A rare word": "Pneumonoultramicroscopicsilicovolcanoconiosis is a word nobody types into a support chat.",
}
