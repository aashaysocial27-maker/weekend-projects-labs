"""Send one request to Claude, to the small open model, or to the offline demo, and measure it.

    from llmlab.providers import Request, run
    req = Request(system="You are PowerCo's support assistant.", user="I was charged twice.")
    r = run("haiku", req)
    r.text, r.input_tokens, r.output_tokens, r.cost_usd, r.latency_s, r.notes

Every part of a request is a field you can fill by hand: system prompt, few-shot examples, the user's
message, documents with IDs, a JSON schema, an image, temperature, top-p, effort and max tokens.
`build_messages` shows exactly what is sent, so nothing is hidden.

Fallbacks keep every cell running: no Claude key -> offline demo; the open model not loaded -> offline demo.
The result's `provider` and `notes` always say what actually answered.
"""
from __future__ import annotations

import base64
import hashlib
import copy
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import keys, models, sim, tokens


@dataclass
class Request:
    user: str
    system: str = ""
    examples: list = field(default_factory=list)      # [(user, assistant), ...] few-shot pairs
    documents: list = field(default_factory=list)     # [(id, text), ...] sources the answer may use
    schema: dict | None = None                        # JSON schema for a structured answer
    image: str | None = None                          # path to a PNG/JPEG
    temperature: float | None = None                  # open model only; Claude 5.5 models don't accept it
    top_p: float | None = None                        # open model only
    effort: str | None = None                         # Claude only: low | medium | high | xhigh | max
    max_tokens: int = 1500                            # Claude's thinking counts towards this
    seed: int = 0
    cache: bool = False                               # cache the shared prompt start (concept 10)

    def copy(self, **changes) -> "Request":
        r = copy.deepcopy(self)
        for k, v in changes.items():
            setattr(r, k, v)
        return r


@dataclass
class Result:
    text: str
    model: str                     # the model key asked for
    provider: str                  # what actually answered: claude | local | offline
    input_tokens: int
    output_tokens: int
    tokens_exact: bool             # False: counted with an open tokenizer, not the model's own
    latency_s: float
    latency_simulated: bool
    cost_usd: float
    notes: list = field(default_factory=list)
    data: dict | None = None       # parsed JSON when a schema was given
    sent: dict | None = None       # the request as sent
    cached_tokens: int = 0         # input tokens read from the prompt cache (included in input_tokens)
    cache_write_tokens: int = 0    # input tokens written to the cache (included in input_tokens)

    def as_dict(self):
        return asdict(self)


def user_content(req: Request) -> str:
    """The user turn: documents first (each with its ID), then the message."""
    if not req.documents:
        return req.user
    docs = "\n".join(f'<document id="{d}">\n{t.strip()}\n</document>' for d, t in req.documents)
    return f"<documents>\n{docs}\n</documents>\n\n{req.user}"


def build_messages(req: Request) -> dict:
    """The request as the API sees it: a system prompt, few-shot turns, then the user's turn."""
    msgs = []
    for u, a in req.examples:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": user_content(req)})
    out = {"system": req.system, "messages": msgs, "max_tokens": req.max_tokens}
    if req.schema:
        out["output_config"] = {"format": {"type": "json_schema", "schema": req.schema}}
    if req.image:
        out["image"] = req.image
    return out


def prompt_text(req: Request) -> str:
    """Everything the model reads, as one string (used for counting with an open tokenizer)."""
    sent = build_messages(req)
    parts = [sent["system"]] + [m["content"] for m in sent["messages"]]
    if req.schema:
        parts.append(json.dumps(req.schema))
    return "\n\n".join(p for p in parts if p)


# ------------------------------------------------------------------ the open model
_OPEN = {}


def load_open_model(model_id: str = tokens.OPEN_TOKENIZER_ID) -> str:
    """Download and load the small open model (about 1 GB). Best on a GPU: in Colab, Runtime > Change runtime
    type > T4 GPU. Returns a one-line status. Safe to call twice."""
    if "model" in _OPEN:
        return f"Open model ready on {_OPEN['device']}."
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        return "Open model not available: install torch and transformers (Colab has both). Using the offline demo."
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device)
        model.eval()
        _OPEN.update(model=model, tok=tok, device=device, id=model_id)
        warn = "" if device == "cuda" else " (CPU: expect 10-30 s per answer; a GPU runtime is much faster)"
        return f"Open model {model_id} loaded on {device}{warn}."
    except Exception as e:
        return f"Open model could not be loaded ({type(e).__name__}: {str(e)[:120]}). Using the offline demo."


def open_model_ready() -> bool:
    return "model" in _OPEN


def _run_open(req: Request) -> Result:
    import torch
    tok, model = _OPEN["tok"], _OPEN["model"]
    system = req.system
    notes = []
    if req.schema:
        system = (system + "\n\nReply with JSON only, matching this schema:\n" + json.dumps(req.schema)).strip()
        notes.append("schema added to the prompt: a small open model has no enforced JSON mode")
    if req.image:
        notes.append("this model can't read images: the image was not sent")
    if req.effort:
        notes.append("effort is a Claude setting: ignored")
    msgs = [{"role": "system", "content": system}] if system else []
    for u, a in req.examples:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": user_content(req)})
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(_OPEN["device"])
    sample = bool(req.temperature) and req.temperature > 0
    kw = dict(max_new_tokens=req.max_tokens, do_sample=sample, pad_token_id=tok.eos_token_id)
    if sample:
        kw.update(temperature=req.temperature, top_p=req.top_p or 1.0)
        torch.manual_seed(req.seed)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(ids, **kw)
    latency = time.time() - t0
    new = out[0][ids.shape[1]:]
    text = tok.decode(new, skip_special_tokens=True).strip()
    data = _parse_json(text) if req.schema else None
    if req.schema and data is None:
        notes.append("the answer is not valid JSON")
    return Result(text, "open", "local", int(ids.shape[1]), int(len(new)), True, latency, False, 0.0, notes, data,
                  {"messages": msgs})


def _parse_json(text: str):
    t = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(t)
    except ValueError:
        return None


# ------------------------------------------------------------------ Claude
def _claude_payload(req: Request, card: models.ModelCard) -> dict:
    content = user_content(req)
    if req.cache and req.documents:     # breakpoint at the end of the shared part: the documents
        docs, _, question = content.rpartition("</documents>")
        content = [{"type": "text", "text": docs + "</documents>", "cache_control": {"type": "ephemeral"}},
                   {"type": "text", "text": question.strip() or "(no message)"}]
    if req.image:
        content = content if isinstance(content, list) else [{"type": "text", "text": content}]
        data = base64.standard_b64encode(Path(req.image).read_bytes()).decode()
        media = "image/png" if req.image.lower().endswith(".png") else "image/jpeg"
        content = [{"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}] + content
    msgs = []
    for u, a in req.examples:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": content})
    kw = {"model": card.model_id, "max_tokens": req.max_tokens, "messages": msgs}
    if req.system:
        kw["system"] = req.system
        if req.cache and not req.documents:
            kw["system"] = [{"type": "text", "text": req.system, "cache_control": {"type": "ephemeral"}}]
    cfg = {}
    if req.effort:
        cfg["effort"] = req.effort
    if req.schema:
        cfg["format"] = {"type": "json_schema", "schema": req.schema}
    if cfg:
        kw["output_config"] = cfg
    return kw


def _run_claude(req: Request, card: models.ModelCard, api_key: str, model_id: str) -> Result:
    import anthropic
    notes = []
    if req.temperature is not None or req.top_p is not None:
        notes.append(f"{card.label.split(' (')[0]} doesn't accept temperature or top-p: not sent")
    kw = _claude_payload(req, card) | {"model": model_id}
    t0 = time.time()
    r = anthropic.Anthropic(api_key=api_key).messages.create(**kw)
    latency = time.time() - t0
    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text").strip()
    if r.stop_reason == "max_tokens":
        notes.append("stopped at max tokens: the answer is cut off")
    if r.stop_reason == "refusal":
        notes.append("the model declined to answer")
    _thinking_note(notes, r.usage.output_tokens, text)
    data = _parse_json(text) if req.schema else None
    read = getattr(r.usage, "cache_read_input_tokens", 0) or 0
    wrote = getattr(r.usage, "cache_creation_input_tokens", 0) or 0
    cost = card.price(r.usage.input_tokens, r.usage.output_tokens, read, wrote)
    _cache_note(notes, req, read, wrote)
    sent = {k: v for k, v in kw.items() if k != "messages"} | {"messages": build_messages(req)["messages"]}
    return Result(text, card.key, "claude", r.usage.input_tokens + read + wrote, r.usage.output_tokens, True,
                  latency, False, cost, notes, data, sent, read, wrote)


def _cache_note(notes, req, read, wrote):
    if read:
        notes.append(f"{read} input tokens read from the prompt cache at about a tenth of the price (concept 10)")
    elif wrote:
        notes.append(f"{wrote} input tokens written to the prompt cache: the next request with the same start "
                     "within 5 minutes reads them cheaply")
    elif req.cache:
        notes.append("nothing cached: the shared start is under the model's minimum, or it changed")


def _thinking_note(notes, output_tokens, text, thinking_tokens=None):
    visible = tokens.estimate(text)
    if thinking_tokens:
        notes.append(f"{thinking_tokens} of the {output_tokens} output tokens were thinking you pay for but don't "
                     "see (concept 19)")
    elif output_tokens > 2 * visible + 20:
        notes.append(f"{output_tokens} output tokens for about {visible} visible ones: the rest is thinking you pay "
                     "for but don't see (concept 19)")


def _image_data_url(path: str) -> str:
    media = "image/png" if path.lower().endswith(".png") else "image/jpeg"
    return f"data:{media};base64," + base64.standard_b64encode(Path(path).read_bytes()).decode()


# ------------------------------------------------------------------ OpenAI and xAI (the same Chat Completions API)
XAI_BASE_URL = "https://api.x.ai/v1"


def _openai_client(provider: str, api_key: str):
    from openai import OpenAI
    return OpenAI(api_key=api_key, base_url=XAI_BASE_URL) if provider == "xai" else OpenAI(api_key=api_key)


def _run_openai_compatible(req: Request, card: models.ModelCard, api_key: str, model_id: str) -> Result:
    """OpenAI and xAI. Settings a model rejects (temperature on reasoning models, for example) are dropped and
    the request is retried once; the notes say which."""
    import openai
    notes = []
    msgs = [{"role": "system", "content": req.system}] if req.system else []
    for u, a in req.examples:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    content = user_content(req)
    if req.image:
        content = [{"type": "image_url", "image_url": {"url": _image_data_url(req.image)}},
                   {"type": "text", "text": content}]
    msgs.append({"role": "user", "content": content})
    kw = {"model": model_id, "messages": msgs, "max_completion_tokens": req.max_tokens}
    if req.temperature is not None:
        kw["temperature"] = req.temperature
    if req.top_p is not None:
        kw["top_p"] = req.top_p
    if req.effort:
        kw["reasoning_effort"] = {"max": "high", "xhigh": "high"}.get(req.effort, req.effort)
    if req.schema:
        kw["response_format"] = {"type": "json_schema",
                                 "json_schema": {"name": "answer", "schema": req.schema, "strict": True}}
    client = _openai_client(card.provider, api_key)
    t0 = time.time()
    for _ in range(4):                               # drop one rejected setting at a time
        try:
            r = client.chat.completions.create(**kw)
            break
        except openai.BadRequestError as e:
            msg = str(e).lower()
            dropped = next((k for k in ("temperature", "top_p", "reasoning_effort", "response_format")
                            if k in kw and k in msg), None)
            if dropped is None:
                raise
            kw.pop(dropped)
            notes.append(f"this model rejected `{dropped}`: sent without it")
            if dropped == "response_format":
                msgs[0:0] = [{"role": "system", "content": "Reply with JSON only, matching this schema:\n"
                              + json.dumps(req.schema)}]
    latency = time.time() - t0
    choice = r.choices[0]
    text = (choice.message.content or "").strip()
    if choice.finish_reason == "length":
        notes.append("stopped at max tokens: the answer is cut off")
    u = r.usage
    tin, tout = (u.prompt_tokens, u.completion_tokens) if u else (tokens.estimate(prompt_text(req)), 0)
    details = getattr(u, "completion_tokens_details", None)
    _thinking_note(notes, tout, text, getattr(details, "reasoning_tokens", None) if details else None)
    pdet = getattr(u, "prompt_tokens_details", None)
    read = (getattr(pdet, "cached_tokens", 0) or 0) if pdet else 0      # automatic caching, no write fee
    _cache_note(notes, req, read, 0)
    data = _parse_json(text) if req.schema else None
    if req.schema and data is None:
        notes.append("the answer is not valid JSON")
    sent = {k: v for k, v in kw.items() if k != "messages"} | {"messages": build_messages(req)["messages"]}
    return Result(text, card.key, card.provider, tin, tout, u is not None, latency, False,
                  card.price(tin - read, tout, read), notes, data, sent, read)


# ------------------------------------------------------------------ Gemini
def _run_gemini(req: Request, card: models.ModelCard, api_key: str, model_id: str) -> Result:
    from google import genai
    from google.genai import types
    notes = []
    contents = []
    for u, a in req.examples:
        contents += [types.Content(role="user", parts=[types.Part.from_text(text=u)]),
                     types.Content(role="model", parts=[types.Part.from_text(text=a)])]
    parts = [types.Part.from_text(text=user_content(req))]
    if req.image:
        media = "image/png" if req.image.lower().endswith(".png") else "image/jpeg"
        parts.insert(0, types.Part.from_bytes(data=Path(req.image).read_bytes(), mime_type=media))
    contents.append(types.Content(role="user", parts=parts))
    cfg = {"max_output_tokens": req.max_tokens}
    if req.system:
        cfg["system_instruction"] = req.system
    if req.temperature is not None:
        cfg["temperature"] = req.temperature
    if req.top_p is not None:
        cfg["top_p"] = req.top_p
    if req.effort:
        level = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH", "xhigh": "HIGH", "max": "HIGH"}[req.effort]
        cfg["thinking_config"] = types.ThinkingConfig(thinking_level=level)
    if req.schema:
        cfg["response_mime_type"] = "application/json"
        cfg["response_json_schema"] = req.schema
    client = genai.Client(api_key=api_key)
    t0 = time.time()
    try:
        r = client.models.generate_content(model=model_id, contents=contents, config=types.GenerateContentConfig(**cfg))
    except Exception as e:
        if "thinking" not in str(e).lower() or "thinking_config" not in cfg:
            raise
        cfg.pop("thinking_config")
        notes.append("this model rejected the thinking level: sent without it")
        r = client.models.generate_content(model=model_id, contents=contents, config=types.GenerateContentConfig(**cfg))
    latency = time.time() - t0
    text = (r.text or "").strip()
    um = r.usage_metadata
    tin = getattr(um, "prompt_token_count", None) or 0
    thoughts = getattr(um, "thoughts_token_count", None) or 0
    tout = (getattr(um, "candidates_token_count", None) or 0) + thoughts
    _thinking_note(notes, tout, text, thoughts or None)
    read = getattr(um, "cached_content_token_count", None) or 0          # implicit caching
    _cache_note(notes, req, read, 0)
    fr = str(getattr(r.candidates[0], "finish_reason", "")) if r.candidates else ""
    if "MAX_TOKENS" in fr:
        notes.append("stopped at max tokens: the answer is cut off")
    data = _parse_json(text) if req.schema else None
    sent = {"model": model_id, "config": {k: (v if k != "thinking_config" else str(v)) for k, v in cfg.items()},
            "messages": build_messages(req)["messages"]}
    return Result(text, card.key, "gemini", tin, tout, um is not None, latency, False,
                  card.price(tin - read, tout, read), notes, data, sent, read)


# ------------------------------------------------------------------ listing models (with a key)
def list_models(provider: str, session: dict | None = None) -> list[dict]:
    """The models your key can use: [{"id", "input_limit", "output_limit"}]. Limits only where the API gives them."""
    key = keys.get(provider, session)
    if not key:
        raise RuntimeError(f"no {keys.PROVIDERS[provider][2]} key")
    if provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=key)
        return [{"id": m.id, "input_limit": getattr(m, "max_input_tokens", None),
                 "output_limit": getattr(m, "max_tokens", None)} for m in client.models.list()]
    if provider in ("openai", "xai"):
        client = _openai_client(provider, key)
        return sorted(({"id": m.id, "input_limit": None, "output_limit": None} for m in client.models.list()),
                      key=lambda d: d["id"])
    if provider == "gemini":
        from google import genai
        out, client = [], genai.Client(api_key=key)     # keep a reference: a closed client can't send
        for m in client.models.list():
            if not m.supported_actions or "generateContent" in m.supported_actions:
                out.append({"id": m.name.removeprefix("models/"), "input_limit": m.input_token_limit,
                            "output_limit": m.output_token_limit})
        return out
    return []


# ------------------------------------------------------------------ offline demo
SIM_SPEED = {1: (0.5, 250), 2: (1.2, 120), 3: (3.0, 70), 0: (0.2, 60)}   # tier: (s to first token, tokens/s)


_SIM_CACHE: dict = {}        # offline demo's prompt cache: (model, prefix hash) -> last used (time.time())


def _sim_cache(req: Request, card: models.ModelCard, tok) -> tuple[int, int]:
    """(read, written) tokens for the offline demo: the shared start (system, examples, documents) is cached when
    it reaches the model's minimum, and read back if the same start was used in the last 5 minutes."""
    if not req.cache or not card.provider_key:
        return 0, 0
    prefix = "\n\n".join([req.system] + [u + "\n" + a for u, a in req.examples]
                          + [f"{d}\n{t}" for d, t in req.documents])
    n = tok.count(prefix)
    if n < card.cache_min_tokens:
        return 0, 0
    k, now = (card.key, hashlib.sha256(prefix.encode()).hexdigest()), time.time()
    hit = k in _SIM_CACHE and now - _SIM_CACHE[k] < 300
    _SIM_CACHE[k] = now
    return (n, 0) if hit else (0, n if card.provider == "claude" else 0)


def _run_offline(req: Request, key: str, why: str | None = None) -> Result:
    card = models.get(key)
    text, notes = sim.answer(req, key)
    tok = tokens.open_tokenizer()
    tin, tout = tok.count(prompt_text(req)), tok.count(text)
    if card.provider_key and (card.tier == 3 or req.effort in ("high", "xhigh", "max")):
        scale = {"low": 0.3, "medium": 0.6, "high": 1.0, "xhigh": 2.0, "max": 2.5}.get(req.effort or "high", 1.0)
        thinking = int((180 if card.tier == 3 else 120) * scale)
        tout += thinking
        notes.append(f"thought before answering: about {thinking} extra output tokens you pay for but don't see "
                     "(simulated; concept 19)")
    read, wrote = _sim_cache(req, card, tok)
    _cache_note(notes, req, read, wrote)
    first, tps = (0.0, 1000) if key == "offline" else SIM_SPEED.get(card.tier, (0.5, 100))
    latency = first + (tin - read) / 20_000 + tout / tps          # reading the prompt takes time too; cache skips it
    if card.provider == "claude" and (req.temperature is not None or req.top_p is not None):
        notes.append(f"{card.label.split(' (')[0]} doesn't accept temperature or top-p: not sent")
    if card.provider == "openai" and req.temperature is not None:
        notes.append("OpenAI reasoning models may reject temperature; with a key you'll see what this one does")
    cost = card.price(tin - read - wrote, tout, read, wrote) if card.provider_key else 0.0
    if req.image and not card.images:
        notes.append("this model can't read images: the image was not sent")
    head = "offline demo: simulated answer" + (f" ({why})" if why else "")
    data = json.loads(text) if req.schema else None
    return Result(text, key, "offline", tin, tout, False, latency, True, cost, [head] + notes, data,
                  build_messages(req), read, wrote)


_RUNNERS = {"claude": _run_claude, "openai": _run_openai_compatible, "xai": _run_openai_compatible,
            "gemini": _run_gemini}


def model_id_for(card: models.ModelCard, session: dict | None = None) -> str:
    return ((session or {}).get("ids") or {}).get(card.key) or card.model_id


# ------------------------------------------------------------------ spending cap (real calls only)
SPEND = {"usd": 0.0, "calls": 0}


def budget() -> float:
    """The most this Python session may spend on real API calls (LLMLAB_BUDGET_USD, default $2)."""
    try:
        return float(os.environ.get("LLMLAB_BUDGET_USD", "2"))
    except ValueError:
        return 2.0


def set_budget(usd: float) -> None:
    os.environ["LLMLAB_BUDGET_USD"] = str(usd)


def spend_summary() -> str:
    return (f"Spent on real API calls this session: ${SPEND['usd']:.4f} in {SPEND['calls']} calls "
            f"(cap ${budget():.2f}; change it with providers.set_budget(...))")


def _real(model_key, req, run_it) -> Result:
    from . import recorded
    if SPEND["usd"] >= budget():
        r = _run_offline(req, model_key, f"spending cap of ${budget():.2f} reached")
        r.notes.insert(1, "raise the cap with providers.set_budget(5) or LLMLAB_BUDGET_USD")
        return r
    r = run_it()
    if r.provider != "offline":
        SPEND["usd"] += r.cost_usd
        SPEND["calls"] += 1
        recorded.save(model_key, req, r)
    return r


def _offline_or_recorded(req: Request, key: str, why: str) -> Result:
    from . import recorded
    return recorded.lookup(key, req) or _run_offline(req, key, why)


def run(model_key: str, req: Request, session: dict | None = None) -> Result:
    """Answer one request with the chosen model, falling back to the offline demo when it can't run.

    `session` holds keys and model IDs typed in one browser tab of the playground: {"openai": "...", "ids": {...}}.
    With no key, a recorded real answer to the identical request is replayed if there is one (llmlab.recorded).
    Real calls count towards a spending cap (`budget()`).
    """
    card = models.get(model_key)
    if card.provider in _RUNNERS:
        provider_key = card.provider_key
        name = keys.PROVIDERS[provider_key][2]
        api_key = keys.get(provider_key, session)
        if not api_key:
            return _offline_or_recorded(req, card.key, f"no {name} API key")
        mid = model_id_for(card, session)

        def call():
            try:
                return _RUNNERS[card.provider](req, card, api_key, mid)
            except Exception as e:
                r = _run_offline(req, card.key, f"{name} call failed: {type(e).__name__}")
                hint = (f"model ID '{mid}' wasn't found for your key: open 🔑 API keys and pick one from the list"
                        if "notfound" in type(e).__name__.lower() or "not found" in str(e).lower()
                        else str(e)[:200])
                r.notes.insert(1, hint)
                return r
        return _real(card.key, req, call)
    if card.provider == "local":
        if not open_model_ready():
            return _offline_or_recorded(req, card.key, "open model not loaded")
        try:
            r = _run_open(req)
            from . import recorded
            recorded.save(card.key, req, r)
            return r
        except Exception as e:
            return _run_offline(req, card.key, f"open model failed: {type(e).__name__}")
    return _run_offline(req, "offline")


def mode(session: dict | None = None) -> str:
    """One line: what will answer right now."""
    ks = " · ".join(f"{keys.PROVIDERS[p][2]} {'✅' if keys.has(p, session) else '—'}" for p in keys.PROVIDERS)
    opn = "open model loaded ✅" if open_model_ready() else "open model not loaded"
    from . import recorded
    rec = " · recorded real answers for " + ", ".join(recorded.count()) if recorded.count() else ""
    spent = f" · spent ${SPEND['usd']:.4f} of the ${budget():.2f} cap" if SPEND["calls"] else ""
    return f"keys: {ks} · {opn}{rec}{spent}. Without a key, that model is answered by the offline demo."
