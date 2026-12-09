"""Real answers, recorded once and replayed: what a real model said, with no key and no cost.

`tools/validate_lessons.py` runs the labs' experiments with real keys and saves every answer here
(`llmlab/data/recordings/<model>.jsonl`). Afterwards, when you pick that model without a key, an identical
request is answered from the recording, labelled "recorded", instead of by the offline demo. A request that
was never recorded (you changed the prompt) still goes to the offline demo.

    LLMLAB_RECORD=1     save every real answer (the validation script sets it)
    LLMLAB_REPLAY=0     never replay recordings (see the offline demo instead)
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import time
from pathlib import Path

from . import tokens

DIR = tokens.DATA / "recordings"
_LOADED: dict[str, dict] = {}


def request_key(model_key: str, req) -> str:
    """Everything that changes the answer, hashed: same request, same key."""
    fields = {k: getattr(req, k) for k in ("user", "system", "examples", "documents", "schema", "temperature",
                                           "top_p", "effort", "max_tokens", "seed")}
    fields["image"] = Path(req.image).name if req.image else None
    fields["model"] = model_key
    return hashlib.sha256(json.dumps(fields, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:24]


def _load(model_key: str) -> dict:
    if model_key not in _LOADED:
        path, rows = DIR / f"{model_key}.jsonl", {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    rows[r["key"]] = r
        _LOADED[model_key] = rows
    return _LOADED[model_key]


def count() -> dict:
    return {p.stem: sum(1 for _ in p.open(encoding="utf-8")) for p in sorted(DIR.glob("*.jsonl"))} if DIR.exists() else {}


def lookup(model_key: str, req):
    """The recorded Result for this exact request, or None."""
    if os.environ.get("LLMLAB_REPLAY", "1") == "0":
        return None
    r = _load(model_key).get(request_key(model_key, req))
    if not r:
        return None
    from .providers import Result
    res = Result(**{k: v for k, v in r["result"].items() if k in {f.name for f in dataclasses.fields(Result)}})
    res.provider = f"recorded {r['result']['provider']}"
    res.notes = [f"recorded real answer from {r['result']['provider']} ({r['when']}): replayed, no key used, "
                 "no cost now"] + list(res.notes or [])
    return res


def save(model_key: str, req, result) -> None:
    if os.environ.get("LLMLAB_RECORD") != "1" or result.provider in ("offline",) or result.provider.startswith("recorded"):
        return
    DIR.mkdir(parents=True, exist_ok=True)
    data = result.as_dict()
    data.pop("sent", None)
    row = {"key": request_key(model_key, req), "when": time.strftime("%Y-%m-%d"), "result": data}
    with (DIR / f"{model_key}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    _load(model_key)[row["key"]] = row
