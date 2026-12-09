"""The one place a project asks a model for structured output.

With a Claude key (ANTHROPIC_API_KEY, or the playground's session) the request goes through `llmlab.providers`,
under its spending cap. Without one, or with LLMLAB_OFFLINE=1, the project's own *simulator* answers: a fixed,
readable rule that makes the same mistakes every time, so every failure in the playground is repeatable.
The returned `meta["provider"]` always says which one answered.

Schema-valid output only proves the *shape* of an answer. Each project still checks what it claims.
"""
from __future__ import annotations

import os
from typing import Callable

from llmlab import keys, models, providers


def default_model() -> str:
    """The cheapest Claude model in llmlab's list, unless WKLAB_MODEL names another llmlab model key."""
    if os.environ.get("WKLAB_MODEL"):
        return os.environ["WKLAB_MODEL"]
    claude = [c for c in models.MODELS.values() if c.provider == "claude"]
    return min(claude, key=lambda c: c.price_in).key


def real_available(session: dict | None = None) -> bool:
    return os.environ.get("LLMLAB_OFFLINE") != "1" and keys.has("anthropic", session)


def mode_line(session: dict | None = None) -> str:
    if real_available(session):
        return "🟢 **Real model** (Claude, through llmlab, spending cap applies). " + providers.spend_summary()
    return ("🟡 **Simulated model**: no Claude key, so a fixed rule answers. It shows the *direction* of each "
            "effect, never real quality. Set ANTHROPIC_API_KEY to use Claude.")


def ask_json(req: "providers.Request", simulate: Callable[[], dict], model: str | None = None,
             session: dict | None = None) -> tuple[dict, dict]:
    """(data, meta). `req.schema` must be set. Falls back to `simulate()` when no real model can answer."""
    model = model or default_model()
    if real_available(session):
        r = providers.run(model, req, session)
        if r.provider != "offline" and isinstance(r.data, dict):
            return r.data, {"provider": r.provider, "model": model, "cost_usd": r.cost_usd, "notes": r.notes}
        why = "; ".join(map(str, r.notes[:2]))
        return simulate(), {"provider": "simulated", "model": "simulator", "cost_usd": 0.0,
                            "notes": [f"real call unusable ({why}); simulator answered"]}
    return simulate(), {"provider": "simulated", "model": "simulator", "cost_usd": 0.0, "notes": []}
