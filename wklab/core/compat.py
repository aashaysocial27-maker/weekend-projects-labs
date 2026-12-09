"""Fail loudly, with a fix, when the `llmlab` on the path is too old for wklab.

wklab ships its own `llmlab`, but a host repo (fde-projects-labs, helpdesk-labs, ...) usually has a copied `llmlab/`
folder at its root, and that one wins on `sys.path`. These are the parts of it wklab uses.
"""
from __future__ import annotations

NEEDED = {
    "llmlab.providers": ("Request", "Result", "run", "budget", "spend_summary"),
    "llmlab.keys": ("get", "has", "PROVIDERS"),
}


def missing() -> list[str]:
    import importlib
    gaps = []
    for mod, names in NEEDED.items():
        try:
            m = importlib.import_module(mod)
        except Exception as e:  # noqa: BLE001 - any import failure is a gap to report
            gaps.append(f"{mod} (import failed: {type(e).__name__}: {e})")
            continue
        gaps += [f"{mod}.{n}" for n in names if not hasattr(m, n)]
    return gaps


def check_llmlab() -> None:
    gaps = missing()
    if gaps:
        raise ImportError(
            "wklab needs a newer llmlab. Missing: " + ", ".join(gaps) + ". Copy llmlab/ from weekend-projects-labs "
            "into this repo, or remove the local llmlab/ folder so the installed one is used.")
