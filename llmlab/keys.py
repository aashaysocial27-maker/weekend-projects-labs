"""API keys for each provider: found in Colab Secrets or the environment, or asked for when you pick a model.

    from llmlab import keys
    keys.load_all()            # setup cell: read every key you saved in Colab's 🔑 Secrets
    keys.need("gemini-flash")  # before using a model: asks for its key (hidden input) if there isn't one

Keys you type are kept only in this runtime's memory, never written to a file or a notebook. In the
playground, a key typed in the 🔑 panel is kept for *your browser tab only*: other people who open your
share link don't use it. (Keys from Colab Secrets are used for every visitor, so share the link with care.)
"""
from __future__ import annotations

import os
import sys

# provider: (environment variable / Colab secret name, other accepted names, display name, where to get a key)
PROVIDERS = {
    "anthropic": ("ANTHROPIC_API_KEY", [], "Claude (Anthropic)", "console.anthropic.com → API keys"),
    "openai": ("OPENAI_API_KEY", [], "OpenAI", "platform.openai.com → API keys"),
    "gemini": ("GEMINI_API_KEY", ["GOOGLE_API_KEY"], "Google Gemini", "aistudio.google.com → Get API key"),
    "xai": ("XAI_API_KEY", [], "xAI Grok", "console.x.ai → API keys"),
}


def _names(provider):
    env, others, *_ = PROVIDERS[provider]
    return [env] + others


def get(provider: str, session: dict | None = None) -> str | None:
    """The key for a provider: one typed in this browser tab first, then the environment."""
    if provider not in PROVIDERS:
        return None
    if session and session.get(provider):
        return session[provider]
    for n in _names(provider):
        if os.environ.get(n):
            return os.environ[n]
    return None


def has(provider: str, session: dict | None = None) -> bool:
    return bool(get(provider, session))


def load_all(verbose: bool = True) -> dict:
    """Read every provider's key from Colab Secrets (if running in Colab) into the environment."""
    if "google.colab" in sys.modules:
        try:
            from google.colab import userdata
        except ImportError:
            userdata = None
        for p in PROVIDERS:
            if has(p) or userdata is None:
                continue
            for n in _names(p):
                try:
                    v = userdata.get(n)
                except Exception:      # secret missing, or notebook access not granted
                    v = None
                if v:
                    os.environ[_names(p)[0]] = v
                    break
    found = {p: has(p) for p in PROVIDERS}
    if verbose:
        print("API keys: " + " · ".join(f"{PROVIDERS[p][2]} {'✅' if ok else '—'}" for p, ok in found.items()))
        if not all(found.values()):
            print("No key? That model is answered by the free offline demo. You'll be asked for a key when you pick a "
                  "model that needs one, or add it in Colab's 🔑 Secrets (names: "
                  + ", ".join(PROVIDERS[p][0] for p, ok in found.items() if not ok) + ").")
    return found


def _interactive() -> bool:
    if os.environ.get("LLMLAB_NO_PROMPT") == "1":
        return False
    try:
        from IPython import get_ipython
        return get_ipython() is not None and sys.stdin is not None
    except ImportError:
        return False


def need(*model_keys: str) -> dict:
    """Before using these models: ask for any missing key (hidden input). Returns {provider: has_key}.

    Press Enter without typing to skip: that model is then answered by the offline demo.
    """
    from . import models
    out = {}
    for mk in model_keys:
        p = models.get(mk).provider_key
        if p is None or p in out:
            continue
        if not has(p) and _interactive():
            env, _, label, where = PROVIDERS[p]
            print(f"{models.get(mk).label} needs {'an' if label[0] in 'AEIOU' else 'a'} {label} API key ({where}).")
            try:
                from getpass import getpass
                v = getpass(f"Paste your {label} key, or press Enter to use the offline demo: ").strip()
            except Exception:          # no way to ask here (e.g. an automated run): skip
                v = ""
            if v:
                os.environ[env] = v
        out[p] = has(p)
        print(f"{PROVIDERS[p][2]}: {'key ready ✅' if out[p] else 'no key: the offline demo answers instead'}")
    return out
