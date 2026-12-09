"""Find API keys: Colab Secrets first, then the environment. No key is fine: the offline demo answers."""
from __future__ import annotations

from . import keys


def load_key() -> bool:
    """Load every provider's key (Claude, OpenAI, Gemini, Grok). Returns True if a Claude key was found."""
    return keys.load_all()["anthropic"]
