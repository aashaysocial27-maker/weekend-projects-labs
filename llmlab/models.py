"""The models the labs compare, and everything that depends on which one you pick.

Change the model and these change with it: price per token, context window, longest answer, whether it reads
images, whether it reasons before answering, which knobs it accepts, where it runs and how fast it is.

Prices are per million tokens, from Anthropic's model documentation in December 2026, for prompts of
100K tokens or fewer. Prices change: check https://claude.com/pricing before quoting them.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ModelCard:
    key: str                      # short name used across the labs
    label: str                    # what the UI shows
    provider: str                 # "claude" | "openai" | "gemini" | "xai" | "local" | "offline"
    model_id: str
    weights: str                  # "closed (API only)" or "open (download and run)"
    price_in: float               # USD per million input tokens
    price_out: float              # USD per million output tokens
    context_window: int           # tokens in + out, one request
    max_output: int               # longest answer, in tokens
    images: bool
    reasoning: str                # how it thinks before answering
    knobs: str                    # which generation settings it accepts
    runs_on: str
    speed: str                    # rough, for the UI; measured latency is shown next to it
    long_prompt_price: tuple | None = None   # (threshold tokens, price_in, price_out) above it
    cache_read: float | None = None          # USD per million cached input tokens
    notes: list = field(default_factory=list)
    verified: bool = True                    # False: model ID, price and limits not checked against the provider
    tier: int = 2                            # 1 small/fast, 2 mid, 3 largest (used by the offline demo)

    @property
    def provider_key(self) -> str | None:
        """Which API key this model needs (see keys.PROVIDERS), or None."""
        return {"claude": "anthropic", "openai": "openai", "gemini": "gemini", "xai": "xai"}.get(self.provider)

    @property
    def company(self) -> str:
        return {"claude": "Anthropic", "openai": "OpenAI", "gemini": "Google", "xai": "xAI",
                "local": "open model", "offline": "offline"}[self.provider]

    def price(self, input_tokens: int, output_tokens: int, cached_tokens: int = 0, written_tokens: int = 0) -> float:
        """USD for one request. input_tokens are uncached; cached_tokens are read from the prompt cache;
        written_tokens are written to it (Claude charges 1.25x input for a 5-minute cache write)."""
        p_in, p_out = self.price_in, self.price_out
        if self.long_prompt_price and input_tokens + cached_tokens + written_tokens > self.long_prompt_price[0]:
            _, p_in, p_out = self.long_prompt_price
        cache_rate = self.cache_read if self.cache_read is not None else p_in * 0.1   # the decks' 0.1x
        write_rate = p_in * (1.25 if self.provider == "claude" else 1.0)
        return (input_tokens * p_in + cached_tokens * cache_rate + written_tokens * write_rate
                + output_tokens * p_out) / 1_000_000

    @property
    def cache_min_tokens(self) -> int:
        """Shortest prompt start that can be cached (Claude 5.5: 512; OpenAI: 1,024; others: assumed 1,024)."""
        return 512 if self.provider == "claude" else 1024


MODELS: dict[str, ModelCard] = {
    "haiku": ModelCard(
        "haiku", "Claude Haiku 5.5 (fast, cheapest Claude)", "claude", "claude-haiku-5-5",
        "closed (API only)", 0.10, 0.50, 1_000_000, 128_000, True,
        "Adaptive thinking, on by default; effort low to max", "effort (no temperature or top-p)",
        "Anthropic's servers, through the API", "fastest Claude",
        long_prompt_price=(100_000, 0.50, 2.50), tier=1,
        notes=["Its tokenizer counts the same text as about 30% more tokens than Claude Haiku 4.5."]),
    "sonnet": ModelCard(
        "sonnet", "Claude Sonnet 5.5 (balanced)", "claude", "claude-sonnet-5-5",
        "closed (API only)", 2.00, 10.00, 1_000_000, 128_000, True,
        "Adaptive thinking, on by default; effort low to max", "effort (no temperature or top-p)",
        "Anthropic's servers, through the API", "medium", cache_read=0.10),
    "opus": ModelCard(
        "opus", "Claude Opus 5.5 (most capable)", "claude", "claude-opus-5-5",
        "closed (API only)", 4.00, 20.00, 1_000_000, 128_000, True,
        "Always thinks first; effort controls how much (default medium)", "effort (no temperature or top-p)",
        "Anthropic's servers, through the API", "slower: thinks before answering", cache_read=0.20, tier=3),
    # ---- Other providers. Their model names and prices change often and could not be checked from the build
    # machine: IDs, prices and limits below are a starting point (aggregator sites, December 2026), marked
    # "unverified". With a key, the playground's 🔑 panel lists the models your key can use; pick from there, and
    # check prices on each provider's pricing page.
    "gpt-small": ModelCard(
        "gpt-small", "OpenAI small (GPT-6 Luna)", "openai", "gpt-6-luna",
        "closed (API only)", 0.10, 0.50, 400_000, 128_000, True,
        "Reasoning models think first; reasoning_effort controls how much",
        "reasoning effort; temperature only on some models", "OpenAI's servers, through the API", "fast",
        verified=False, tier=1),
    "gpt-large": ModelCard(
        "gpt-large", "OpenAI large (GPT-6.2 Sol)", "openai", "gpt-6.2-sol",
        "closed (API only)", 2.00, 10.00, 400_000, 128_000, True,
        "Reasoning model: thinks first; reasoning_effort controls how much",
        "reasoning effort; temperature only on some models", "OpenAI's servers, through the API", "medium",
        verified=False, tier=2),
    "gemini-flash": ModelCard(
        "gemini-flash", "Gemini Flash-Lite (3.1)", "gemini", "gemini-3.1-flash-lite",
        "closed (API only)", 0.25, 1.50, 1_000_000, 64_000, True,
        "Thinking with a thinking level", "temperature, top-p, thinking level", "Google's servers, through the API",
        "fast", verified=False, tier=1),
    "gemini-pro": ModelCard(
        "gemini-pro", "Gemini Pro (3.1)", "gemini", "gemini-3.1-pro-preview",
        "closed (API only)", 2.00, 12.00, 1_000_000, 64_000, True,
        "Always thinks first; thinking level controls how much", "temperature, top-p, thinking level",
        "Google's servers, through the API", "slower: thinks before answering",
        long_prompt_price=(200_000, 4.00, 18.00), verified=False, tier=3),
    "grok-fast": ModelCard(
        "grok-fast", "Grok 4.3 (xAI, cheaper)", "xai", "grok-4.3",
        "closed (API only)", 1.25, 2.50, 1_000_000, 64_000, True,
        "Reasoning on some models", "temperature, top-p; reasoning effort on some models",
        "xAI's servers, through the API", "fast", verified=False, tier=1),
    "grok": ModelCard(
        "grok", "Grok 4.7 (xAI flagship)", "xai", "grok-4.7",
        "closed (API only)", 2.00, 6.00, 500_000, 64_000, True,
        "Thinks first", "temperature, top-p; reasoning effort on some models",
        "xAI's servers, through the API", "medium", long_prompt_price=(200_000, 4.00, 12.00), verified=False, tier=3),
    "open": ModelCard(
        "open", "Qwen2.5 0.5B Instruct (small open model)", "local", "Qwen/Qwen2.5-0.5B-Instruct",
        "open (download and run, Apache 2.0)", 0.0, 0.0, 32_768, 8_192, False,
        "None: answers straight away", "temperature, top-p, max tokens",
        "your own GPU (Colab's free T4 works)", "fast on a GPU, slow on a CPU", tier=0,
        notes=["No per-token price, but you pay for the GPU and you run it yourself.",
               "Half a billion parameters: fine for demos, much weaker than any Claude model."]),
    "offline": ModelCard(
        "offline", "Offline demo (simulated, free)", "offline", "offline-demo",
        "not a model", 0.0, 0.0, 32_768, 4_096, True,
        "Simulated", "everything (it only pretends)", "this notebook, no network",
        "instant",
        notes=["Not a language model: fixed rules that react to your prompt so every cell runs with no key. "
               "Its answers show the direction of an effect, never real quality."]),
}

CLAUDE = ["haiku", "sonnet", "opus"]
API_MODELS = [k for k, m in MODELS.items() if m.provider in ("claude", "openai", "gemini", "xai")]


def set_model_id(key: str, model_id: str) -> None:
    """Point a slot at another model ID, e.g. one listed for your key: models.set_model_id("gpt-small", "...")."""
    if model_id:
        MODELS[key].model_id = model_id.strip()


def get(key: str) -> ModelCard:
    if key in MODELS:
        return MODELS[key]
    for m in MODELS.values():                       # also accept a label or a model id
        if key in (m.label, m.model_id):
            return m
    raise KeyError(f"unknown model {key!r}; choose one of {list(MODELS)}")


def choices() -> list[tuple[str, str]]:
    """(label, key) pairs for a dropdown."""
    return [(m.label, m.key) for m in MODELS.values()]


def facts(key: str, input_tokens: int = 0, output_tokens: int = 0, per_day: int = 1000) -> dict:
    """Everything that changes when you switch model, as plain words for a table."""
    m = get(key)
    cost = m.price(input_tokens, output_tokens)
    return {
        "Model": m.label,
        "Weights": m.weights,
        "Runs on": m.runs_on,
        "Company": m.company,
        "Price per million tokens (in / out)": ("no per-token price" if m.provider_key is None
                                                else f"${m.price_in:g} / ${m.price_out:g}"
                                                + ("" if m.verified else " (unverified: check the pricing page)")),
        "This answer costs": _usd(cost),
        f"{per_day:,} answers a day cost (30 days)": _usd(cost * per_day * 30),
        "Context window": f"{m.context_window:,} tokens" + ("" if m.verified else " (unverified)"),
        "Longest answer": f"{m.max_output:,} tokens",
        "Reads images": "yes" if m.images else "no",
        "Thinks before answering": m.reasoning,
        "Settings it accepts": m.knobs,
        "Speed": m.speed,
    }


def _usd(x: float) -> str:
    if x == 0:
        return "$0"
    if x < 0.01:
        return f"${x:.5f}"
    return f"${x:,.2f}"


usd = _usd
