"""Lab 1 · Choose the model: model selection (16), reasoning models (19), multimodal inputs (20),
open vs closed (21) and free LLM APIs (22).

    from llmlab import choose
    choose.shortlist(needs_images=True, min_context=200_000, max_price_out=15)
    choose.cheapest_that_passes(reports, pass_mark=0.9)
    choose.statement_image("results/statement.png")     # Asha's bank statement, for multimodal tests
"""
from __future__ import annotations

from pathlib import Path

from . import models

# Concept 22: ways to try models without paying per token. Terms change: check each before relying on it.
FREE_OPTIONS = [
    ("Offline demo (this repo)", "Free, no key, no network", "Not a model: shows the direction of effects only"),
    ("Small open model on Colab's free GPU", "Free while Colab gives you a GPU",
     "Small models are much weaker; sessions time out"),
    ("Open model on your own laptop", "Free after the hardware", "Slow without a GPU; you run and update it"),
    ("Providers' free tiers or trial credits", "Free up to a limit",
     "Low rate limits; terms change; some free tiers may use your prompts to improve models: read the terms "
     "before sending customer data"),
    ("Batch APIs", "Not free: about half price for non-urgent work", "Answers can take hours"),
]


def shortlist(needs_images: bool = False, min_context: int = 0, max_price_out: float | None = None,
              open_weights: bool | None = None, keys_only=None) -> list[str]:
    """Model keys that meet hard requirements, cheapest output price first. Quality is a separate test."""
    out = []
    for k, m in models.MODELS.items():
        if m.provider == "offline":
            continue
        if needs_images and not m.images:
            continue
        if m.context_window < min_context:
            continue
        if max_price_out is not None and m.price_out > max_price_out:
            continue
        if open_weights is not None and (m.provider == "local") != open_weights:
            continue
        if keys_only is not None and k not in keys_only:
            continue
        out.append(k)
    return sorted(out, key=lambda k: (models.get(k).price_out, models.get(k).price_in))


def cheapest_that_passes(reports: list[dict], pass_mark: float) -> str | None:
    """Concept 16: of the models whose test-set accuracy reaches the pass mark, the cheapest per answer."""
    passing = [r for r in reports if r["accuracy"] >= pass_mark]
    if not passing:
        return None
    return min(passing, key=lambda r: (r["cost_per_answer"], r["avg_latency_s"]))["model"]


def breakeven_requests_per_day(api_cost_per_request: float, gpu_cost_per_hour: float,
                               hours_per_day: float = 24) -> float:
    """Concept 21: requests a day above which renting a GPU for an open model costs less than an API.

    Ignores the people who run it, and assumes the open model is good enough: both are big assumptions.
    """
    if api_cost_per_request <= 0:
        return float("inf")
    return gpu_cost_per_hour * hours_per_day / api_cost_per_request


def statement_image(path: str | Path = "results/statement.png") -> str:
    """Draw Asha's bank statement (the decks' example): two ₹1,200 PowerCo payments on 2 Dec."""
    from PIL import Image, ImageDraw, ImageFont
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (640, 300), "white")
    d = ImageDraw.Draw(img)

    def font(size, bold=False):
        for name in (("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
                     "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
        return ImageFont.load_default()

    d.rectangle([0, 0, 640, 54], fill="#1e3a8a")
    d.text((20, 14), "ExampleBank · Account statement · Asha", fill="white", font=font(20, True))
    rows = [("Date", "Description", "Amount"), ("02 Dec", "PowerCo", "₹1,200"), ("02 Dec", "PowerCo", "₹1,200"),
            ("03 Dec", "Grocer", "₹450"), ("05 Dec", "Salary", "+₹52,000")]
    y = 74
    for i, (a, b, c) in enumerate(rows):
        f = font(18, i == 0)
        if i in (1, 2):
            d.rectangle([12, y - 4, 628, y + 26], fill="#fef3c7")
        d.text((24, y), a, fill="black", font=f)
        d.text((180, y), b, fill="black", font=f)
        d.text((480, y), c, fill="black", font=f)
        y += 42
    img.save(path)
    return str(path)
