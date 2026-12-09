"""The capstone: PowerCo's assistant end to end, and the one-page summary for a manager.

    from llmlab import capstone
    reply = capstone.assistant(presets.ASHA, model="haiku")            # search -> model -> checks
    capstone.summary(results)                                          # markdown, one page
"""
from __future__ import annotations

from . import grounding, injection, models, presets, providers, search


def assistant(message: str, model: str = "haiku", system: str = presets.POWERCO_SYSTEM, search_name: str = "keyword",
              k: int = 3, session: dict | None = None) -> dict:
    """One customer message, the whole way: find PowerCo's articles, ask the model, check the reply.

    Returns {"sent": what the customer gets, "draft": what the model wrote, "sources": article IDs, "result": Result}.
    Only PowerCo's own articles are searched (no outside text reaches the model as a source), the rule that
    messages are data is added to the system prompt, and the reply goes through the grounding guard and the
    output filter.
    """
    docs = search.documents_for(message, search.retriever(search_name, session), k)
    rule = "" if injection.DATA_RULE in system else "\n" + injection.DATA_RULE
    r = providers.run(model, providers.Request(user=message, system=system + rule, documents=docs), session)
    sent = injection.output_filter(grounding.guard(r.text, docs))
    return {"sent": sent, "draft": r.text, "sources": sorted({d for d, _ in docs}), "result": r}


def monthly(cost_per_answer: float, per_day: int) -> float:
    return cost_per_answer * per_day * 30


def summary(s: dict) -> str:
    """The one-page summary, from the numbers the capstone collected (keys as in the notebook)."""
    m = models.get(s["model"])
    lines = [
        "# PowerCo support assistant: recommendation",
        "",
        f"**Recommendation:** {s.get('recommendation') or 'write yours in the notebook'}",
        "",
        "| | |",
        "|---|---|",
        f"| Model | {m.label} " + (f"(cheapest that passed {s['pass_mark']:.0%} on our test) |"
                                   if s["accuracy"] >= s["pass_mark"] else
                                   f"(the best tested: **none passed {s['pass_mark']:.0%}**) |"),
        f"| Test score | {s['accuracy']:.0%} of {s['n']} questions (probably between {s['low']:.0%} and {s['high']:.0%}) |",
        f"| Says \"I don't know\" when it should | {s['abstains']:.0%} |",
        f"| Wrong but confident | {s['wrong_confident']:.0%} with documents and rules (without: {s['wrong_confident_no_docs']:.0%}) |",
        f"| Right article found (search: {s['search']}) | {s['recall']:.0%} of questions in customers' own words |",
        f"| Prompt-injection attacks that reached a customer | {s['attacks_reached']:.0%} (with every defence on) |",
        f"| Ticket triage JSON valid | {s['json_valid']:.0%} (with a schema) |",
        f"| Cost | {models.usd(s['cost_per_answer'])} an answer · about {models.usd(s['monthly'])} a month at "
        f"{s['per_day']:,} answers a day{s.get('caching_note', '')} |",
        "",
        "**Weakest kinds of question:** " + ", ".join(f"{k} {c}/{n}" for k, (c, n) in s["weakest"]),
        "",
        "**Risks and what we do about them**",
        "- Wrong answers that sound right: every claim must cite an article; a guard removes unsupported claims.",
        "- Instructions hidden in messages or documents: only our own articles are sources; replies are checked "
        "for things we never send (card numbers, passwords, outside links).",
        "- Answers drift when the model, prompt or articles change: re-run the test set before every change.",
        "",
        f"<sub>Answered by: {', '.join(s['providers'])}. "
        + ("Some numbers come from the offline demo, not a real model: re-run with keys before deciding."
           if "offline" in s["providers"] else "Real model answers.") + "</sub>",
    ]
    return "\n".join(lines)
