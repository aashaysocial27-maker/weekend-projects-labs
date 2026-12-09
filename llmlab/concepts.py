"""The 26 LLM concepts, the 7 labs that cover them, and how to show which ones a page covers.

Numbers follow the LLM Concepts decks (Beginners, Intermediate, Advanced), so "concept 13" means the
same thing in a slide, a notebook and the playground.

    from llmlab import concepts
    concepts.banner(3)          # HTML chips for the top of a notebook or a playground tab
    concepts.coverage_table()   # markdown: every concept, its lab, and where to try it
"""
from __future__ import annotations

import html

# id: (name, lab, plain one-line meaning)
CONCEPTS: dict[int, tuple[str, int, str]] = {
    1: ("Tokenization", 3, "Models read and write tokens: word pieces, not words or letters."),
    2: ("Transformer", 4, "The architecture: layers that read all tokens at once and predict the next one."),
    3: ("Self-attention", 4, "Each token looks at every earlier token to decide what matters."),
    4: ("Context window", 3, "The most tokens a model can read and write in one request."),
    5: ("Temperature & top-p", 5, "How adventurous the choice of next token is."),
    6: ("Prompt engineering", 2, "Clear task, context and rules in the message get better answers."),
    7: ("System prompts", 2, "Standing instructions that apply to every message."),
    8: ("Few-shot examples", 2, "Show two or three worked examples and the model copies the pattern."),
    9: ("Structured outputs", 5, "Ask for JSON that matches a schema, so code can read the answer."),
    10: ("Prompt caching", 4, "Re-use the work on a repeated prompt start: cheaper and faster."),
    11: ("Cache-friendly order", 4, "Put what never changes first, what changes last, so the cache hits."),
    12: ("Token pricing", 3, "You pay per token in and per token out; output costs more."),
    13: ("Token estimation", 3, "Guess tokens before you send: about 4 characters per token in English."),
    14: ("Hallucinations", 6, "Fluent, confident and wrong: the model fills gaps with plausible text."),
    15: ("Grounding with IDs", 6, "Give sources with IDs and require a citation for every claim."),
    16: ("Model selection", 1, "Pick the smallest model that passes your tests, per job."),
    17: ("KV cache", 4, "Inside one answer, the model keeps earlier tokens' work instead of redoing it."),
    18: ("Chain of thought", 2, "Asking for steps before the answer helps on multi-step problems."),
    19: ("Reasoning models", 1, "Models that think before answering: better on hard problems, slower, costlier."),
    20: ("Multimodal inputs", 1, "Images (and documents) go in with the text."),
    21: ("Open vs closed models", 1, "Rent a model through an API, or run your own copy of open weights."),
    22: ("Free LLM APIs", 1, "Ways to experiment without paying per token, and their limits."),
    23: ("LoRA", 7, "Fine-tune by training small add-on matrices instead of the whole model."),
    24: ("QLoRA", 7, "LoRA on a quantized model: fine-tuning that fits one small GPU."),
    25: ("Quantization", 7, "Store weights in fewer bits: smaller and faster, slightly less exact."),
    26: ("Distillation", 7, "Train a small model to copy a big one on your task."),
}

# lab: (title, question it answers, concept ids in teaching order, notebook file)
LABS: dict[int, tuple[str, str, list[int], str]] = {
    1: ("Choose the model", "Which model should answer, and can it read her screenshot?",
        [16, 19, 20, 21, 22], "01_choose_the_model"),
    2: ("Build the prompt", "What exactly do we tell the model?", [7, 6, 8, 18], "02_build_the_prompt"),
    3: ("Count & price it", "How big is the request, and what does it cost?", [1, 13, 4, 12], "03_count_and_price"),
    4: ("The model reads it", "What happens inside, and what can be re-used?", [2, 3, 17, 10, 11],
        "04_model_reads_it"),
    5: ("The model writes", "How is each token chosen, and in what shape is the answer?", [5, 9],
        "05_model_writes"),
    6: ("Check the answer", "Is it true, and can we prove it?", [14, 15], "06_check_the_answer"),
    7: ("Improve & customise", "How do we make it cheaper, faster and more on-brand?", [25, 23, 24, 26],
        "07_improve_and_customise"),
}

# The five chains from the decks: concepts that only make sense together.
CHAINS = {
    "Cost": [1, 13, 12, 10, 11],
    "Memory": [2, 3, 17, 4, 10],
    "Control": [7, 6, 8, 18, 9, 5],
    "Truth": [5, 14, 15, 19],
    "Customise": [21, 23, 25, 24, 26],
}

LAB_COLOURS = {1: "#2563eb", 2: "#7c3aed", 3: "#0891b2", 4: "#059669", 5: "#d97706", 6: "#dc2626",
               7: "#db2777"}

# Labs whose notebook and playground tab exist in this version of the repo.
BUILT_LABS = {1, 2, 3, 4, 5, 6, 7}


def name(cid: int) -> str:
    return f"{cid} · {CONCEPTS[cid][0]}"


def lab_of(cid: int) -> int:
    return CONCEPTS[cid][1]


def chip(cid: int, active: bool = True) -> str:
    """One concept as a coloured chip. Inactive chips are grey (covered elsewhere)."""
    nm, lab, meaning = CONCEPTS[cid]
    colour = LAB_COLOURS[lab] if active else "#9ca3af"
    return (f'<span title="{html.escape(meaning)} (Lab {lab})" style="display:inline-block;margin:2px 4px 2px 0;'
            f'padding:2px 9px;border-radius:999px;border:1.5px solid {colour};color:{colour};'
            f'font:600 12.5px/1.6 system-ui,sans-serif;background:{colour}14">'
            f'{cid} · {html.escape(nm)}</span>')


def chips(ids, active: bool = True) -> str:
    return "".join(chip(i, active) for i in ids)


def banner(lab: int, ids=None, where: str = "this lab") -> str:
    """The 'concepts covered' box at the top of a notebook or a playground tab."""
    title, question, lab_ids, _ = LABS[lab]
    ids = lab_ids if ids is None else ids
    colour = LAB_COLOURS[lab]
    rows = "".join(
        f'<tr style="border:none"><td style="border:none;padding:2px 10px 2px 0;white-space:nowrap">{chip(i)}</td>'
        f'<td style="border:none;padding:2px 0;color:#374151">{html.escape(CONCEPTS[i][2])}</td></tr>' for i in ids)
    chain_bits = [f"<b>{c}</b> chain" for c, members in CHAINS.items() if set(ids) & set(members)]
    return (f'<div style="border-left:5px solid {colour};background:{colour}0d;padding:10px 14px;'
            f'border-radius:6px;font:14px/1.45 system-ui,sans-serif;margin:4px 0">'
            f'<div style="font-weight:700;color:{colour};margin-bottom:4px">Step {lab} · {html.escape(title)}: '
            f'concepts covered in {html.escape(where)}</div>'
            f'<div style="color:#4b5563;margin-bottom:6px"><i>{html.escape(question)}</i></div>'
            f'<table style="border-collapse:collapse;border:none;margin:0">{rows}</table>'
            f'<div style="color:#6b7280;font-size:12.5px;margin-top:6px">Part of the '
            f'{", ".join(chain_bits)}. Hover a chip for its meaning.</div></div>')


def map_html(highlight=(), playground_labs=None) -> str:
    """All 26 concepts by lab. Coloured: you can try it in the playground (or highlighted); grey: not yet."""
    playground_labs = BUILT_LABS if playground_labs is None else playground_labs
    cols = []
    for lab, (title, _, ids, _) in LABS.items():
        live = lab in playground_labs
        colour = LAB_COLOURS[lab] if live else "#9ca3af"
        body = "".join(chip(i, active=live and (not highlight or i in highlight)) for i in ids)
        nb = "notebook ready" if lab in BUILT_LABS else "notebook coming"
        cols.append(f'<div style="min-width:150px;flex:1"><div style="font:700 12.5px system-ui;color:{colour}">'
                    f'{lab} · {html.escape(title)}</div>{body}'
                    f'<div style="font-size:11px;color:#6b7280">{nb}</div></div>')
    return f'<div style="display:flex;gap:10px;flex-wrap:wrap">{"".join(cols)}</div>'


def coverage_table() -> str:
    lines = ["| # | Concept | Lab | Meaning |", "|---|---|---|---|"]
    for cid, (nm, lab, meaning) in sorted(CONCEPTS.items()):
        lines.append(f"| {cid} | {nm} | {lab} · {LABS[lab][0]} | {meaning} |")
    return "\n".join(lines)


def check() -> None:
    """Every concept is taught in exactly one lab, and the lab lists agree with CONCEPTS."""
    listed = [i for _, _, ids, _ in LABS.values() for i in ids]
    assert sorted(listed) == list(range(1, 27)), "each concept must appear in exactly one lab"
    for lab, (_, _, ids, _) in LABS.items():
        for i in ids:
            assert CONCEPTS[i][1] == lab, f"concept {i} says lab {CONCEPTS[i][1]}, LABS says {lab}"
