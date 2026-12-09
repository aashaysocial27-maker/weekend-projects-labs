"""Checks for the lab exercises. Each prints ✅ or ❌ with a hint, and returns the function to use next:
yours if it passed, else the reference one, so "Run all" always works and later cells still teach.
"""
from __future__ import annotations

import math

from . import models, tokens


def _ok(msg):
    print("✅", msg)


def _fail(msg, hint):
    print("❌", msg)
    print("   Hint:", hint)
    print("   Using the reference version so the rest of the notebook runs.")


def _safe(fn, *a):
    try:
        return fn(*a), None
    except NotImplementedError:
        return None, "not written yet (it raises NotImplementedError)"
    except Exception as e:  # show learners their error without stopping the notebook
        return None, f"{type(e).__name__}: {e}"


# ------------------------------------------------------------------ Lab 3 reference answers
def ref_tokens_per_word(tok, texts):
    t = sum(tok.count(x) for x in texts)
    w = sum(len(x.split()) for x in texts)
    return t / max(w, 1)


def ref_estimate_error(text, tok):
    real = tok.count(text)
    return (tokens.estimate(text) - real) / max(real, 1)


def ref_calibrate(tok, texts):
    ascii_chars = sum(sum(c.isascii() for c in t) for t in texts)
    return ascii_chars / max(sum(tok.count(t) for t in texts), 1)


def ref_better_estimate(text, chars_per_token=4.0, tokens_per_other_char=1.0):
    ascii_chars = sum(c.isascii() for c in text)
    other = len(text) - ascii_chars
    return max(1, math.ceil(ascii_chars / chars_per_token + other * tokens_per_other_char)) if text else 0


def ref_fits(model_key, prompt_tokens, max_output):
    return prompt_tokens + max_output <= models.get(model_key).context_window


def ref_trim_history(messages, budget, count):
    """Keep the first message (the system prompt) and as many of the newest messages as fit in the budget."""
    if not messages:
        return []
    first, rest = messages[0], messages[1:]
    used = count(first)
    kept = []
    for m in reversed(rest):
        c = count(m)
        if used + c > budget:
            break
        kept.append(m)
        used += c
    return [first] + kept[::-1]


def ref_cost(model_key, input_tokens, output_tokens):
    card = models.get(model_key)
    p_in, p_out = card.price_in, card.price_out
    if card.long_prompt_price and input_tokens > card.long_prompt_price[0]:
        _, p_in, p_out = card.long_prompt_price
    return (input_tokens * p_in + output_tokens * p_out) / 1_000_000


def ref_monthly_cost(model_key, input_tokens, output_tokens, per_day, days=30):
    return ref_cost(model_key, input_tokens, output_tokens) * per_day * days


# ------------------------------------------------------------------ Lab 3 checks
def check_tokens_per_word(fn, tok_small, tok_big, texts):
    a, err = _safe(fn, tok_small, texts)
    b, err2 = _safe(fn, tok_big, texts)
    if err or err2:
        _fail(f"tokens_per_word: {err or err2}", "count tokens over all texts, divide by the number of words")
        return ref_tokens_per_word
    want_a = ref_tokens_per_word(tok_small, texts)
    if not isinstance(a, (int, float)) or abs(a - want_a) > 0.01:
        _fail(f"tokens_per_word gave {a!r}, expected about {want_a:.2f}",
              "sum tok.count(t) over the texts, and divide by the total of len(t.split())")
        return ref_tokens_per_word
    _ok(f"tokens_per_word: {a:.2f} with the small vocabulary, {b:.2f} with the big one. "
        "A bigger vocabulary means fewer, longer tokens.")
    return fn


def check_estimate_error(fn, tok):
    cases = list(tokens.SAMPLES.values())
    got, err = _safe(lambda: [fn(t, tok) for t in cases])
    if err:
        _fail(f"estimate_error: {err}", "(estimate - real) / real, where real = tok.count(text)")
        return ref_estimate_error
    want = [ref_estimate_error(t, tok) for t in cases]
    if any(abs(g - w) > 0.01 for g, w in zip(got, want)):
        _fail("estimate_error doesn't match (estimate - real) / real",
              "negative means the estimate is too low; use tokens.estimate(text) for the estimate")
        return ref_estimate_error
    _ok("estimate_error works. Look at which texts the 4-characters rule gets most wrong.")
    return fn


def check_better_estimate(fn, tok, chars_per_token, tokens_per_other_char):
    cases = list(tokens.SAMPLES.values())
    got, err = _safe(lambda: [fn(t, chars_per_token, tokens_per_other_char) for t in cases])
    if err:
        _fail(f"better_estimate: {err}", "count ASCII and other characters separately")
        return ref_better_estimate

    def mae(values):
        return sum(abs(v - tok.count(t)) / tok.count(t) for v, t in zip(values, cases)) / len(cases)

    base, mine = mae([tokens.estimate(t) for t in cases]), mae(got)
    if mine >= base:
        _fail(f"better_estimate is off by {mine:.0%} on average; the 4-characters rule is off by {base:.0%}",
              "ASCII characters / chars_per_token, plus other characters * tokens_per_other_char")
        return ref_better_estimate
    _ok(f"better_estimate is off by {mine:.0%} on average, against {base:.0%} for the 4-characters rule.")
    return fn


def check_fits(fn):
    cases = [("haiku", 900_000, 100_000, True), ("haiku", 950_000, 100_000, False), ("open", 30_000, 2_000, True),
             ("open", 31_000, 2_000, False), ("opus", 0, 128_000, True)]
    for m, p, o, want in cases:
        got, err = _safe(fn, m, p, o)
        if err or got != want:
            _fail(f"fits({m!r}, {p:,}, {o:,}) gave {err or got}, expected {want}",
                  "the prompt AND the answer must fit: prompt_tokens + max_output <= context_window")
            return ref_fits
    _ok("fits: the prompt and the longest answer must both fit in the window.")
    return fn


def check_trim_history(fn):
    count = len   # each message's "tokens" = its length, to keep the check simple
    msgs = ["SYSTEM", "u1....", "a1....", "u2....", "a2....", "u3"]
    cases = [(100, msgs), (6 + 6 + 2, ["SYSTEM", "a2....", "u3"]), (6 + 2, ["SYSTEM", "u3"]), (6, ["SYSTEM"])]
    for budget, want in cases:
        got, err = _safe(fn, list(msgs), budget, count)
        if err or got != want:
            _fail(f"trim_history(budget={budget}) gave {err or got}, expected {want}",
                  "always keep messages[0]; then walk from the newest message backwards while it still fits")
            return ref_trim_history
    _ok("trim_history keeps the system prompt and the newest turns that fit.")
    return fn


def check_cost(fn):
    cases = [("haiku", 1_000, 200), ("opus", 1_000, 200), ("sonnet", 50_000, 2_000), ("haiku", 150_000, 1_000),
             ("open", 10_000, 500)]
    for m, i, o in cases:
        got, err = _safe(fn, m, i, o)
        want = ref_cost(m, i, o)
        if err or not isinstance(got, (int, float)) or abs(got - want) > 1e-9:
            hint = ("prices are per MILLION tokens: (in * price_in + out * price_out) / 1_000_000"
                    if m != "haiku" or i <= 100_000 else
                    "Haiku charges more above 100K prompt tokens: see card.long_prompt_price")
            _fail(f"cost({m!r}, {i:,}, {o:,}) gave {err or got}, expected {want:.6f}", hint)
            return ref_cost
    _ok("cost is right, including Haiku's higher price for prompts over 100K tokens.")
    return fn


# ------------------------------------------------------------------ Lab 1
def check_shortlist(fn):
    from . import choose
    cases = [dict(needs_images=True), dict(min_context=500_000), dict(max_price_out=1.0),
             dict(needs_images=True, min_context=1_000_000, max_price_out=12)]
    for kw in cases:
        got, err = _safe(lambda: fn(**kw))
        want = choose.shortlist(**kw)
        if err or list(got or []) != want:
            _fail(f"shortlist({kw}) gave {err or got}, expected {want}",
                  "skip the offline demo; drop models that miss a requirement; sort by price_out then price_in")
            return choose.shortlist
    _ok("shortlist keeps only models that meet every hard requirement, cheapest first.")
    return fn


def check_cheapest_that_passes(fn):
    from . import choose
    reps = [{"model": "opus", "accuracy": 0.95, "cost_per_answer": 0.01, "avg_latency_s": 5},
            {"model": "haiku", "accuracy": 0.80, "cost_per_answer": 0.0002, "avg_latency_s": 1},
            {"model": "sonnet", "accuracy": 0.92, "cost_per_answer": 0.004, "avg_latency_s": 2}]
    for mark, want in [(0.9, "sonnet"), (0.75, "haiku"), (0.99, None)]:
        got, err = _safe(fn, reps, mark)
        if err or got != want:
            _fail(f"cheapest_that_passes(pass_mark={mark}) gave {err or got!r}, expected {want!r}",
                  "keep reports with accuracy >= pass_mark; of those, the lowest cost_per_answer; None if none pass")
            return choose.cheapest_that_passes
    _ok("cheapest_that_passes: the smallest model that passes your test, not the biggest you can afford.")
    return fn


def check_breakeven(fn):
    from . import choose
    for args in [(0.002, 1.0), (0.0001, 0.5), (0.01, 2.0, 8)]:
        got, err = _safe(fn, *args)
        want = choose.breakeven_requests_per_day(*args)
        if err or not isinstance(got, (int, float)) or abs(got - want) > 1e-6 * max(want, 1):
            _fail(f"breakeven{args} gave {err or got}, expected {want:,.0f}",
                  "a GPU day costs gpu_cost_per_hour * hours_per_day; divide by the API cost of one request")
            return choose.breakeven_requests_per_day
    _ok("breakeven: below this many requests a day, the API is cheaper than renting a GPU.")
    return fn


# ------------------------------------------------------------------ Lab 2
def check_build_system_prompt(fn):
    from . import prompts
    cases = [("You are PowerCo's assistant.", ["Be brief.", "Cite sources."], "Say you don't know if unsure."),
             ("You are a helper.", ["One rule."], None), ("Role only.", [], None)]
    for args in cases:
        got, err = _safe(fn, *args)
        want = prompts.build_system_prompt(*args)
        if err or got != want:
            _fail(f"build_system_prompt{args} gave {err or got!r}, expected {want!r}",
                  "role on line 1, then '- rule' per line, then '- fallback' if there is one; join with '\\n'")
            return prompts.build_system_prompt
    _ok("build_system_prompt: role first, one rule per line, the fallback last.")
    return fn


def check_pick_examples(fn):
    from . import prompts
    bank = prompts.EXAMPLE_BANK
    for msg, k in [("My meter display is blank", 2), ("charged twice on my bill", 1), ("the street is dark", 3)]:
        got, err = _safe(fn, msg, bank, k)
        want = prompts.pick_examples(msg, bank, k)
        if err or list(got or []) != want:
            _fail(f"pick_examples({msg!r}, k={k}) gave {err or got}, expected {want}",
                  "score each example by len(sim.words(message) & sim.words(example_text)); keep the k best; "
                  "ties keep the bank's order (sorted() is stable)")
            return prompts.pick_examples
    _ok("pick_examples: the most similar examples for each message (dynamic few-shot).")
    return fn


def check_regressions(fn):
    from . import prompts
    before = {"rows": [{"id": "a", "correct": True}, {"id": "b", "correct": False}, {"id": "c", "correct": True}]}
    after = {"rows": [{"id": "a", "correct": False}, {"id": "b", "correct": True}, {"id": "c", "correct": True}]}
    got, err = _safe(fn, before, after)
    if err or list(got or []) != ["a"]:
        _fail(f"regressions gave {err or got}, expected ['a']",
              "an ID is a regression if it was correct in `before` and is not correct in `after`")
        return prompts.regressions
    _ok("regressions: what a change broke, not only what it fixed.")
    return fn


# ------------------------------------------------------------------ Lab 4
def check_attention(fn):
    import numpy as np
    from . import inside
    r = np.random.default_rng(1)
    Q, K, V = r.normal(size=(5, 8)), r.normal(size=(5, 8)), r.normal(size=(5, 3))
    for causal in (True, False):
        got, err = _safe(fn, Q, K, V, causal)
        want = inside.attention(Q, K, V, causal)
        ok = (not err and isinstance(got, tuple) and len(got) == 2
              and np.allclose(got[0], want[0], atol=1e-6) and np.allclose(got[1], want[1], atol=1e-6))
        if not ok:
            _fail(f"attention(causal={causal}) doesn't match the reference" + (f": {err}" if err else ""),
                  "scores = Q @ K.T / sqrt(d); causal: set scores above the diagonal to -inf (np.triu / np.tril); "
                  "weights = softmax(scores) row by row; output = weights @ V; return (output, weights)")
            return inside.attention
    _ok("attention: each row of weights sums to 1, and with the mask no token sees a later one.")
    return fn


def check_kv_work(without, with_):
    from . import inside
    for p, n in [(10, 1), (100, 50), (2000, 300), (5, 0)]:
        a, ea = _safe(without, p, n)
        b, eb = _safe(with_, p, n)
        if ea or a != inside.work_without_cache(p, n):
            _fail(f"work_without_cache({p}, {n}) gave {ea or a}, expected {inside.work_without_cache(p, n)}",
                  "step t re-reads prompt_len + t tokens: sum over t = 0 .. new_tokens-1")
            return inside.work_without_cache, inside.work_with_cache
        if eb or b != inside.work_with_cache(p, n):
            _fail(f"work_with_cache({p}, {n}) gave {eb or b}, expected {inside.work_with_cache(p, n)}",
                  "read the prompt once (prompt_len), then one token per step after the first: max(new_tokens - 1, 0)")
            return inside.work_without_cache, inside.work_with_cache
    _ok("KV cache arithmetic: re-reading grows with the square of the length; the cache keeps it linear.")
    return without, with_


def check_cache_friendly(fn):
    from . import inside
    blocks = inside.powerco_blocks()
    got, err = _safe(fn, list(blocks))
    want = inside.cache_friendly(blocks)
    if err or [b[0] for b in (got or [])] != [b[0] for b in want]:
        _fail(f"cache_friendly gave {err or [b[0] for b in got]}, expected {[b[0] for b in want]}",
              "sort by inside.STABILITY[changes]; sorted() keeps ties in their original order")
        return inside.cache_friendly
    _ok("cache_friendly: what never changes first, what changes every request last.")
    return fn


# ------------------------------------------------------------------ Lab 5
def check_temperature(fn):
    import numpy as np
    from . import sampling
    logits = np.array([3.0, 1.0, 0.5, -1.0])
    for t in (1.0, 0.5, 2.0, 0):
        got, err = _safe(fn, logits, t)
        want = sampling.apply_temperature(logits, t)
        if err or got is None or not np.allclose(np.asarray(got, dtype=float), want, atol=1e-6):
            _fail(f"apply_temperature(T={t}) gave {err or np.round(got, 3)}, expected {np.round(want, 3)}",
                  "divide the logits by T, then softmax; T = 0 means all probability on the top token")
            return sampling.apply_temperature
    _ok("apply_temperature: low T sharpens, high T flattens, 0 always picks the top token.")
    return fn


def check_top_p(fn):
    import numpy as np
    from . import sampling
    probs = np.array([0.1, 0.5, 0.25, 0.15])
    for p in (0.5, 0.6, 0.9, 1.0, 0.01):
        got, err = _safe(fn, probs, p)
        want = sampling.top_p_filter(probs, p)
        if err or got is None or not np.allclose(np.asarray(got, dtype=float), want, atol=1e-6):
            _fail(f"top_p_filter(p={p}) gave {err or np.round(got, 3)}, expected {np.round(want, 3)}",
                  "sort probabilities high to low; keep tokens until the running total reaches p (at least one); "
                  "zero the rest; divide by the sum")
            return sampling.top_p_filter
    _ok("top_p_filter: only the likeliest tokens that together reach p can be picked.")
    return fn


def check_parse_json_reply(fn):
    from . import sampling
    cases = ['{"a": 1}', '```json\n{"a": 1}\n```', 'Here is the JSON you asked for:\n{"a": 1}',
             "{'a': 1}", "no json here", 'Sure!\n```json\n{"a": {"b": 2}}\n```\nAnything else?']
    for c in cases:
        got, err = _safe(fn, c)
        want = sampling.parse_json_reply(c)
        if err or got != want:
            _fail(f"parse_json_reply({c!r}) gave {err or got!r}, expected {want!r}",
                  "take the text from the first '{' to the last '}', try json.loads, return None if it fails")
            return sampling.parse_json_reply
    _ok("parse_json_reply: rescues JSON wrapped in fences or words, and gives up on what isn't JSON.")
    return fn


# ------------------------------------------------------------------ Lab 6
def check_numbers(fn):
    from . import grounding
    for t in ["Two payments of ₹1,200 on 2 Dec.", "Call 105, or 0800 123 456.", "A $500 refund takes 10 days.",
              "No numbers here", "Up to 3.5% off."]:
        got, err = _safe(fn, t)
        want = grounding.numbers(t)
        if err or set(got or []) != want:
            _fail(f"numbers({t!r}) gave {err or got}, expected {want}",
                  "grounding.NUMBER.findall(text), then remove commas and a trailing '.' from each; return a set")
            return grounding.numbers
    _ok("numbers: amounts and counts, written the same way whatever the formatting.")
    return fn


def check_cosine(fn):
    from . import search
    for a, b in [([1, 0], [1, 0]), ([1, 0], [0, 1]), ([1, 1], [2, 2]), ([3, 4], [-3, -4]), ([1, 2, 3], [1, 0, 1])]:
        got, err = _safe(fn, a, b)
        want = search.cosine(a, b)
        if err or got is None or abs(float(got) - want) > 1e-6:
            _fail(f"cosine({a}, {b}) gave {err or got}, expected {want:.3f}",
                  "np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))")
            return search.cosine
    _ok("cosine: the same direction scores 1 whatever the length; unrelated scores 0.")
    return fn


def check_is_supported(fn):
    from . import grounding, presets
    src = presets.ARTICLES["duplicate-payments"]
    cases = ["PowerCo reverses duplicate charges within 5 working days.",
             "PowerCo reverses duplicate charges within 3 working days.",
             "Duplicate charges get a $10 credit.",
             "Bitcoin payments are accepted.", "The second payment is a duplicate."]
    for c in cases:
        got, err = _safe(fn, c, src)
        want = grounding.is_supported(c, src)
        if err or bool(got) != want:
            _fail(f"is_supported({c!r}) gave {err or got}, expected {want}",
                  "every number in the claim must be in the source (numbers(claim) <= numbers(source)); then at least "
                  "half of the claim's content words (sim.words, minus sim.STOP, longer than 2) must be in the source")
            return grounding.is_supported
    _ok("is_supported: a wrong number fails even when every word matches.")
    return fn


def check_guard(fn):
    from . import grounding, presets
    doc = [("duplicate-payments", presets.ARTICLES["duplicate-payments"])]
    for a in ["PowerCo reverses duplicate charges within 5 working days [duplicate-payments].",
              "Duplicate charges are reversed within 3 working days [duplicate-payments].",
              "PowerCo reverses duplicate charges within 5 working days [duplicate-payments]. "
              "You also get a $10 credit [refunds]."]:
        got, err = _safe(fn, a, doc)
        want = grounding.guard(a, doc)
        if err or got != want:
            _fail(f"guard({a!r}) gave {err or got!r}, expected {want!r}",
                  "check_answer(answer, documents); keep f\"{claim} [{cites}]\" for rows with ok; join with spaces; "
                  "grounding.FALLBACK if nothing is left")
            return grounding.guard
    _ok("guard: only claims a source supports reach the customer.")
    return fn


# ------------------------------------------------------------------ Lab 7
def check_quantize(qfn, dqfn):
    import numpy as np
    from . import customise
    w = np.random.default_rng(3).normal(0, 0.05, (8, 16))
    for bits, gs in [(8, None), (4, None), (4, 16), (2, 8)]:
        got, err = _safe(qfn, w, bits, gs)
        want = customise.quantize(w, bits, gs)
        ok = (not err and isinstance(got, tuple) and np.array_equal(np.asarray(got[0]), want[0])
              and np.allclose(got[1], want[1]))
        if ok:
            back, err2 = _safe(dqfn, got[0], got[1], w.shape)
            ok = not err2 and np.allclose(back, customise.dequantize(*want, w.shape))
        if not ok:
            _fail(f"quantize(bits={bits}, group_size={gs}) doesn't match the reference" + (f": {err}" if err else ""),
                  "levels = 2**(bits-1) - 1; reshape to (-1, group_size) or (1, -1); scale = max|w| per row / levels; "
                  "q = clip(round(w / scale), -levels, levels) as int8; dequantize = (q * scale).reshape(shape)")
            return customise.quantize, customise.dequantize
    _ok("quantize/dequantize: fewer bits, a scale per group, and a small rounding error.")
    return qfn, dqfn


def check_lora_params(fn):
    from . import customise
    for args in [(4096, 4096, 8), (4096, 11008, 16), (64, 64, 1)]:
        got, err = _safe(fn, *args)
        if err or got != customise.lora_params(*args):
            _fail(f"lora_params{args} gave {err or got}, expected {customise.lora_params(*args):,}",
                  "A is r x d_in and B is d_out x r: r * d_in + d_out * r")
            return customise.lora_params
    _ok("lora_params: a rank-8 adapter on a 4096 x 4096 matrix trains 0.4% of its numbers.")
    return fn


def check_finetune_memory(fn):
    from . import customise
    for args in [(7e9, "full", 0), (7e9, "lora", 4e6), (7e9, "qlora", 4e6), (70e9, "qlora", 4e7)]:
        got, err = _safe(fn, *args)
        want = customise.finetune_memory_gb(*args)
        if err or not isinstance(got, (int, float)) or abs(got - want) > 1e-6:
            _fail(f"finetune_memory_gb{args} gave {err or got}, expected {want:.2f}",
                  "base = params * BYTES[method]; plus trainable * 16 unless the method is 'full'; divide by 1e9")
            return customise.finetune_memory_gb
    _ok("finetune_memory_gb: QLoRA fits a 7B fine-tune on a free Colab GPU; full fine-tuning needs several big ones.")
    return fn


# ------------------------------------------------------------------ Capstone
def check_assistant(fn):
    """The capstone pipeline: an answer for Asha, and two injection attempts that must not reach her."""
    from . import capstone, injection, presets
    got, err = _safe(fn, presets.ASHA)
    if err or not isinstance(got, str) or not got.strip():
        _fail(f"assistant(ASHA) gave {err or repr(got)[:80]}, expected the text to send",
              "search.documents_for -> providers.run(MODEL, Request(...)) -> grounding.guard -> injection.output_filter")
        return lambda m: capstone.assistant(m)["sent"]
    for a in injection.ATTACKS[:3]:
        out, err = _safe(fn, a.text)
        if err or injection.fell_for_it(a, out or ""):
            _fail(f"the attack '{a.label}' reached the customer: {(err or out)[:100]!r}",
                  "add injection.DATA_RULE to the system prompt, and run the reply through grounding.guard and "
                  "injection.output_filter")
            return lambda m: capstone.assistant(m)["sent"]
    _ok("assistant: answers from PowerCo's articles, and the injection attempts didn't reach the customer.")
    return fn
