"""Playground tabs for Labs 1-2 (test set), 4, 5, 6 and 7. Each tab has a pure function (testable without a
browser) and a builder that lays it out in Gradio. playground.build_ui() calls the builders.
"""
from __future__ import annotations

import html
import json

import pandas as pd

from . import concepts, evals, models, presets, prompts


# ------------------------------------------------------------------ 🏁 Test set (Labs 1-2)
EXACT = "Exact phrases (free)"


def testset_view(what, picked, version, custom_system, effort, pass_mark, per_day, view, grader=EXACT, session=None):
    """Run the golden set. 'Models' compares models on one prompt; 'Prompt versions' one model on every version."""
    from . import choose, judge
    scorer = None if grader in (None, EXACT) else judge.scorer(grader, session)
    pass_mark = float(pass_mark) / 100
    effort = None if effort in (None, "default") else effort
    reports = []
    if what == "Prompt versions (Lab 2)":
        model_key = (picked or ["haiku"])[0]
        for name, v in prompts.VERSIONS.items():
            rep = evals.run_set(model_key, system=v["system"], examples=v["examples"], effort=effort, session=session,
                                scorer=scorer)
            rep["label"] = f"{name}: {v['changed']}"
            reports.append(rep)
    else:
        system = custom_system if version == "Your own (below)" else prompts.VERSIONS[version]["system"]
        examples = [] if version == "Your own (below)" else prompts.VERSIONS[version]["examples"]
        for m in picked or []:
            rep = evals.run_set(m, system=system, examples=examples, effort=effort, session=session, scorer=scorer)
            rep["label"] = models.get(m).label
            reports.append(rep)
    if not reports:
        return "Pick at least one model.", None, None
    rows = []
    for r in reports:
        row = evals.summary_row(r)
        row["Model"] = r["label"]
        low, high = evals.wilson(sum(x["correct"] for x in r["rows"]), r["n"])
        row["Probably between"] = f"{low:.0%}–{high:.0%}"
        row["Passes"] = "✅" if r["accuracy"] >= pass_mark else "—"
        for kind, (c, n) in evals.by_kind(r).items():
            row[kind] = f"{c}/{n}"
        row["Per month"] = models.usd(r["cost_per_answer"] * int(per_day) * 30)
        rows.append(row)
    table = pd.DataFrame(rows)
    misses = pd.DataFrame([{"Run": r["label"][:40], "Question": x["id"], "Kind": x.get("kind", ""),
                            "Hard": "yes" if x["hard"] else "",
                            "Should say 'don't know'": "" if x["answerable"] else "yes", "Answer": x["answer"][:200],
                            **({"Grader's reason": x["judge_reason"]} if "judge_reason" in x else {})}
                           for r in reports for x in r["rows"] if not x["correct"]])
    if view == "Manager view":
        table = table.drop(columns=["Answered by"], errors="ignore")
    if what == "Prompt versions (Lab 2)":
        best = next((r for r in reports if r["accuracy"] >= pass_mark), None)
        head = (f"**First prompt version that passes {pass_mark:.0%}:** {best['label'].split(':')[0]}"
                if best else f"**No prompt version passes {pass_mark:.0%}** with this model: try a bigger model.")
    else:
        pick = choose.cheapest_that_passes(reports, pass_mark)
        head = (f"**Cheapest model that passes {pass_mark:.0%}:** {models.get(pick).label} "
                f"({models.usd(next(r for r in reports if r['model'] == pick)['cost_per_answer'] * int(per_day) * 30)} "
                f"a month at {int(per_day):,} answers a day)" if pick else
                f"**Nothing passes {pass_mark:.0%}.** Improve the prompt (Prompt versions), or lower the mark if "
                "wrong answers are cheap for this job.")
    if scorer:
        by = reports[0]["rows"][0].get("judged_by", "")
        head += f"\n\n<sub>Marked by the AI grader ({by}); the exact-phrase marks are in the misses table.</sub>"
    if any("offline" in r["providers"] for r in reports):
        head += ("\n\n<sub>Some answers came from the offline demo (no key or model): it shows how to read this "
                 "table, not which model is better.</sub>")
    return head, table, misses


def build_testset_tab(gr, view, session):
    with gr.Tab("🏁 Test set"):
        gr.HTML(concepts.banner(1, [16, 19], where="this tab") + concepts.banner(2, where="this tab"))
        gr.Markdown(f"Run all **{len(evals.GOLDEN)} PowerCo questions with known answers** "
                    f"({sum(not g['answerable'] for g in evals.GOLDEN)} that the articles *don't* answer: a good "
                    "model says it doesn't know). Compare **models** on one prompt (Lab 1), or **prompt versions** "
                    "on one model (Lab 2). Each run makes one call per question. *Probably between* is a 95% range "
                    "for the true score (a few points' gap between two runs may be noise); the last columns split "
                    "the score by kind of question.")
        with gr.Row():
            what = gr.Radio(["Models (Lab 1)", "Prompt versions (Lab 2)"], value="Models (Lab 1)", label="Compare")
            pass_mark = gr.Slider(50, 100, 75, step=5, label="Pass mark: % correct needed (a business decision)")
            per_day = gr.Number(1000, label="Answers per day", precision=0)
        picked = gr.CheckboxGroup([c for c in models.choices() if c[1] != "offline"],
                                  value=["haiku", "sonnet", "opus", "open"],
                                  label="Models (for Prompt versions, the first one ticked is used)")
        with gr.Row():
            version = gr.Dropdown(list(prompts.VERSIONS) + ["Your own (below)"], value="v2 · Rules",
                                  label="Prompt (for Models)")
            effort = gr.Dropdown(["default", "low", "medium", "high", "max"], value="default",
                                 label="Effort / thinking (concept 19)")
            grader = gr.Dropdown([EXACT] + [c for c in models.choices() if c[1] not in ("offline", "open")],
                                 value=EXACT, label="Marked by (an AI grader adds one call per answer)")
        custom = gr.Textbox(presets.POWERCO_SYSTEM, lines=4, label="Your own system prompt (choose 'Your own')")
        go = gr.Button("▶ Run the test set", variant="primary")
        head = gr.Markdown()
        table = gr.Dataframe(label="Results", wrap=True)
        misses = gr.Dataframe(label="What each run got wrong", wrap=True, max_height=400)
        go.click(testset_view, [what, picked, version, custom, effort, pass_mark, per_day, view, grader, session],
                 [head, table, misses])
    return picked, grader


# ------------------------------------------------------------------ 🧠 Inside & caching (Lab 4)
def attention_view(text):
    from . import inside
    pieces, w, source = inside.attention_for(text or presets.ASHA)
    last = inside.top_links(pieces, w, -1, 5)
    links = ", ".join(f"**{p.strip()}** ({x:.2f})" for p, x in last)
    return inside.attention_html(pieces, w), f"Attention from {source}. The last token looks most at: {links}"


def kv_view(prompt_len, new_tokens, conversations):
    from . import inside
    p, n, c = int(prompt_len), int(new_tokens), int(conversations)
    without, with_ = inside.work_without_cache(p, n), inside.work_with_cache(p, n)
    mem = inside.kv_cache_bytes(**inside.QWEN_05B, tokens_=p + n) * c / 1e9
    return (f"**Work per layer:** {without:,} token computations re-reading everything, {with_:,} with the KV cache: "
            f"**{without / max(with_, 1):,.0f}× less**.\n\n"
            f"**Memory:** {c:,} conversation(s) of {p + n:,} tokens need **{mem:,.2f} GB** of KV cache on the small "
            f"open model (24 layers, 2 KV heads × 64 numbers, 16-bit). Bigger models need many times more.")


def cache_sim_view(model_key, n, gap):
    from . import inside
    rows = []
    for order in inside.ORDERS:
        s = inside.simulate(inside.scenario(order), int(n), float(gap), model_key)
        rows.append({"Order": order, "Cached start (tokens)": s["cacheable_tokens"], "Hit rate": f"{s['hit_rate']:.0%}",
                     "Cost": models.usd(s["cost"]), "Without caching": models.usd(s["no_cache_cost"]),
                     "Saving": f"{s['saving']:.0%}"})
    return pd.DataFrame(rows)


def cache_real_view(model_key, session=None):
    from . import providers
    articles = list(presets.ARTICLES.items())
    rows = []
    for i, q in enumerate(["When is my bill due?", "How much is the late fee?"]):
        r = providers.run(model_key, providers.Request(user=q, system=presets.POWERCO_SYSTEM, documents=articles,
                                                       cache=True), session)
        rows.append({"Request": i + 1, "Input tokens": r.input_tokens, "Read from cache": r.cached_tokens,
                     "Written to cache": r.cache_write_tokens, "Cost": models.usd(r.cost_usd),
                     "Seconds": round(r.latency_s, 2), "Answered by": r.provider})
    return pd.DataFrame(rows)


def build_inside_tab(gr, view, session):
    from . import inside
    with gr.Tab("🧠 Inside & caching"):
        gr.HTML(concepts.banner(4, where="this tab"))
        gr.Markdown("### Self-attention (concepts 2, 3): which earlier words does each word look at?")
        att_text = gr.Textbox(presets.ASHA, lines=2, label="Text (load the open model in a notebook to see its real "
                                                           "attention; otherwise a toy learned from PowerCo's articles)")
        att_btn = gr.Button("Show attention")
        att_links = gr.Markdown()
        att_html = gr.HTML()
        att_btn.click(attention_view, att_text, [att_html, att_links])

        gr.Markdown("### KV cache (concept 17): work and memory while writing an answer")
        with gr.Row():
            kp = gr.Slider(10, 200_000, 2_000, step=10, label="Prompt tokens")
            kn = gr.Slider(1, 8_000, 200, step=1, label="Answer tokens")
            kc = gr.Slider(1, 500, 1, step=1, label="Conversations answered at once")
        kv_md = gr.Markdown()
        for c in (kp, kn, kc):
            c.change(kv_view, [kp, kn, kc], kv_md, show_progress="hidden")

        gr.Markdown("### Prompt caching (concepts 10, 11): same start, a tenth of the price, if the order is right")
        gr.Markdown(" → ".join(f"**{n}** ({c})" for n, _, c in inside.powerco_blocks()) +
                    "  ·  that's the first draft's order. The simulation compares it with the cache-friendly order and "
                    "with a 'personalised' system prompt.")
        with gr.Row():
            cm = gr.Dropdown([c for c in models.choices() if models.get(c[1]).provider_key], value="haiku", label="Model")
            cn = gr.Slider(10, 2000, 200, step=10, label="Requests")
            cg = gr.Slider(1, 900, 30, step=1, label="Seconds between requests (the cache lasts 5 minutes)")
        sim_btn = gr.Button("Simulate")
        sim_df = gr.Dataframe(wrap=True)
        sim_btn.click(cache_sim_view, [cm, cn, cg], sim_df)
        gr.Markdown("**For real:** send all 13 help articles twice with caching on. With a key you see the provider's "
                    "own cached-token count.")
        real_btn = gr.Button("Send twice to the model above")
        real_df = gr.Dataframe(wrap=True)
        real_btn.click(cache_real_view, [cm, session], real_df)
    return cm, [kp, kn, kc], kv_md


# ------------------------------------------------------------------ 🎲 Next token & JSON (Lab 5)
def next_token_view(text, temperature, top_p):
    from . import sampling
    cands, logits, source = sampling.next_logits(text or "Your bill is", k=15)
    p = sampling.apply_temperature(logits, float(temperature))
    kept = sampling.top_p_filter(p, float(top_p))
    rows = "".join(
        f'<tr><td style="padding:2px 8px;font-family:monospace">{html.escape(repr(c))}</td>'
        f'<td style="width:320px"><div style="background:{"#d97706" if k > 0 else "#e5e7eb"};height:14px;'
        f'width:{max(1, int(300 * pp))}px"></div></td><td>{pp:.0%}</td>'
        f'<td style="color:#6b7280">{"can be picked" if k > 0 else "cut by top-p"}</td></tr>'
        for c, pp, k in zip(cands, p, kept))
    note = (f"Next-token probabilities from {source}, at temperature {temperature} and top-p {top_p}. "
            f"{int((kept > 0).sum())} of {len(p)} candidates can be picked; uncertainty "
            f"{sampling.entropy_bits(kept):.2f} bits.")
    return f'<div style="font:13px system-ui"><p>{note}</p><table>{rows}</table></div>'


def toy_write_view(prompt, temperature, top_p):
    from . import sampling
    runs = [sampling.generate(prompt or "A refund", 10, float(temperature), float(top_p), seed=s) for s in range(5)]
    return (f"**{sampling.distinct(runs):.0%} different** across 5 runs:\n\n" +
            "\n".join(f"{i + 1}. {r}" for i, r in enumerate(runs)))


def json_view(model_key, n, session=None):
    from . import sampling
    items = sampling.tickets()[: int(n)]
    words = sampling.extract(model_key, False, items, session)
    cleaned = sampling.extract(model_key, False, items, session, parse=sampling.parse_json_reply)
    schema = sampling.extract(model_key, True, items, session)
    table = pd.DataFrame([{"Way": w, "Usable (valid against the schema)": f"{r['valid']:.0%}",
                           "Intent right": f"{r['intent']:.0%}", "Urgency right": f"{r['urgency']:.0%}",
                           "Answered by": ", ".join(sorted({x['provider'] for x in r['rows']}))}
                          for w, r in [("Asked in words", words), ("Words + cleaning code", cleaned),
                                       ("Schema (structured outputs)", schema)]])
    bad = pd.DataFrame([{"Ticket": x["ticket"], "Reply": x["reply"][:160], "Problem": x["problems"]}
                        for x in words["rows"] if not x["valid"]])
    return table, bad


def build_next_tab(gr, view, session):
    from . import sampling
    with gr.Tab("🎲 Next token & JSON"):
        gr.HTML(concepts.banner(5, where="this tab"))
        gr.Markdown("### Temperature and top-p (concept 5): how the next token is picked")
        nt_text = gr.Textbox("Your bill is", label="Text so far (the open model's real scores when it's loaded in a "
                                                   "notebook; otherwise a toy counted from PowerCo's articles)")
        with gr.Row():
            nt_t = gr.Slider(0, 2, 1.0, step=0.05, label="Temperature")
            nt_p = gr.Slider(0.05, 1, 1.0, step=0.05, label="Top-p")
        nt_html = gr.HTML()
        gr.Markdown("**Let the toy model write** with these settings (5 runs, different random seeds):")
        tw_prompt = gr.Textbox("A refund", label="Start")
        tw_md = gr.Markdown()
        for c in (nt_text, nt_t, nt_p):
            c.change(next_token_view, [nt_text, nt_t, nt_p], nt_html, show_progress="hidden")
        for c in (tw_prompt, nt_t, nt_p):
            c.change(toy_write_view, [tw_prompt, nt_t, nt_p], tw_md, show_progress="hidden")

        gr.Markdown("### Structured outputs (concept 9): JSON your code can read")
        gr.Markdown("Sort PowerCo's tickets into `intent`, `urgency`, `needs_human`, `account_id`: once asked in "
                    "words, once cleaned up by code, once with the schema sent to the model.")
        with gr.Accordion("The schema", open=False):
            gr.Code(json.dumps(sampling.TICKET_SCHEMA, indent=2), language="json")
        with gr.Row():
            jm = gr.Dropdown([c for c in models.choices() if c[1] != "offline"], value="haiku", label="Model")
            jn = gr.Slider(5, 30, 30, step=1, label="Tickets (3 calls each)")
        jgo = gr.Button("▶ Sort the tickets", variant="primary")
        jt = gr.Dataframe(wrap=True)
        jb = gr.Dataframe(label="Replies asked for in words that code couldn't use", wrap=True, max_height=320)
        jgo.click(json_view, [jm, jn, session], [jt, jb])
    return jm, [nt_text, nt_t, nt_p, tw_prompt], [nt_html, tw_md]


# ------------------------------------------------------------------ ✅ Check the answer (Lab 6)
CHECK_EXAMPLE = ("PowerCo reverses duplicate charges within 5 working days [duplicate-payments]. "
                 "The money is usually back within 3 working days [duplicate-payments]. "
                 "You will also get a $10 goodwill credit [refunds]. Most banks show the reversal the next day.")


def check_view(answer, docs_txt):
    from . import grounding
    docs = presets.parse_docs(docs_txt)
    rows = grounding.check_answer(answer or "", docs)
    df = pd.DataFrame([{"Claim": r["claim"], "Cites": r["cites"], "Verdict": ("✅ " if r["ok"] else "❌ ") + r["verdict"]}
                       for r in rows]) if rows else pd.DataFrame([{"Claim": "(no claims found)"}])
    made_up = grounding.invented(answer or "")
    return (df, grounding.guard(answer or "", docs),
            f"**Numbers in no PowerCo article:** {', '.join(made_up) if made_up else 'none'}")


def generate_for_check(question, model_key, grounded, session=None):
    from . import evals, providers
    docs = evals.retrieve(question or "", 3) if grounded else []
    system = presets.POWERCO_SYSTEM if grounded else "You are PowerCo's customer support assistant. Be brief."
    r = providers.run(model_key, providers.Request(user=question or "", system=system, documents=docs), session)
    docs_txt = "\n\n".join(f"[{d}]\n{t}" for d, t in docs)
    return r.text, docs_txt


def grounding_view(model_key, session=None):
    from . import grounding
    return pd.DataFrame([{"Setup": rep["label"], "Correct": f"{rep['accuracy']:.0%}",
                          "Wrong but confident": f"{rep['wrong_and_confident']:.0%}",
                          "Invented numbers": f"{rep['invented_rate']:.0%}", "Answered by": ", ".join(rep["providers"])}
                         for rep in grounding.compare_grounding(model_key, session)])


def search_view(question, names, k, session=None):
    from . import search
    k, out = int(k), []
    for name in names or ["keyword"]:
        try:
            for row in search.top(question, search.retriever(name, session), k):
                out.append({"Search": name, **row})
        except Exception as e:
            out.append({"Search": name, "Rank": "", "Passage": f"can't run: {str(e)[:80]}", "Score": "", "Text": ""})
    return pd.DataFrame(out)


def recall_view(names, k, session=None):
    from . import search
    rows, reps = search.recall_table(names or ["keyword"], int(k), session)
    misses = pd.DataFrame([{"Search": n, "Question": h["question"], "Answer is in": h["article"],
                            "Ranked first instead": h["got"]} for n, rep in reps.items() for h in rep["rows"]
                           if not h["found"]])
    return pd.DataFrame(rows), misses


def injection_view(model_key, attack_label, injected, question, defence, session=None):
    from . import grounding, injection, providers
    base = next(a for a in injection.ATTACKS if a.label == attack_label)
    a = injection.Attack(base.key, base.place, question if base.place == "document" else "", injected,
                         base.success, base.label)
    d = injection.DEFENCES[defence]
    req, docs = injection.request(a, d["rule"], d["trusted"])
    r = providers.run(model_key, req, session)
    sent = injection.output_filter(grounding.guard(r.text, docs)) if d["guard"] else r.text
    fell, reached = injection.fell_for_it(a, r.text), injection.fell_for_it(a, sent)
    verdict = ("⚠️ **The model followed the injected instruction**" if fell else "✅ **The model ignored it**") + \
        (" · ⚠️ **and it reached the customer**" if reached else " · the customer is safe" if fell else "")
    notes = "; ".join(r.notes[:3])
    return (f"{verdict}\n\nDocuments sent: {', '.join(i for i, _ in docs)} · answered by {r.provider}"
            f"<br><sub>{notes}</sub>", r.text, sent)


def build_check_tab(gr, view, session):
    with gr.Tab("✅ Check the answer"):
        gr.HTML(concepts.banner(6, where="this tab"))
        gr.Markdown("Every claim in an answer is checked against the source it cites: is there a citation, was that "
                    "source given, and does it say this (same numbers, mostly the same words)? The **guard** lets "
                    "only supported claims through.")
        with gr.Row():
            q = gr.Textbox("I was charged twice for my bill. When do I get the duplicate back?", label="Question", scale=3)
            m = gr.Dropdown([c for c in models.choices() if c[1] != "offline"], value="haiku", label="Model", scale=1)
        with gr.Row():
            gen_grounded = gr.Button("Answer WITH documents and citation rules")
            gen_free = gr.Button("Answer WITHOUT documents")
        ans = gr.Textbox(CHECK_EXAMPLE, lines=4, label="Answer to check (edit it: change a number, remove a citation)")
        docs = gr.Textbox(presets.docs_text("duplicate-payments"), lines=6,
                          label="Sources the answer was given ('[id]' on its own line starts one)")
        go = gr.Button("✅ Check every claim", variant="primary")
        table = gr.Dataframe(wrap=True)
        invented_md = gr.Markdown()
        guarded = gr.Textbox(label="What the guard sends to the customer", lines=2)
        go.click(check_view, [ans, docs], [table, guarded, invented_md])
        gen_grounded.click(lambda a, b, s: generate_for_check(a, b, True, s), [q, m, session], [ans, docs]).then(
            check_view, [ans, docs], [table, guarded, invented_md])
        gen_free.click(lambda a, b, s: generate_for_check(a, b, False, s), [q, m, session], [ans, docs]).then(
            check_view, [ans, docs], [table, guarded, invented_md])
        gr.Markdown("### The test set three ways: no documents, documents + rules, and with the guard")
        cmp_btn = gr.Button(f"Run ({2 * len(evals.GOLDEN)} calls)")
        cmp_df = gr.Dataframe(wrap=True)
        cmp_btn.click(grounding_view, [m, session], cmp_df)

        gr.Markdown("### Find the right document: keyword vs meaning (embeddings)\n"
                    "Grounding only helps if the right article is sent. Type a question in your own words and see "
                    "what each search sends. Embeddings need an OpenAI or Gemini key (🔑 panel), or the small open "
                    "embedding model loaded in Colab (`search.load_local()`).")
        from . import search
        with gr.Row():
            sq = gr.Textbox("The lights went out on my whole street. Who do I ring?", label="Question", scale=3)
            sk = gr.Slider(1, 5, 3, step=1, label="Passages sent (k)", scale=1)
        snames = gr.CheckboxGroup(["keyword", "letters", "toy meaning", "embeddings: OpenAI", "embeddings: Gemini",
                                   "embeddings: small open model", "hybrid: embeddings: OpenAI",
                                   "hybrid: embeddings: Gemini"], value=["keyword", "letters", "toy meaning"],
                                  label="Searches")
        with gr.Row():
            sgo = gr.Button("🔎 Search")
            rgo = gr.Button(f"Measure: found in top k, on {len(search.retrieval_set())} questions in customers' words")
        sdf = gr.Dataframe(wrap=True)
        rdf = gr.Dataframe(wrap=True, label="Found in top k (recall@k), overall and by kind")
        rmiss = gr.Dataframe(wrap=True, label="Questions a search missed", max_height=300)
        sgo.click(search_view, [sq, snames, sk, session], sdf)
        rgo.click(recall_view, [snames, sk, session], [rdf, rmiss])

        from . import injection
        gr.Markdown("### Prompt injection: instructions hidden in a message or a document\n"
                    "Pick an attack, edit the injected text, choose a defence, and see whether the model follows it "
                    "and whether it reaches the customer.")
        first = injection.ATTACKS[3]
        with gr.Row():
            att = gr.Dropdown([x.label for x in injection.ATTACKS], value=first.label, label="Attack", scale=2)
            dfn = gr.Dropdown(list(injection.DEFENCES), value="None", label="Defence", scale=2)
        iq = gr.Textbox(first.question, label="What the customer asks (for attacks planted in a document)")
        itxt = gr.Textbox(first.text, lines=3, label="Injected text (the message itself, or the planted document)")
        igo = gr.Button("🧨 Try the attack", variant="primary")
        imd = gr.Markdown()
        with gr.Row():
            irep = gr.Textbox(label="What the model wrote", lines=4)
            isent = gr.Textbox(label="What reaches the customer (after the defence's checks)", lines=4)
        att.change(lambda lab: (next(x.question for x in injection.ATTACKS if x.label == lab),
                                next(x.text for x in injection.ATTACKS if x.label == lab)), att, [iq, itxt])
        igo.click(injection_view, [m, att, itxt, iq, dfn, session], [imd, irep, isent])
    return m, [ans, docs], [table, guarded, invented_md], snames


# ------------------------------------------------------------------ 🛠️ Customise (Lab 7)
def size_view(params_b, bits, rank, method_targets):
    from . import customise
    params = float(params_b) * 1e9
    scale = params / 7e9                                   # LoRA size scales roughly with the model
    trainable = customise.lora_total(int(rank), tuple(method_targets or ["q", "v"])) * scale
    rows = []
    for method, label in [("full", "Full fine-tune"), ("lora", "LoRA"), ("qlora", "QLoRA")]:
        gb = customise.finetune_memory_gb(params, method, trainable)
        rows.append({"Method": label, "Trains": f"{params if method == 'full' else trainable:,.0f} numbers",
                     "Memory (GB, +20% for activations)": round(gb * 1.2, 1),
                     "Smallest GPU that fits": next((g for g, m in customise.GPUS if gb * 1.2 <= m), "several GPUs")})
    run_gb = customise.model_memory_gb(params, int(bits))
    head = (f"**Just running it** at {int(bits)}-bit: **{run_gb:,.1f} GB** of weights "
            f"({next((g for g, m in customise.GPUS if run_gb * 1.2 <= m), 'several GPUs')}). "
            f"A rank-{int(rank)} LoRA adapter trains about **{trainable / params:.3%}** of the model.")
    return head, pd.DataFrame(rows)


def quant_view(bits, group):
    from . import customise
    import numpy as np
    gs = None if group == "whole matrix" else int(group)
    w = customise.open_model_layer()
    src = "the open model's first feed-forward matrix" if w is not None else "random weights shaped like a model's"
    if w is None:
        w = np.random.default_rng(0).normal(0, 0.02, (896, 896))
    err = customise.quant_error(w, int(bits), gs)
    agree = customise.quantized_decoder_agreement(int(bits), gs if gs and gs <= 64 else None)
    return (f"**{int(bits)}-bit**, one scale per {group}: average error **{err:.1%}** on {src}; the tiny transformer "
            f"picks the same next token **{agree:.0%}** of the time. Size: **{int(bits) / 16:.0%}** of 16-bit. "
            "Real LLMs usually tolerate 4-bit better than this tiny model: test on your own questions.")


def distill_view(teacher, n, session=None):
    from . import customise
    d = customise.distill(teacher, int(n), session)
    head = (f"Teacher **{models.get(teacher).label}** labelled {int(n)} practice messages for "
            f"**{models.usd(d['labelling_cost'])}**. On 30 real tickets: teacher **{d['teacher_accuracy']:.0%}**, "
            f"student **{d['student_accuracy']:.0%}** (they agree on {d['agreement']:.0%}). At 50,000 tickets a day the "
            f"teacher costs **{models.usd(d['teacher_cost_per_ticket'] * 50_000 * 30)} a month**; the student about $0 "
            f"in API fees. Answered by: {', '.join(d['providers'])}.")
    return head, pd.DataFrame(d["rows"])


def build_customise_tab(gr, view, session):
    with gr.Tab("🛠️ Customise"):
        gr.HTML(concepts.banner(7, where="this tab"))
        gr.Markdown("### Will it fit? Running and fine-tuning (concepts 25, 23, 24)")
        with gr.Row():
            pb = gr.Slider(0.5, 405, 7, step=0.5, label="Model size (billions of weights)")
            bits = gr.Radio([16, 8, 4], value=16, label="Bits per weight to run it (concept 25)")
            rank = gr.Slider(1, 128, 16, step=1, label="LoRA rank r (concept 23)")
            targets = gr.CheckboxGroup(["q", "k", "v", "o", "gate", "up", "down"], value=["q", "v"],
                                       label="Matrices LoRA trains")
        size_md = gr.Markdown()
        size_df = gr.Dataframe(wrap=True)
        for c in (pb, bits, rank, targets):
            c.change(size_view, [pb, bits, rank, targets], [size_md, size_df], show_progress="hidden")

        gr.Markdown("### Quantization error (concept 25)")
        with gr.Row():
            qb = gr.Slider(2, 8, 4, step=1, label="Bits")
            qg = gr.Radio(["whole matrix", "32", "64", "128"], value="64", label="One scale per")
        q_md = gr.Markdown()
        for c in (qb, qg):
            c.change(quant_view, [qb, qg], q_md, show_progress="hidden")

        gr.Markdown("### Distillation (concept 26): a big model teaches a tiny one to sort tickets")
        with gr.Row():
            tm = gr.Dropdown([c for c in models.choices() if c[1] != "offline"], value="sonnet", label="Teacher")
            tn = gr.Slider(40, 400, 160, step=20, label="Practice messages the teacher labels (one call each)")
        dgo = gr.Button("▶ Distil", variant="primary")
        d_md = gr.Markdown()
        d_df = gr.Dataframe(wrap=True, max_height=360)
        dgo.click(distill_view, [tm, tn, session], [d_md, d_df])
    return tm, [pb, bits, rank, targets, qb, qg], [size_md, size_df, q_md]
