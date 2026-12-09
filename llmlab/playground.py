"""The LLM Concepts Playground: change one thing, see everything that depends on it.

    from llmlab.playground import launch
    launch()            # in Colab: prints a public link to share; elsewhere http://127.0.0.1:7860

Tabs
- 🆚 Compare A/B (Labs 1-2): a model and a prompt on each side; both answers and everything that depends on them.
- 🏁 Test set (Labs 1-2): 69 questions with known answers; models or prompt versions; the cheapest that passes.
- 🔤 Tokens & cost (Lab 3): tokens, real counts vs the estimate, price on every model, context window fill.
- 🧠 Inside & caching (Lab 4), 🎲 Next token & JSON (Lab 5), ✅ Check the answer (Lab 6), 🛠️ Customise (Lab 7):
  built in tabs.py.

Every tab starts with the concepts it covers, numbered as in the LLM Concepts decks.
**Manager view** hides engineering details; **Engineer view** shows token IDs, settings and the raw request.
"""
from __future__ import annotations

import difflib
import html
import json
import os
import sys
import warnings

import pandas as pd

from . import concepts, keys, models, presets, providers, tokens

warnings.filterwarnings("ignore", message=".*IProgress not found.*")

PLAYGROUND_LABS = {1, 2, 3, 4, 5, 6, 7}       # labs with a tab in this version
EFFORTS = ["default", "low", "medium", "high", "xhigh", "max"]
CSS = """
.gradio-container {max-width: 1280px !important}
.answer-box {min-height: 90px}
footer {display: none !important}
"""


# ------------------------------------------------------------------ Compare A/B
def _side_request(user, docs, system, examples, schema, use_temp, temp, effort, max_tokens):
    schema_obj, err = None, None
    if schema and schema.strip():
        try:
            schema_obj = json.loads(schema)
        except ValueError as e:
            err = f"The JSON schema isn't valid JSON ({e}); sent without it."
    req = providers.Request(
        user=user or "", system=system or "", examples=presets.parse_examples(examples),
        documents=presets.parse_docs(docs), schema=schema_obj,
        temperature=float(temp) if use_temp else None, effort=None if effort == "default" else effort,
        max_tokens=int(max_tokens))
    return req, err


def _answer_md(r: providers.Result, err) -> str:
    who = {"claude": "Claude", "openai": "OpenAI", "gemini": "Google Gemini", "xai": "xAI Grok",
           "local": "the open model, on this machine", "offline": "the offline demo"}[r.provider]
    body = r.text
    if r.data is not None:
        body = "```json\n" + json.dumps(r.data, indent=2, ensure_ascii=False) + "\n```"
    notes = ([err] if err else []) + r.notes
    note_md = "\n".join(f"- {html.escape(n)}" for n in notes)
    return f"{body}\n\n<sub>Answered by **{who}**.</sub>\n\n{note_md}"


def _facts_table(ra, rb, per_day, manager: bool):
    fa = models.facts(ra.model, ra.input_tokens, ra.output_tokens, per_day)
    fb = models.facts(rb.model, rb.input_tokens, rb.output_tokens, per_day)
    ca, cb = models.get(ra.model), models.get(rb.model)
    rows = list(zip(fa, fa.values(), fb.values()))
    extra = [
        ("Tokens in (prompt)", f"{ra.input_tokens:,}", f"{rb.input_tokens:,}"),
        ("Tokens out (answer)", f"{ra.output_tokens:,}", f"{rb.output_tokens:,}"),
        ("Time to answer", _secs(ra), _secs(rb)),
        ("Context window used", f"{(ra.input_tokens + ra.output_tokens) / ca.context_window:.3%}",
         f"{(rb.input_tokens + rb.output_tokens) / cb.context_window:.3%}"),
    ]
    rows = rows[:1] + extra + rows[1:]
    if manager:
        keep = {"Model", "This answer costs", f"{per_day:,} answers a day cost (30 days)", "Time to answer",
                "Reads images", "Thinks before answering", "Weights", "Runs on", "Context window"}
        rows = [r for r in rows if r[0] in keep]
    rows = [(("● " if a != b else "") + k, a, b) for k, a, b in rows]      # ● marks what changed
    return pd.DataFrame(rows, columns=["What depends on the model (● = differs between A and B)", "A", "B"])


def _a(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def _secs(r):
    return f"{r.latency_s:.2f} s" + (" (simulated)" if r.latency_simulated else "")


def _diff_html(a: str, b: str) -> str:
    wa, wb = a.split(), b.split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=wa, b=wb).get_opcodes():
        if op == "equal":
            out.append(html.escape(" ".join(wa[i1:i2])))
        if op in ("delete", "replace"):
            out.append(f'<del style="background:#fee2e2;color:#991b1b">{html.escape(" ".join(wa[i1:i2]))}</del>')
        if op in ("insert", "replace"):
            out.append(f'<ins style="background:#dcfce7;color:#166534;text-decoration:none">'
                       f'{html.escape(" ".join(wb[j1:j2]))}</ins>')
    return ('<div style="font:14px/1.6 system-ui"><b>How the answer changed from A to B</b> '
            '<span style="color:#6b7280">(red: only in A, green: only in B)</span><br>' + " ".join(out) + "</div>")


def _summary(ra, rb, per_day) -> str:
    def pct(a, b):
        return "" if not a else f" ({(b - a) / a:+.0%})"
    ma, mb = ra.cost_usd * per_day * 30, rb.cost_usd * per_day * 30
    lines = [
        f"**Prompt tokens:** A {ra.input_tokens:,} → B {rb.input_tokens:,}{pct(ra.input_tokens, rb.input_tokens)}",
        f"**Answer tokens:** A {ra.output_tokens:,} → B {rb.output_tokens:,}{pct(ra.output_tokens, rb.output_tokens)}",
        f"**Cost per answer:** A {models.usd(ra.cost_usd)} → B {models.usd(rb.cost_usd)}"
        f"{pct(ra.cost_usd, rb.cost_usd)} · **{per_day:,} a day for 30 days:** {models.usd(ma)} → {models.usd(mb)}",
        f"**Time:** A {_secs(ra)} → B {_secs(rb)}",
    ]
    if not (ra.tokens_exact and rb.tokens_exact):
        lines.append("<sub>Token counts marked as estimates come from an open tokenizer, not the model's own.</sub>")
    return "\n\n".join(lines)


def compare(user, docs, per_day, view, *side_values):
    a, b, (ma, mb) = side_values[:7], side_values[7:14], side_values[14:16]
    session = side_values[16] if len(side_values) > 16 else None
    image = side_values[17] if len(side_values) > 17 else None
    ra_req, ea = _side_request(user, docs, *a)
    rb_req, eb = _side_request(user, docs, *b)
    ra_req.image = rb_req.image = image or None
    ra, rb = providers.run(ma, ra_req, session), providers.run(mb, rb_req, session)
    manager = view == "Manager view"
    return (_answer_md(ra, ea), _answer_md(rb, eb), _facts_table(ra, rb, int(per_day), manager),
            _summary(ra, rb, int(per_day)), _diff_html(ra.text, rb.text),
            json.dumps(ra.sent, indent=2, ensure_ascii=False), json.dumps(rb.sent, indent=2, ensure_ascii=False))


def _preset_values(name, saved):
    if name in presets.PRESETS:
        what, ids, user, docs, A, B = presets.PRESETS[name]
    elif name in saved:
        p = saved[name]
        what, ids, user, docs, A, B = p.get("what", "Your saved experiment."), [], p["user"], p["docs"], p["A"], p["B"]
    else:
        return [gr_skip()] * 19
    vals = [f"**{name}.** {what}" + (f"  Concepts: {', '.join(concepts.name(i) for i in ids)}." if ids else ""),
            user, docs]
    for s in (A, B):
        t = s.get("temperature")
        vals += [s["model"], s.get("system", ""), s.get("examples", ""), s.get("schema", ""),
                 t is not None, t if t is not None else 0.7, s.get("effort", "default"), 1500]
    return vals


def gr_skip():
    import gradio as gr
    return gr.skip()


# ------------------------------------------------------------------ Tokens & cost
def _tokenizer(choice, vocab):
    if choice == "Train your own tiny BPE":
        return tokens.train_bpe(int(vocab), name=f"Your tiny BPE ({int(vocab):,} tokens, trained just now)")
    if choice == "PowerCo tiny BPE":
        return tokens.tiny_bpe()
    if choice == "OpenAI's tokenizer":
        return tokens.openai_tokenizer() or tokens.open_tokenizer()
    return tokens.open_tokenizer()


def token_view(text, repeat, choice, vocab, out_tokens, per_day, picked, view, session=None):
    text = text or ""
    full = (text + "\n") * int(repeat) if int(repeat) > 1 else text
    tok = _tokenizer(choice, vocab)
    shown = tok.pieces(text)
    n = len(shown) * int(repeat) if int(repeat) > 1 else len(shown)
    if int(repeat) > 1:
        n = tok.count(full) if len(full) < 400_000 else n
    est = tokens.estimate(full)
    words = len(full.split())
    exact = {k: (tokens.exact_count(full, k, session) if len(full) < 2_000_000 else None)
             for k in (picked or []) if models.get(k).provider_key}
    manager = view == "Manager view"

    head = (f'<div style="font:13px system-ui;color:#374151;margin:2px 0 6px"><b>{len(shown):,} tokens</b> for '
            f'{len(text):,} characters and {len(text.split()):,} words'
            f'{" (one copy; the counts below use all copies)" if int(repeat) > 1 else ""} · '
            f'{html.escape(tok.name)}</div>')
    pieces = head + tokens.pieces_html(shown, show_ids=not manager)

    rows = [("Characters", f"{len(full):,}", ""), ("Words", f"{words:,}", ""),
            (f"Tokens: {tok.name}", f"{n:,}",
             f"{n / max(words, 1):.2f} tokens per word"),
            ("Estimate: characters ÷ 4 (concept 13)", f"{est:,}",
             f"{(est - n) / max(n, 1):+.0%} vs the tokenizer above")]
    for k, c in exact.items():
        card = models.get(k)
        how = ("public tokenizer, no key needed" if card.provider == "openai"
               else f"counted by {card.company}'s API")
        missing = ("needs the tiktoken download (works in Colab)" if card.provider == "openai"
                   else f"add a {card.company} key in 🔑 API keys to see it")
        rows.append((f"Exact count: {card.label}", f"{c:,}" if c else "—",
                     f"{how}; {(est - c) / c:+.0%} for the estimate" if c else missing))
    counts = pd.DataFrame(rows, columns=["Measure", "Count", "Note"])

    # price and context window on every chosen model, using Claude's own count when we have it
    price_rows, bars = [], []
    for k in picked or []:
        card = models.get(k)
        tin = exact.get(k) or n
        cost = card.price(tin, int(out_tokens))
        fill = (tin + int(out_tokens)) / card.context_window
        tier = ""
        if card.long_prompt_price and tin > card.long_prompt_price[0]:
            tier = f"over {card.long_prompt_price[0] // 1000}K tokens: the higher price applies"
        fits = "yes" if fill <= 1 else "NO: too long"
        price_rows.append((card.label.split(" (")[0], f"{tin:,}" + ("" if exact.get(k) else " (est.)"),
                           models.usd(cost), models.usd(cost * per_day), models.usd(cost * per_day * 30),
                           f"{fill:.2%}", fits, tier or ("no per-token price: you pay for the GPU"
                                                         if not card.provider_key else
                                                         "" if card.verified else "price unverified")))
        colour = "#dc2626" if fill > 1 else "#0891b2"
        bars.append(f'<div style="margin:3px 0;font:13px system-ui"><div style="display:flex;gap:8px;'
                    f'align-items:center"><span style="width:190px">{html.escape(card.label.split(" (")[0])}</span>'
                    f'<div style="flex:1;background:#e5e7eb;border-radius:4px;height:14px;position:relative">'
                    f'<div style="width:{min(fill, 1) * 100:.2f}%;min-width:2px;background:{colour};height:14px;'
                    f'border-radius:4px"></div></div><span style="width:200px">{fill:.2%} of '
                    f'{card.context_window:,}</span></div></div>')
    cols = ["Model", "Tokens in", "Per answer", "Per day", "Per 30 days", "Context window used", "Fits?", "Note"]
    price = pd.DataFrame(price_rows, columns=cols)
    if manager:
        price = price[["Model", "Per answer", "Per day", "Per 30 days", "Fits?"]]
    bars_html = ('<div style="font:600 13px system-ui;margin-bottom:4px">How much of each context window this '
                 f'fills (with a {int(out_tokens):,}-token answer)</div>' + "".join(bars))
    return pieces, counts, price, bars_html


# ------------------------------------------------------------------ the app
def build_ui():
    import gradio as gr

    saved = presets.load_saved()
    with gr.Blocks(title="LLM Concepts Playground") as demo:
        gr.HTML('<div style="font:700 24px system-ui;margin:4px 0">🧪 LLM Concepts Playground</div>'
                '<div style="font:14px system-ui;color:#4b5563">Change one thing (the model, the prompt, the text) '
                'and see everything that depends on it. Each tab names the concepts it covers, numbered as in '
                'the LLM Concepts decks.</div>')
        with gr.Row():
            view = gr.Radio(["Manager view", "Engineer view"], value="Engineer view", label="View", scale=1)
            status = gr.Markdown(f"**Answering now:** {providers.mode()}")
        session = gr.State({})
        with gr.Accordion("🔑 API keys: Claude, OpenAI, Gemini, Grok (optional)", open=False) as keys_acc:
            key_warn = gr.Markdown(visible=False)
            gr.Markdown("Keys typed here stay in **this browser tab only**, in memory: they're never saved, and "
                        "other people using your share link don't get them. A model without a key is answered by "
                        "the offline demo. Keys saved in Colab Secrets work too.")
            with gr.Row():
                key_boxes = {p: gr.Textbox(type="password", label=f"{keys.PROVIDERS[p][2]} key",
                                           placeholder=keys.PROVIDERS[p][3]) for p in keys.PROVIDERS}
            use_keys = gr.Button("Use these keys", variant="primary")
            gr.Markdown("**Model IDs.** Names and prices change often; those marked *unverified* may need updating. "
                        "List what your key can use, then point a model slot at the right ID.")
            with gr.Row():
                list_provider = gr.Dropdown([(keys.PROVIDERS[p][2], p) for p in keys.PROVIDERS], value="openai",
                                            label="Provider")
                list_btn = gr.Button("List the models my key can use")
            listed = gr.Dataframe(label="Models your key can use", max_height=260, visible=False)
            with gr.Row():
                slot = gr.Dropdown([(m.label, m.key) for m in models.MODELS.values() if m.provider_key],
                                   label="Model slot")
                new_id = gr.Textbox(label="Model ID to use for that slot")
                set_id = gr.Button("Use this ID")
            ids_msg = gr.Markdown()

        with gr.Accordion("Map: all 26 concepts, by lab (each tab covers one or two labs)", open=False):
            gr.HTML(concepts.map_html(playground_labs=PLAYGROUND_LABS))

        # ------------------------------------------------ Compare
        with gr.Tab("🆚 Compare A/B"):
            gr.HTML(concepts.banner(1, where="this tab: model choice") + concepts.banner(2, where="this tab: the prompt"))
            with gr.Row():
                names = list(presets.PRESETS) + [n for n in saved if n not in presets.PRESETS]
                preset = gr.Dropdown(names, value=names[0], label="Start from an experiment", scale=3)
                per_day = gr.Number(1000, label="Answers per day (for the monthly cost)", precision=0, scale=1)
            what = gr.Markdown()
            user = gr.Textbox(label="Customer's message (shared by A and B)", lines=2)
            with gr.Accordion("Documents the model may use (shared). '[id]' on its own line starts one", open=False):
                docs = gr.Textbox(lines=8, show_label=False)
                with gr.Row():
                    add_doc = gr.Dropdown(list(presets.ARTICLES), label="Add a PowerCo article", scale=3)
                    clear_docs = gr.Button("Remove all documents", scale=1)
            with gr.Accordion("Image (concept 20): attach a screenshot to the message (shared)", open=False):
                with gr.Row():
                    image = gr.Image(type="filepath", label="Image sent with the message", height=220, scale=3)
                    asha_img = gr.Button("Use Asha's bank statement", scale=1)
            sides = []
            with gr.Row():
                for name in ("A", "B"):
                    with gr.Column():
                        gr.Markdown(f"### {name}")
                        m = gr.Dropdown(models.choices(), label=f"Model {name}")
                        mw = gr.Markdown(visible=False)
                        sp = gr.Textbox(label="System prompt (concept 7)", lines=4)
                        ex = gr.Textbox(label="Few-shot examples (concept 8): 'User:' / 'Assistant:' pairs", lines=3)
                        with gr.Accordion("Engineer settings", open=False, visible=True) as acc:
                            sch = gr.Textbox(label="JSON schema (concept 9): leave empty for free text", lines=3)
                            with gr.Row():
                                ut = gr.Checkbox(label="Send temperature (open model only)")
                                t = gr.Slider(0, 2, 0.7, step=0.1, label="Temperature (concept 5)")
                            eff = gr.Dropdown(EFFORTS, value="default", label="Effort (Claude: how much it thinks)")
                            mt = gr.Slider(64, 4000, 1500, step=64, label="Max tokens")
                        sides.append(dict(model=m, system=sp, examples=ex, schema=sch, use_t=ut, temp=t, effort=eff,
                                          max_tokens=mt, acc=acc, warn=mw))
            run_btn = gr.Button("▶ Run A and B", variant="primary")
            with gr.Row():
                ans_a = gr.Markdown(label="Answer A", elem_classes="answer-box")
                ans_b = gr.Markdown(label="Answer B", elem_classes="answer-box")
            summary = gr.Markdown()
            facts = gr.Dataframe(label="Everything that depends on the model and the prompt", wrap=True, max_height=900)
            diff = gr.HTML()
            with gr.Accordion("Exactly what was sent (engineers)", open=False) as raw_acc:
                with gr.Row():
                    raw_a = gr.Code(language="json", label="A")
                    raw_b = gr.Code(language="json", label="B")
            with gr.Row():
                save_name = gr.Textbox(label="Save this experiment as", placeholder="e.g. My refund prompt v2", scale=3)
                save_btn = gr.Button("💾 Save", scale=1)
            save_msg = gr.Markdown()

            side_inputs = []
            for s in sides:
                side_inputs += [s["system"], s["examples"], s["schema"], s["use_t"], s["temp"], s["effort"],
                                s["max_tokens"]]
            side_inputs += [sides[0]["model"], sides[1]["model"]]
            preset_outputs = [what, user, docs]
            for s in sides:
                preset_outputs += [s["model"], s["system"], s["examples"], s["schema"], s["use_t"], s["temp"],
                                   s["effort"], s["max_tokens"]]
            saved_state = gr.State(saved)

            preset.change(_preset_values, [preset, saved_state], preset_outputs)
            demo.load(_preset_values, [preset, saved_state], preset_outputs)
            add_doc.change(lambda cur, i: (cur + "\n\n" if cur and cur.strip() else "") + presets.docs_text(i)
                           if i else cur, [docs, add_doc], docs)
            clear_docs.click(lambda: "", None, docs)
            def _asha_statement():
                from . import choose
                return choose.statement_image(os.path.join(presets.saved_path().parent, "statement.png"))

            asha_img.click(_asha_statement, None, image)
            run_btn.click(compare, [user, docs, per_day, view] + side_inputs + [session, image],
                          [ans_a, ans_b, facts, summary, diff, raw_a, raw_b])

            def do_save(nm, sv, u, d, *vals):
                if not nm or not nm.strip():
                    return "Type a name first.", gr.update(), sv
                keys = ["model", "system", "examples", "schema", "use_t", "temperature", "effort", "max_tokens"]
                a, b = dict(zip(keys, vals[:8])), dict(zip(keys, vals[8:]))
                for s in (a, b):
                    s["temperature"] = s["temperature"] if s.pop("use_t") else None
                p = {"what": "Your saved experiment.", "user": u, "docs": d, "A": a, "B": b}
                sv = dict(sv) | {nm.strip(): p}
                msg = presets.save(nm.strip(), p)
                return msg, gr.update(choices=list(presets.PRESETS) + list(sv), value=nm.strip()), sv

            save_btn.click(do_save, [save_name, saved_state, user, docs] + preset_outputs[3:],
                           [save_msg, preset, saved_state])

        # ------------------------------------------------ Test set
        from . import tabs
        test_picked, test_grader = tabs.build_testset_tab(gr, view, session)

        # ------------------------------------------------ Tokens & cost
        with gr.Tab("🔤 Tokens & cost"):
            gr.HTML(concepts.banner(3, where="this tab"))
            with gr.Row():
                sample = gr.Dropdown(list(tokens.SAMPLES), value=list(tokens.SAMPLES)[0], label="Try a sample", scale=2)
                repeat = gr.Slider(1, 3000, 1, step=1, label="Paste it this many times (fill the context window)",
                                   scale=2)
            text = gr.Textbox(value=list(tokens.SAMPLES.values())[0], lines=4,
                              label="Your text: type or paste anything (a prompt, a document, another language)")
            with gr.Row() as tok_row:
                tok_choice = gr.Radio(["The open model's tokenizer", "OpenAI's tokenizer", "PowerCo tiny BPE",
                                       "Train your own tiny BPE"],
                                      value="The open model's tokenizer", label="Tokenizer", scale=3)
                vocab = gr.Slider(260, 5000, 500, step=20, label="Vocabulary size (train your own)", scale=2)
            pieces = gr.HTML()
            counts = gr.Dataframe(label="Counting tokens: real counts and the estimate", wrap=True)
            gr.Markdown("### What it costs, and whether it fits (concepts 12 and 4)")
            with gr.Row():
                out_tokens = gr.Slider(0, 8000, 200, step=50, label="Answer length (output tokens)")
                per_day_t = gr.Number(1000, label="Requests per day", precision=0)
                picked = gr.CheckboxGroup([c for c in models.choices() if c[1] != "offline"],
                                          value=["haiku", "opus", "gpt-small", "gemini-flash", "grok-fast", "open"],
                                          label="Models")
            price = gr.Dataframe(label="Price on each model", wrap=True)
            bars = gr.HTML()
            tok_inputs = [text, repeat, tok_choice, vocab, out_tokens, per_day_t, picked, view, session]
            tok_outputs = [pieces, counts, price, bars]
            sample.change(lambda k: tokens.SAMPLES[k], sample, text)
            for c in [text, repeat, tok_choice, vocab, out_tokens, per_day_t, picked, view]:
                c.change(token_view, tok_inputs, tok_outputs, show_progress="hidden")
            demo.load(token_view, tok_inputs, tok_outputs)

        # ------------------------------------------------ Labs 4-7
        inside_model, kv_inputs, kv_output = tabs.build_inside_tab(gr, view, session)
        demo.load(tabs.kv_view, kv_inputs, kv_output)
        json_model, nt_inputs, nt_outputs = tabs.build_next_tab(gr, view, session)
        check_model, ck_inputs, ck_outputs, search_names = tabs.build_check_tab(gr, view, session)
        demo.load(tabs.check_view, ck_inputs, ck_outputs)
        teacher_model, cu_inputs, cu_outputs = tabs.build_customise_tab(gr, view, session)
        demo.load(lambda a, b_, c, d, e, f: (*tabs.size_view(a, b_, c, d), tabs.quant_view(e, f)), cu_inputs, cu_outputs)
        demo.load(lambda t, T, p, w: (tabs.next_token_view(t, T, p), tabs.toy_write_view(w, T, p)),
                  nt_inputs, nt_outputs)

        # ------------------------------------------------ keys
        def apply_keys(sess, *vals):
            sess = dict(sess or {})
            for p, v in zip(keys.PROVIDERS, vals):
                if v and v.strip():
                    sess[p] = v.strip()
            return sess, f"**Answering now:** {providers.mode(sess)}", gr.update(visible=False)

        use_keys.click(apply_keys, [session] + list(key_boxes.values()), [session, status, key_warn]).then(
            token_view, tok_inputs, tok_outputs).then(
            lambda a, b, sess: (need_key_side(a, sess)[2], need_key_side(b, sess)[2]),
            [sides[0]["model"], sides[1]["model"], session], [sides[0]["warn"], sides[1]["warn"]])

        def do_list(p, sess):
            try:
                rows = providers.list_models(p, sess)
            except Exception as e:
                return gr.update(visible=False), f"Couldn't list models: {e}"
            df = pd.DataFrame(rows or [{"id": "(none)"}])
            return gr.update(value=df, visible=True), f"{len(rows)} models. Copy an ID into the box below."

        list_btn.click(do_list, [list_provider, session], [listed, ids_msg])

        def do_set_id(sess, k, mid):
            if not k or not (mid or "").strip():
                return sess, "Pick a slot and type a model ID."
            sess = dict(sess or {})
            sess["ids"] = dict(sess.get("ids") or {}) | {k: mid.strip()}
            return sess, f"**{models.get(k).label}** now uses `{mid.strip()}` in this tab."

        set_id.click(do_set_id, [session, slot, new_id], [session, ids_msg])

        def need_key(model_key, sess):
            """Picking a model with no key opens the key panel and says what to do."""
            card = models.get(model_key) if model_key else None
            p = card.provider_key if card else None
            if not p or keys.has(p, sess):
                return gr.update(visible=False), gr.update()
            name, where = keys.PROVIDERS[p][2], keys.PROVIDERS[p][3]
            return (gr.update(visible=True, value=f"⚠️ **{card.label} needs {_a(name)} {name} key.** Paste it below and click "
                              f"**Use these keys** (get one at {where}). Until then the offline demo answers for it."),
                    gr.update(open=True))

        def need_key_side(model_key, sess):
            top, acc = need_key(model_key, sess)
            card = models.get(model_key) if model_key else None
            if not card or not card.provider_key or keys.has(card.provider_key, sess):
                return top, acc, gr.update(visible=False)
            return top, acc, gr.update(visible=True, value=(
                f"🔑 **Needs {_a(keys.PROVIDERS[card.provider_key][2])} {keys.PROVIDERS[card.provider_key][2]} key.** Scroll to the top: the **API keys** panel "
                "is open. Without a key, the offline demo answers."))

        for s_ in sides:
            s_["model"].change(need_key_side, [s_["model"], session], [key_warn, keys_acc, s_["warn"]])
        for dd in (inside_model, json_model, check_model, teacher_model):
            dd.change(need_key, [dd, session], [key_warn, keys_acc])
        search_names.change(lambda ns, sess: next((need_key(k, sess) for n, k in
                                                   (("OpenAI", "gpt-small"), ("Gemini", "gemini-flash"))
                                                   if any(n in x for x in (ns or []))
                                                   and not keys.has(models.get(k).provider_key, sess)),
                                                  (gr.update(visible=False), gr.update())),
                            [search_names, session], [key_warn, keys_acc])
        test_grader.change(lambda k, sess: (gr.update(visible=False), gr.update()) if k == tabs.EXACT
                           else need_key(k, sess), [test_grader, session], [key_warn, keys_acc])
        for group in (picked, test_picked):
            group.change(lambda ks, sess: next((need_key(k, sess) for k in (ks or [])
                                                if models.get(k).provider_key
                                                and not keys.has(models.get(k).provider_key, sess)),
                                               (gr.update(visible=False), gr.update())),
                         [group, session], [key_warn, keys_acc])

        # ------------------------------------------------ view switch
        def set_view(v):
            eng = v == "Engineer view"
            return [gr.update(visible=eng) for _ in range(4)]

        view.change(set_view, view, [sides[0]["acc"], sides[1]["acc"], raw_acc, tok_row])
        gr.Markdown("<sub>Prices: Anthropic's documentation, December 2026, prompts of 100K tokens or fewer; they "
                    "change, so check claude.com/pricing. The offline demo is not a model: it shows the direction "
                    "of each effect, never real quality.</sub>")
    return demo


def launch(share: bool | None = None, port: int | None = None, password: str | None = None, **kw):
    """Start the playground. In Colab, share=True by default and a public link is printed."""
    import gradio as gr
    demo = build_ui()
    if os.environ.get("LLMLAB_NO_LAUNCH") == "1":        # CI: build the app to test it, don't serve it
        print("Playground built (not launched: LLMLAB_NO_LAUNCH=1).")
        return demo
    if share is None:
        share = "google.colab" in sys.modules
    auth = ("learner", password) if password else None
    from .guide import HEAD
    demo.launch(share=share, server_port=port, auth=auth, prevent_thread_lock=True, css=CSS, head=HEAD,
                theme=gr.themes.Soft(), quiet=True, **kw)
    if not share:
        print(f"Playground running at http://127.0.0.1:{port or os.environ.get('GRADIO_SERVER_PORT', 7860)}")
    return demo
