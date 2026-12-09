"""Project 1 Playground: Evidence-First Chat With Your Docs.

    from wklab.p01_evidence_chat import launch
    launch()
"""
from __future__ import annotations

from ..core import llm, store, ui
from ..core.trace import Tracer
from . import pipeline as P
from .acceptance import suite

META = {"short": "Evidence chat", "id": "p01", "number": 1, "title": "Evidence-First Chat With Your Docs", "skill": "Retrieval and citations",
        "lesson": "A citation is useful only when the cited evidence actually supports the claim."}
CSS = ui.CSS


def _qlabel(q):
    return f"{q['id']} · {q['question']}" + ("" if q["gold"] else "   (not in the documents)")


def ask_view(choice, free, faults, control, k, uploads, tracer=None, session=None):
    """Plain function behind the Run button (tested without a browser)."""
    qs = {_qlabel(q): q for q in P.questions()}
    q = qs.get(choice)
    question = (free or "").strip() or (q["question"] if q else "")
    gold = q["gold"] if q and not (free or "").strip() else []
    if not question:
        return "Pick or type a question.", ui.df([]), ui.df([]), ui.df([]), ""
    extra = [getattr(u, "name", u) for u in (uploads or [])]
    a = P.run(question, faults=set(faults or []), control=bool(control), k=int(k), extra_pdfs=extra,
              gold=gold, tracer=tracer, session=session)
    badge = "🟢 answered" if a.status == "answered" else "🟠 not enough evidence"
    head = f"### {badge}\n\n{a.text}\n\n<sub>run `{a.run_id}` · answered by **{a.provider}**</sub>"
    claims = [{"claim": c.text, "cites": ", ".join(c.cites), "support": c.support, "score": c.support_score}
              for c in a.claims]
    ev = [{"source": e.source_id, "doc": e.doc, "version": e.version, "where": e.location, "passage": e.quote}
          for e in a.evidence]
    notes = "\n".join(f"- {n}" for n in a.notes) or "- (none)"
    return head, ui.df(claims), ui.df(ev), ui.df(a.retrieved), notes


def audit_view(choice, free, faults, control, k):
    qs = {_qlabel(q): q for q in P.questions()}
    q = qs.get(choice)
    question = (free or "").strip() or (q["question"] if q else "")
    a = P.run(question, faults=set(faults or []), control=bool(control), k=int(k), gold=q["gold"] if q else [])
    return ui.df(P.audit(a))


def library_view(stale):
    return ui.df([{"id": p.id, "doc": p.doc, "version": p.version, "page": p.page, "section": p.section,
                   "text": p.text} for p in P.library(stale=bool(stale))])


def build_ui(db_path=None):
    import gradio as gr
    con = store.connect(db_path or store.default_path("p01"))
    tracer = Tracer(con, "p01")
    labels = [_qlabel(q) for q in P.questions()]
    with gr.Blocks(title=META["title"]) as demo:
        gr.HTML(ui.header(META))
        gr.Markdown(llm.mode_line())
        with gr.Tab("▶ Run it"):
            with gr.Row():
                with gr.Column(scale=3):
                    choice = gr.Dropdown(labels, value=labels[0], label="Question (10 test questions, 2 the documents can't answer)")
                    free = gr.Textbox(label="…or type your own", placeholder="Can I return an opened razor?")
                    uploads = gr.File(label="Add your own text PDFs (optional; scanned PDFs need OCR, not covered)",
                                      file_count="multiple", file_types=[".pdf"])
                with gr.Column(scale=2):
                    faults = gr.CheckboxGroup(list(P.FAULTS), label="💥 Break it", info=" · ".join(
                        f"{k}: {v}" for k, v in P.FAULTS.items()))
                    control = gr.Checkbox(True, label="🛡 Evidence controls: latest version only · abstain when "
                                                      "evidence is missing · support check on every citation")
                    k = gr.Slider(1, 8, 4, step=1, label="Passages retrieved (k)")
                    go = gr.Button("Ask", variant="primary")
            answer = gr.Markdown()
            with gr.Row():
                claims = gr.Dataframe(label="Claims and their citations", wrap=True, interactive=False)
                evidence = gr.Dataframe(label="Evidence (the cited passages, with version and page)", wrap=True,
                                        interactive=False)
            retrieved = gr.Dataframe(label="Retrieved: keyword rank + vector rank → fused (RRF); coverage = how much "
                                           "of the question the passage covers", interactive=False)
            notes = gr.Markdown()
            go.click(lambda *a: ask_view(*a, tracer=tracer), inputs=[choice, free, faults, control, k, uploads],
                     outputs=[answer, claims, evidence, retrieved, notes])
            gr.Markdown("**Open every citation** (what a reviewer does): does the cited passage contain the claim?")
            aud = gr.Button("Audit the citations")
            audit = gr.Dataframe(ui.df([]), wrap=True, interactive=False)
            aud.click(audit_view, inputs=[choice, free, faults, control, k], outputs=audit)
        with gr.Tab("📚 Library"):
            stale = gr.Checkbox(False, label="Include the old refund policy (v2)")
            lib = gr.Dataframe(wrap=True, interactive=False)
            gr.Button("Show passages").click(library_view, inputs=stale, outputs=lib)
        with gr.Tab("✅ Prove it"):
            ui.prove_panel(suite)
            gr.Markdown(f"<span class='wk-note'>The abstain bar ({P.ABSTAIN_BELOW:.0%} coverage) was tuned on these "
                        "10 questions. Ten questions are a debugging set, not proof of reliability.</span>")
        with gr.Tab("🧾 Trace"):
            ui.trace_panel(lambda: tracer)
        with gr.Tab("📖 About"):
            gr.Markdown(ABOUT)
    return demo


ABOUT = """
**Workflow.** PDFs → text page by page (pypdf) → one passage per numbered section, with doc, version, page and
section in its ID → keyword search (SQLite FTS5, BM25) and toy embeddings (character trigrams; *not a model*: swap in
Sentence Transformers for real meaning) → reciprocal rank fusion → the top passages go to the model → citations are
rebuilt from stored IDs → support check.

**The control lives in code, not in the prompt.** Old versions never reach the model; if the best passage doesn't
cover the question, the app abstains *before* calling the model; every citation is checked against its passage.

**Limits.** Word-overlap support checks are rough. Passages never cross pages here; real documents need page spans.
No OCR. Production warning from the article: a citation can point to a real page and still fail to support a claim.
"""


def launch(db_path=None, **kw):
    return ui.launch_blocks(build_ui(db_path), **kw)
