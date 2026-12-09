"""The shared playground layout: every project shows the same panels.

    ▶ Run it      the happy path, with the evidence beside the output
    💥 Break it   switches for the failures the article says to test
    🛡 Control    the project's main control, on or off, so you see the outcome with and without it
    ✅ Prove it   the acceptance tests, run now, with the control on and off
    🧾 Trace      every run's ID, configuration, evidence IDs, proposed and executed actions

`build_ui()` in each project returns a `gr.Blocks`. To place a project inside another playground, call
`.render()` on it inside a tab (see README, "Use a project in another repo").
"""
from __future__ import annotations

import os
import sys

import pandas as pd

from . import acceptance as acc

CSS = (".gradio-container {max-width: 1250px !important} .wk-note {font-size: 12px; color: #666} "
       ".wk-ok {color: #0a7a2f; font-weight: 600} .wk-bad {color: #b3261e; font-weight: 600}")
INVENTED = ("Cartwheel, its customers, staff, orders and documents are invented for teaching. "
            "No real company or person is described.")


def df(rows) -> pd.DataFrame:
    return pd.DataFrame(rows) if rows is not None and len(rows) else pd.DataFrame({"": ["(nothing)"]})


def header(meta: dict) -> str:
    return (f"<div style='font:700 20px system-ui'>{meta['number']}. {meta['title']}</div>"
            f"<div style='font:500 14px system-ui;color:#444'>Skill: {meta['skill']} · <i>{meta['lesson']}</i></div>"
            f"<div class='wk-note'>{INVENTED}</div>")


def prove_panel(suite) -> None:
    """Build the ✅ Prove it panel inside the current Blocks context."""
    import gradio as gr
    gr.Markdown("Run the project's acceptance tests now. Then switch the control **off** and run them again: the "
                "tests marked *control matters* should fail. That failure is what this project teaches.")
    with gr.Row():
        on = gr.Button("Run with the control ON", variant="primary")
        off = gr.Button("Run with the control OFF")
        both = gr.Button("Compare ON vs OFF")
    summary = gr.Markdown()
    table = gr.Dataframe(wrap=True, interactive=False)

    def run(control):
        res = suite.run(control=control)
        return acc.summary(res), df([{k: v for k, v in r.items() if k != "ok"} for r in res])

    def compare():
        a, b = suite.run(control=True), suite.run(control=False)
        rows = [{"test": x["test"], "control ON": x[""], "control OFF": y[""],
                 "control matters": x["control matters"], "with control OFF": y["detail"]} for x, y in zip(a, b)]
        return (f"Control ON: **{sum(r['ok'] for r in a)}/{len(a)}** pass · control OFF: "
                f"**{sum(r['ok'] for r in b)}/{len(b)}** pass"), df(rows)

    on.click(lambda: run(True), outputs=[summary, table])
    off.click(lambda: run(False), outputs=[summary, table])
    both.click(compare, outputs=[summary, table])


def trace_panel(get_tracer) -> None:
    """Build the 🧾 Trace panel. `get_tracer()` returns the project's Tracer."""
    import gradio as gr
    gr.Markdown("Every run is recorded with its ID, the hash of its configuration and its events (evidence IDs, "
                "proposed and executed actions, approvals, errors). Paste a run ID to see its events.")
    with gr.Row():
        refresh = gr.Button("Show recent runs")
        rid = gr.Textbox(label="Run ID", scale=3)
        show = gr.Button("Show events", variant="primary")
    recent = gr.Dataframe(interactive=False)
    config = gr.JSON(label="Configuration")
    events = gr.Dataframe(wrap=True, interactive=False)
    refresh.click(lambda: df(get_tracer().recent()), outputs=recent)
    show.click(lambda r: (get_tracer().config(r), df(get_tracer().events(r))), inputs=rid, outputs=[config, events])


def launch_blocks(demo, share: bool | None = None, port: int | None = None, **kw):
    """Serve a project's (or the hub's) Blocks. LLMLAB_NO_LAUNCH=1 builds without serving (CI)."""
    import gradio as gr
    if os.environ.get("LLMLAB_NO_LAUNCH") == "1":
        print("Playground built (not launched: LLMLAB_NO_LAUNCH=1).")
        return demo
    if share is None:
        share = "google.colab" in sys.modules
    try:
        from llmlab.guide import HEAD
    except ImportError:
        HEAD = None
    demo.launch(share=share, server_port=port, prevent_thread_lock=True, css=CSS, head=HEAD,
                theme=gr.themes.Soft(), quiet=True, **kw)
    if not share:
        print(f"Playground running at http://127.0.0.1:{port or os.environ.get('GRADIO_SERVER_PORT', 7860)}")
    return demo
