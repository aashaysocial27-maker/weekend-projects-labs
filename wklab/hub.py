"""The Weekend Projects hub: all twelve projects in one app.

    python -m wklab.hub            # http://127.0.0.1:7860
    from wklab.hub import launch; launch()
"""
from __future__ import annotations

from . import catalog
from .core import llm, ui

TITLE = "Weekend Projects Labs: 12 production AI projects"
CSS = ui.CSS
INTRO = f"""
# 🛠️ Weekend Projects Labs
**Pick one real workflow. Then make its failures visible.** Each project has the same panels: **▶ Run it** ·
**💥 Break it** · **🛡 Control** · **✅ Prove it** · **🧾 Trace**. Switch the control off and the acceptance tests
fail: that failure is the lesson.

<span class='wk-note'>{ui.INVENTED}</span>

**Where to start:** new to retrieval → **1**. Have a RAG app and want to know why it fails → **2**. Actions with
approvals → **3**, then **10**.
"""


def build_ui(db_dir=None):
    import gradio as gr
    from pathlib import Path
    with gr.Blocks(title=TITLE) as demo:
        with gr.Tab("🏠 Pick a project"):
            gr.Markdown(INTRO)
            gr.Markdown(llm.mode_line())
            gr.Dataframe(ui.df(catalog.rows()), wrap=True, interactive=False)
        planned = []
        for pid, mod, title, skill, fail, ctl in catalog.PROJECTS:
            m = catalog.module(pid)
            if not m:
                planned.append(f"### {int(pid[1:])}. {title}\n**Skill:** {skill} · **💥 Break it:** {fail} · "
                               f"**🛡 Control:** {ctl}")
                continue
            with gr.Tab(f"{int(pid[1:])} · {m.META['short']}"):
                m.build_ui(Path(db_dir) / f"{pid}.db" if db_dir else None)   # built inside the tab = rendered here
        if planned:
            with gr.Tab(f"📋 Next ({len(planned)})"):
                gr.Markdown("These are being built next, in this order: 2 → 9 → 6 → 5 → 4 → 11 → 8 → 7 → 12.\n\n"
                            + "\n\n".join(planned))
    return demo


def launch(db_dir=None, **kw):
    return ui.launch_blocks(build_ui(db_dir), **kw)


if __name__ == "__main__":
    import os
    os.environ.setdefault("LLMLAB_NO_LAUNCH", "0")
    demo = build_ui()
    import gradio as gr
    demo.launch(css=CSS, theme=gr.themes.Soft())
