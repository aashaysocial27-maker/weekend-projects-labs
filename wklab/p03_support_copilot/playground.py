"""Project 3 Playground: Support Reply Copilot With Approval.

    from wklab.p03_support_copilot import launch
    launch()
"""
from __future__ import annotations

import json
import os
import tempfile

from ..core import llm, store, ui
from . import copilot as C
from .acceptance import suite

META = {"short": "Support copilot", "id": "p03", "number": 3, "title": "Support Reply Copilot With Approval",
        "skill": "Grounding and execution permissions",
        "lesson": "Generating a response and authorising its execution are separate responsibilities."}
CSS = ui.CSS


def _tlabel(t):
    return f"{t['id']} · {t['subject']} ({t['customer']})"


def state_view(cp: C.Copilot, draft_id: str):
    """Everything about one draft: current version, its evidence, versions, approvals, inbox, audit."""
    if not draft_id:
        return "No draft yet.", "", "", "", ui.df([]), ui.df([]), ui.df([]), ui.df([]), ui.df([])
    cur = cp.latest(draft_id)
    refs = json.loads(cur["policy_refs"])
    ev = [{"section": p["id"], "title": p["title"], "text": p["text"]} for p in C.policies() if p["id"] in refs]
    head = (f"**{draft_id} · v{cur['version']} · {cur['status']}** · ticket {cur['ticket_id']} · "
            f"drafted by: {cur['editor']}")
    return (head, cur["recipient"], cur["subject"], cur["body"], ui.df(ev), ui.df(cp.versions(draft_id)),
            ui.df(cp.approvals(draft_id)), ui.df(cp.outbox(draft_id)), ui.df(cp.audit_log(draft_id)))


def scenario_view(name, control):
    r = C.scenario(name, os.path.join(tempfile.mkdtemp(), "scenario.db"), bool(control))
    verdict = "✅ as expected" if r["pass"] else "❌ NOT as expected"
    md = (f"### {verdict}: {r['outcome']} (expected **{r['expected']}**) · messages in inbox: "
          f"**{r['messages in inbox']}** (expected {r['expected in inbox']})\n\n" + "\n".join(f"1. {s}" for s in r["steps"]))
    return md, ui.df(r["audit"])


def build_ui(db_path=None):
    import gradio as gr
    cp = C.Copilot(db_path or store.default_path("p03"))
    labels = [_tlabel(t) for t in C.tickets()]
    by_label = {_tlabel(t): t["id"] for t in C.tickets()}
    with gr.Blocks(title=META["title"]) as demo:
        gr.HTML(ui.header(META))
        gr.Markdown(llm.mode_line())
        draft_id = gr.State("")
        with gr.Tab("▶ Run it · review queue"):
            with gr.Row():
                tk = gr.Dropdown(labels, value=labels[0], label="Ticket", scale=3)
                mk = gr.Button("Draft a reply", variant="primary")
                existing = gr.Dropdown([], label="…or open an existing draft", scale=2)
                load = gr.Button("Open")
            head = gr.Markdown()
            with gr.Row():
                with gr.Column(scale=3):
                    rcpt = gr.Textbox(label="Recipient")
                    subj = gr.Textbox(label="Subject")
                    body = gr.Textbox(label="Body", lines=8)
                with gr.Column(scale=2):
                    ev = gr.Dataframe(label="Policy evidence the draft relies on (with version)", wrap=True,
                                      interactive=False)
            with gr.Row():
                reviewer = gr.Textbox("maya.reviewer", label="Reviewer")
                save = gr.Button("Save edit (new version)")
                appr = gr.Button("✅ Approve this version")
                rej = gr.Button("⛔ Reject")
                control = gr.Checkbox(True, label="🛡 Execution gate on")
                send = gr.Button("📤 Send", variant="primary")
            result = gr.Markdown()
            with gr.Row():
                vers = gr.Dataframe(label="Versions", wrap=True, interactive=False)
                apps = gr.Dataframe(label="Approvals (bound to version + payload hash)", interactive=False)
            with gr.Row():
                inbox = gr.Dataframe(label="Test inbox (mock sender: nothing leaves this machine)", interactive=False)
                audit = gr.Dataframe(label="Audit log", wrap=True, interactive=False)
            outs = [head, rcpt, subj, body, ev, vers, apps, inbox, audit]

            def refresh(d):
                return state_view(cp, d)

            def make(label):
                d = cp.draft(by_label[label])
                return (d, gr.update(choices=[r["draft_id"] for r in cp.drafts()], value=d), *refresh(d))

            mk.click(make, tk, [draft_id, existing, *outs])
            load.click(lambda d: (d, *refresh(d)), existing, [draft_id, *outs])

            def do_save(d, r, s, b, who):
                if not d:
                    return "Draft something first.", *refresh(d)
                v = cp.edit(d, editor=who, recipient=r, subject=s, body=b)
                return f"Saved as v{v}. It needs its own approval.", *refresh(d)

            def do(d, fn, *a):
                if not d:
                    return "Draft something first.", *refresh(d)
                return fn(d, *a), *refresh(d)

            save.click(do_save, [draft_id, rcpt, subj, body, reviewer], [result, *outs])
            appr.click(lambda d, who: do(d, lambda x, w: f"Approved: {cp.approve(x, w)}", who), [draft_id, reviewer],
                       [result, *outs])
            rej.click(lambda d, who: do(d, lambda x, w: f"Rejected: {cp.reject(x, w)}", who), [draft_id, reviewer],
                      [result, *outs])

            def do_send(d, ctl):
                if not d:
                    return "Draft something first.", *refresh(d)
                o = cp.send(d, bool(ctl))
                icon = {"ok": "📤", "blocked": "⛔", "deduplicated": "♻️"}.get(o.status, "")
                return f"### {icon} {o.status}: {o.detail}", *refresh(d)

            send.click(do_send, [draft_id, control], [result, *outs])
            gr.Markdown("Try it: press **Send** before approving; approve, then change the recipient and **Save**; "
                        "approve, send, then send again. Turn the gate off and repeat.")
            reset = gr.Button("Reset demo data")
            reset.click(lambda: (cp.reset(), "")[1], outputs=draft_id)
        with gr.Tab("💥 Break it"):
            gr.Markdown("Each scenario runs from scratch on a throwaway database, so you can repeat it.")
            with gr.Row():
                name = gr.Radio(list(C.FAULTS), value="send_before_approval", label="Scenario",
                                info=" · ".join(f"{k}: {v}" for k, v in C.FAULTS.items()))
                sctl = gr.Checkbox(True, label="🛡 Execution gate on")
                runb = gr.Button("Run scenario", variant="primary")
            smd = gr.Markdown()
            saud = gr.Dataframe(label="Audit log", wrap=True, interactive=False)
            runb.click(scenario_view, [name, sctl], [smd, saud])
        with gr.Tab("✅ Prove it"):
            ui.prove_panel(suite)
        with gr.Tab("🧾 Trace"):
            ui.trace_panel(lambda: cp.tracer)
        with gr.Tab("📖 About"):
            gr.Markdown(ABOUT)
    return demo


ABOUT = """
**Why a prompt can't be the gate.** "Wait for approval" in a prompt is a request to the model; the send function can
still be called. Here the gate is in `Copilot.send()`, checked at execution, bound to the exact payload (recipient,
subject, body) by a hash, and each approval is consumed once, atomically.

**What persists.** Drafts, versions, approvals, the inbox and the audit log are in SQLite. Gradio's session state
dies with the browser tab; approvals must not.

**Not covered (production).** Reviewer permissions (who may approve what), policy freshness checks, a real helpdesk
API and reconciling uncertain delivery (see Project 10).
"""


def launch(db_path=None, **kw):
    return ui.launch_blocks(build_ui(db_path), **kw)
