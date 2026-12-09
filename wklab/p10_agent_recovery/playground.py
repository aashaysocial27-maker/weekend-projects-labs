"""Project 10 Playground: AI Agent With Approvals and Recovery.

    from wklab.p10_agent_recovery import launch
    launch()
"""
from __future__ import annotations

import os
import tempfile

from ..core import llm, store, ui
from . import agent as A
from .acceptance import suite
from .service import TicketService

META = {"short": "Agent recovery", "id": "p10", "number": 10, "title": "AI Agent With Approvals and Recovery",
        "skill": "State, approvals and idempotency",
        "lesson": "Safe recovery requires checking both saved execution state and the actual external outcome."}
CSS = ui.CSS
SCENARIOS = {"happy": "Happy path", "crash_before_approval": A.FAULTS["crash_before_approval"],
             "restart_while_waiting": "Restart while waiting for approval",
             "fail_before_execution": A.FAULTS["fail_before_execution"], "lose_response": A.FAULTS["lose_response"],
             "duplicate_delivery": A.FAULTS["duplicate_delivery"], "change_args": A.FAULTS["change_args"]}


def scenario_view(name, control):
    d = tempfile.mkdtemp()
    r = A.scenario(name, os.path.join(d, "agent.db"), os.path.join(d, "service.db"), bool(control))
    verdict = "✅ as expected" if r["pass"] else "❌ NOT as expected"
    md = (f"### {verdict}: state **{r['state']}** (expected {r['expected state']}) · tickets in the service: "
          f"**{r['tickets']}** (expected {r['expected tickets']})\n\n" + "\n".join(f"1. {s}" for s in r["steps"]))
    return md, ui.df(r["events"]), ui.df(r["service"])


class _Live:
    """The workbench's agent and service. 'Restart' throws both objects away and reopens the databases."""
    def __init__(self, agent_db, service_db):
        self.agent_db, self.service_db = agent_db, service_db
        self.restart()

    def restart(self):
        self.svc = TicketService(self.service_db)
        self.agent = A.Agent(self.agent_db, self.svc)


def build_ui(db_path=None):
    import gradio as gr
    base = str(db_path or store.default_path("p10"))
    live = _Live(base, base.replace(".db", "") + "-ticket-service.db")
    with gr.Blocks(title=META["title"]) as demo:
        gr.HTML(ui.header(META))
        gr.Markdown(llm.mode_line())
        rid = gr.State("")
        with gr.Tab("▶ Run it · workbench"):
            with gr.Row():
                req = gr.Textbox(A.REQUEST, label="Request to the agent", scale=4)
                control = gr.Checkbox(True, label="🛡 Operation ID + bound approval + reconcile")
                start = gr.Button("Plan", variant="primary")
            with gr.Row():
                appr = gr.Button("✅ Approve")
                rej = gr.Button("⛔ Reject")
                chg = gr.Button("✏️ Change priority after approval")
                fault = gr.Dropdown(["(none)", "fail_before_execution", "lose_response"], value="(none)",
                                    label="💥 Fault on the next step")
                step = gr.Button("Next step")
                resume = gr.Button("Resume to the end")
            with gr.Row():
                crash = gr.Button("💥 Restart the app (new process, same databases)")
                redeliver = gr.Button("💥 Deliver the operation again")
                reset = gr.Button("Reset demo data")
            msg = gr.Markdown()
            state = gr.JSON(label="Saved checkpoint (what a restarted process sees)")
            with gr.Row():
                events = gr.Dataframe(label="Run events", wrap=True, interactive=False)
                service = gr.Dataframe(label="The ticket service's own records (the external truth)", wrap=True,
                                       interactive=False)

            def show(r, m=""):
                if not r:
                    return m or "Plan something first.", {}, ui.df([]), ui.df(live.svc.tickets())
                return m, live.agent.get(r), ui.df(live.agent.tracer.events(r)), ui.df(live.svc.tickets())

            def guard(fn):
                def wrapped(r, *a):
                    if not r:
                        return show(r)
                    try:
                        return show(r, fn(r, *a))
                    except A.Crash as e:
                        return show(r, f"### 💥 {e}. Press **Restart the app**, then **Resume**.")
                return wrapped

            start.click(lambda q, c: (lambda r: (r, *show(r, f"Planned **{r}**. Waiting for approval.")))(
                live.agent.start(q, bool(c))), [req, control], [rid, msg, state, events, service])
            outs = [msg, state, events, service]
            appr.click(guard(lambda r: f"Approved: {live.agent.approve(r)}"), rid, outs)
            rej.click(guard(lambda r: (live.agent.reject(r), "Rejected.")[1]), rid, outs)
            chg.click(guard(lambda r: (live.agent.change_args(r, priority="high"), "Priority changed to high.")[1]),
                      rid, outs)
            step.click(guard(lambda r, f: f"→ **{live.agent.step(r, None if f == '(none)' else f)}**"), [rid, fault],
                       outs)
            resume.click(guard(lambda r: f"→ **{live.agent.resume(r)}**"), rid, outs)
            crash.click(guard(lambda r: (live.restart(), "Restarted: everything in memory is gone; the checkpoint "
                                                         "and the service's records remain.")[1]), rid, outs)
            redeliver.click(guard(lambda r: f"Redelivered → {live.agent.redeliver(r)}"), rid, outs)

            def do_reset():
                live.svc.reset()
                live.agent.con.execute("DELETE FROM runs")
                return "", *show("", "Reset.")
            reset.click(do_reset, outputs=[rid, *outs])
            gr.Markdown("Try it: Plan → Approve → set the fault to **lose_response** → Next step (UNCERTAIN, but the "
                        "service has the ticket) → Restart → Resume. Then turn the control off and repeat.")
        with gr.Tab("💥 Break it"):
            gr.Markdown("Each scenario runs from scratch on throwaway databases.")
            with gr.Row():
                name = gr.Radio(list(SCENARIOS), value="lose_response", label="Scenario",
                                info=" · ".join(f"{k}: {v}" for k, v in SCENARIOS.items()))
                sctl = gr.Checkbox(True, label="🛡 Control on")
                go = gr.Button("Run scenario", variant="primary")
            smd = gr.Markdown()
            with gr.Row():
                sev = gr.Dataframe(label="Run events", wrap=True, interactive=False)
                ssv = gr.Dataframe(label="Service records", wrap=True, interactive=False)
            go.click(scenario_view, [name, sctl], [smd, sev, ssv])
        with gr.Tab("✅ Prove it"):
            ui.prove_panel(suite)
        with gr.Tab("🧾 Trace"):
            ui.trace_panel(lambda: live.agent.tracer)
        with gr.Tab("📖 About"):
            gr.Markdown(ABOUT)
    return demo


ABOUT = """
**Why checkpoints are not enough.** A checkpoint records where *your* process was. It can't tell you whether the
ticket service committed the request before the response was lost. Only the service can: so the operation gets a
stable ID before the call, the service refuses to create a second ticket for the same ID, and recovery asks the
service (reconcile) before retrying.

**Plain state machine.** States and transitions are explicit Python, so you see the mechanics. LangGraph's
interrupts and SQLite checkpointer are the drop-in extension; note that LangGraph may rerun a node from its start,
so side effects need exactly this protection.

**Limits.** Exactly-once external effects are only as strong as the service's idempotency contract.
"""


def launch(db_path=None, **kw):
    return ui.launch_blocks(build_ui(db_path), **kw)
