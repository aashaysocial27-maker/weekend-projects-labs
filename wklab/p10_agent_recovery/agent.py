"""Project 10 · AI Agent With Approvals and Recovery: a small, explicit state machine.

    PLANNING → WAITING_APPROVAL → APPROVED → EXECUTING → VERIFYING → DONE
                         ↘ STOPPED (rejected)        ↘ UNCERTAIN (outcome unknown: reconcile before anything else)

Rules, in code:
  * the plan's action gets a stable operation ID, saved BEFORE the side effect;
  * an approval is bound to the hash of the action's arguments; changing them needs a fresh approval;
  * every state change is a checkpoint in SQLite, so a new process can resume from it;
  * after a crash or a lost response, RECONCILE first (ask the service whether the operation happened), then decide.

With the control OFF: no stable operation ID, approvals aren't bound to arguments, and recovery is a blind retry.
The model (simulator or Claude) only proposes the plan. It never calls the tool itself.
"""
from __future__ import annotations

import json
import re
import time
import uuid

from llmlab import providers

from ..core import llm, store
from ..core.trace import Tracer, stable_hash
from .service import Conflict, LostResponse, TicketService

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(run_id TEXT PRIMARY KEY, request TEXT, state TEXT, args TEXT, args_hash TEXT,
    operation_id TEXT, approval_id TEXT, approved_hash TEXT, receipt TEXT, attempts INTEGER, control INTEGER,
    updated REAL);
"""
TERMINAL = {"DONE", "STOPPED", "WAITING_APPROVAL"}
FAULTS = {
    "crash_before_approval": "The app dies while the plan waits for approval",
    "fail_before_execution": "The app crashes after the checkpoint, before calling the tool",
    "lose_response": "The service creates the ticket, then the response is lost (timeout)",
    "duplicate_delivery": "The same approved operation is delivered twice (double click, queue redelivery)",
    "change_args": "The arguments change after approval",
}
PLAN_SCHEMA = {"type": "object", "properties": {
    "order_id": {"type": "string"}, "title": {"type": "string"},
    "priority": {"type": "string", "enum": ["low", "normal", "high"]}},
    "required": ["order_id", "title", "priority"], "additionalProperties": False}


class Crash(RuntimeError):
    """A simulated process crash."""


def _simulate_plan(request: str) -> dict:
    order = re.search(r"\b([A-Z]-\d{3,})\b", request)
    urgent = re.search(r"urgent|asap|today|broken|fire|smok", request, re.I)
    title = re.sub(r"\s+", " ", request).strip().rstrip(".")
    return {"order_id": order.group(1) if order else "unknown", "title": title[:80],
            "priority": "high" if urgent else "normal"}


class Agent:
    def __init__(self, db_path, service: TicketService):
        self.con = store.connect(db_path, SCHEMA)
        self.svc = service
        self.tracer = Tracer(self.con, "p10")

    # ---------------------------------------------------------------- checkpoints
    def get(self, run_id: str) -> dict:
        row = self.con.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        r = dict(row)
        r["args"] = json.loads(r["args"])
        r["receipt"] = json.loads(r["receipt"]) if r["receipt"] else None
        return r

    def _save(self, run_id: str, **changes):
        for k in ("args", "receipt"):
            if k in changes and not isinstance(changes[k], str) and changes[k] is not None:
                changes[k] = json.dumps(changes[k])
        sets = ", ".join(f"{k}=?" for k in changes)
        self.con.execute(f"UPDATE runs SET {sets}, updated=? WHERE run_id=?", (*changes.values(), time.time(), run_id))
        if "state" in changes:
            self.tracer.event(run_id, "checkpoint", state=changes["state"])

    def runs(self) -> list[dict]:
        return store.rows(self.con.execute("SELECT run_id, state, operation_id, args_hash, approved_hash, attempts, "
                                           "receipt FROM runs ORDER BY updated DESC"))

    # ---------------------------------------------------------------- the workflow
    def start(self, request: str, control: bool = True, session=None) -> str:
        run_id = self.tracer.start({"project": "p10", "request": request, "control": control})
        req = providers.Request(system="Turn the request into one create_ticket action for Cartwheel support.",
                                user=request, schema=PLAN_SCHEMA, max_tokens=300)
        args, meta = llm.ask_json(req, lambda: _simulate_plan(request), session=session)
        op = f"op-{uuid.uuid4().hex[:10]}" if control else None     # stable identity, saved before any side effect
        self.con.execute("INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                         (run_id, request, "PLANNING", json.dumps(args), stable_hash(args), op, None, None, None, 0,
                          int(control), time.time()))
        self.tracer.event(run_id, "planned", provider=meta["provider"], action="create_ticket", args=args)
        self._save(run_id, state="WAITING_APPROVAL")
        return run_id

    def approve(self, run_id: str, reviewer: str = "reviewer") -> str:
        r = self.get(run_id)
        aid = f"A-{uuid.uuid4().hex[:6]}"
        self._save(run_id, state="APPROVED", approval_id=aid, approved_hash=r["args_hash"])
        self.tracer.event(run_id, "approved", approval_id=aid, by=reviewer, args_hash=r["args_hash"])
        return aid

    def reject(self, run_id: str, reviewer: str = "reviewer") -> None:
        self._save(run_id, state="STOPPED")
        self.tracer.event(run_id, "rejected", by=reviewer)
        self.tracer.finish(run_id, "stopped")

    def change_args(self, run_id: str, **changes) -> None:
        r = self.get(run_id)
        args = {**r["args"], **changes}
        upd = {"args": args, "args_hash": stable_hash(args)}
        if r["control"] and r["state"] == "APPROVED":
            upd["state"] = "WAITING_APPROVAL"                   # the approval was for different arguments
        self._save(run_id, **upd)
        self.tracer.event(run_id, "args changed", changes=changes, needs_new_approval=bool(r["control"]))

    def step(self, run_id: str, fault: str | None = None) -> str:
        """Advance one state. Returns the new state. Raises Crash for simulated crashes."""
        r = self.get(run_id)
        ctl, state = bool(r["control"]), r["state"]
        if state == "APPROVED":
            if ctl and r["approved_hash"] != r["args_hash"]:
                self._save(run_id, state="WAITING_APPROVAL")
                return "WAITING_APPROVAL"
            self._save(run_id, state="EXECUTING", attempts=r["attempts"] + 1)   # checkpoint BEFORE the side effect
            if fault == "fail_before_execution":
                self.tracer.event(run_id, "crash", where="after checkpoint, before the tool call")
                raise Crash("process crashed before calling the tool")
            return self._execute(run_id, fault)
        if state in ("EXECUTING", "UNCERTAIN"):
            return self._recover(run_id, fault)
        if state == "VERIFYING":
            rec = r["receipt"]
            ok = rec and (not ctl or self.svc.lookup(r["operation_id"]) is not None)
            self._save(run_id, state="DONE" if ok else "UNCERTAIN")
            if ok:
                self.tracer.finish(run_id, f"done: {rec['ticket_id']}")
            return "DONE" if ok else "UNCERTAIN"
        return state

    def _execute(self, run_id: str, fault: str | None) -> str:
        r = self.get(run_id)
        op = r["operation_id"] if r["control"] else None
        try:
            rec = self.svc.create_ticket(r["args"], op, fault="lose_response" if fault == "lose_response" else None)
        except LostResponse as e:
            self._save(run_id, state="UNCERTAIN")
            self.tracer.event(run_id, "uncertain", error=str(e))
            return "UNCERTAIN"
        except Conflict as e:
            self._save(run_id, state="WAITING_APPROVAL")
            self.tracer.event(run_id, "conflict", error=str(e))
            return "WAITING_APPROVAL"
        self._save(run_id, state="VERIFYING", receipt=rec)
        self.tracer.event(run_id, "executed", receipt=rec)
        return "VERIFYING"

    def _recover(self, run_id: str, fault: str | None) -> str:
        r = self.get(run_id)
        if r["control"]:
            found = self.svc.lookup(r["operation_id"])
            self.tracer.event(run_id, "reconcile", operation_id=r["operation_id"], found=bool(found))
            if found:
                self._save(run_id, state="VERIFYING", receipt=found)
                return "VERIFYING"
            self._save(run_id, attempts=r["attempts"] + 1)
            return self._execute(run_id, None)                     # never happened: safe to execute, same ID
        self.tracer.event(run_id, "blind retry", attempt=r["attempts"] + 1)
        self._save(run_id, attempts=r["attempts"] + 1)
        return self._execute(run_id, None)

    def redeliver(self, run_id: str) -> dict:
        """Fault injector: the same approved operation arrives again (double click, queue redelivery)."""
        r = self.get(run_id)
        rec = self.svc.create_ticket(r["args"], r["operation_id"] if r["control"] else None)
        self.tracer.event(run_id, "redelivered", receipt=rec)
        return rec

    def resume(self, run_id: str, fault: str | None = None, max_steps: int = 10) -> str:
        """Run steps until the run finishes or needs a person. A fault applies to the first step only."""
        state = self.get(run_id)["state"]
        for _ in range(max_steps):
            if state in TERMINAL:
                break
            state = self.step(run_id, fault)
            fault = None
        return state


# ------------------------------------------------------------------ scenarios (Break it + acceptance)
REQUEST = "Customer Chen says the blender from order C-1103 arrived broken. Open a support ticket."


def scenario(name: str, agent_db, service_db, control: bool = True) -> dict:
    svc = TicketService(service_db)
    a = Agent(agent_db, svc)
    steps, rid = [], a.start(REQUEST, control)
    steps.append(f"planned {rid}: create_ticket {a.get(rid)['args']} · operation {a.get(rid)['operation_id']}")

    def restart():
        nonlocal a, svc
        a.con.close()
        svc = TicketService(service_db)
        a = Agent(agent_db, svc)          # a new process: only the databases survive
        steps.append(f"restarted · saved state: {a.get(rid)['state']}")

    want_state, want_tickets = "DONE", 1
    if name == "happy":
        a.approve(rid)
    elif name == "crash_before_approval":
        restart()
        st = a.resume(rid)
        steps.append(f"resumed without approval → {st}")
        want_state, want_tickets = "WAITING_APPROVAL", 0
    elif name == "restart_while_waiting":
        restart()
        steps.append(f"approved after restart: {a.approve(rid)}")
    elif name == "fail_before_execution":
        a.approve(rid)
        try:
            a.step(rid, "fail_before_execution")
        except Crash as e:
            steps.append(f"💥 {e}")
        restart()
    elif name == "lose_response":
        a.approve(rid)
        steps.append(f"executed → {a.step(rid, 'lose_response')} (tickets in service: {svc.count()})")
        restart()
    elif name == "duplicate_delivery":
        a.approve(rid)
        steps.append(f"first run → {a.resume(rid)}")
        rec = a.redeliver(rid)
        steps.append(f"redelivered → {rec['ticket_id']} (replayed={rec['replayed']})")
    elif name == "change_args":
        a.approve(rid)
        a.change_args(rid, priority="low", order_id="C-9999")
        steps.append("arguments changed after approval")
        want_state, want_tickets = "WAITING_APPROVAL", 0
    else:
        raise ValueError(name)
    final = a.resume(rid)
    steps.append(f"resume → {final}")
    n = svc.count()
    r = a.get(rid)
    return {"scenario": name, "run_id": rid, "steps": steps, "state": final, "expected state": want_state,
            "tickets": n, "expected tickets": want_tickets, "receipt": r["receipt"],
            "pass": final == want_state and n == want_tickets, "events": a.tracer.events(rid),
            "service": svc.tickets()}
