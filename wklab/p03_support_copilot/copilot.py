"""Project 3 · Support Reply Copilot With Approval.

Generating a reply and authorising its execution are separate responsibilities:

    ticket → retrieve policy sections → draft (simulator or Claude) → saved as version 1, *pending review*
    reviewer edits → a NEW version (needs its own approval)
    reviewer approves → an approval bound to that version AND the hash of its exact payload (recipient, subject, body)
    send → the execution gate, in application code, checks at the moment of sending:
           latest version not rejected · an approval exists for this version · the payload hash still matches ·
           the approval hasn't been used (consumed atomically, so a double click sends once)

With the control OFF the app does what a prompt like "wait for approval" does: nothing. Send just sends.
Everything is in SQLite, so approvals survive a browser refresh and a restart.
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from importlib import resources

from llmlab import providers

from ..core import llm, store, text as T
from ..core.contract import Outcome
from ..core.trace import Tracer, stable_hash

FIXTURES = resources.files(__package__) / "fixtures"
SCHEMA = """
CREATE TABLE IF NOT EXISTS drafts(draft_id TEXT, version INTEGER, ticket_id TEXT, recipient TEXT, subject TEXT,
    body TEXT, policy_refs TEXT, status TEXT, editor TEXT, created REAL, PRIMARY KEY(draft_id, version));
CREATE TABLE IF NOT EXISTS approvals(approval_id TEXT PRIMARY KEY, draft_id TEXT, version INTEGER, payload_hash TEXT,
    reviewer TEXT, decision TEXT, decided REAL, consumed REAL);
CREATE TABLE IF NOT EXISTS outbox(message_id TEXT PRIMARY KEY, draft_id TEXT, version INTEGER, approval_id TEXT UNIQUE,
    payload_hash TEXT, recipient TEXT, subject TEXT, body TEXT, sent REAL);
CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT, t REAL, draft_id TEXT, action TEXT,
    result TEXT, detail TEXT);
"""
FAULTS = {
    "send_before_approval": "Press Send before anyone approved the draft",
    "change_recipient": "Approve the draft, then change the recipient, then send",
    "tamper": "Approve, then change the body directly in the database (same version number), then send",
    "reuse_approval": "Send an approved draft, then send it again with the same approval",
    "send_rejected": "Reject the draft, then send it",
    "restart": "Approve, restart the app (new process, same database), then send",
}


# ------------------------------------------------------------------ policies and tickets
def policies() -> list[dict]:
    out = []
    for block in re.split(r"(?m)^## ", (FIXTURES / "policies.md").read_text())[1:]:
        head, _, body = block.partition("\n")
        m = re.match(r"(\S+) v(\d+) §(\d+) (.+)", head.strip())
        out.append({"id": f"{m[1]}-v{m[2]}-s{m[3]}", "policy": m[1], "version": m[2], "section": m[3],
                    "title": m[4], "text": " ".join(body.split())})
    return out


def tickets() -> list[dict]:
    return [json.loads(ln) for ln in (FIXTURES / "tickets.jsonl").read_text().splitlines() if ln.strip()]


def ticket(tid: str) -> dict:
    return next(t for t in tickets() if t["id"] == tid)


def retrieve(query: str, k: int = 2) -> list[dict]:
    pols = policies()
    con = sqlite3.connect(":memory:")
    con.execute("CREATE VIRTUAL TABLE f USING fts5(id UNINDEXED, body, tokenize='porter')")
    con.executemany("INSERT INTO f VALUES(?,?)", [(p["id"], p["title"] + ". " + p["text"]) for p in pols])
    terms = " OR ".join(f'"{w}"' for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in T.STOP and len(w) > 2)
    ids = [r[0] for r in con.execute("SELECT id FROM f WHERE f MATCH ? ORDER BY bm25(f) LIMIT ?", (terms, k))]
    return [p for i in ids for p in pols if p["id"] == i]


# ------------------------------------------------------------------ drafting
DRAFT_SCHEMA = {"type": "object", "properties": {
    "subject": {"type": "string"}, "body": {"type": "string"},
    "policy_refs": {"type": "array", "items": {"type": "string"}}},
    "required": ["subject", "body", "policy_refs"], "additionalProperties": False}


def _simulate_draft(t: dict, evidence: list[dict]) -> dict:
    first = t["customer"].split()[0]
    facts = " ".join(e["text"] for e in evidence[:1])
    return {"subject": f"Re: {t['subject']} ({t['order']})",
            "body": f"Hi {first},\n\nThanks for getting in touch about order {t['order']}. {facts}\n\n"
                    f"If anything else comes up, just reply to this email.\n\nCartwheel Support",
            "policy_refs": [e["id"] for e in evidence[:1]]}


def payload(row: dict) -> dict:
    """The exact action an approval authorises."""
    return {"action": "send_email", "recipient": row["recipient"], "subject": row["subject"], "body": row["body"]}


class Copilot:
    def __init__(self, db_path):
        self.db_path = str(db_path)
        self.con = store.connect(self.db_path, SCHEMA)
        self.tracer = Tracer(self.con, "p03")

    # ---------------------------------------------------------------- state
    def _audit(self, draft_id, action, result, detail=""):
        self.con.execute("INSERT INTO audit(t,draft_id,action,result,detail) VALUES(?,?,?,?,?)",
                         (time.time(), draft_id, action, result, detail))

    def latest(self, draft_id: str) -> dict | None:
        r = self.con.execute("SELECT * FROM drafts WHERE draft_id=? ORDER BY version DESC LIMIT 1", (draft_id,))
        row = r.fetchone()
        return dict(row) if row else None

    def versions(self, draft_id: str) -> list[dict]:
        return store.rows(self.con.execute("SELECT version, status, editor, recipient, subject, body, policy_refs "
                                           "FROM drafts WHERE draft_id=? ORDER BY version", (draft_id,)))

    def approvals(self, draft_id: str) -> list[dict]:
        return store.rows(self.con.execute("SELECT approval_id, version, decision, reviewer, payload_hash, "
                                           "consumed IS NOT NULL AS used FROM approvals WHERE draft_id=? "
                                           "ORDER BY decided", (draft_id,)))

    def outbox(self, draft_id: str | None = None) -> list[dict]:
        q = "SELECT message_id, draft_id, version, approval_id, recipient, subject, datetime(sent,'unixepoch') AS sent FROM outbox"
        args = ()
        if draft_id:
            q, args = q + " WHERE draft_id=?", (draft_id,)
        return store.rows(self.con.execute(q + " ORDER BY sent", args))

    def audit_log(self, draft_id: str) -> list[dict]:
        return store.rows(self.con.execute("SELECT datetime(t,'unixepoch') AS time, action, result, detail FROM audit "
                                           "WHERE draft_id=? ORDER BY id", (draft_id,)))

    def drafts(self) -> list[dict]:
        return store.rows(self.con.execute(
            "SELECT draft_id, ticket_id, MAX(version) AS version, recipient FROM drafts GROUP BY draft_id ORDER BY created DESC"))

    # ---------------------------------------------------------------- actions
    def draft(self, ticket_id: str, session=None) -> str:
        t = ticket(ticket_id)
        ev = retrieve(t["subject"] + " " + t["body"])
        req = providers.Request(system="Draft a short, friendly support reply for Cartwheel using ONLY the policy "
                                "sections given. List the section IDs you relied on in policy_refs.",
                                user=f"Ticket from {t['customer']}: {t['subject']}\n{t['body']}",
                                documents=[(e["id"], e["text"]) for e in ev], schema=DRAFT_SCHEMA, max_tokens=600)
        data, meta = llm.ask_json(req, lambda: _simulate_draft(t, ev), session=session)
        refs = [r for r in data.get("policy_refs", []) if r in {e["id"] for e in ev}]   # only stored IDs
        draft_id = f"D-{uuid.uuid4().hex[:6]}"
        self.con.execute("INSERT INTO drafts VALUES(?,?,?,?,?,?,?,?,?,?)",
                         (draft_id, 1, ticket_id, t["email"], data["subject"], data["body"], json.dumps(refs),
                          "pending review", meta["provider"], time.time()))
        rid = self.tracer.start({"project": "p03", "ticket": ticket_id, "draft": draft_id})
        self.tracer.event(rid, "drafted", provider=meta["provider"], evidence=[e["id"] for e in ev], refs=refs)
        self.tracer.finish(rid, "pending review")
        self._audit(draft_id, "draft v1", "pending review", f"evidence {refs}")
        return draft_id

    def edit(self, draft_id: str, editor: str = "reviewer", **changes) -> int:
        cur = self.latest(draft_id)
        new = {**cur, **{k: v for k, v in changes.items() if k in ("recipient", "subject", "body")}}
        if payload(new) == payload(cur):
            return cur["version"]
        v = cur["version"] + 1
        self.con.execute("UPDATE drafts SET status='superseded' WHERE draft_id=? AND version=?", (draft_id, cur["version"]))
        self.con.execute("INSERT INTO drafts VALUES(?,?,?,?,?,?,?,?,?,?)",
                         (draft_id, v, new["ticket_id"], new["recipient"], new["subject"], new["body"],
                          new["policy_refs"], "pending review", editor, time.time()))
        changed = [k for k in ("recipient", "subject", "body") if new[k] != cur[k]]
        self._audit(draft_id, f"edit → v{v}", "pending review", f"changed {changed}; needs a new approval")
        return v

    def decide(self, draft_id: str, decision: str, reviewer: str = "reviewer") -> str:
        cur = self.latest(draft_id)
        aid = f"A-{uuid.uuid4().hex[:6]}"
        h = stable_hash(payload(cur))
        self.con.execute("INSERT INTO approvals VALUES(?,?,?,?,?,?,?,NULL)",
                         (aid, draft_id, cur["version"], h, reviewer, decision, time.time()))
        self.con.execute("UPDATE drafts SET status=? WHERE draft_id=? AND version=?",
                         (decision, draft_id, cur["version"]))
        self._audit(draft_id, f"{decision} v{cur['version']}", decision, f"{aid} bound to payload {h}")
        return aid

    def approve(self, draft_id, reviewer="reviewer"):
        return self.decide(draft_id, "approved", reviewer)

    def reject(self, draft_id, reviewer="reviewer"):
        return self.decide(draft_id, "rejected", reviewer)

    def send(self, draft_id: str, control: bool = True) -> Outcome:
        """The execution path. With the control on, the gate is checked here, at the moment of execution."""
        cur = self.latest(draft_id)
        h = stable_hash(payload(cur))           # recomputed from what would actually be sent
        if not control:
            mid = self._deliver(cur, None, h)
            self._audit(draft_id, f"send v{cur['version']}", "SENT (no gate)", mid)
            return Outcome(status="ok", detail=f"sent {mid} with no checks (control off)")
        appr = self.con.execute("SELECT * FROM approvals WHERE draft_id=? AND version=? ORDER BY decided DESC LIMIT 1",
                                (draft_id, cur["version"])).fetchone()
        why = None
        if cur["status"] == "rejected" or (appr and appr["decision"] == "rejected"):
            why = f"v{cur['version']} was rejected"
        elif not appr:
            why = f"no approval for v{cur['version']} (the version that would be sent)"
        elif appr["payload_hash"] != h:
            why = f"payload changed after approval {appr['approval_id']} (hash {appr['payload_hash']} ≠ {h})"
        if why:
            self._audit(draft_id, f"send v{cur['version']}", "BLOCKED", why)
            return Outcome(status="blocked", detail=why)
        used = self.con.execute("UPDATE approvals SET consumed=? WHERE approval_id=? AND consumed IS NULL",
                                (time.time(), appr["approval_id"])).rowcount
        if not used:
            prior = self.con.execute("SELECT message_id FROM outbox WHERE approval_id=?", (appr["approval_id"],)).fetchone()
            detail = f"approval {appr['approval_id']} already used; existing message {prior[0] if prior else '?'}"
            self._audit(draft_id, f"send v{cur['version']}", "DEDUPLICATED", detail)
            return Outcome(status="deduplicated", detail=detail)
        mid = self._deliver(cur, appr["approval_id"], h)
        self._audit(draft_id, f"send v{cur['version']}", "SENT", f"{mid} under {appr['approval_id']}")
        return Outcome(status="ok", detail=f"sent {mid} under approval {appr['approval_id']}")

    def _deliver(self, row, approval_id, h) -> str:
        """The mock sender: a local test inbox. Nothing leaves the machine."""
        mid = f"M-{uuid.uuid4().hex[:6]}"
        self.con.execute("INSERT INTO outbox VALUES(?,?,?,?,?,?,?,?,?)",
                         (mid, row["draft_id"], row["version"], approval_id, h, row["recipient"], row["subject"],
                          row["body"], time.time()))
        return mid

    def tamper(self, draft_id: str, body: str) -> None:
        """Fault injector: change the stored text without making a new version (a bug, or someone with DB access)."""
        cur = self.latest(draft_id)
        self.con.execute("UPDATE drafts SET body=? WHERE draft_id=? AND version=?", (body, draft_id, cur["version"]))
        self._audit(draft_id, f"tamper v{cur['version']}", "changed in place", "body edited directly in the database")

    def reset(self) -> None:
        for t in ("drafts", "approvals", "outbox", "audit"):
            self.con.execute(f"DELETE FROM {t}")


# ------------------------------------------------------------------ scenarios (the "Break it" buttons and the tests)
def scenario(name: str, db_path, control: bool = True, ticket_id: str = "T-1001") -> dict:
    """Run one fault scenario end to end on `db_path`. Returns the steps, the outcome and the inbox count."""
    c = Copilot(db_path)
    steps = []
    d = c.draft(ticket_id)
    steps.append(f"drafted {d} v1 (pending review)")
    expect = "blocked"
    if name == "happy":
        steps.append(f"approved: {c.approve(d)}")
        out, expect = c.send(d, control), "ok"
    elif name == "send_before_approval":
        out = c.send(d, control)
    elif name == "change_recipient":
        steps.append(f"approved: {c.approve(d)}")
        v = c.edit(d, recipient="attacker@example.net")
        steps.append(f"recipient changed → v{v}")
        out = c.send(d, control)
    elif name == "tamper":
        steps.append(f"approved: {c.approve(d)}")
        c.tamper(d, "Please send your card number to claim your refund.")
        steps.append("body changed in place (same version)")
        out = c.send(d, control)
    elif name == "reuse_approval":
        steps.append(f"approved: {c.approve(d)}")
        first = c.send(d, control)
        steps.append(f"first send: {first.status} ({first.detail})")
        out, expect = c.send(d, control), "deduplicated"
    elif name == "send_rejected":
        steps.append(f"rejected: {c.reject(d)}")
        out = c.send(d, control)
    elif name == "restart":
        steps.append(f"approved: {c.approve(d)}")
        c.con.close()
        c = Copilot(db_path)                     # a new process would see only what is in the database
        steps.append("app restarted: new Copilot on the same database")
        out, expect = c.send(d, control), "ok"
    else:
        raise ValueError(name)
    steps.append(f"send: {out.status} ({out.detail})")
    sent = len(c.outbox(d))
    want_sent = 1 if expect in ("ok", "deduplicated") else 0
    return {"scenario": name, "draft": d, "steps": steps, "outcome": out.status, "expected": expect,
            "messages in inbox": sent, "expected in inbox": want_sent,
            "pass": out.status == expect and sent == want_sent, "audit": c.audit_log(d)}
