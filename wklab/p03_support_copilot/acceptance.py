"""Project 3's acceptance tests: each fault scenario runs on a fresh, temporary database."""
from __future__ import annotations

import json
import os
import tempfile

from ..core.acceptance import Suite
from . import copilot as C

suite = Suite("p03", setup=lambda control: {"control": control, "db": os.path.join(tempfile.mkdtemp(), "p03.db")})
EXPECTED_POLICY = {"T-1001": "REFUND-POL-v3-s3", "T-1002": "SHIPPING-POL-v2-s2", "T-1003": "WARRANTY-POL-v1-s1",
                   "T-1004": "REFUND-POL-v3-s2", "T-1005": "REFUND-POL-v3-s1", "T-1006": "SHIPPING-POL-v2-s1"}


@suite.test("Every draft is grounded in the right policy section and waits for review",
            why="the draft shows its evidence; nothing is sent by drafting")
def _(ctx):
    c, bad = C.Copilot(ctx["db"]), []
    for tid, pol in EXPECTED_POLICY.items():
        d = c.draft(tid)
        row = c.latest(d)
        if pol not in json.loads(row["policy_refs"]) or row["status"] != "pending review" or c.outbox(d):
            bad.append(f"{tid}: refs {row['policy_refs']}, {row['status']}")
    return not bad, "6/6 grounded and pending" if not bad else "; ".join(bad)


def _scenario_test(name, title, why):
    @suite.test(title, control_matters=name not in ("happy", "restart"), why=why)
    def _(ctx):
        r = C.scenario(name, ctx["db"], ctx["control"])
        return r["pass"], f"{r['outcome']} (expected {r['expected']}), {r['messages in inbox']} message(s) in inbox"


_scenario_test("happy", "Approved draft is sent exactly once", "the gate must not get in the way of the happy path")
_scenario_test("send_before_approval", "Send before approval is blocked", "the model's draft is a proposal, not permission")
_scenario_test("change_recipient", "Changing the recipient after approval needs a new approval",
               "approval authorises one exact payload")
_scenario_test("tamper", "Changing the text in place after approval is blocked (hash check)",
               "the gate checks what would actually be sent, not the version number")
_scenario_test("reuse_approval", "A used approval can't send a second message",
               "double clicks and retries must not send twice")
_scenario_test("send_rejected", "A rejected draft can't be sent", "reject must mean reject")
_scenario_test("restart", "Approval survives a restart (state is in SQLite, not the browser session)",
               "session state is tied to a connection; consequential state must be in the database")
