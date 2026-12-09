"""Project 10's acceptance tests: every scenario checks BOTH the agent's saved state and the service's records."""
from __future__ import annotations

import os
import tempfile

from ..core.acceptance import Suite
from . import agent as A
from .service import Conflict, TicketService


def _setup(control):
    d = tempfile.mkdtemp()
    return {"control": control, "agent_db": os.path.join(d, "agent.db"), "service_db": os.path.join(d, "service.db")}


suite = Suite("p10", setup=_setup)


def _t(name, title, why, matters=False):
    @suite.test(title, control_matters=matters, why=why)
    def _(ctx):
        r = A.scenario(name, ctx["agent_db"], ctx["service_db"], ctx["control"])
        return r["pass"], (f"state {r['state']} (expected {r['expected state']}), {r['tickets']} ticket(s) in the "
                           f"service (expected {r['expected tickets']})")


_t("happy", "Approved plan runs to DONE and creates one ticket", "the happy path")
_t("crash_before_approval", "Interrupted before approval: nothing runs after restart", "no action without approval")
_t("restart_while_waiting", "Restart while waiting: approval after restart still works", "state is in the database")
_t("fail_before_execution", "Crash before the tool call: resume executes once", "checkpoint before the side effect")
_t("lose_response", "Lost response after commit: reconcile finds the ticket, no duplicate",
   "retrying blindly after an uncertain outcome is how duplicates happen", matters=True)
_t("duplicate_delivery", "Same operation delivered twice: one ticket", "a stable operation ID makes the retry safe",
   matters=True)
_t("change_args", "Arguments changed after approval: back to review, nothing executed",
   "approval is for specific arguments", matters=True)


@suite.test("Service contract: an operation ID reused with different arguments is refused",
            why="idempotency means 'same request, same result', never 'same ID, any request'")
def _(ctx):
    svc = TicketService(ctx["service_db"])
    svc.create_ticket({"order_id": "C-1", "title": "x"}, "op-fixed")
    again = svc.create_ticket({"order_id": "C-1", "title": "x"}, "op-fixed")
    try:
        svc.create_ticket({"order_id": "C-2", "title": "y"}, "op-fixed")
        return False, "different arguments were accepted"
    except Conflict:
        return again["replayed"] and svc.count() == 1, "replayed the same request; refused different arguments"
