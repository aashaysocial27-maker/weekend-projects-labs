"""The mock external system: a ticket service with its own database (a separate file, like a real remote service).

Its contract, which makes safe retries possible:
  * `create_ticket(args, operation_id)` with an operation ID it has seen before and the SAME arguments returns the
    existing receipt (replayed=True) instead of creating another ticket;
  * the same operation ID with DIFFERENT arguments is refused (Conflict), never silently applied;
  * `lookup(operation_id)` tells you whether an operation happened, so an uncertain outcome can be reconciled.
The `lose_response` fault commits the ticket and then raises a timeout: the caller can't tell it succeeded.
"""
from __future__ import annotations

import json
import time
import uuid

from ..core import store
from ..core.trace import stable_hash

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets(ticket_id TEXT PRIMARY KEY, operation_id TEXT UNIQUE, args_hash TEXT, args TEXT,
    created REAL);
"""


class Conflict(Exception):
    """Operation ID reused with different arguments (HTTP 409 in a real API)."""


class LostResponse(TimeoutError):
    """The request was committed, but the response never arrived."""


class TicketService:
    def __init__(self, db_path):
        self.con = store.connect(db_path, SCHEMA)

    def _receipt(self, row, replayed=False) -> dict:
        return {"ticket_id": row["ticket_id"], "operation_id": row["operation_id"], "args_hash": row["args_hash"],
                "replayed": replayed}

    def create_ticket(self, args: dict, operation_id: str | None = None, fault: str | None = None) -> dict:
        h = stable_hash(args)
        if operation_id:
            row = self.con.execute("SELECT * FROM tickets WHERE operation_id=?", (operation_id,)).fetchone()
            if row:
                if row["args_hash"] != h:
                    raise Conflict(f"operation {operation_id} was already used with different arguments")
                return self._receipt(row, replayed=True)
        tid = f"TCK-{uuid.uuid4().hex[:6].upper()}"
        self.con.execute("INSERT INTO tickets VALUES(?,?,?,?,?)", (tid, operation_id, h, json.dumps(args), time.time()))
        if fault == "lose_response":
            raise LostResponse(f"timed out waiting for the response (the ticket {tid} WAS created)")
        row = self.con.execute("SELECT * FROM tickets WHERE ticket_id=?", (tid,)).fetchone()
        return self._receipt(row)

    def lookup(self, operation_id: str) -> dict | None:
        row = self.con.execute("SELECT * FROM tickets WHERE operation_id=?", (operation_id,)).fetchone()
        return self._receipt(row) if row else None

    def tickets(self) -> list[dict]:
        return store.rows(self.con.execute("SELECT ticket_id, operation_id, args, datetime(created,'unixepoch') AS "
                                           "created FROM tickets ORDER BY created"))

    def count(self) -> int:
        return self.con.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]

    def reset(self) -> None:
        self.con.execute("DELETE FROM tickets")
