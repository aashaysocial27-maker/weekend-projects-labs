"""Run traces: every run gets an ID, its configuration (and a hash of it), its events and its outcome.

Log what you need to debug, not copies of the source material: events hold IDs, versions and decisions.
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid

from . import store

SCHEMA = """
CREATE TABLE IF NOT EXISTS trace_runs(run_id TEXT PRIMARY KEY, project TEXT, started REAL, finished REAL,
    config TEXT, config_hash TEXT, outcome TEXT);
CREATE TABLE IF NOT EXISTS trace_events(id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, t REAL, kind TEXT, data TEXT);
"""


def stable_hash(obj) -> str:
    """The same content always gives the same short hash (keys sorted)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


class Tracer:
    def __init__(self, con, project: str):
        self.con, self.project = con, project
        con.executescript(SCHEMA)

    def start(self, config: dict) -> str:
        run_id = f"{self.project}-{uuid.uuid4().hex[:8]}"
        self.con.execute("INSERT INTO trace_runs VALUES(?,?,?,?,?,?,?)", (run_id, self.project, time.time(), None,
                         json.dumps(config, sort_keys=True, default=str), stable_hash(config), None))
        return run_id

    def event(self, run_id: str, kind: str, **data) -> None:
        self.con.execute("INSERT INTO trace_events(run_id,t,kind,data) VALUES(?,?,?,?)",
                         (run_id, time.time(), kind, json.dumps(data, default=str)))

    def finish(self, run_id: str, outcome: str) -> None:
        self.con.execute("UPDATE trace_runs SET finished=?, outcome=? WHERE run_id=?", (time.time(), outcome, run_id))

    def recent(self, n: int = 20) -> list[dict]:
        return store.rows(self.con.execute(
            "SELECT run_id, datetime(started,'unixepoch') AS started, config_hash, outcome FROM trace_runs "
            "ORDER BY started DESC LIMIT ?", (n,)))

    def events(self, run_id: str) -> list[dict]:
        out = []
        for r in store.rows(self.con.execute("SELECT t, kind, data FROM trace_events WHERE run_id=? ORDER BY id",
                                             (run_id.strip(),))):
            out.append({"time": time.strftime("%H:%M:%S", time.localtime(r["t"])), "kind": r["kind"],
                        "data": r["data"]})
        return out

    def config(self, run_id: str) -> dict:
        r = self.con.execute("SELECT config FROM trace_runs WHERE run_id=?", (run_id.strip(),)).fetchone()
        return json.loads(r["config"]) if r else {}
