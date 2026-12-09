"""One SQLite file per project, so state that matters (approvals, receipts, operations) survives a refresh and a restart.

The file lives in $WKLAB_HOME (default ~/.wklab). Pass `db_path` to put it somewhere else, e.g. a host project's
data folder or a temporary directory in tests.
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path


def home() -> Path:
    p = Path(os.environ.get("WKLAB_HOME", Path.home() / ".wklab"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def default_path(project_id: str) -> Path:
    return home() / f"{project_id}.db"


def connect(path: str | os.PathLike, schema: str = "") -> sqlite3.Connection:
    """Open (and create) the database. Rows come back as dicts-by-name; `schema` is run idempotently."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), isolation_level=None, check_same_thread=False, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    if schema:
        con.executescript(schema)
    return con


def rows(cur) -> list[dict]:
    return [dict(r) for r in cur.fetchall()]
