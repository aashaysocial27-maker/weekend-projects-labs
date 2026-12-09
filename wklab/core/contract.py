"""Shared record types. "Unknown" is a real value: a blank owner, a missing deadline or an unresolved outcome must be
representable, not guessed."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

UNKNOWN = "unknown"


class Evidence(BaseModel):
    """A pointer to the exact source text that supports something: which document, which version, where."""
    source_id: str = Field(description="stable ID of the passage, row, event or code unit")
    doc: str
    version: str
    location: str = Field(description="page, line range, timestamp ...")
    quote: str = ""


class Claim(BaseModel):
    text: str
    cites: list[str] = Field(default_factory=list)
    support: Literal["supported", "unsupported", "not checked"] = "not checked"
    support_score: float = 0.0


class Outcome(BaseModel):
    status: Literal["ok", "abstained", "blocked", "deduplicated", "failed", "uncertain"]
    detail: str = ""
