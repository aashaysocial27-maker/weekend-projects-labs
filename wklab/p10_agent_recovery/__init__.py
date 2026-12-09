"""Project 10 · AI Agent With Approvals and Recovery (state, approvals and idempotency)."""
from ..core import check_llmlab  # noqa: F401
from .acceptance import suite
from .agent import Agent, scenario as run
from .playground import CSS, META, build_ui, launch
from .service import TicketService


def acceptance(control: bool = True) -> list[dict]:
    return suite.run(control=control)


__all__ = ["META", "CSS", "build_ui", "launch", "run", "acceptance", "Agent", "TicketService"]
