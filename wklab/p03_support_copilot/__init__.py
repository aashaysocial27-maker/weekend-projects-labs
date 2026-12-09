"""Project 3 · Support Reply Copilot With Approval (grounding and execution permissions)."""
from ..core import check_llmlab  # noqa: F401
from .acceptance import suite
from .copilot import Copilot, scenario as run
from .playground import CSS, META, build_ui, launch


def acceptance(control: bool = True) -> list[dict]:
    return suite.run(control=control)


__all__ = ["META", "CSS", "build_ui", "launch", "run", "acceptance", "Copilot"]
