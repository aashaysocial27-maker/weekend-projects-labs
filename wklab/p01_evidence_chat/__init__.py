"""Project 1 · Evidence-First Chat With Your Docs (retrieval and citations)."""
from ..core import check_llmlab  # noqa: F401 - fail early if the host's llmlab is too old
from .acceptance import suite
from .pipeline import run
from .playground import CSS, META, build_ui, launch


def acceptance(control: bool = True) -> list[dict]:
    return suite.run(control=control)


__all__ = ["META", "CSS", "build_ui", "launch", "run", "acceptance"]
