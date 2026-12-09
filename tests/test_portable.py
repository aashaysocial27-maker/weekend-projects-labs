"""The plug-in contract: every project can be placed inside another repo's playground."""
import ast
import importlib
from pathlib import Path

import pytest

from wklab import catalog

PKG = Path(__file__).resolve().parents[1] / "wklab"
BUILT = catalog.built()
MODS = {p: m for p, m, *_ in catalog.PROJECTS if m}


@pytest.mark.parametrize("pid", BUILT)
def test_exports(pid):
    m = catalog.module(pid)
    for name in ("META", "CSS", "build_ui", "launch", "run", "acceptance"):
        assert hasattr(m, name), name
    for key in ("id", "number", "title", "short", "skill", "lesson"):
        assert key in m.META, key


@pytest.mark.parametrize("pid", BUILT)
def test_no_imports_between_projects(pid):
    """A project imports only llmlab, wklab.core and its own folder."""
    others = {m for p, m in MODS.items() if p != pid}
    for py in (PKG / MODS[pid]).rglob("*.py"):
        for node in ast.walk(ast.parse(py.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                parts = set(node.module.split("."))
                assert not parts & others, f"{py.name} imports {node.module}"


@pytest.mark.parametrize("pid", BUILT)
def test_no_repo_relative_data_paths(pid):
    """Fixtures are read from the package (importlib.resources), so they travel with it."""
    for py in (PKG / MODS[pid]).rglob("*.py"):
        src = py.read_text()
        assert "Path(__file__).parents" not in src and "os.getcwd" not in src, py.name


@pytest.mark.parametrize("pid", BUILT)
def test_mounts_inside_a_host_playground(pid, tmp_path):
    """What a host repo does: build the project inside one of its own tabs, with its own database path."""
    import gradio as gr
    m = catalog.module(pid)
    with gr.Blocks() as host:
        with gr.Tab("Host's own tab"):
            gr.Markdown("host content")
        with gr.Tab(m.META["title"]):
            m.build_ui(tmp_path / f"{pid}.db")
    assert len(host.fns) > 3
    assert (tmp_path / f"{pid}.db").exists(), "state must go to the database path the host gave"


def test_hub_builds(tmp_path):
    from wklab import hub
    assert hub.build_ui(tmp_path) is not None


def test_old_llmlab_fails_loudly(monkeypatch):
    from llmlab import providers
    from wklab.core import compat
    monkeypatch.delattr(providers, "spend_summary")
    with pytest.raises(ImportError, match="llmlab.providers.spend_summary"):
        compat.check_llmlab()
