"""Acceptance tests that run in pytest *and* live in the playground's "Prove it" panel.

    suite = Suite("p03")
    @suite.test("Send before approval is blocked", control_matters=True)
    def _(ctx): ...; return ok, "what happened"

Each test gets a fresh context from the suite's `setup(control=...)`. A test marked `control_matters` must FAIL when the
project's control is switched off: that is the lesson the project teaches, and `tests/` checks it.
"""
from __future__ import annotations

import time
import traceback
from dataclasses import dataclass
from typing import Callable


@dataclass
class Test:
    name: str
    fn: Callable
    control_matters: bool
    why: str


class Suite:
    def __init__(self, project: str, setup: Callable | None = None):
        self.project, self.setup, self.tests = project, setup, []

    def test(self, name: str, control_matters: bool = False, why: str = ""):
        def wrap(fn):
            self.tests.append(Test(name, fn, control_matters, why))
            return fn
        return wrap

    def run(self, control: bool = True, only: str | None = None) -> list[dict]:
        out = []
        for t in self.tests:
            if only and only not in t.name:
                continue
            t0 = time.perf_counter()
            try:
                ctx = self.setup(control=control) if self.setup else None
                ok, detail = t.fn(ctx)
            except Exception as e:  # noqa: BLE001 - a crashing test is a failing test, with its reason shown
                ok, detail = False, f"error: {type(e).__name__}: {e} | {traceback.format_exc(limit=2)[-300:]}"
            out.append({"": "✅" if ok else "❌", "test": t.name, "control": "on" if control else "off",
                        "control matters": "yes" if t.control_matters else "", "detail": detail,
                        "why": t.why, "ms": round((time.perf_counter() - t0) * 1000), "ok": bool(ok)})
        return out


def summary(results: list[dict]) -> str:
    n, ok = len(results), sum(r["ok"] for r in results)
    ctl = results[0]["control"] if results else "on"
    return f"**{ok}/{n} acceptance tests pass** with the control **{ctl}**."
