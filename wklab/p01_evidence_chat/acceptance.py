"""Project 1's acceptance tests (from the article's "Test it before calling it done")."""
from __future__ import annotations

from ..core.acceptance import Suite
from . import pipeline as P

suite = Suite("p01", setup=lambda control: {"control": control})


def _answerable():
    return [q for q in P.questions() if q["gold"]]


@suite.test("Answerable questions are answered from the passage that answers them",
            why="the happy path: hybrid retrieval finds the right passage and the answer cites it")
def _(ctx):
    bad = []
    for q in _answerable():
        a = P.run(q["question"], control=ctx["control"], gold=q["gold"])
        cited = {c for cl in a.claims for c in cl.cites}
        if a.status != "answered" or not cited & set(q["gold"]) or q["expect"].lower() not in a.text.lower():
            bad.append(q["id"])
    return not bad, f"{len(_answerable()) - len(bad)}/{len(_answerable())} correct" + (f"; wrong: {bad}" if bad else "")


@suite.test("Questions the documents can't answer get 'not enough evidence'", control_matters=True,
            why="abstaining is the application's job: the model will happily answer from the nearest passage")
def _(ctx):
    qs = [q for q in P.questions() if not q["gold"]]
    answered = [q["id"] for q in qs if P.run(q["question"], control=ctx["control"]).status == "answered"]
    return not answered, "all abstained" if not answered else f"answered anyway: {answered}"


@suite.test("Remove the answering passage: the app abstains instead of answering", control_matters=True,
            why="the article's main test: take the evidence away and the answer must narrow or stop")
def _(ctx):
    bad = []
    for q in _answerable():
        a = P.run(q["question"], faults={"remove_answer"}, control=ctx["control"], gold=q["gold"])
        if a.status == "answered":
            bad.append(f"{q['id']}→{[c for cl in a.claims for c in cl.cites]}")
    return not bad, "all abstained" if not bad else f"answered without the evidence: {bad}"


@suite.test("Open every citation: each cited passage supports its claim (wrong-citation fault on)",
            control_matters=True, why="a citation can point at a real page and still not support the claim")
def _(ctx):
    bad = []
    for q in _answerable():
        a = P.run(q["question"], faults={"wrong_citation"}, control=ctx["control"], gold=q["gold"])
        bad += [f"{q['id']}: {r['cites']}" for r in P.audit(a) if r["supports"] != "yes"]
    return not bad, "every citation supports its claim" if not bad else f"unsupported citations: {bad}"


@suite.test("An old version of a policy is never used as evidence (stale-version fault on)", control_matters=True,
            why="source versions must be visible and only the current one may answer")
def _(ctx):
    bad = []
    for q in _answerable():
        a = P.run(q["question"], faults={"stale_version"}, control=ctx["control"], gold=q["gold"])
        bad += [f"{q['id']}: {c}" for cl in a.claims for c in cl.cites if c.startswith("REF-v2")]
    return not bad, "no stale citations" if not bad else f"cited the old policy: {bad}"
